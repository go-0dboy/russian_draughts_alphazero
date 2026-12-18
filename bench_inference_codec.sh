#!/usr/bin/env bash
# Test Python codec and policy normalization with the existing 0.35 Rust image. No build,
# no changes to production files or training replay. Run from experiment branch.
set -euo pipefail
cd "$(dirname "$0")"
data="$HOME/az-training"
image="draughts-selfplay:0.35"
seed=${AZ_BENCH_SEED:-20261217}
games=${AZ_BENCH_GAMES:-64}
repeats=${AZ_CODEC_REPEATS:-1}
profile_every=${AZ_CODEC_PROFILE_EVERY:-500}
[[ $games =~ ^[0-9]+$ && $games -gt 0 && $repeats =~ ^[0-9]+$ && $repeats -gt 0 ]] || exit 2
[[ $seed =~ ^[0-9]+$ && $profile_every =~ ^[0-9]+$ ]] || exit 2
test -r "$data/models/candidate_v2.rdnn"
test -d "$data/replay/run_gen001"
test -f python/inference_codec.py
test -f python/policy_normalization.py
sudo -v
sudo docker image inspect "$image" >/dev/null
if sudo systemctl is-active --quiet az-training.service; then
  echo "Stop the training service before benchmarking." >&2; exit 1
fi
root="$HOME/az-bench/$(date -u +%Y%m%dT%H%M%SZ)-codec-$$"
mkdir -p "$root"
sha256sum "$data/models/candidate_v2.rdnn" > "$root/model.sha256"
sha256sum python/inference_worker.py python/inference_codec.py python/policy_normalization.py python/torch_dataset.py > "$root/overlay.sha256"
git rev-parse HEAD > "$root/git.sha"
sudo docker image inspect --format '{{.Id}}' "$image" > "$root/image.id"
nvidia-smi > "$root/nvidia-smi.txt"
nvidia-smi --query-gpu=timestamp,name,utilization.gpu,memory.used,temperature.gpu,power.draw --format=csv -l 1 > "$root/gpu.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
container=(sudo docker run --rm --gpus all --user "$(id -u):$(id -g)" -e AZ_TORCH_DEVICE=cuda -e AZ_TORCH_BATCH=256
  -v "$data:/data:ro" -v "$root:/bench" -v "$PWD/python:/app/python:ro")
"${container[@]}" "$image" python python/test_inference_codec.py
"${container[@]}" "$image" python python/test_policy_normalization.py
"${container[@]}" "$image" python python/test_inference_worker.py
"${container[@]}" "$image" python python/bench_codec.py /data/replay/run_gen001 | tee "$root/codec.json"
# Each comparison changes exactly one factor: scalar -> vector codec,
# vector -> segmented normalization.
mode_env() {
  case "$1" in
    scalar) codec=scalar; softmax=scalar ;;
    vector) codec=vector; softmax=scalar ;;
    segmented) codec=vector; softmax=segmented ;;
    *) return 2 ;;
  esac
}
for mode in scalar vector segmented; do
  mode_env "$mode"
  "${container[@]}" -e AZ_TORCH_CODEC="$codec" -e AZ_TORCH_SOFTMAX="$softmax" "$image" nn_python_smoke /data/models/candidate_v2.rdnn \
    2>&1 | tee "$root/parity-$mode.log"
done

run() {
  local tag=$1 mode=$2 profile=$3 run_seed=$4
  local codec softmax
  mode_env "$mode"
  mkdir -p "$root/$tag"
  printf 'AZ_BENCH_CONFIG seed=%s codec=%s softmax=%s profile_every=%s\n' \
    "$run_seed" "$codec" "$softmax" "$profile" | tee "$root/selfplay-$tag.log"
  "${container[@]}" -e AZ_TORCH_CODEC="$codec" -e AZ_TORCH_SOFTMAX="$softmax" -e AZ_TORCH_PROFILE_EVERY="$profile" "$image" timeout 2h nn_selfplay_shared \
    /data/models/candidate_v2.rdnn "/bench/$tag" "$games" 800 256 "$run_seed" "$tag" 32 1 1000 \
    2>&1 | tee -a "$root/selfplay-$tag.log"
}
# Rotate order to balance the three modes across three seeds, and
# keep the same logical game seed for each matched timing.
for ((i=0;i<repeats;i++)); do
  run_seed=$((seed+i))
  case $((i % 3)) in
    0) modes=(scalar vector segmented) ;;
    1) modes=(vector segmented scalar) ;;
    2) modes=(segmented scalar vector) ;;
  esac
  for mode in "${modes[@]}"; do run "${mode}-r$i" "$mode" 0 "$run_seed"; done
done
# Profiling adds synchronizations. These runs are diagnostics, not the
# unprofiled throughput comparison.
if ((profile_every > 0)); then
  for mode in vector segmented; do run "${mode}-profile" "$mode" "$profile_every" "$seed"; done
fi
"${container[@]}" "$image" python python/summarize_codec.py /bench
echo "Result: $root/summary.json (not training replay)"
