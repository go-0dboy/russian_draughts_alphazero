#!/usr/bin/env bash
# Compare dense and lossless compact Rust/Python IPC on the existing CUDA image.
set -euo pipefail
cd "$(dirname "$0")"
data="$HOME/az-training"
image="draughts-selfplay:0.35"
seed=${AZ_BENCH_SEED:-20261221}
games=${AZ_BENCH_GAMES:-64}
repeats=${AZ_IPC_REPEATS:-3}
profile_every=${AZ_IPC_PROFILE_EVERY:-500}
[[ $games =~ ^[0-9]+$ && $games -gt 0 && $repeats =~ ^[0-9]+$ && $repeats -gt 0 ]] || exit 2
[[ $seed =~ ^[0-9]+$ && $profile_every =~ ^[0-9]+$ ]] || exit 2
test -r "$data/models/candidate_v2.rdnn"
test -d "$data/replay/run_gen001"
sudo -v
sudo docker image inspect "$image" >/dev/null
if sudo systemctl is-active --quiet az-training.service; then
  echo "Stop the training service before benchmarking." >&2; exit 1
fi
root="$HOME/az-bench/$(date -u +%Y%m%dT%H%M%SZ)-ipc-$$"
mkdir -p "$root/build-context" "$root/bin"
sha256sum "$data/models/candidate_v2.rdnn" > "$root/model.sha256"
git rev-parse HEAD > "$root/git.sha"
sudo docker image inspect --format '{{.Id}}' "$image" > "$root/image.id"
# Use a minimal clean build context; avoid uploading target/replay/model data.
cp -r Cargo.toml Dockerfile.ipc src examples "$root/build-context/"
sudo docker build -f "$root/build-context/Dockerfile.ipc" \
  --output "type=local,dest=$root/bin" "$root/build-context"
sha256sum "$root/bin/"* > "$root/binaries.sha256"
sha256sum python/inference_worker.py python/ipc_state_codec.py python/inference_codec.py python/policy_normalization.py > "$root/overlay.sha256"
nvidia-smi > "$root/nvidia-smi.txt"
nvidia-smi --query-gpu=timestamp,name,utilization.gpu,memory.used,temperature.gpu,power.draw --format=csv -l 1 > "$root/gpu.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
container=(sudo docker run --rm --gpus all --user "$(id -u):$(id -g)"
  -e AZ_TORCH_DEVICE=cuda -e AZ_TORCH_BATCH=256 -e AZ_TORCH_CODEC=vector -e AZ_TORCH_SOFTMAX=segmented
  -v "$data:/data:ro" -v "$root:/bench" -v "$root/bin:/ipc-bin:ro" -v "$PWD/python:/app/python:ro")
"${container[@]}" "$image" /ipc-bin/nn_ipc_fixture > "$root/state-fixture.bin"
"${container[@]}" "$image" python python/test_ipc_state_codec.py --fixture /bench/state-fixture.bin
"${container[@]}" "$image" python python/test_inference_worker.py
"${container[@]}" "$image" python python/bench_codec.py /data/replay/run_gen001 | tee "$root/codec.json"
for mode in dense compact; do
  "${container[@]}" -e AZ_TORCH_IPC="$mode" "$image" /ipc-bin/nn_python_smoke /data/models/candidate_v2.rdnn \
    2>&1 | tee "$root/parity-$mode.log"
done
run() {
  local tag=$1 mode=$2 profile=$3 run_seed=$4
  mkdir -p "$root/$tag"
  printf 'AZ_BENCH_CONFIG seed=%s codec=vector softmax=segmented ipc=%s profile_every=%s\n' \
    "$run_seed" "$mode" "$profile" | tee "$root/selfplay-$tag.log"
  "${container[@]}" -e AZ_TORCH_IPC="$mode" -e AZ_TORCH_PROFILE_EVERY="$profile" "$image" timeout 2h /ipc-bin/nn_selfplay_shared \
    /data/models/candidate_v2.rdnn "/bench/$tag" "$games" 800 256 "$run_seed" "$tag" 32 1 1000 \
    2>&1 | tee -a "$root/selfplay-$tag.log"
}
for ((i=0;i<repeats;i++)); do
  run_seed=$((seed+i))
  if ((i % 2 == 0)); then modes=(dense compact); else modes=(compact dense); fi
  for mode in "${modes[@]}"; do run "${mode}-r$i" "$mode" 0 "$run_seed"; done
done
if ((profile_every > 0)); then
  for mode in dense compact; do run "${mode}-profile" "$mode" "$profile_every" "$seed"; done
fi
"${container[@]}" "$image" python python/summarize_codec.py /bench
echo "Result: $root/summary.json (not training replay)"
