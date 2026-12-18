#!/usr/bin/env bash
# Matched 2x2 experiment: TT capacity vs NN eval-cache capacity.
set -euo pipefail
cd "$(dirname "$0")"
data="$HOME/az-training"
image="draughts-selfplay:0.35"
seed=${AZ_BENCH_SEED:-20261227}
games=${AZ_BENCH_GAMES:-64}
repeats=${AZ_STORAGE_REPEATS:-3}
profile_every=${AZ_STORAGE_PROFILE_EVERY:-0}
[[ $games =~ ^[0-9]+$ && $games -gt 0 && $repeats =~ ^[0-9]+$ && $repeats -gt 0 ]] || exit 2
[[ $seed =~ ^[0-9]+$ && $profile_every =~ ^[0-9]+$ ]] || exit 2
test -r "$data/models/candidate_v2.rdnn"
sudo -v
sudo docker image inspect "$image" >/dev/null
if sudo systemctl is-active --quiet az-training.service; then
  echo "Stop the training service before benchmarking." >&2; exit 1
fi
root="$HOME/az-bench/$(date -u +%Y%m%dT%H%M%SZ)-storage-$$"
mkdir -p "$root/build-context" "$root/bin"
sha256sum "$data/models/candidate_v2.rdnn" > "$root/model.sha256"
git rev-parse HEAD > "$root/git.sha"
sudo docker image inspect --format '{{.Id}}' "$image" > "$root/image.id"
cp -r Cargo.toml Dockerfile.storage src examples "$root/build-context/"
sudo docker build -f "$root/build-context/Dockerfile.storage" \
  --output "type=local,dest=$root/bin" "$root/build-context"
sha256sum "$root/bin/"* > "$root/binaries.sha256"
sha256sum python/{inference_worker,ipc_state_codec,device_state_codec,model,inference_codec,policy_normalization}.py > "$root/overlay.sha256"
free -h > "$root/memory.txt"
nvidia-smi > "$root/nvidia-smi.txt"
nvidia-smi --query-gpu=timestamp,name,utilization.gpu,memory.used,temperature.gpu,power.draw --format=csv -l 1 > "$root/gpu.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
container=(sudo docker run --rm --gpus all --user "$(id -u):$(id -g)"
  -e AZ_TORCH_DEVICE=cuda -e AZ_TORCH_BATCH=256 -e AZ_TORCH_CODEC=vector -e AZ_TORCH_SOFTMAX=segmented
  -e AZ_TORCH_IPC=compact -e AZ_TORCH_EXPAND=device -e AZ_TORCH_HEAD=dense -e AZ_MCTS_POLICY_VALUES=524288
  -v "$data:/data:ro" -v "$root:/bench" -v "$root/bin:/ipc-bin:ro" -v "$PWD/python:/app/python:ro")
"${container[@]}" "$image" /ipc-bin/nn_ipc_fixture > "$root/state-fixture.bin"
"${container[@]}" "$image" python python/test_device_state_codec.py --device cuda --fixture /bench/state-fixture.bin
"${container[@]}" "$image" /ipc-bin/nn_python_smoke /data/models/candidate_v2.rdnn | tee "$root/parity.log"
# Existing summarizer expects codec.json. Codec fixed, so don't re-benchmark.
printf '{"fixed":true,"codec":"vector","softmax":"segmented","ipc":"compact","expand":"device","head":"dense"}\n' > "$root/codec.json"
mode_env() {
  case "$1" in
    control) tt=16384; eval=8192 ;;
    smalltt) tt=1024; eval=8192 ;;
    largecache) tt=16384; eval=32768 ;;
    both) tt=1024; eval=32768 ;;
    *) return 2 ;;
  esac
}
run() {
  local tag=$1 mode=$2 profile=$3 run_seed=$4 tt eval
  mode_env "$mode"
  mkdir -p "$root/$tag"
  printf 'AZ_BENCH_CONFIG seed=%s codec=vector softmax=segmented ipc=compact expand=device head=dense profile_every=%s\n' \
    "$run_seed" "$profile" | tee "$root/selfplay-$tag.log"
  "${container[@]}" -e AZ_MCTS_TT_BUCKETS="$tt" -e AZ_MCTS_EVAL_BUCKETS="$eval" -e AZ_TORCH_PROFILE_EVERY="$profile" "$image" \
    timeout 2h /ipc-bin/nn_selfplay_shared /data/models/candidate_v2.rdnn "/bench/$tag" "$games" 800 256 "$run_seed" "$tag" 32 1 1000 \
    2>&1 | tee -a "$root/selfplay-$tag.log"
}
for ((i=0;i<repeats;i++)); do
  run_seed=$((seed+i))
  case $((i % 4)) in
    0) modes=(control smalltt both largecache) ;;
    1) modes=(smalltt largecache control both) ;;
    2) modes=(largecache both smalltt control) ;;
    3) modes=(both control largecache smalltt) ;;
  esac
  for mode in "${modes[@]}"; do run "${mode}-r$i" "$mode" 0 "$run_seed"; done
done
# No extra profile runs by default: counters and RSS already measured in
# unprofiled runs. Enable if needed, e.g. AZ_STORAGE_PROFILE_EVERY=500.
if ((profile_every > 0)); then
  for mode in control smalltt largecache both; do run "${mode}-profile" "$mode" "$profile_every" "$seed"; done
fi
"${container[@]}" "$image" python python/summarize_codec.py /bench
echo "Result: $root/summary.json (not training replay)"
