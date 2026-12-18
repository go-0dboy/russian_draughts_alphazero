#!/usr/bin/env bash
# Matched 2x2 experiment: state expansion placement vs policy feature assembly.
# Optional positional argument: verified Rust binaries from the prior IPC test.
set -euo pipefail
cd "$(dirname "$0")"
data="$HOME/az-training"
image="draughts-selfplay:0.35"
seed=${AZ_BENCH_SEED:-20261224}
games=${AZ_BENCH_GAMES:-64}
repeats=${AZ_FORWARD_REPEATS:-3}
profile_every=${AZ_FORWARD_PROFILE_EVERY:-500}
[[ $games =~ ^[0-9]+$ && $games -gt 0 && $repeats =~ ^[0-9]+$ && $repeats -gt 0 ]] || exit 2
[[ $seed =~ ^[0-9]+$ && $profile_every =~ ^[0-9]+$ ]] || exit 2
test -r "$data/models/candidate_v2.rdnn"
test -d "$data/replay/run_gen001"
sudo -v
sudo docker image inspect "$image" >/dev/null
if sudo systemctl is-active --quiet az-training.service; then
  echo "Stop the training service before benchmarking." >&2; exit 1
fi
root="$HOME/az-bench/$(date -u +%Y%m%dT%H%M%SZ)-forward-$$"
mkdir -p "$root"
sha256sum "$data/models/candidate_v2.rdnn" > "$root/model.sha256"
git rev-parse HEAD > "$root/git.sha"
sudo docker image inspect --format '{{.Id}}' "$image" > "$root/image.id"
if [[ $# -gt 0 ]]; then
  bin_dir="$(realpath "$1")"
  previous="$(dirname "$bin_dir")"
  # Reuse only the audited IPC experiment binaries from this exact commit.
  # The accepted default changed, but all modes explicitly select compact.
  if [[ "$(cat "$previous/git.sha")" != "1bc6c7957a861ebc637a125c83e551463c66fce4" ]]; then
    echo "Unexpected binary source commit. Run without argument to build verified binaries." >&2
    exit 2
  fi
  sha256sum -c "$previous/binaries.sha256"
  cp "$previous/git.sha" "$root/binary-source.sha"
else
  bin_dir="$root/bin"
  mkdir -p "$root/build-context" "$bin_dir"
  cp -r Cargo.toml Dockerfile.ipc src examples "$root/build-context/"
  sudo docker build -f "$root/build-context/Dockerfile.ipc" \
    --output "type=local,dest=$bin_dir" "$root/build-context"
  cp "$root/git.sha" "$root/binary-source.sha"
fi
for name in nn_ipc_fixture nn_python_smoke nn_selfplay_shared; do test -x "$bin_dir/$name"; done
sha256sum "$bin_dir/"{nn_ipc_fixture,nn_python_smoke,nn_selfplay_shared} > "$root/binaries.sha256"
sha256sum python/{inference_worker,ipc_state_codec,device_state_codec,policy_capture_index,model,inference_codec,policy_normalization}.py > "$root/overlay.sha256"
nvidia-smi > "$root/nvidia-smi.txt"
nvidia-smi --query-gpu=timestamp,name,utilization.gpu,memory.used,temperature.gpu,power.draw --format=csv -l 1 > "$root/gpu.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
container=(sudo docker run --rm --gpus all --user "$(id -u):$(id -g)"
  -e AZ_TORCH_DEVICE=cuda -e AZ_TORCH_BATCH=256 -e AZ_TORCH_CODEC=vector -e AZ_TORCH_SOFTMAX=segmented -e AZ_TORCH_IPC=compact
  -v "$data:/data:ro" -v "$root:/bench" -v "$bin_dir:/ipc-bin:ro" -v "$PWD/python:/app/python:ro")
"${container[@]}" "$image" /ipc-bin/nn_ipc_fixture > "$root/state-fixture.bin"
"${container[@]}" "$image" python python/test_ipc_state_codec.py --fixture /bench/state-fixture.bin
"${container[@]}" "$image" python python/test_device_state_codec.py --device cuda --fixture /bench/state-fixture.bin
"${container[@]}" "$image" python python/test_policy_indexed.py --device cuda
"${container[@]}" "$image" python python/test_inference_worker.py
"${container[@]}" "$image" python python/bench_codec.py /data/replay/run_gen001 | tee "$root/codec.json"
mode_env() {
  case "$1" in
    control) expand=host; head=dense ;;
    device) expand=device; head=dense ;;
    indexed) expand=host; head=indexed ;;
    both) expand=device; head=indexed ;;
    *) return 2 ;;
  esac
}
for mode in control device indexed both; do
  mode_env "$mode"
  "${container[@]}" -e AZ_TORCH_EXPAND="$expand" -e AZ_TORCH_HEAD="$head" "$image" \
    /ipc-bin/nn_python_smoke /data/models/candidate_v2.rdnn 2>&1 | tee "$root/parity-$mode.log"
done
run() {
  local tag=$1 mode=$2 profile=$3 run_seed=$4 expand head
  mode_env "$mode"
  mkdir -p "$root/$tag"
  printf 'AZ_BENCH_CONFIG seed=%s codec=vector softmax=segmented ipc=compact expand=%s head=%s profile_every=%s\n' \
    "$run_seed" "$expand" "$head" "$profile" | tee "$root/selfplay-$tag.log"
  "${container[@]}" -e AZ_TORCH_EXPAND="$expand" -e AZ_TORCH_HEAD="$head" -e AZ_TORCH_PROFILE_EVERY="$profile" "$image" \
    timeout 2h /ipc-bin/nn_selfplay_shared /data/models/candidate_v2.rdnn "/bench/$tag" "$games" 800 256 "$run_seed" "$tag" 32 1 1000 \
    2>&1 | tee -a "$root/selfplay-$tag.log"
}
# Rotate ordering rather than always heating the GPU with the same mode.
for ((i=0;i<repeats;i++)); do
  run_seed=$((seed+i))
  case $((i % 4)) in
    0) modes=(control device both indexed) ;;
    1) modes=(device indexed control both) ;;
    2) modes=(indexed both device control) ;;
    3) modes=(both control indexed device) ;;
  esac
  for mode in "${modes[@]}"; do run "${mode}-r$i" "$mode" 0 "$run_seed"; done
done
if ((profile_every > 0)); then
  for mode in control device indexed both; do run "${mode}-profile" "$mode" "$profile_every" "$seed"; done
fi
"${container[@]}" "$image" python python/summarize_codec.py /bench
echo "Result: $root/summary.json (not training replay)"
