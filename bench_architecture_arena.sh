#!/usr/bin/env bash
# Use immutable matched research checkpoints; no training or CUDA-image rebuild.
set -euo pipefail
cd "$(dirname "$0")"
screen=$(realpath "${1:?Usage: bash bench_architecture_arena.sh /path/to/architecture-run}")
test -r "$screen/summary.json"
test -d "$screen/research-weights"
image=draughts-selfplay:0.35
pairs=${AZ_ARCH_PAIRS:-48}
games=${AZ_ARCH_GAMES:-32}
sims=${AZ_ARCH_SIMS:-800}
opening_seed=${AZ_ARCH_OPENING_SEED:-20261240}
game_seed=${AZ_ARCH_GAME_SEED:-20261250}
for value in "$pairs" "$games" "$sims" "$opening_seed" "$game_seed"; do
  [[ $value =~ ^[1-9][0-9]*$ ]] || exit 2
done
((sims>=2)) || exit 2
sudo -v
sudo docker image inspect "$image" >/dev/null
if sudo systemctl is-active --quiet az-training.service; then
  echo "Stop the training service before benchmarking." >&2; exit 1
fi
root="$HOME/az-bench/$(date -u +%Y%m%dT%H%M%SZ)-architecture-arena-$$"
mkdir -p "$root"/{build-context,bin,models}
git rev-parse HEAD > "$root/git.sha"
sudo docker image inspect --format '{{.Id}}' "$image" > "$root/image.id"
cp -r Cargo.toml Dockerfile.architecture src examples "$root/build-context/"
sudo docker build -f "$root/build-context/Dockerfile.architecture" --output "type=local,dest=$root/bin" "$root/build-context"
sha256sum "$root/bin/"* > "$root/binaries.sha256"
printf '{"pairs":%s,"games":%s,"sims":%s,"opening_seed":%s,"game_seed":%s,"opening_plies":4,"selfplay_workers":32,"arena_workers":32,"batch":256,"coalesce_micros":1000}\n' \
   "$pairs" "$games" "$sims" "$opening_seed" "$game_seed" > "$root/settings.json"
nvidia-smi > "$root/nvidia-smi.txt"
nvidia-smi --query-gpu=timestamp,name,utilization.gpu,memory.used,temperature.gpu,power.draw --format=csv -l 1 > "$root/gpu.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
container=(sudo docker run --rm --gpus all --user "$(id -u):$(id -g)" --shm-size=1g
  -e AZ_TORCH_DEVICE=cuda -e AZ_TORCH_BATCH=256 -e AZ_TORCH_CODEC=vector -e AZ_TORCH_SOFTMAX=segmented
  -e AZ_TORCH_IPC=compact -e AZ_TORCH_EXPAND=device -e AZ_TORCH_HEAD=dense
  -e AZ_MCTS_TT_BUCKETS=16384 -e AZ_MCTS_EVAL_BUCKETS=8192 -e AZ_MCTS_POLICY_VALUES=524288
  -v "$screen:/screen:ro" -v "$root:/bench" -v "$root/bin:/arch-bin:ro" -v "$PWD/python:/app/python:ro" "$image")
"${container[@]}" python python/export_research.py /screen/summary.json /bench/models | tee "$root/export.log"
mapfile -t seeds < <(python3 -c 'import json,sys; print("\n".join(map(str,sorted({x["seed"] for x in json.load(open(sys.argv[1]))["models"]}))))' "$root/models/manifest.json")
(("${#seeds[@]}" > 0)) || exit 2
for seed in "${seeds[@]}"; do
  for arch in 4x64 6x64; do
    tag="$arch-seed$seed"
    "${container[@]}" /arch-bin/nn_python_smoke "/bench/models/$tag.rdnn" | tee "$root/parity-$tag.log"
  done
done
for i in "${!seeds[@]}"; do
  seed=${seeds[$i]}
  "${container[@]}" timeout 2h /arch-bin/nn_match "/bench/models/4x64-seed$seed.rdnn" "/bench/models/6x64-seed$seed.rdnn" \
      "$sims" "$pairs" 4 "$((opening_seed+i))" 32 2>&1 | tee "$root/arena-seed$seed.log"
  if ((i%2==0)); then architectures=(4x64 6x64); else architectures=(6x64 4x64); fi
  for arch in "${architectures[@]}"; do
    tag="$arch-seed$seed"
    mkdir -p "$root/replay-$tag"
    "${container[@]}" timeout 2h /arch-bin/nn_selfplay_shared "/bench/models/$tag.rdnn" "/bench/replay-$tag" \
      "$games" "$sims" 256 "$((game_seed+i))" "$tag" 32 1 1000 2>&1 | tee "$root/selfplay-$tag.log"
  done
done
"${container[@]}" python python/summarize_architecture_arena.py /bench
echo "Result: $root/summary.json (isolated research models and replay, not training data)"
