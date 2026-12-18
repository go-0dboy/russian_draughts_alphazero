#!/usr/bin/env bash
# Isolated comparison; uses existing image, does not build or change production.
set -euo pipefail
version=${1:-0.35}
case "$version" in 0.34|0.35) ;; *) echo "Use image version 0.34 or 0.35" >&2; exit 2 ;; esac
data="$HOME/az-training"
image="draughts-selfplay:$version"
seed=${AZ_BENCH_SEED:-20261217}
games=${AZ_BENCH_GAMES:-64}
[[ $games =~ ^[0-9]+$ && $games -gt 0 ]] || exit 2
test -r "$data/models/candidate_v2.rdnn"
sudo -v
sudo docker image inspect "$image" >/dev/null
if sudo systemctl is-active --quiet az-training.service; then
  echo "Stop the training service before benchmarking." >&2; exit 1
fi
root="$HOME/az-bench/$(date -u +%Y%m%dT%H%M%SZ)-$version-$$"
mkdir -p "$root"
sha256sum "$data/models/candidate_v2.rdnn" > "$root/model.sha256"
sudo docker image inspect --format '{{.Id}}' "$image" > "$root/image.id"
nvidia-smi > "$root/nvidia-smi.txt"
nvidia-smi --query-gpu=timestamp,name,utilization.gpu,memory.used,temperature.gpu,power.draw --format=csv -l 1 > "$root/gpu.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
container=(sudo docker run --rm --gpus all --user "$(id -u):$(id -g)" -e AZ_TORCH_DEVICE=cuda
  -v "$data:/data:ro" -v "$root:/bench")
for pair in 16:128 16:256 24:256 32:256; do
  workers=${pair%:*}; batch=${pair#*:}; tag="w${workers}b${batch}"
  mkdir -p "$root/$tag"
  "${container[@]}" -e AZ_TORCH_BATCH="$batch" "$image" timeout 2h nn_selfplay_shared \
    /data/models/candidate_v2.rdnn "/bench/$tag" "$games" 800 256 "$seed" "$tag" "$workers" 1 1000 \
    | tee "$root/$tag.log"
done
"${container[@]}" "$image" python python/architecture_bench.py /data/replay/run_gen001 \
  --batch 256 --warmup 5 --steps 50 | tee "$root/architecture.jsonl"
echo "Result: $root (not training replay)"
