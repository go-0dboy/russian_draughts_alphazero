#!/usr/bin/env bash
# Resident model compute; existing CUDA image, no model/replay writes.
set -euo pipefail
cd "$(dirname "$0")"
data="$HOME/az-training"
image="draughts-selfplay:0.35"
replay=${AZ_TRAIN_REPLAY:-"$data/replay/run_gen001"}
test -d "$replay"
test -r "$data/models/candidate_v2.rdnn"
sudo -v
sudo docker image inspect "$image" >/dev/null
if sudo systemctl is-active --quiet az-training.service; then
  echo "Stop the training service before benchmarking." >&2; exit 1
fi
root="$HOME/az-bench/$(date -u +%Y%m%dT%H%M%SZ)-precision-$$"
mkdir -p "$root"
git rev-parse HEAD > "$root/git.sha"
sudo docker image inspect --format '{{.Id}}' "$image" > "$root/image.id"
nvidia-smi > "$root/nvidia-smi.txt"
nvidia-smi --query-gpu=timestamp,name,utilization.gpu,memory.used,temperature.gpu,power.draw --format=csv -l 1 > "$root/gpu.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
sudo docker run --rm --gpus all --user "$(id -u):$(id -g)" --shm-size=1g \
  -v "$data:/data:ro" -v "$replay:/replay:ro" -v "$root:/bench" -v "$PWD/python:/app/python:ro" "$image" \
  python python/bench_precision.py /replay --model /data/models/candidate_v2.rdnn --output /bench/summary.json \
  --batch-size 256 --repeats "${AZ_PRECISION_REPEATS:-3}" --seed "${AZ_BENCH_SEED:-20261233}" | tee "$root/precision.log"
echo "Result: $root/summary.json (resident model benchmark; no model publication)"
