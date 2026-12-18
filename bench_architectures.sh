#!/usr/bin/env bash
# Research-only architecture screen: read-only replay; isolated final weights.
set -euo pipefail
cd "$(dirname "$0")"
data="$HOME/az-training"
image="draughts-selfplay:0.35"
replay=${AZ_TRAIN_REPLAY:-"$data/replay/run_gen001"}
test -d "$replay"
sudo -v
sudo docker image inspect "$image" >/dev/null
if sudo systemctl is-active --quiet az-training.service; then
  echo "Stop the training service before benchmarking." >&2; exit 1
fi
root="$HOME/az-bench/$(date -u +%Y%m%dT%H%M%SZ)-architecture-$$"
mkdir -p "$root"
git rev-parse HEAD > "$root/git.sha"
sudo docker image inspect --format '{{.Id}}' "$image" > "$root/image.id"
nvidia-smi > "$root/nvidia-smi.txt"
nvidia-smi --query-gpu=timestamp,name,utilization.gpu,memory.used,temperature.gpu,power.draw --format=csv -l 1 > "$root/gpu.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
container=(sudo docker run --rm --gpus all --user "$(id -u):$(id -g)" --shm-size=1g
  -v "$replay:/replay:ro" -v "$root:/bench" -v "$PWD/python:/app/python:ro" "$image")
"${container[@]}" python python/test_research_model.py
"${container[@]}" python python/bench_architectures.py /replay --output /bench/summary.json \
  --weights-dir /bench/research-weights --device cuda --batch-size 256 --workers 4 \
  --epochs "${AZ_ARCH_EPOCHS:-3}" --repeats "${AZ_ARCH_REPEATS:-3}" --seed "${AZ_BENCH_SEED:-20261236}" "$@" \
  | tee "$root/architecture.log"
echo "Result: $root/summary.json (research weights only in $root/research-weights)"
