#!/usr/bin/env bash
# Real training steps, immutable replay and model. No model/checkpoint publication.
set -euo pipefail
cd "$(dirname "$0")"
data="$HOME/az-training"
image="draughts-selfplay:0.35"
replay=${AZ_TRAIN_REPLAY:-"$data/replay/run_gen001"}
test -d "$replay" || { echo "Replay not found: $replay; set AZ_TRAIN_REPLAY to completed training replay" >&2; exit 1; }
test -r "$data/models/candidate_v2.rdnn"
sudo -v
sudo docker image inspect "$image" >/dev/null
if sudo systemctl is-active --quiet az-training.service; then
  echo "Stop the training service before benchmarking." >&2; exit 1
fi
root="$HOME/az-bench/$(date -u +%Y%m%dT%H%M%SZ)-training-$$"
mkdir -p "$root"
git rev-parse HEAD > "$root/git.sha"
sudo docker image inspect --format '{{.Id}}' "$image" > "$root/image.id"
nvidia-smi > "$root/nvidia-smi.txt"
nvidia-smi --query-gpu=timestamp,name,utilization.gpu,memory.used,temperature.gpu,power.draw --format=csv -l 1 > "$root/gpu.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
container=(sudo docker run --rm --gpus all --user "$(id -u):$(id -g)" --shm-size=1g
  -v "$data:/data:ro" -v "$replay:/replay:ro" -v "$root:/bench" -v "$PWD/python:/app/python:ro" "$image")
"${container[@]}" python python/test_replay_batch_codec.py
"${container[@]}" python python/bench_training.py /replay --model /data/models/candidate_v2.rdnn \
  --output /bench/summary.json --device cuda --batch-size 256 --steps "${AZ_TRAIN_STEPS:-64}" \
  --repeats "${AZ_TRAIN_REPEATS:-3}" --workers "${AZ_TRAIN_WORKERS:-4}" \
  --seed "${AZ_BENCH_SEED:-20261230}" | tee "$root/training.log"
echo "Result: $root/summary.json (no model or replay publication)"
