#!/usr/bin/env bash
# Independent learning lines from the same frozen v2. No production writes.
set -euo pipefail
cd "$(dirname "$0")"
arch=${1:-10x128}
until=${2:-3}
case "$arch" in 6x64|10x128|15x128) ;; *) exit 2 ;; esac
[[ "$until" =~ ^[0-9]+$ ]] && ((until >= 3)) || exit 2
data="$HOME/az-training"
out="$HOME/az-strength/$arch"
image=draughts-selfplay:0.35
test -r "$data/models/candidate_v2.rdnn"
test -r "$data/checkpoints/gen002.best.pt"
test -d "$data/replay/run_gen001"
sudo -v
if sudo systemctl is-active --quiet az-training.service; then
  echo "Служба обучения уже работает" >&2
  exit 1
fi
sudo docker image inspect "$image" >/dev/null
mkdir -p "$out/auto35"
run=(sudo docker run --rm --name az-strength --gpus all --shm-size=1g
  --user "$(id -u):$(id -g)" -e AZ_TORCH_DEVICE=cuda -e AZ_TORCH_BATCH=256
  -v "$PWD/python:/app/python:ro"
  -v "$out:/data"
  -v "$data/models:/data/models:ro"
  -v "$data/checkpoints:/data/checkpoints:ro"
  -v "$data/replay:/data/replay:ro" "$image")
"${run[@]}" python python/server_check.py /data
"${run[@]}" nn_python_smoke /data/models/candidate_v2.rdnn
"${run[@]}" python -u python/auto_train.py /data --architecture "$arch" --until "$until" \
  --games 1000 --chunk 250 --sims 800 --workers 32 --window 10000 --every 5 --pairs 100
"${run[@]}" nn_python_smoke "/data/auto35/$(printf 'v%06d' "$until")/model.rdnn"
cat "$out/auto35/progress.json"
