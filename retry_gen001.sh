#!/usr/bin/env bash
# Replay only the unresolved gen001 games in a separate directory.
set -euo pipefail
cd "$(dirname "$0")"
logs=("$HOME"/az-training/replay/run_gen001/worker_*/games.tsv)
ids=$(awk -F '\t' '$3=="AdjudicationRequired" {print $1}' "${logs[@]}" | sort -n)
if [[ -z "$ids" ]]; then echo "Нет партий для повтора"; exit 0; fi
count=$(wc -l <<< "$ids")
list=$(paste -sd, <<< "$ids")
echo "Повтор $count партий gen001: $list"
mkdir -p "$HOME/az-diagnostics"
sudo docker build -f Dockerfile.selfplay -t draughts-selfplay:0.30 .
sudo docker run --rm --gpus all --user "$(id -u):$(id -g)" \
  -e AZ_GAME_IDS="$list" -e AZ_TORCH_DEVICE=cuda -e AZ_TORCH_BATCH=256 \
  -v "$HOME/az-diagnostics:/data" draughts-selfplay:0.30 \
  nn_selfplay_shared models/bootstrap_a2_v1.rdnn /data "$count" 800 256 \
  20261219 "retry_gen001_$(date +%s)" 32 1 1000
