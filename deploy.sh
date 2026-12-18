#!/usr/bin/env bash
# Run as the owner of the input files. Only "install" modifies systemd.
set -euo pipefail
cd "$(dirname "$0")"
mode=${1:-check}
case "$mode" in
  check|run|install) ;;
  *) echo 'Usage: bash deploy.sh [check|run|install]' >&2; exit 2 ;;
esac
if [[ $EUID == 0 ]]; then echo "Запустите без sudo от владельца данных" >&2; exit 2; fi
data="$HOME/az-training"
image=draughts-selfplay:0.35
if [[ "$mode" == install && "$data" != /home/go_0dboy/az-training ]]; then
  echo "Служба настроена на /home/go_0dboy/az-training" >&2
  exit 2
fi
test -r "$data/models/candidate_v2.rdnn"
test -r "$data/checkpoints/gen002.best.pt"
test -d "$data/replay/run_gen001"
test -w "$data"
if sudo systemctl is-active --quiet az-training.service; then
  echo "Обучение уже запущено. Сначала остановите службу." >&2
  exit 1
fi
sudo docker build -f Dockerfile.selfplay -t "$image" .
container=(sudo docker run --rm --gpus all --shm-size=1g --user "$(id -u):$(id -g)" -e AZ_TORCH_DEVICE=cuda)
readonly_run=("${container[@]}" -v "$data:/data:ro" "$image")
"${readonly_run[@]}" python python/server_check.py /data
"${readonly_run[@]}" nn_python_smoke /data/models/candidate_v2.rdnn
"${readonly_run[@]}" python python/architecture_bench.py /data/replay/run_gen001 --steps 2 --warmup 1 --production-only
case "$mode" in
  run)
    "${container[@]}" --name draughts-training -v "$data:/data" "$image" python -u python/auto_train.py /data --until 3 ;;
  install)
    printf 'AZ_UID=%s\nAZ_GID=%s\n' "$(id -u)" "$(id -g)" | sudo tee /etc/az-training.env >/dev/null
    sudo install -m 644 az-training.service /etc/systemd/system/
    sudo systemctl daemon-reload
    sudo systemctl enable --now az-training.service ;;
esac
