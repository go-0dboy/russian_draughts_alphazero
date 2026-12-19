#!/usr/bin/env bash
# Exercise real shell argument expansion, with no GPU or training writes.
set -euo pipefail
cd "$(dirname "$0")/.."
export HOME
HOME=$(mktemp -d)
trap 'rm -rf -- "$HOME"' EXIT
mkdir -p "$HOME/az-training/"{models,checkpoints,replay/run_gen001}
touch "$HOME/az-training/models/candidate_v2.rdnn" "$HOME/az-training/checkpoints/gen002.best.pt"
sudo() {
  case "$1 ${2:-}" in
    "systemctl "*) return 1 ;;
    "docker build")
      for bin in nn_python_smoke nn_selfplay_shared nn_match rdz_validate; do
        touch "${!#}/bin/$bin"
        chmod +x "${!#}/bin/$bin"
      done ;;
    "docker run")
      printf '%s\0' "$@" >> "$HOME/args"
      touch "$HOME/az-strength/10x128/auto35/progress.json" ;;
  esac
}
export -f sudo
bash strength.sh 10x128 3
python3 - <<'PY'
from pathlib import Path
home = Path.home()
runs = (home/'args').read_bytes().decode().split('docker\0run\0')[1:]
assert len(runs) == 4
for run in runs:
    args = run.split('\0')
    volumes = [args[i+1] for i,x in enumerate(args) if x=='-v']
    assert len(volumes)==9
    for name in ('models','checkpoints','replay'):
        assert f'{home}/az-training/{name}:/data/{name}:ro' in volumes
    for binary in ('nn_python_smoke','nn_selfplay_shared','nn_match','rdz_validate'):
        assert any(v.endswith(f'/bin/{binary}:/usr/local/bin/{binary}:ro') for v in volumes)
    assert 'AZ_TORCH_IPC=compact' in args
assert '--reset-v2-optimizer' in runs[2]
assert '/data/auto35/v000003/model.rdnn' in runs[3]
PY
