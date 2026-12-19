#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
data="$HOME/az-training"
line="$HOME/az-strength/10x128/auto35"
test -r "$line/v000012/generation.json"
test -r "$line/v000011/train.best.pt"
image=draughts-selfplay:0.35
sudo -v
if sudo systemctl is-active --quiet az-training.service; then exit 1; fi
sudo docker image inspect "$image" >/dev/null
mkdir -p "$HOME/az-bench"
out=$(mktemp -d "$HOME/az-bench/profile-v12-XXXXXXXX")
echo "Output: $out"
revision=$(git rev-parse HEAD)
snapshot=$(mktemp -d)
trap 'rm -rf -- "$snapshot"' EXIT
git archive "$revision" Cargo.toml src examples python Dockerfile.architecture | tar -x -C "$snapshot"
mkdir "$snapshot/bin"
sudo docker build -f "$snapshot/Dockerfile.architecture" --output "type=local,dest=$snapshot/bin" "$snapshot"
echo "Rust + Python: $revision"
mounts=()
for binary in nn_python_smoke nn_selfplay_shared nn_match rdz_validate; do
  test -x "$snapshot/bin/$binary"
  mounts+=(-v "$snapshot/bin/$binary:/usr/local/bin/$binary:ro")
done
run=(sudo docker run --rm --name az-strength --gpus all --shm-size=1g
  --user "$(id -u):$(id -g)" -e AZ_TORCH_DEVICE=cuda -e AZ_TORCH_BATCH=256
  -e AZ_TORCH_IPC=compact -e AZ_TORCH_EXPAND=device
  "${mounts[@]}" -v "$snapshot/python:/app/python:ro"
  -v "$line:/data/auto35:ro" -v "$data/replay:/data/replay:ro"
  -v "$out:/bench")
echo "$revision" > "$out/git.sha"
"${run[@]}" "$image" python -u python/profile_generation.py /data /bench/profile | tee "$out/train.log"
for rate in 0 250; do
  "${run[@]}" -e AZ_TORCH_PROFILE_EVERY="$rate" "$image" timeout 2h nn_selfplay_shared \
    /data/auto35/v000012/model.rdnn /bench/replay 64 800 256 20261260 "profile$rate" 32 1 1000 \
    > "$out/selfplay-$rate.log" 2>&1 || { tail -30 "$out/selfplay-$rate.log"; exit 1; }
  tail -1 "$out/selfplay-$rate.log"
done
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$snapshot/python" python3 - "$out" <<'PYTHON'
import json, sys
from pathlib import Path
from summarize_codec import summarize
root = Path(sys.argv[1])
result = dict(training=json.loads((root/"profile/summary.json").read_text()),
              selfplay=[summarize(root/f"selfplay-{rate}.log") for rate in (0,250)])
if "profile" not in result["selfplay"][1]:
    raise RuntimeError("no NN profile records")
(root/"summary.json").write_text(json.dumps(result, indent=2)+"\n")
print((root/"summary.json").read_text())
print("Result:",root/"summary.json")
PYTHON
