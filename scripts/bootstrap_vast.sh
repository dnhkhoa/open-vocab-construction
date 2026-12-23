#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
base=/venv/main/bin/python
"$base" - <<'PY'
import sys
import torch
import torchvision
assert sys.version_info[:2] == (3, 12)
assert (torch.__version__, torchvision.__version__) == ("2.14.1+cu126", "0.29.1+cu126")
print("Vast PyTorch base OK", sys.version.split()[0], torch.__version__, torchvision.__version__)
PY
if [[ ! -x .venv-runtime/bin/python ]]; then
  uv venv --system-site-packages --python "$base" .venv-runtime
fi
uv pip install --python .venv-runtime/bin/python --no-deps -r configs/runtime-requirements.txt
mkdir -p .cache/ultralytics checkpoints
if [[ ! -f checkpoints/yolov8s-worldv2.pt ]]; then
  curl -fsSL --retry 2 -o checkpoints/yolov8s-worldv2.pt.part \
    https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8s-worldv2.pt
  mv checkpoints/yolov8s-worldv2.pt.part checkpoints/yolov8s-worldv2.pt
fi
sha256sum -c configs/yolo_checkpoint.sha256
export HF_HOME="$PWD/.cache/hf"
export HF_HUB_CACHE="$HF_HOME/hub"
export HF_HUB_DISABLE_XET=1
export HF_HUB_DISABLE_TELEMETRY=1
.venv-runtime/bin/python - <<'PY'
from huggingface_hub import snapshot_download
from pathlib import Path
import json

revisions = json.loads(Path("configs/hf_revisions.json").read_text())
for repo, revision in revisions.items():
    print(snapshot_download(repo, revision=revision, allow_patterns=["*.json", "*.txt", "*.safetensors"]))
PY
