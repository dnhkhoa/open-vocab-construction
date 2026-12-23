#!/usr/bin/env bash
# Dựng lại đúng môi trường đã dùng khi đánh giá (torch 2.14.1+cu126, transformers 4.57.6, ...). Không đụng /venv/main.
set -euo pipefail
cd /workspace/open_vocab_construction_safety
uv venv --python /venv/main/bin/python .venv-runtime
sed -E 's/^packaging @ .*/packaging/; /^(wheel|setuptools)==/d' api_moi/pip_freeze_venv_runtime.txt > /tmp/req.txt
uv pip install --python .venv-runtime/bin/python --no-deps --index-strategy unsafe-best-match \
  --extra-index-url https://download.pytorch.org/whl/cu126 -r /tmp/req.txt setuptools==84.2.1
.venv-runtime/bin/python - <<'PY'
import torch, torchvision, transformers, ultralytics, clip, cv2, numpy, pycocotools
print(torch.__version__, torchvision.__version__, transformers.__version__, ultralytics.__version__, cv2.__version__, numpy.__version__)
print(torch.cuda.get_device_name(0), torch.cuda.get_arch_list(), (torch.ones(2, device="cuda") @ torch.ones(2, device="cuda")).item())
PY
