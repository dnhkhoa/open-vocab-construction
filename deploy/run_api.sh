#!/usr/bin/env bash
# Chạy API nền trong tmux "ovd"; log ở api_moi/api.log
set -euo pipefail
cd /workspace/open_vocab_construction_safety
tmux kill-session -t ovd 2>/dev/null || true
tmux new-session -d -s ovd "HF_HUB_OFFLINE=1 .venv-runtime/bin/python api_moi/api_server.py --port 17080 --warm 2>&1 | tee api_moi/api.log"
