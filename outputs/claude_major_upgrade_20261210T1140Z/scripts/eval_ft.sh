#!/bin/bash
# Evaluate fine-tune checkpoints on VAL as they appear: detector run (joint, fp16, floor 0.20),
# COCO standard + source-aware AP, per-person states (predeclared config). Usage: eval_ft.sh F1_llmdet_base_fed_e6 "2 4 6"
set -u
cd /workspace/open_vocab_construction_safety
R=outputs/claude_major_upgrade_20261210T1140Z; D=data/processed/unified16_rebuild_candidate_v1; PY=.venv-runtime/bin/python
export HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_OFFLINE=1
for e in $2; do
  C=$R/ft/$1/ckpt_e$e; N=${1%%_*}_e$e
  until [ -f $C/model.safetensors ] && [ -f $C/preprocessor_config.json ]; do sleep 60; done; sleep 30
  echo "$(date -u +%FT%TZ) eval $N"
  $PY $R/scripts/hf_ovd_run.py --repo $C --revision local --mode joint --floor 0.20 --dtype fp16 --dataset $D --output $R/runs/$N > $R/logs/$N.run.log 2>&1 || { echo "run failed $N"; continue; }
  $PY $R/scripts/eval_runs.py --dataset $D --run $N=$R/runs/$N --output $R/eval/$N.json > $R/logs/$N.eval.log 2>&1
  $PY $R/scripts/person_state_v2.py --dataset $D --run $R/runs/$N --name $N --output $R/person_state_v2/$N > $R/logs/$N.ps.log 2>&1
  echo "$(date -u +%FT%TZ) done $N"
done
