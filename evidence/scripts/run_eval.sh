#!/usr/bin/env bash
# Frozen evaluation, one pass per model. Usage: run_eval.sh val | test
# val  = reproduce the saved F1_e6 numbers on this machine first (AP50/AP 67.61/46.74, vest V3 101/107, hat 101/124).
# test = F1_e6 and zero-shot LLMDet-base on the 336 test images. Refuses to overwrite any earlier run.
set -euo pipefail
cd /workspace/open_vocab_construction_safety
export EVAL_SPLIT=$1 HF_HUB_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
R=outputs/claude_major_upgrade_20261210T1140Z; D=data/processed/unified16_rebuild_candidate_v1; PY=.venv-runtime/bin/python
X=$R/scripts_test; O=outputs/eval_frozen_$1; mkdir -p $O
CK=$R/ft/F1_llmdet_base_fed_e6/ckpt_e6
ZS=.cache/hf_claude_upgrade/models--iSEE-Laboratory--llmdet_base/snapshots/3537869413e7dca01cfd86d6ab10553b72e4fe29
sha256sum $CK/model.safetensors $R/vest_crop/head_v1/vest_crop_head.pt $D/annotations/instances_$1.json $D/annotations/instances_train.json $X/*.py | tee $O/sha256.txt
grep -q '^570806b7.*7c61 .*ckpt_e6/model.safetensors' $O/sha256.txt
nvidia-smi --query-gpu=name,driver_version --format=csv,noheader | tee $O/gpu.txt; $PY -m pip --version >/dev/null 2>&1 || true
run() { # name repo
  $PY $X/hf_ovd_run.py --repo $2 --revision local --mode joint --floor 0.20 --dtype fp16 --dataset $D --split $EVAL_SPLIT --output $O/runs/$1
  $PY $X/person_state_v2.py --dataset $D --run $O/runs/$1 --name $1 --output $O/person/$1 > $O/person_$1.log
  $PY $X/vest_crop.py apply --dataset $D --run $O/runs/$1 --head $R/vest_crop/head_v1 --out $O/vest/$1 > $O/vest_$1.log
}
run F1_e6 $CK
A="--run F1_e6=$O/runs/F1_e6 --run F1_e6_cut035=$O/runs/F1_e6=0.35"
if [ "$1" = test ]; then sha256sum $ZS/model.safetensors >> $O/sha256.txt; run ZS_base $ZS; A="$A --run ZS_base=$O/runs/ZS_base --run ZS_base_cut035=$O/runs/ZS_base=0.35"; fi
$PY $X/eval_runs.py --dataset $D $A --output $O/eval.json
echo DONE
