#!/bin/bash
# Track A screening. Runs arms sequentially; refuses to start if another process holds the GPU.
set -u
cd /workspace/open_vocab_construction_safety
R=outputs/claude_major_upgrade_20261210T1140Z
D=data/processed/unified16_rebuild_candidate_v1
PY=.venv-runtime/bin/python
export HF_HUB_DISABLE_TELEMETRY=1
CACHE=$PWD/.cache/hf_claude_upgrade
while read name repo rev mode dtype; do
  [ -z "$name" ] && continue
  n=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader | wc -l)
  if [ "$n" != "0" ]; then echo "$(date -u +%FT%TZ) GPU busy, stop before $name"; exit 3; fi
  echo "$(date -u +%FT%TZ) start $name"
  $PY $R/scripts/hf_ovd_run.py --repo $repo --revision $rev --mode $mode --dtype ${dtype:-fp32} --dataset $D --output $R/runs/$name --cache-dir $CACHE > $R/logs/$name.log 2>&1
  echo "$(date -u +%FT%TZ) end $name exit=$?"
done < $R/scripts/arms_$1.txt
