#!/usr/bin/env bash
# Renders only, on the RTX 3090 (GPU=2), one process at a time, only while no other process uses the 3090 (it is
# shared with the factory session). GPU 1 renders black (see README). Usage: [INHAND=sim] tools/render_gpu2.sh V...
cd "$(dirname "$0")/../../phase1"
U3090=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', ' '$1==2{print $2}')   # uuid of GPU 2
RARGS=(); SUF=""; [ -n "$INHAND" ] && RARGS=(--inhand "$INHAND") && SUF="_inhand_$INHAND"
for v in "$@"; do
  # 3 consecutive free checks, 20 s apart, then a 60 s gap after each run so factory / phase 2 jobs can slot in
  ok=0; while [ $ok -lt 3 ]; do
    if nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q $U3090 || tmux ls 2>/dev/null | grep -q '^factory_'; then ok=0; else ok=$((ok+1)); fi
    sleep 20
  done
  LOG=out/$v/logs/render_check$SUF.log GPU=2 ./run.sh render_check.py --version $v "${RARGS[@]}"
  echo "$(date +%T) $v$SUF rendered on GPU 2" >> out/render_gpu2.log
  sleep 60
done
