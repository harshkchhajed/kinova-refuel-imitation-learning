#!/usr/bin/env bash
# auto_g2 (12-09, coordinator): unattended G2 while the laptop is off. Runs in tmux kinova_p3_g2auto on the server.
# From 10:50 poll $TRAIN_DIR/N_best.txt (written by the training agent's watcher).
# PASS -> G2: model N on the 20 `nominal` held-out starts (eval_sets.json, 900000-900019) through policy_server.py
# (GPU 1, training env) + policy_run.py (GPU 2, one process, --lagtest), early stop at 6 failures (15/20 impossible).
# FAIL, or no file by 13:30 -> do nothing, write a note. Line 1 of N_best.txt is `PASS <dir>` or `FAIL <dir>`. Waits for GPU 2 free (3 checks) and no A2 render running.
cd "$(dirname "$0")/.."
F=${TRAIN_DIR:?set TRAIN_DIR}/N_best.txt; OUT=out/v0_real/g2_N; NOTE=out/v0_real/g2_auto_note.txt
note() { echo "$(date '+%F %T') $*" | tee -a $NOTE; }
note "auto_g2 armed: start polling at 10:50, give up at 13:30"
while [ "$(date +%H%M)" -lt 1050 ]; do sleep 60; done
while [ ! -f $F ]; do
  [ "$(date +%H%M)" -ge 1330 ] && { note "no $F by 13:30: G2 not run"; exit 0; }
  sleep 60
done
note "found $F: $(tr '\n' ' ' < $F | cut -c1-300)"
read -r VERDICT DIR _ < $F
[ "$VERDICT" = PASS ] || { note "N_best line 1 is '$VERDICT $DIR': G2 not run"; exit 0; }
CKPT=""
for base in "" "$(dirname $F)/" "$TRAIN_DIR/"; do
  [ -f "$base$DIR/config.json" ] && { CKPT=$base$DIR; break; }
  [ -f "$base$DIR/pretrained_model/config.json" ] && { CKPT=$base$DIR/pretrained_model; break; }
done
[ -n "$CKPT" ] || { note "PASS but no checkpoint with config.json at $DIR: G2 not run"; exit 0; }
note "checkpoint $CKPT"
# no A2 render may be running (the D2 driver and render_replay stop at the stop file; the last render ends within ~80 s)
while ls -d out/v0_real/batch/D2 >/dev/null 2>&1 && for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do grep -q render_replay /proc/$p/cmdline 2>/dev/null && echo busy; done | grep -q busy; do sleep 60; done
while tmux ls 2>/dev/null | grep -q '^factory_'; do sleep 30; done      # no factory_* session (chained GPU 2 jobs)
bash tools/gpu_free.sh 2
CUDA_VISIBLE_DEVICES=1 "$ACT_VENV/bin/python" policy_server.py --ckpt "$CKPT" > $OUT.server.log 2>&1 &
SRV=$!; note "policy server pid $SRV"
for i in $(seq 1 60); do grep -q "\[server\]" $OUT.server.log && break; sleep 5; done
grep -q "\[server\]" $OUT.server.log || { note "policy server did not start: $(tail -3 $OUT.server.log)"; kill $SRV; exit 1; }
SEEDS=$(python3 -c "import json; print(' '.join(map(str, json.load(open('eval_sets.json'))['nominal']['seeds'])))")
GPU=2 NOWAIT=1 TIMEOUT=10800 LOG=$OUT.log ./run3.sh policy_run.py --render 1 --lagtest --source act --ckpt "$CKPT" \
  --mode nominal --max_fail 6 --seeds $SEEDS --out $OUT
rc=$?; kill $SRV 2>/dev/null
note "G2 exit $rc: $(grep -hE 'locks|EARLY STOP' $OUT.log | tr '\n' ' ')"
note "rollouts: $OUT/rollouts.jsonl, videos: $OUT/_videos/"
