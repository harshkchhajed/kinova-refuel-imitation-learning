#!/usr/bin/env bash
# auto.sh: the whole training pipeline, unattended, in tmux kinova_train_auto (server). Progress in STATUS + logs/auto.log.
# 1 wait until train / val / nominal are finalized (sources.json in all three, no converter process left)
# 2 episodes.py (N, S subsets) + recheck.py (the 7 re-checks); any fail -> STATUS FAIL, stop, no training
# 3 start kinova_train_M / _N / _S (train_run.sh: GPU 1, taskset -c 1-15,17-31, nice 19)
# 4 g1b.py --watch: scores every checkpoint on val, appends g1b_results.jsonl, writes <run>_best.txt after each
#   run's last checkpoint (N_best.txt, M_best.txt, S_best.txt)
H=${TRAIN_DIR:?set TRAIN_DIR}; D=${P3_DS:-${DATASET_DIR:?set DATASET_DIR}}
PY="$ACT_VENV/bin/python"; cd $H; mkdir -p logs
st() { echo "$(date '+%F %T') $*" > $H/STATUS; echo "[auto] $(date +%T) $*"; }
st "WAITING for the datasets in $D"
while :; do
  n=0; for p in train val nominal; do [ -f $D/$p/sources.json ] && n=$((n + 1)); done
  conv=$(ps -eo args | grep -c "[t]o_lerobot_segment")
  [ $n -eq 3 ] && [ $conv -eq 0 ] && break
  sleep 60
done
sleep 30
st "RECHECK running"
nice -n 19 taskset -c 1-15,17-31 $PY episodes.py || { st "FAIL episodes.py"; exit 1; }
nice -n 19 taskset -c 1-15,17-31 $PY recheck.py --out $H/recheck.json > logs/recheck.log 2>&1
if [ $? -ne 0 ]; then st "FAIL re-checks (see recheck.json, logs/recheck.log); no training"; exit 1; fi
st "RECHECK all 7 pass; starting M N S"
for r in M N S; do
  if tmux has-session -t =kinova_train_$r 2>/dev/null; then st "FAIL kinova_train_$r already exists"; exit 1; fi
  tmux new-session -d -s kinova_train_$r "bash $H/train_run.sh $r > $H/logs/train_$r.log 2>&1"
  sleep 20
done
sleep 240
for r in M N S; do echo "[auto] $r: $(tr '\r' '\n' < logs/train_$r.log | grep -o '[0-9.]*step/s' | tail -1)"; done
st "TRAINING M N S; G1b watcher running"
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 nice -n 19 taskset -c 1-15,17-31 $PY g1b.py --runs M N S --watch \
  > logs/g1b.log 2>&1
st "DONE (g1b exit $?): see g1b_results.jsonl, M_best.txt N_best.txt S_best.txt"
