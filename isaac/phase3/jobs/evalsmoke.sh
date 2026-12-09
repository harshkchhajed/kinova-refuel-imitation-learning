#!/usr/bin/env bash
# evalsmoke (12-08): one episode of each held-out set (eval_sets.json, first seed), physics only, GPU 1, 4 processes.
cd "$(dirname "$0")/.."
pids=""
for m in nominal:900000 notag:901000 heldout_look:902000 shifted:903000; do
  GPU=1 NOWAIT=1 TIMEOUT=3600 LOG=out/v0_real/logs/evalsmoke_${m%%:*}.log ./run3.sh segment.py --render 0 --mode ${m%%:*} --prefix eval --seeds ${m##*:} --out out/v0_real/evalsmoke &
  pids="$pids $!"; sleep 5
done
wait $pids; echo "evalsmoke done $(date +%T)"
