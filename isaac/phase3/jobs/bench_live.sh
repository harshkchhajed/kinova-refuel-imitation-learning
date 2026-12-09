#!/usr/bin/env bash
# bench_live.sh N: N parallel live-render processes on GPU 2 (3090), 2 randomized segment episodes each, every process
# with --lagtest (lag 0, 0.1 s dt) and the per-frame dt assert. Process 0 always records seed 500 (JPEG md5 vs serial).
# One 3x-free check for the group (tools/gpu_free.sh), then NOWAIT=1 launches. Timing -> out/v0_real/bench/live_N.txt
cd "$(dirname "$0")/.."
N=$1; B=out/v0_real/bench; mkdir -p $B
bash tools/gpu_free.sh 2
t0=$(date +%s); echo "start $(date +%T) N=$N" > $B/live_$N.txt
( while sleep 15; do nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader | grep '^2,' ; done ) > $B/live_${N}_gpu.txt &
mon=$!; pids=""
for i in $(seq 0 $((N - 1))); do
  if [ $i = 0 ]; then S="500 $((600 + 10 * N))"; else S="$((600 + 10 * N + 2 * i - 1)) $((600 + 10 * N + 2 * i))"; fi
  GPU=2 NOWAIT=1 TIMEOUT=5400 LOG=$B/live_${N}_p$i.log ./run3.sh segment.py --render 1 --lagtest --mode train \
    --seeds $S --out $B/live_${N}_p$i > $B/live_${N}_p$i.run 2>&1 &
  pids="$pids $!"; sleep 5
done
wait $pids; kill $mon
t1=$(date +%s); echo "end $(date +%T) wall_s $((t1 - t0))" >> $B/live_$N.txt
grep -h "exit " $B/live_${N}_p*.log >> $B/live_$N.txt
