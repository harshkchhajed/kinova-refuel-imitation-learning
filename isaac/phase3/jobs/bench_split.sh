#!/usr/bin/env bash
# bench_split.sh NPHYS: split method. NPHYS physics-only processes (render 0, GPU 1, CPU PhysX) x 2 episodes each,
# then ONE replay-render process on GPU 2 renders every episode under looks 0 and 1. Timing -> out/v0_real/bench/split_N.txt
# STAGE=phys (default) runs the physics half only; STAGE=render the render half (GPU 2 queue, jobs/gpu2_queue.sh).
cd "$(dirname "$0")/.."
N=$1; B=out/v0_real/bench; mkdir -p $B
if [ "${STAGE:-phys}" = phys ]; then
t0=$(date +%s); echo "physics start $(date +%T) N=$N" > $B/split_$N.txt
for i in $(seq 0 $((N - 1))); do
  GPU=1 NOWAIT=1 TIMEOUT=5400 LOG=$B/split_${N}_phys$i.log ./run3.sh segment.py --render 0 --mode train \
    --seeds $((700 + 2 * i)) $((701 + 2 * i)) --out $B/split_${N}_phys > $B/split_${N}_phys$i.run 2>&1 &
  sleep 5
done
wait
t1=$(date +%s); echo "physics end $(date +%T) wall_s $((t1 - t0))" >> $B/split_$N.txt
grep -h "exit " $B/split_${N}_phys*.log >> $B/split_$N.txt
exit 0
fi
eps=$(ls -d $B/split_${N}_phys/seg_* 2>/dev/null | grep -v partial)
bash tools/gpu_free.sh 2
t2=$(date +%s); echo "render start $(date +%T)" >> $B/split_$N.txt
GPU=2 NOWAIT=1 TIMEOUT=7200 LOG=$B/split_${N}_render.log ./run3.sh render_replay.py --render 1 --looks 0 1 \
  --episodes $eps --out $B/split_${N}_render
t3=$(date +%s); echo "render end $(date +%T) wall_s $((t3 - t2)) exit $?" >> $B/split_$N.txt
