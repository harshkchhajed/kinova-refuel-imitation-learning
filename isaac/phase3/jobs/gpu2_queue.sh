#!/usr/bin/env bash
# GPU 2 queue (12-08): every GPU 2 step of the phase 3 review gate, one after the other; each step waits for GPU 2 to
# be free on 3 checks 20 s apart. Live benchmark 1 / 2 / 3 processes, split render half, replay-vs-live match, videos.
cd "$(dirname "$0")/.."
B=out/v0_real/bench
for n in 1 2 3; do bash jobs/bench_live.sh $n; echo "live $n done $(date +%T)"; done
STAGE=render bash jobs/bench_split.sh 4; echo "split render done $(date +%T)"
# replay of the LIVE seed-500 episode (look 0) vs its own live JPEGs: does the split renderer reproduce live frames?
GPU=2 TIMEOUT=3600 LOG=$B/match.log ./run3.sh render_replay.py --render 1 --looks 0 --episodes $B/live_1_p0/seg_train_s000500 \
  --match $B/live_1_p0/seg_train_s000500 --out $B/match; echo "match done $(date +%T)"
eps=$(ls -d $B/live_*_p*/seg_* $B/split_4_render/seg_* out/v0_real/dev1/seg_* out/v0_real/g1_dev/roll_* 2>/dev/null | grep -v partial)
GPU=2 TIMEOUT=7200 LOG=$B/videos.log ./run3.sh tools/replay_video3.py --prefix bench --episodes $eps --out $B/videos
echo "videos done $(date +%T)"
