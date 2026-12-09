#!/usr/bin/env bash
# gate_images (12-08): the review-gate episodes WITH images, final expert, on GPU 2, one process at a time (parallel
# live rendering showed lag 1, bench live_2 / live_3). (1) live recording, --lagtest, gate20 seeds 1000 1001 1004 1005
# 1006 (2 without, 3 with wall contact); (2) the split renderer on the SAME seeds' physics-only gate20 episodes, look 0,
# --lagtest, frame-by-frame JPEG match against (1); (3) the same physics under look 1 and 2 (split throughput);
# (4) replay videos of the gate episodes and one episode of every earlier run.
cd "$(dirname "$0")/.."
S="1000 1001 1004 1005 1006"; G=${G:-out/v0_real/gate20b}; L=out/v0_real/gate_live; R=out/v0_real/gate_replay
GPU=2 TIMEOUT=7200 LOG=out/v0_real/logs/gate_live.log ./run3.sh segment.py --render 1 --lagtest --mode train --seeds $S --out $L
echo "live done $(date +%T) exit $?"
eps=""; for s in $S; do eps="$eps $G/seg_train_s00$s"; done
GPU=2 TIMEOUT=7200 LOG=out/v0_real/logs/gate_replay.log ./run3.sh render_replay.py --render 1 --lagtest --looks 0 1 2 --episodes $eps --match $L --out $R
echo "replay done $(date +%T) exit $?"
V=$(ls -d $L/seg_* out/v0_real/negctrl/negctrl_* $R/*_L1 out/v0_real/g1_gate_k3/p0/roll_* out/v0_real/dev2/seg_train_s000711 out/v0_real/bench/live_1_p0/seg_train_s000500 out/v0_real/bench/split_4_render/seg_train_s000700_L1 2>/dev/null | grep -v partial)
GPU=2 TIMEOUT=7200 LOG=out/v0_real/logs/gate_videos.log ./run3.sh tools/replay_video3.py --prefix gate --episodes $V --out out/v0_real/videos
echo "videos done $(date +%T) exit $?"
