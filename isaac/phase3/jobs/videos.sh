#!/usr/bin/env bash
# Demo videos for one run: bash jobs/videos.sh PREFIX EPISODE_DIR [EPISODE_DIR ...]
# Kinematic replay on GPU 2 (run.sh waits until GPU 2 is free for 3 checks). Episodes whose name ends in _rN (repeats)
# are skipped. Called at the end of every dev / recording job script.
cd "$(dirname "$0")/../../phase2"
P=$1; shift
eps=""; for d in "$@"; do case "$(basename "$d")" in *_r[0-9]*) ;; *) [ -f "$d/meta.json" ] && eps="$eps $d";; esac; done
[ -n "$eps" ] || { echo "videos $P: no episodes"; exit 0; }
GPU=2 TIMEOUT=3600 LOG=out/v0_real/logs/videos_$P.log ./run.sh tools/replay_video.py --prefix "$P" --episodes $eps
echo "videos $P run.sh exit $?"
