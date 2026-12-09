#!/usr/bin/env bash
# negctrl (12-08): retention negative control: seed 1000 with NEG_CONTROL=1 (no lock turn), physics only, GPU 1.
cd "$(dirname "$0")/.."
NEG_CONTROL=1 GPU=1 NOWAIT=1 TIMEOUT=3600 LOG=out/v0_real/logs/negctrl.log ./run3.sh segment.py --render 0 --mode train --seeds 1000 --prefix negctrl --out out/v0_real/negctrl
