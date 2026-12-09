#!/usr/bin/env bash
# Usage: [GPU=1|2] [TIMEOUT=s] [NOWAIT=1] [LOG=...] ./run3.sh SCRIPT.py [args]   (phase 3 copy of run.sh)
# One headless Isaac process, CPUs 1-15,17-31 (0 and 16 stay idle). GPU=1 (RTX PRO 6000): physics only (renders
# black). GPU=2 (3090): rendering, shared with phase 2 (kinova_p2_*) and factory (factory_*).
# Waits until the GPU had no compute process on 3 checks 20 s apart (tools/gpu_free.sh), unless NOWAIT=1: parallel
# launches (jobs/bench_*.sh) run that check ONCE for the whole group, then start every process with NOWAIT=1.
# Exit code from the log (tools/exit_from_log.sh): Kit swallows Python exceptions and exits 0.
cd "$(dirname "$0")"
: "${ISAAC_ENV:?set ISAAC_ENV to the Isaac Sim 6.2 Python 3.12 env, see the top-level README}"; export PATH="$ISAAC_ENV/bin:$PATH"
: "${REFUEL_ASSETS:?set REFUEL_ASSETS, see the top-level README}"
GPU=${GPU:-1}
export OMNI_KIT_ACCEPT_EULA=YES CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU
s=$1; shift
tag=$(echo "$*" | tr -c 'A-Za-z0-9_.-' '_' | cut -c1-80 | sed 's/_*$//')
LOG=${LOG:-out/logs/${s%.py}${tag:+_$tag}.log}
mkdir -p "$(dirname "$LOG")"
[ -n "$NOWAIT" ] || bash tools/gpu_free.sh "$GPU"
echo "$(date +%T) GPU $GPU start, log: $LOG"
timeout ${TIMEOUT:-3600} taskset -c 1-15,17-31 python "$s" "$@" > "$LOG" 2>&1
py=$?
code=$(bash tools/exit_from_log.sh "$LOG" $py)
echo "exit $code (python process $py)" >> "$LOG"
exit $code
