#!/usr/bin/env bash
# Usage: [GPU=1|2] ./run.sh SCRIPT.py [args]  -- runs a phase1 script headless on ONE GPU, CPUs 0 and 16 left idle,
# log in out/<script>.log. GPU=1 (default, 12-08 PM): RTX PRO 6000, free once the GUI stream is stopped. GPU=0 on a single-GPU machine.
# GPU=2: RTX 3090, fallback ONLY by agreement: since 12-08 PM the factory session (tmux factory_*) owns it.
# One heavy process at a time (CPU budget shared with the factory session: <= 8 heavy processes in total).
cd "$(dirname "$0")"
: "${ISAAC_ENV:?set ISAAC_ENV to the Isaac Sim 6.2 Python 3.12 env, see the top-level README}"; export PATH="$ISAAC_ENV/bin:$PATH"
: "${REFUEL_ASSETS:?set REFUEL_ASSETS, see the top-level README}"
GPU=${GPU:-1}
export OMNI_KIT_ACCEPT_EULA=YES CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU
mkdir -p out
s=$1; shift
# one log per run: LOG=... or out/<script>_<args>.log (re-check 12-08: two runs once shared out/push_check.log)
tag=$(echo "$*" | tr -c 'A-Za-z0-9_.-' '_' | sed 's/_*$//')
LOG=${LOG:-out/${s%.py}${tag:+_$tag}.log}
mkdir -p "$(dirname "$LOG")"
echo "log: $LOG"
timeout 1800 taskset -c 1-15,17-31 python "$s" "$@" > "$LOG" 2>&1
echo "exit $?" >> "$LOG"
