#!/usr/bin/env bash
# Usage: [GPU=1|2] [TIMEOUT=s] ./run.sh SCRIPT.py [args]  -- one headless Isaac run on ONE GPU, CPUs 0 and 16 idle.
# GPU=1 (RTX PRO 6000): physics only (headless renders there are black). GPU=2 (RTX 3090): rendering, shared with
# the factory session and the phase 1 builder: the run WAITS until no compute process is on the chosen GPU
# (one Isaac process per GPU). Log: LOG=... or out/<script>_<args>.log. Start it inside tmux kinova_p2_*.
cd "$(dirname "$0")"
: "${ISAAC_ENV:?set ISAAC_ENV to the Isaac Sim 6.2 Python 3.12 env, see the top-level README}"; export PATH="$ISAAC_ENV/bin:$PATH"
: "${REFUEL_ASSETS:?set REFUEL_ASSETS, see the top-level README}"
GPU=${GPU:-1}
export OMNI_KIT_ACCEPT_EULA=YES CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU
mkdir -p out
s=$1; shift
tag=$(echo "$*" | tr -c 'A-Za-z0-9_.-' '_' | sed 's/_*$//')
LOG=${LOG:-out/${s%.py}${tag:+_$tag}.log}
mkdir -p "$(dirname "$LOG")"
uuid=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', ' -v g="$GPU" '$1==g{print $2}')
# free = no compute process on the GPU for 3 checks 20 s apart (a chain of runs, e.g. phase 1 run_all.sh, leaves only
# second-long gaps; starting in one would put two Isaac processes on the GPU)
quiet=0
while [ $quiet -lt 3 ]; do
  if nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$uuid"; then
    [ $quiet -gt 0 ] || echo "$(date +%T) GPU $GPU busy: $(nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader | grep "$uuid" | tr '\n' ' ')"
    quiet=0; sleep 30
  else
    quiet=$((quiet + 1)); [ $quiet -lt 3 ] && sleep 20
  fi
done
echo "$(date +%T) GPU $GPU free, log: $LOG"
timeout ${TIMEOUT:-1800} taskset -c 1-15,17-31 python "$s" "$@" > "$LOG" 2>&1
py=$?
code=$(bash tools/exit_from_log.sh "$LOG" $py)
echo "exit $code (python process $py)" >> "$LOG"
exit $code
