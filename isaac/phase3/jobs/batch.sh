#!/usr/bin/env bash
# Phase 3 batch driver (independent review REVIEW_phase3.md section 4, M3). Runs on the server inside tmux kinova_p3_batch; every
# wait is in here (nothing chained from the laptop).
#   bash jobs/batch.sh phys A B C      GPU 1, 4 processes, 10 seeds per process per chunk round
#   bash jobs/batch.sh render D E      GPU 2, 1 process, 20 renders per chunk, --looks 0 --lagtest, successes only
#   NPROC=2 ... phys A2 / RENDER_STOP_AT=13:00 RENDER_STOP_FILE=... render D2   (12-09 extra batch: seeds 2400-2599;
#   render_replay.py also checks RENDER_STOP_FILE before every episode, so a render ends within ~80 s of the file)
# Stages: A = train physics seeds 2000-2399 (--mode train); B = held-out starts (eval_sets.json, 80, expert);
#         C = nominal physics seeds 3000-3049 (--mode nominal); D = render A; E = render C.
# Rules: skip seeds / renders whose meta.json exists; TIMEOUT 7200 per chunk; one line per chunk with its exit code in
# out/v0_real/batch/driver.log; STOP after 2 failed chunks in a row, on any failed lag test, or under 200 GB free on
# the work disk. Renders wait while ANY foreign compute process is on GPU 2 (logged) or any GPU 1 physics process is younger
# than 150 s, and log GPU 2 apps every 60 s. render_replay.py checks the rendered arm per episode (.suspect on failure).
# Split (written to out/v0_real/batch/split.json after every chunk): val = seed % 10 == 0, seeds >= 900000 never train.
cd "$(dirname "$0")/.."
B=out/v0_real/batch; mkdir -p $B/logs; LOG=$B/driver.log; PY="$ISAAC_ENV/bin/python"
log() { echo "$(date '+%F %T') $*" | tee -a $LOG; }
fails=0
stop() { log "STOP: $*"; touch $B/STOPPED; exit 1; }
check_disk() { local free; free=$(df -BG --output=avail . | tail -1 | tr -dc 0-9); [ "$free" -ge 200 ] || stop "only ${free} GB free on the work disk"; }
chunk_result() {   # $1 = exit code, $2 = label, $3 = log file
  if grep -q "lag test failed" "$3" 2>/dev/null; then log "chunk $2 exit $1 LAG TEST FAILED ($3)"; stop "lag test failed in $2"; fi
  log "chunk $2 exit $1 ($3)"
  if [ "$1" = 0 ]; then fails=0; else fails=$((fails + 1)); [ $fails -ge 2 ] && stop "2 failed chunks in a row (last $2)"; fi
  $PY tools/batch_split.py $B > /dev/null 2>&1
}
todo_seeds() {     # $1 = out dir, $2 = prefix_mode, rest = seeds -> seeds without a finished episode
  local d=$1 pm=$2; shift 2
  for s in "$@"; do [ -f "$d/${pm}_s$(printf %06d $s)/meta.json" ] || echo $s; done
}
run_phys() {       # $1 = stage label, $2 = mode, $3 = prefix, $4 = out dir, rest = seeds
  local st=$1 mode=$2 pre=$3 out=$4; shift 4
  local todo=($(todo_seeds $out ${pre}_$mode "$@")); local k=0 N=${#todo[@]}
  log "stage $st: $N seeds to do in $out"
  while [ $k -lt $N ]; do
    check_disk; [ -f $B/STOPPED ] && exit 1
    local pids=() logs=() labs=()
    for p in $(seq 0 $((${NPROC:-4} - 1))); do
      [ $k -lt $N ] || break
      local S=("${todo[@]:$k:10}"); k=$((k + ${#S[@]}))
      local L=$B/logs/${st}_${S[0]}.log
      GPU=1 NOWAIT=1 TIMEOUT=7200 LOG=$L ./run3.sh segment.py --render 0 --mode $mode --prefix $pre --seeds "${S[@]}" --out $out &
      pids+=($!); logs+=($L); labs+=("$st:${S[0]}-${S[-1]}"); sleep 5
    done
    for j in "${!pids[@]}"; do
      wait ${pids[$j]}; chunk_result $? "${labs[$j]}" "${logs[$j]}"
    done
  done
}

gpu2_monitor() {   # every 60 s: GPU 2 compute apps with their command line
  local u; u=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', ' '$1==2{print $2}')
  while true; do
    nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader | grep "$u" | while IFS=', ' read -r _ pid mem _; do
      echo "$(date '+%F %T') pid $pid mem ${mem} MiB cmd $(tr '\0' ' ' < /proc/$pid/cmdline 2>/dev/null | cut -c1-100)"
    done
    echo "$(date '+%F %T') tick"
    sleep 60
  done >> $B/gpu2_apps.log
}
wait_gpu2_clear() { # wait while ANY compute process is on GPU 2 (3 checks 20 s apart), logging foreign ones
  # 12-09: first wait until no tmux session named factory_* exists (its chained GPU 2 jobs leave short gaps)
  if tmux ls 2>/dev/null | grep -q '^factory_'; then
    log "GPU 2: waiting for tmux factory_* to end ($(tmux ls 2>/dev/null | grep '^factory_' | cut -d: -f1 | tr '\n' ' '))"
    while tmux ls 2>/dev/null | grep -q '^factory_'; do sleep 30; done
  fi
  local u q=0; u=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', ' '$1==2{print $2}')
  while [ $q -lt 3 ]; do
    local apps; apps=$(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader | grep "$u")
    if [ -n "$apps" ]; then
      [ $q -gt 0 ] || log "GPU 2 busy (foreign, waiting): $(echo "$apps" | awk -F', ' '{print $2}' | while read p; do echo -n "$p:$(tr '\0' ' ' < /proc/$p/cmdline 2>/dev/null | cut -c1-60); "; done)"
      q=0; sleep 30
    else q=$((q + 1)); [ $q -lt 3 ] && sleep 20; fi
  done
}
wait_phys_settled() {   # smoke run 1 (frozen arm) and repro_freeze (no image at the lag test) both began while physics
  # processes were starting: no render chunk starts while any GPU 1 process is younger than 150 s
  local u; u=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', ' '$1==1{print $2}')
  while true; do
    local young=0
    for p in $(nvidia-smi --query-compute-apps=gpu_uuid,pid --format=csv,noheader | grep "$u" | awk -F', ' '{print $2}'); do
      local age; age=$(ps -o etimes= -p $p 2>/dev/null | tr -d ' '); [ -n "$age" ] && [ "$age" -lt 150 ] && young=1
    done
    [ $young = 0 ] && return; sleep 30
  done
}
render_todo() {    # $1 = physics dir, $2 = render dir -> successful physics episodes without a finished render, seed order
  $PY - "$1" "$2" <<'EOF'
import glob, json, os, sys
src, dst = sys.argv[1], sys.argv[2]
for m in sorted(glob.glob(os.path.join(src, '*', 'meta.json'))):
    ep = os.path.dirname(m); d = json.load(open(m))
    if d['labels'].get('success') and not os.path.exists(os.path.join(dst, os.path.basename(ep) + '_L0', 'meta.json')):
        print(ep)
EOF
}
run_render() {     # $1 = stage label, $2 = physics dir, $3 = render dir, $4 = physics stage label (wait while it runs)
  local st=$1 src=$2 dst=$3 pst=$4
  while true; do
    check_disk; [ -f $B/STOPPED ] && exit 1
    local maxn=20
    if [ -n "$RENDER_STOP_FILE" ] && [ -f "$RENDER_STOP_FILE" ]; then log "stage $st: stop file $RENDER_STOP_FILE exists"; return; fi
    if [ -n "$RENDER_STOP_AT" ]; then   # no render may run past RENDER_STOP_AT (HH:MM): shrink the chunk, ~80 s per render
      local left=$(( ($(date -d "$RENDER_STOP_AT" +%s) - $(date +%s)) / 80 )); [ $left -lt $maxn ] && maxn=$left
      if [ $maxn -lt 1 ]; then log "stage $st: render stop time $RENDER_STOP_AT reached"; return; fi
    fi
    local todo n; todo=$(render_todo $src $dst | head -$maxn); n=$(echo "$todo" | grep -c .)
    local phys_running=0; [ -f $B/phys_$pst.running ] && phys_running=1
    if [ $n -eq 0 ] && [ $phys_running = 0 ]; then log "stage $st: nothing left to render"; return; fi
    if [ $n -lt $maxn ] && [ $phys_running = 1 ]; then sleep 60; continue; fi
    wait_gpu2_clear; wait_phys_settled
    local first; first=$(basename $(echo "$todo" | head -1)); local L=$B/logs/${st}_${first}.log
    local t0; t0=$(date '+%F %T'); log "render chunk $st:$first start ($n episodes)"
    GPU=2 NOWAIT=1 TIMEOUT=7200 LOG=$L ./run3.sh render_replay.py --render 1 --lagtest --looks 0 --episodes $todo --out $dst
    rc=$?; echo "$st:$first $t0 $(date '+%F %T')" >> $B/render_chunks.txt
    chunk_result $rc "$st:$first" "$L"
  done
}

mode=$1; shift
case $mode in
  phys)
    for st in "$@"; do
      touch $B/phys_$st.running
      case $st in
        A) run_phys A train seg $B/A $(seq 2000 2399) ;;
        B) for set in nominal notag heldout_look shifted; do
             seeds=$($PY -c "import json; print(' '.join(map(str, json.load(open('eval_sets.json'))['$set']['seeds'])))")
             run_phys B_$set $set eval $B/B_$set $seeds; done ;;
        C) run_phys C nominal seg $B/C $(seq 3000 3049) ;;
        A2) run_phys A2 train seg $B/A2 $(seq 2400 2599) ;;
      esac
      rm -f $B/phys_$st.running; log "stage $st physics done"
    done ;;
  render)
    gpu2_monitor & mon=$!; trap "kill $mon 2>/dev/null" EXIT
    for st in "$@"; do
      case $st in
        D) run_render D $B/A $B/D A ;;
        E) run_render E $B/C $B/E C ;;
        D2) run_render D2 $B/A2 $B/D2 A2 ;;
      esac
      log "stage $st renders done"
    done ;;
esac
