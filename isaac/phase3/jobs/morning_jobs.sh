#!/usr/bin/env bash
# morning_jobs (12-09, REVIEW_phase3 morning checklist 6-7): G1 on 10 random stage A passes (GPU 1, 4 processes), then
# the segment converter (3 ahead, binary gripper) on the D renders split by seed (val = seed % 10 == 0) and on E, one
# conversion at a time, nice 19, in the server training env (LeRobot 0.4.4).
cd "$(dirname "$0")/.."
B=out/v0_real/batch; set -- $(cat $B/g1_eps.txt); pids=""; i=0
for grp in "$1 $2 $3" "$4 $5 $6" "$7 $8" "$9 ${10}"; do
  GPU=1 NOWAIT=1 TIMEOUT=3600 LOG=$B/logs/g1_morning_p$i.log ./run3.sh rollout.py --render 0 --ahead 3 --episodes $grp --out $B/g1_morning/p$i &
  pids="$pids $!"; i=$((i + 1)); sleep 5
done
wait $pids; echo "g1 done $(date +%T)"
grep -h "\[rollout\] locks" $B/logs/g1_morning_p*.log
D=${DATASET_DIR:?set DATASET_DIR}; mkdir -p $D
for part in train val nominal; do
  case $part in
    train) E=$(ls -d $B/D/seg_train_s*_L0 | awk -F'_s' '{s=substr($NF,1,6)+0; if (s % 10 != 0) print}') ;;
    val) E=$(ls -d $B/D/seg_train_s*_L0 | awk -F'_s' '{s=substr($NF,1,6)+0; if (s % 10 == 0) print}') ;;
    nominal) E=$(ls -d $B/E/seg_nominal_s*_L0) ;;
  esac
  echo "$part: $(echo $E | wc -w) episodes"
  nice -n 19 taskset -c 1-15,17-31 "$ACT_VENV/bin/python" tools/to_lerobot_segment.py --episodes $E --root $D/$part --ahead 3 > $B/logs/convert_$part.log 2>&1
  echo "convert $part exit $?"; tail -1 $B/logs/convert_$part.log
done
echo "morning_jobs done $(date +%T)"
