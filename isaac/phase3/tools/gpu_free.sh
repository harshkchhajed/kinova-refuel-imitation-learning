#!/usr/bin/env bash
# gpu_free.sh GPU: return once GPU (PCI index) had no compute process on 3 checks 20 s apart (PLAYBOOK, phase 2 lesson).
GPU=$1
uuid=$(nvidia-smi --query-gpu=index,uuid --format=csv,noheader | awk -F', ' -v g="$GPU" '$1==g{print $2}')
quiet=0
while [ $quiet -lt 3 ]; do
  if nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader | grep -q "$uuid"; then
    [ $quiet -gt 0 ] || echo "$(date +%T) GPU $GPU busy: $(nvidia-smi --query-compute-apps=gpu_uuid,pid,used_memory --format=csv,noheader | grep "$uuid" | tr '\n' ' ')"
    quiet=0; sleep 30
  else
    quiet=$((quiet + 1)); [ $quiet -lt 3 ] && sleep 20
  fi
done
echo "$(date +%T) GPU $GPU free on 3 checks 20 s apart"
