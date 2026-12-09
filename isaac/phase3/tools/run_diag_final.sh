#!/usr/bin/env bash
# Server: the settled drive model (scene_cfg.yaml as built) with and without a 0.1 kg payload, plus 240 Hz.
cd "$(dirname "$0")/.."
while read -r name var; do
  [ -z "$name" ] && continue
  ./run.sh drive_diag.py --name "$name" --variant "$var"
done <<'LIST'
final_as_built {}
final_payload {"payload": 0.1}
final_payload_240hz {"payload": 0.1, "hz": 240}
LIST
