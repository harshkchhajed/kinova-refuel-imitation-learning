#!/usr/bin/env bash
# Server: drive diagnostic variants (review must-fix 2), one process each. Results: out/v0_real/drive_diag.jsonl
cd "$(dirname "$0")/.."
rm -f out/v0_real/drive_diag.jsonl
while read -r name var; do
  [ -z "$name" ] && continue
  ./run.sh drive_diag.py --name "$name" --variant "$var"
done <<'LIST'
base {}
base_payload {"payload": 0.1}
gravity_off {"gravity_off": true}
iters64 {"pos_iters": 64}
iters128 {"pos_iters": 128}
hz240 {"hz": 240}
mimic_off {"mimic_off": true}
k1000_d100 {"stiffness": 1000, "damping": 100}
k300_d30 {"stiffness": 300, "damping": 30}
k100_d10 {"stiffness": 100, "damping": 10}
k300_arm01 {"stiffness": 300, "damping": 30, "armature": 0.1}
k300_arm05 {"stiffness": 300, "damping": 30, "armature": 0.5}
eff1x {"effort_scale": 1.0}
eff1x_k300_arm01 {"effort_scale": 1.0, "stiffness": 300, "damping": 30, "armature": 0.1}
LIST
echo DIAG DONE >> out/v0_real/drive_diag.jsonl.done
