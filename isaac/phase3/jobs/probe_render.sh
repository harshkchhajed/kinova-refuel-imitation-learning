#!/usr/bin/env bash
# which render call does not step physics (after rec10b), GPU 2
cd "$(dirname "$0")/../../phase2"
GPU=2 TIMEOUT=900 LOG=out/v0_real/logs/probe_render.log ./run.sh tools/render_probe.py
echo "probe_render run.sh exit $?"
