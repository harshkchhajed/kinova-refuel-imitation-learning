#!/usr/bin/env bash
# videos for dev5 now, then dev6 once its job has finished (dev6.sh is running; edited scripts must not be changed while bash reads them)
cd "$(dirname "$0")/../../phase2"
bash jobs/videos.sh dev5 out/v0_real/dev5_episodes/isaac_*
until grep -q "dev6 run.sh exit" out/dev6_driver.log 2>/dev/null; do sleep 60; done
bash jobs/videos.sh dev6 out/v0_real/dev6_episodes/isaac_*
