#!/usr/bin/env bash
set -Eeuo pipefail

ROOT=/home/fangzhen/workspace
W=/mnt/workspace/users/dtc/3d-vla/vla-work
BASE=g1-spatial-room2000-uniform-demand18-50k-20261010
TAIL=g1-spatial-room2000-uniform-demand12-tail15k-20261011-r6-batch132
RUN=g1-spatial-room2000-uniform-demand12-batch132-70k-20261011
PY=$ROOT/.tmp/swanlab-pixi/.pixi/envs/default/bin/python
LOG=$ROOT/.tmp/deploy_logs/$RUN.swanlab.log

test -x "$PY"
mkdir -p "$(dirname "$LOG")"
exec 9>"$ROOT/.tmp/deploy_logs/$RUN.swanlab.lock"
flock -n 9 || exit 73
exec >>"$LOG" 2>&1

exec "$PY" -u "$ROOT/scripts/swanlab_trainlog_bridge.py" \
  --interval 60 --project g1-spatial-room200-20261010 --run-id "$RUN" \
  --deploy-env "$ROOT/.deploy.env" \
  --base-remote-log "$W/runs/$BASE/train.log" \
  --base-remote-log "$W/runs/$BASE/train_resume_10000.log" \
  --remote-log "$W/runs/$TAIL/train.log" \
  --minimal-config --num-gpus 4 --max-steps 70000 --global-batch-size 132 \
  --learning-rate 2e-5 --tune-visual 0 --tune-llm 0 \
  --code-change 'Six tasks x 2000, uniform mixing; action head only; 320x320 camera; global batch 132 query pairs = 264 observation rows (per-rank 33 pairs on 4 GPUs)' \
  --code-change 'Steps 0-10k: original log; 10k-50k: corrected full-state resume log; 50k-70k: current full-state tail' \
  --code-change 'Absolute previous40, target 12 percent; two-lane demand-only rolling cache from trainer requests, max age 6500; importance sampling off' \
  --code-change 'Initial learning rate 2e-5, tail learning rate 1e-6; cosine to zero without minimum floor'
