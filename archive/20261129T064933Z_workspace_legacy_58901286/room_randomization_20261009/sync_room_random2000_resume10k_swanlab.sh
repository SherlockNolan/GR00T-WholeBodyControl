#!/usr/bin/env bash
set -Eeuo pipefail

ROOT=/home/fangzhen/workspace
W=/mnt/workspace/users/dtc/3d-vla/vla-work
RUN=g1-spatial-room2000-uniform-demand18-50k-20261010
SWAN_RUN=${RUN}-resume10k-swr
PY=$ROOT/.tmp/swanlab-pixi/.pixi/envs/default/bin/python
LOG=$ROOT/.tmp/deploy_logs/$SWAN_RUN.swanlab.log

test -x "$PY"
mkdir -p "$(dirname "$LOG")"
exec 9>"$ROOT/.tmp/deploy_logs/$SWAN_RUN.swanlab.lock"
flock -n 9 || exit 73
exec >>"$LOG" 2>&1

exec "$PY" -u "$ROOT/scripts/swanlab_trainlog_bridge.py" \
  --interval 60 --project g1-spatial-room2000-20261010 --run-id "$SWAN_RUN" \
  --deploy-env "$ROOT/.deploy.env" \
  --remote-log "$W/runs/$RUN/train_resume_10000.log" \
  --minimal-config --num-gpus 4 --max-steps 50000 --global-batch-size 132 \
  --learning-rate 2e-5 --tune-visual 0 --tune-llm 0 --min-step 10000 \
  --code-change 'Full-state resume from checkpoint-10000; original 10k-14k low-injection segment excluded' \
  --code-change 'Stale-while-refresh previous: consumer grace 85000 steps; producer refresh 6500 steps; target 18 percent' \
  --code-change 'Uniform six-task x 2000; action head only; 320x320 camera; four H200 GPUs 0-3'
