#!/usr/bin/env bash
set -Eeuo pipefail

root=/home/fangzhen/workspace
work=/mnt/workspace/users/dtc/3d-vla/vla-work
run=${RUN_OVERRIDE:-g1-spatial-uniform5000-demand18-50k-20261008}
project=${SWANLAB_PROJECT_OVERRIDE:-g1-spatial-uniform5000-20261008}
num_gpus=${TRAIN_NUM_GPUS:-6}
python=$root/.tmp/swanlab-pixi/.pixi/envs/default/bin/python
test -x "$python"

while :; do
  state=$(bash "$root/connect_h200.sh" "cat $work/runs/$run/status 2>/dev/null || true")
  if [[ "$state" == *' launching_from_step_zero' || "$state" == *' complete' ]]; then
    break
  fi
  if [[ "$state" == *' failed '* || "$state" == *' blocked'* ]]; then
    echo "Training did not start: $state" >&2
    exit 1
  fi
  sleep 60
done

exec "$python" -u "$root/scripts/swanlab_trainlog_bridge.py" \
  --interval 60 --project "$project" --run-id "$run" \
  --deploy-env "$root/.deploy.env" --remote-log "$work/runs/$run/train.log" \
  --minimal-config --num-gpus "$num_gpus" --max-steps 50000 --global-batch-size 132 \
  --learning-rate 2e-5 --tune-visual 0 --tune-llm 0 \
  --remote-status-file "$work/runs/$run/status" \
  --code-change "${TRAIN_DATA_DESCRIPTION:-Six tasks x 5000 inclusive episodes; fresh 50k GR00T Spatial action-head-only, uniform random sampling, absolute previous40}" \
  --code-change "${TRAIN_FEEDBACK_DESCRIPTION:-Demand-driven causal previous cache with 18 percent target; no query importance sampling; min LR 1e-6}"
