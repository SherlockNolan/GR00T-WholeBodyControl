#!/usr/bin/env bash
set -Eeuo pipefail

W=/mnt/workspace/users/dtc/3d-vla/vla-work
RUN=${RUN_OVERRIDE:-g1-spatial-room50-nested-uniform-demand12-batch132-50k-20261012}
ROOT=$W/runs/$RUN
DATA=${DATA_OVERRIDE:-$W/training_views/g1_room_random50_nested_20261011/datasets}
TASKS=${TRAIN_TASKS:-1 2 3 4 5 6}
FIRST_CACHE_STEP=${FIRST_CACHE_STEP:-5000}
[[ "$FIRST_CACHE_STEP" == 5000 ]]
REPO=$W/code_snapshots/Isaac-GR00T-spatial-g1_uniform_feedback_swr_20261008
BOOTSTRAP=$W/outputs/$RUN/$RUN/checkpoint-$FIRST_CACHE_STEP
PY=$W/.pixi/envs/groot/bin/python

test "$(hostname)" = nb-0vbevnvfe4-0
mkdir -p "$ROOT/predicted_previous" "$ROOT/feedback_requests" "$W/.locks"
exec 9>"$W/.locks/$RUN.cache.lock"
flock -n 9 || exit 73
exec >"$ROOT/cache_controller.log" 2>&1
stage() { printf '%s %s\n' "$(date -Is)" "$1" | tee "$ROOT/cache_status"; }
trap 'rc=$?; if ((rc)); then stage "failed:$rc"; fi' EXIT
printf '%s\n' "$$" >"$ROOT/cache.pid"
stage waiting_for_this_runs_first_checkpoint
until test -s "$DATA/READY" && test -s "$BOOTSTRAP/trainer_state.json"; do
  training=$(cat "$ROOT/status" 2>/dev/null || true)
  [[ "$training" != *failed* && "$training" != *blocked* ]] || exit 32
  sleep 30
done
test "$(jq -r .global_step "$BOOTSTRAP/trainer_state.json")" -eq "$FIRST_CACHE_STEP"
jq -e '.g1_spatial_absolute_previous40 == true' "$BOOTSTRAP/config.json" >/dev/null
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 NUMEXPR_NUM_THREADS=2
export PYTHONPATH=$REPO HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export HF_HOME=$W/.cache/huggingface GROOT_BACKBONE_INIT_CONFIG_MODEL=$W/models/huggingface/cosmos_config_only
export GROOT_BACKBONE_PROCESSOR_MODEL=$W/models/huggingface/cosmos_config_only G1_SPATIAL_FEEDBACK_PRODUCER_MAX_AGE=6500
export G1_SPATIAL_FEEDBACK_QUERY_BUDGET=12000
export G1_SPATIAL_FEEDBACK_REFRESH_AHEAD_STEPS=1000
paths0=(); paths1=()
for task in $TASKS; do
  [[ "$task" =~ ^[1-7]$ ]]
  if ((task % 2)); then paths0+=(--dataset-path "$DATA/task$task"); else paths1+=(--dataset-path "$DATA/task$task"); fi
done
healthy_gpu() {
  local gpu=$1 healthy=0 row cpu runnable blocked load available
  while ((healthy < 3)); do
    row=$(vmstat 1 2 | tail -1)
    read -r runnable blocked _ <<<"$row"
    cpu=$(awk '{print 100-$15}' <<<"$row")
    load=$(awk '{print int($1)}' /proc/loadavg)
    available=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)
    if ((cpu < 60 && runnable < 96 && blocked < 8 && load < 192 && available > 67108864)) &&
       test -z "$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader,nounits)"; then
      healthy=$((healthy+1))
    else healthy=0; fi
    ((healthy == 3)) || sleep 20
  done
}
healthy_gpu 0
stage launching_two_lane_demand_cache
for lane in 0 1; do mkdir -p "$ROOT/predicted_previous/lane$lane"; done
CUDA_VISIBLE_DEVICES=0 "$PY" -u "$REPO/examples/G1Spatial/build_predicted_previous_cache.py" \
  --model-path "$BOOTSTRAP" "${paths0[@]}" --output "$ROOT/predicted_previous/lane0" \
  --watch-checkpoints "$W/outputs/$RUN/$RUN" --rolling \
  --requests-path "$ROOT/feedback_requests" --ignore-other-datasets \
  --batch-size 128 --initial-batch-size 64 --refresh-episodes 128 --ramp-batch >"$ROOT/cache_lane0.log" 2>&1 &
p0=$!
sleep 30
healthy_gpu 1
CUDA_VISIBLE_DEVICES=1 "$PY" -u "$REPO/examples/G1Spatial/build_predicted_previous_cache.py" \
  --model-path "$BOOTSTRAP" "${paths1[@]}" --output "$ROOT/predicted_previous/lane1" \
  --watch-checkpoints "$W/outputs/$RUN/$RUN" --rolling \
  --requests-path "$ROOT/feedback_requests" --ignore-other-datasets \
  --batch-size 128 --initial-batch-size 64 --refresh-episodes 128 --ramp-batch >"$ROOT/cache_lane1.log" 2>&1 &
p1=$!
printf '%s\n' "$p0" >"$ROOT/cache_lane0.pid"; printf '%s\n' "$p1" >"$ROOT/cache_lane1.pid"
while :; do
  training=$(cat "$ROOT/status" 2>/dev/null || true)
  [[ "$training" == *' complete' ]] && break
  if [[ "$training" == *failed* || "$training" == *blocked* ]]; then
    kill -TERM "$p0" "$p1" 2>/dev/null || true
    wait "$p0" || true; wait "$p1" || true
    stage "blocked_training_$training"
    exit 32
  fi
  if ! kill -0 "$p0" 2>/dev/null || ! kill -0 "$p1" 2>/dev/null; then
    kill -TERM "$p0" "$p1" 2>/dev/null || true
    wait "$p0" || true; wait "$p1" || true
    stage generator_exited_before_training_complete
    exit 33
  fi
  sleep 30
done
kill -TERM "$p0" "$p1" 2>/dev/null || true
wait "$p0" || true; wait "$p1" || true
stage complete
