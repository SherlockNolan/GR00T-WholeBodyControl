#!/usr/bin/env bash
set -Eeuo pipefail

work=/mnt/workspace/users/dtc/3d-vla/vla-work
base=g1-spatial-room2000-uniform-demand18-50k-20261010
tail=${RUN_OVERRIDE:-g1-spatial-room2000-uniform-demand12-tail15k-20261011-r6-batch132}
resume_step=${RESUME_STEP:-50000}
source_run=${SOURCE_RUN:-$base}
root=$work/runs/$tail
cache=$root/predicted_previous
data=$work/training_views/g1_room_random2000_20261010/datasets
repo=$work/code_snapshots/Isaac-GR00T-spatial-g1_uniform_feedback_swr_20261008
checkpoint=$work/outputs/$source_run/$source_run/checkpoint-$resume_step
watch=$work/outputs/$tail/$tail
mkdir -p "$watch"
# The bootstrap source is immutable; only this run publishes newer checkpoints.
test "$watch" = "$work/outputs/$tail/$tail"

test "$(hostname)" = nb-0vbevnvfe4-0
test "$(jq -r .global_step "$checkpoint/trainer_state.json")" -eq "$resume_step"
test -s "$cache/lane0/manifest.json"
test -s "$cache/lane1/manifest.json"
mkdir -p "$root/feedback_requests" "$work/.locks"
exec 9>"$work/.locks/$tail.cache.lock"
flock -n 9 || exit 73
exec >"$root/cache_controller.log" 2>&1
stage() { printf '%s %s\n' "$(date -Is)" "$1" | tee "$root/generator_status"; }
trap 'rc=$?; if ((rc)); then stage "failed rc=$rc line=$LINENO"; fi' EXIT
printf '%s\n' "$$" >"$root/cache_controller.pid"

stage waiting_for_two_idle_gpus
good=0
while (( good < 3 )); do
  row=$(vmstat 1 2 | tail -1)
  cpu=$(awk '{print 100-$15}' <<<"$row")
  runnable=$(awk '{print $1}' <<<"$row")
  blocked=$(awk '{print $2}' <<<"$row")
  load=$(awk '{print int($1)}' /proc/loadavg)
  available=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)
  if (( cpu < 60 && runnable < 96 && blocked < 8 && load < 192 && available > 67108864 )) &&
     test -z "$(nvidia-smi -i 0,1 --query-compute-apps=pid --format=csv,noheader,nounits)"; then
    good=$((good+1))
  else
    good=0
  fi
  (( good == 3 )) || sleep 20
done

export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export PYTHONPATH=$repo HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export HF_HOME=$work/.cache/huggingface
export GROOT_BACKBONE_INIT_CONFIG_MODEL=$work/models/huggingface/cosmos_config_only
export GROOT_BACKBONE_PROCESSOR_MODEL=$work/models/huggingface/cosmos_config_only
export G1_SPATIAL_FEEDBACK_PRODUCER_MAX_AGE=6500
# Refresh requested prefixes before expiration; consumer age bound is unchanged.
export G1_SPATIAL_FEEDBACK_REFRESH_AHEAD_STEPS=1000
# Each lane remains demand-only; separate manifests avoid concurrent writes
# while doubling the proven two-card producer throughput.
export G1_SPATIAL_FEEDBACK_QUERY_BUDGET=12000
stage refreshing_requested_prefixes_gpu0_gpu1_warm_cache
cd "$repo"
lane() {
  local name=$1 gpu=$2; shift 2
  local paths=() task
  for task in "$@"; do paths+=(--dataset-path "$data/task$task"); done
  CUDA_VISIBLE_DEVICES="$gpu" "$work/.pixi/envs/groot/bin/python" -u \
    examples/G1Spatial/build_predicted_previous_cache.py \
    --model-path "$checkpoint" "${paths[@]}" \
    --output "$root/predicted_previous/$name" \
    --watch-checkpoints "$watch" --rolling \
    --requests-path "$root/feedback_requests" --ignore-other-datasets \
    --batch-size 128 --initial-batch-size 64 --refresh-episodes 128 --ramp-batch \
    >"$root/generator_$name.log" 2>&1
}
lane lane0 0 1 3 5 & p0=$!
healthy=0
while (( healthy < 3 )); do
  row=$(vmstat 1 2 | tail -1)
  cpu=$(awk '{print 100-$15}' <<<"$row")
  runnable=$(awk '{print $1}' <<<"$row")
  blocked=$(awk '{print $2}' <<<"$row")
  load=$(awk '{print int($1)}' /proc/loadavg)
  if (( cpu < 60 && runnable < 96 && blocked < 8 && load < 192 )) &&
     test -z "$(nvidia-smi -i 1 --query-compute-apps=pid --format=csv,noheader,nounits)"; then
    healthy=$((healthy+1))
  else healthy=0; fi
  (( healthy == 3 )) || sleep 10
done
lane lane1 1 2 4 6 & p1=$!
printf '%s %s\n' "$p0" "$p1" >"$root/generator.pid"
while :; do
  training=$(cat "$root/status" 2>/dev/null || true)
  [[ "$training" == *' complete' ]] && break
  if [[ "$training" == *' failed '* || "$training" == *' blocked_'* ]]; then
    kill -TERM "$p0" "$p1" 2>/dev/null || true
    wait "$p0" || true
    wait "$p1" || true
    stage "blocked_training_$training"
    exit 32
  fi
  if ! kill -0 "$p0" 2>/dev/null || ! kill -0 "$p1" 2>/dev/null; then
    # A failed lane must not leave the controller blocked in wait on the
    # surviving lane; drain only this run's two exact children.
    kill -TERM "$p0" "$p1" 2>/dev/null || true
    wait "$p0" || true
    wait "$p1" || true
    stage generator_exited_before_training_complete
    exit 33
  fi
  sleep 30
done
kill -TERM "$p0" "$p1" 2>/dev/null || true
wait "$p0" || true
wait "$p1" || true
stage complete
