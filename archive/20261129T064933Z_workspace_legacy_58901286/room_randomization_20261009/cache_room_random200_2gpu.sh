#!/usr/bin/env bash
set -Eeuo pipefail

W=/mnt/workspace/users/dtc/3d-vla/vla-work
VIEW=${VIEW_OVERRIDE:-$W/training_views/g1_room_random200_20261010}
RUN=${RUN_OVERRIDE:-g1-spatial-room200-uniform-demand18-50k-20261010}
EXPECTED_EPISODES=${EXPECTED_EPISODES:-200}
EXPORT_STATUS_PATH=${EXPORT_STATUS_PATH:-$W/runs/g1-room-random200-prep-20261010/export_status}
ROOT=$W/runs/$RUN
REPO=$W/code_snapshots/Isaac-GR00T-spatial-g1_uniform_feedback_swr_20261008
BASE=g1-spatial-core06-six-task200-dense-queryfeedback-from40k-tail20k-lr1e5-cosine-minlr1e6-6gpu-20260929-gb264fix-nasfix
CP=$W/outputs/$BASE/$BASE/checkpoint-60000

test "$(hostname)" = nb-0vbevnvfe4-0
test -s "$CP/trainer_state.json"
mkdir -p "$ROOT" "$ROOT/feedback_requests" "$W/.locks"
exec 9>"$W/.locks/$RUN.cache.lock"
flock -n 9 || exit 73
exec >>"$ROOT/cache_controller.log" 2>&1
stage() { printf '%s %s\n' "$(date -Is)" "$1" | tee "$ROOT/generator_status"; }
trap 'rc=$?; if ((rc)); then stage "failed_rc_${rc}_line_${LINENO}"; fi' EXIT
printf '%s\n' "$$" >"$ROOT/cache_controller.pid"

stage waiting_for_validated_export
until test -s "$VIEW/datasets/READY"; do
  export_status=$(cat "$EXPORT_STATUS_PATH" 2>/dev/null || true)
  [[ "$export_status" != *failed* ]] || { stage "blocked_export_$export_status"; exit 31; }
  sleep 60
done
for task in 1 2 3 4 5 6; do
  test "$(jq -r .total_episodes "$VIEW/datasets/task${task}/meta/info.json")" -eq "$EXPECTED_EPISODES"
done

stage waiting_for_gpu1_admission
good=0
while ((good < 3)); do
  row=$(vmstat 1 2 | tail -1)
  cpu=$(awk '{print 100-$15}' <<<"$row")
  runnable=$(awk '{print $1}' <<<"$row")
  blocked=$(awk '{print $2}' <<<"$row")
  available=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)
  load=$(awk '{print int($1)}' /proc/loadavg)
  if ((cpu < 60 && runnable < 96 && blocked < 8 && available > 67108864 && load < 96)) &&
     test -z "$(nvidia-smi -i 1 --query-compute-apps=pid --format=csv,noheader,nounits)"; then
    good=$((good + 1))
  else good=0; fi
  ((good == 3)) || sleep 20
done

export CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export PYTHONPATH="$REPO" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export HF_HOME="$W/.cache/huggingface"
export GROOT_BACKBONE_INIT_CONFIG_MODEL="$W/models/huggingface/cosmos_config_only"
export GROOT_BACKBONE_PROCESSOR_MODEL="$W/models/huggingface/cosmos_config_only"
export G1_SPATIAL_FEEDBACK_PRODUCER_MAX_AGE=6500
paths=(); for task in 1 2 3 4 5 6; do paths+=(--dataset-path "$VIEW/datasets/task$task"); done
stage generating_requested_prefixes_gpu1
cd "$REPO"
"$W/.pixi/envs/groot/bin/python" -u examples/G1Spatial/build_predicted_previous_cache.py \
  --model-path "$CP" "${paths[@]}" --output "$ROOT/predicted_previous" \
  --watch-checkpoints "$W/outputs/$RUN/$RUN" --bootstrap-step-zero --rolling \
  --requests-path "$ROOT/feedback_requests" \
  --batch-size 64 --initial-batch-size 64 --refresh-episodes 64 --ramp-batch \
  >>"$ROOT/generator.log" 2>&1 & child=$!
printf '%s\n' "$child" >"$ROOT/generator.pid"
while :; do
  training=$(cat "$ROOT/status" 2>/dev/null || true)
  [[ "$training" == *' complete' ]] && break
  if [[ "$training" == *failed* || "$training" == *blocked* ]]; then
    kill -TERM "$child" 2>/dev/null || true
    wait "$child" || true
    stage "blocked_training_$training"
    exit 32
  fi
  if ! kill -0 "$child" 2>/dev/null; then
    wait "$child" || true
    stage generator_exited_before_training_complete
    exit 33
  fi
  sleep 30
done
kill -TERM "$child" 2>/dev/null || true
wait "$child" || true
stage complete
