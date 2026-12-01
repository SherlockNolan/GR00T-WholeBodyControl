#!/usr/bin/env bash
set -Eeuo pipefail

W=/mnt/workspace/users/dtc/3d-vla/vla-work
VIEW=${VIEW_OVERRIDE:-$W/training_views/g1_room_random200_20261010}
RUN=${RUN_OVERRIDE:-g1-spatial-room200-uniform-demand18-50k-20261010}
EXPECTED_EPISODES=${EXPECTED_EPISODES:-200}
RESUME_STEP=${RESUME_STEP:-0}
EXPORT_STATUS_PATH=${EXPORT_STATUS_PATH:-$W/runs/g1-room-random200-prep-20261010/export_status}
ROOT=$W/runs/$RUN
OUT=$W/outputs/$RUN
REPO=$W/code_snapshots/Isaac-GR00T-spatial-g1_uniform_feedback_swr_20261008
DATA=$VIEW/datasets

test "$(hostname)" = nb-8fvwwk5cke-0
test -s "$REPO/gr00t/data/demand_previous.py"
mkdir -p "$ROOT" "$W/.locks"
exec 9>"$W/.locks/$RUN.train.lock"
flock -n 9 || exit 73
exec >>"$ROOT/train_controller.log" 2>&1
stage() { printf '%s %s\n' "$(date -Is)" "$1" | tee "$ROOT/status"; }
trap 'rc=$?; if ((rc)); then stage "failed_rc_${rc}_line_${LINENO}"; fi' EXIT
printf '%s\n' "$$" >"$ROOT/queue.pid"

stage waiting_for_validated_export
until test -s "$DATA/READY"; do
  export_status=$(cat "$EXPORT_STATUS_PATH" 2>/dev/null || true)
  [[ "$export_status" != *failed* ]] || { stage "blocked_export_$export_status"; exit 31; }
  sleep 60
done
for task in 1 2 3 4 5 6; do
  test "$(jq -r .total_episodes "$DATA/task$task/meta/info.json")" -eq "$EXPECTED_EPISODES"
done

stage waiting_for_cache_manifest
until test -s "$ROOT/predicted_previous/manifest.json"; do
  generator_status=$(cat "$ROOT/generator_status" 2>/dev/null || true)
  [[ "$generator_status" != *failed* && "$generator_status" != *blocked* ]] || {
    stage "blocked_generator_$generator_status"; exit 32;
  }
  sleep 30
done
"$W/.pixi/envs/groot/bin/python" - "$ROOT/predicted_previous/manifest.json" <<'PY'
import json,sys
manifest=json.load(open(sys.argv[1]))
assert manifest['schema']=='g1_predicted_previous_v2'
assert len(manifest['datasets'])==6
assert manifest['feedback_policy']['mode']=='upcoming_shards'
PY

# Do not start a resumed run with an empty cache.  Resumed runs still require
# entries generated within the same strict freshness window.
"$W/.pixi/envs/groot/bin/python" - "$ROOT/predicted_previous/manifest.json" "$EXPECTED_EPISODES" "$RESUME_STEP" <<'PY'
import json,sys
m=json.load(open(sys.argv[1])); per_task=int(sys.argv[2]); step=int(sys.argv[3])
entries=[e for d in m['datasets'].values() for e in d['entries'].values()]
minimum=int(6*per_task*0.30) if step else 0
usable=sum(int(e['checkpoint_step'])<=step<=int(e['checkpoint_step'])+6500 for e in entries)
if usable < minimum:
    raise SystemExit(f'previous cache preflight failed: usable={usable}, required={minimum}, step={step}')
print(f'previous cache preflight: usable={usable}, required={minimum}, step={step}')
PY

stage waiting_for_four_idle_gpus
good=0
while ((good < 3)); do
  row=$(vmstat 1 2 | tail -1)
  cpu=$(awk '{print 100-$15}' <<<"$row")
  runnable=$(awk '{print $1}' <<<"$row")
  blocked=$(awk '{print $2}' <<<"$row")
  available=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)
  load=$(awk '{print int($1)}' /proc/loadavg)
  if ((cpu < 60 && runnable < 96 && blocked < 8 && available > 67108864 && load < 96)); then
    free=1
    for gpu in 0 1 2 3; do
      test -z "$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader,nounits)" || free=0
    done
    ((free)) && good=$((good + 1)) || good=0
  else good=0; fi
  ((good == 3)) || sleep 20
done
if (( RESUME_STEP > 0 )); then
  CP="$OUT/$RUN/checkpoint-$RESUME_STEP"
  test "$(jq -r .global_step "$CP/trainer_state.json")" -eq "$RESUME_STEP"
  for required in config.json optimizer.pt scheduler.pt trainer_state.json rng_state_0.pth rng_state_1.pth rng_state_2.pth rng_state_3.pth; do
    test -s "$CP/$required"
  done
else
  test ! -e "$OUT"
  mkdir -p "$OUT"
fi

export CUDA_VISIBLE_DEVICES=0,1,2,3 NUM_GPUS=4 USE_DDP=1 MASTER_PORT=29987
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
export PYTHONNOUSERSITE=1 NO_ALBUMENTATIONS_UPDATE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export HF_HOME="$W/.cache/huggingface" TORCH_HOME="$W/.cache/torch"
export GROOT_BACKBONE_INIT_CONFIG_MODEL="$W/models/huggingface/cosmos_config_only"
export GROOT_BACKBONE_PROCESSOR_MODEL="$W/models/huggingface/cosmos_config_only"
export GROOT_DISABLE_UNUSED_DEEPSPEED=1 GROOT_DDP_FIND_UNUSED_PARAMETERS=1 PYTHONPATH="$REPO"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PATH="$W/.pixi/envs/groot/bin:$PATH"
export GLOBAL_BATCH_SIZE=132 GRADIENT_ACCUMULATION_STEPS=1 MAX_STEPS=50000
export SAVE_STEPS=5000 SAVE_TOTAL_LIMIT=5 LOGGING_STEPS=10 GROOT_ENFORCE_CONFIGURED_BATCH=1
export LEARNING_RATE=2e-5 LR_SCHEDULER_TYPE=cosine
unset LR_SCHEDULER_MIN_LR
export WARMUP_RATIO=0.02 WEIGHT_DECAY=7e-5 DATALOADER_NUM_WORKERS=8
export SHARD_SIZE=1024 NUM_SHARDS_PER_EPOCH=100000 EPISODE_SAMPLING_RATE=1.0
export RUN_STATS=0 USE_WANDB=1 TUNE_VISUAL=0 TUNE_LLM=0 G1_ACTION_HEAD_ONLY=1
export GROOT_RANK_STARTUP_STAGGER_SECONDS=25 GROOT_MODEL_INITIALIZATION_LOCK="$ROOT/model_initialization.lock"
export G1_SPATIAL_ADAPTIVE_IMPORTANCE_SAMPLING=0 G1_SPATIAL_GRASP_PAIR_REPEAT=1
unset G1_SPATIAL_IMPORTANCE_STATE_PATH G1_SPATIAL_IMPORTANCE_GRANULARITY
export G1_SPATIAL_PREDICTED_PREVIOUS_CACHE="$ROOT/predicted_previous"
export G1_SPATIAL_FEEDBACK_REQUESTS="$ROOT/feedback_requests"
export G1_SPATIAL_FEEDBACK_STEP_PATH="$ROOT/feedback_step.json"
export G1_SPATIAL_FEEDBACK_FRACTION=0.18 G1_SPATIAL_FEEDBACK_PREFETCH_MARGIN=0.10
export G1_SPATIAL_FEEDBACK_LOOKAHEAD_STEPS=500
# Every training mode uses only fresh previous; continuation does not extend this bound.
export G1_SPATIAL_FEEDBACK_MAX_AGE=6500 G1_SPATIAL_FEEDBACK_PRODUCER_MAX_AGE=6500
export G1_SPATIAL_PREDICTED_PREVIOUS_RAMP_START_STEP=0
export G1_SPATIAL_PREDICTED_PREVIOUS_RAMP_STEPS=5000 G1_SPATIAL_PREDICTED_PREVIOUS_PROBABILITY=0
export G1_SPATIAL_PREVIOUS_POSITION_NOISE_STD_M=0.03 G1_SPATIAL_PREVIOUS_POSITION_NOISE_CLIP_M=0.09
export G1_SPATIAL_PREVIOUS_ROTATION_NOISE_STD_RAD=0.075 G1_SPATIAL_PREVIOUS_ROTATION_NOISE_CLIP_RAD=0.225
export G1_SPATIAL_PREVIOUS_WRIST_NOISE_STD_RAD=0.03 G1_SPATIAL_PREVIOUS_WRIST_NOISE_CLIP_RAD=0.09
export G1_SPATIAL_PREVIOUS_HAND_JOINT_NOISE_STD_RAD=0.045 G1_SPATIAL_PREVIOUS_HAND_JOINT_NOISE_CLIP_RAD=0.15
export WANDB_MODE=offline WANDB_PROJECT=g1-vla-six-task-absolute-spatial
export WANDB_NAME="$RUN" WANDB_RUN_ID="$RUN" WANDB_RESUME=allow WANDB_SILENT=true
unset G1_SPATIAL_MOE G1_SPATIAL_MOE_ENABLED
if (( RESUME_STEP > 0 )); then
  export RESUME_FROM_CHECKPOINT=1 GROOT_RESUME_CHECKPOINT_PATH="$CP" GROOT_EXPECTED_RESUME_STEP="$RESUME_STEP"
  train_log="$ROOT/train_resume_${RESUME_STEP}.log"
  base_model="$CP"
else
  unset RESUME_FROM_CHECKPOINT GROOT_RESUME_CHECKPOINT_PATH GROOT_EXPECTED_RESUME_STEP
  train_log="$ROOT/train.log"
  base_model="$W/models/huggingface/nvidia__GR00T-N1.7-3B"
fi

paths=(); for task in 1 2 3 4 5 6; do paths+=("$DATA/task$task"); done
dataset_path=$(IFS=:; printf '%s' "${paths[*]}")
printf '%s\n' "$$" >"$ROOT/train.pid"
stage "launching_from_step_${RESUME_STEP}_on_gpus_0_1_2_3"
bash "$W/experiments/room_randomization_20261009/guard_previous_injection_4gpu.sh" "$RUN" "$train_log" "$RESUME_STEP" &
guard_pid=$!
cd "$REPO"
bash examples/G1Spatial/finetune_g1_spatial_receding_v2_temporal3_absolute_previous40.sh \
  --base-model-path "$base_model" \
  --dataset-path "$dataset_path" --output-dir "$OUT" --experiment-name "$RUN" \
  >>"$train_log" 2>&1
stage complete
