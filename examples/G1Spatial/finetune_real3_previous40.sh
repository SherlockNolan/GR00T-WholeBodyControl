#!/usr/bin/env bash
# Current real3 previous40 adapter over the same verified native launch path.
set -Eeuo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
: "${WORK_ROOT:?Set workspace root containing models and environments}"
: "${TRAIN_DATASET:?Set exported dataset path (colon-separated for multiple tasks)}"
: "${TRAIN_BASE_MODEL:?Set ORIGINAL pretrained model path, or explicit resume checkpoint}"
: "${RUN_OVERRIDE:?Set a new experiment name}"
: "${CUDA_VISIBLE_DEVICES:?Select admitted GPUs before launch}"
W=$WORK_ROOT RUN=$RUN_OVERRIDE ROOT=$WORK_ROOT/runs/$RUN_OVERRIDE
selected_gpus=$CUDA_VISIBLE_DEVICES
IFS=, read -ra ids <<<"$selected_gpus"
export TRAIN_GPU_COUNT=${#ids[@]} TRAIN_VIDEO_KEYS=${TRAIN_VIDEO_KEYS:-ego_left,ego_right}
export TRAIN_FULL_MODEL_FINETUNE=0 TRAIN_PELVIS_ANCHOR_POSE=1
export TRAIN_RTC_ENABLED=0 TRAIN_RTC_PREDICTED_PREFIX=0 TRAIN_PREVIOUS_INJECTION=1
export TRAIN_MICRO_GLOBAL_BATCH_SIZE=132 TRAIN_GRADIENT_ACCUMULATION_STEPS=1
export TRAIN_STATE_NOISE_JSON='{"probability":0.8,"position_std_m":0.01,"rotation_std_rad":0.02,"wrist_std_rad":0.01,"finger_std_rad":0.02,"clip_std":3.0}'
mkdir -p "$ROOT"
source "$REPO/workspace_ops/realdeploy_rtc20_20261021/h200_profiles/training_env600.sh"
source "$REPO/workspace_ops/realdeploy_previous40_20261031/profile.env"
export SAVE_STEPS=5000 SAVE_TOTAL_LIMIT=3 GROOT_OPTIMIZER=adamw_torch_fused
export GROOT_RESUME_ACTION_HEAD_FROM_FULL=0
unset GROOT_RESUME_TAIL_ORIGIN_STEP GROOT_RESUME_TAIL_INITIAL_LR GROOT_RESUME_TAIL_MIN_LR
if [[ -n "${TRAIN_RESUME_STEP:-}" ]]; then
  export RESUME_FROM_CHECKPOINT=1 GROOT_RESUME_CHECKPOINT_PATH="$TRAIN_BASE_MODEL"
  export GROOT_EXPECTED_RESUME_STEP="$TRAIN_RESUME_STEP"
fi
cd "$REPO"
exec bash examples/G1Spatial/finetune_g1_spatial_receding_v2_temporal3_absolute_previous40.sh \
  --base-model-path "$TRAIN_BASE_MODEL" --dataset-path "$TRAIN_DATASET" \
  --output-dir "$WORK_ROOT/outputs" --experiment-name "$RUN"
