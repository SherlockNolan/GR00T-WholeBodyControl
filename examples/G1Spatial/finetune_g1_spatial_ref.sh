#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_root"

BASE_MODEL_PATH="${BASE_MODEL_PATH:-nvidia/GR00T-N1.7-3B}"
DATASET_PATH="${DATASET_PATH:-}"
OUTPUT_DIR="${OUTPUT_DIR:-}"
MODALITY_CONFIG_PATH="${MODALITY_CONFIG_PATH:-examples/G1Spatial/g1_spatial_config.py}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-g1-spatial-ref-rollout}"
RUN_STATS="${RUN_STATS:-1}"
USE_WANDB="${USE_WANDB:-0}"
SKIP_WEIGHT_LOADING="${SKIP_WEIGHT_LOADING:-0}"
TUNE_VISUAL="${TUNE_VISUAL:-0}"
TUNE_LLM="${TUNE_LLM:-0}"

usage() {
    cat <<'EOF'
Usage: bash examples/G1Spatial/finetune_g1_spatial_ref.sh \
  --dataset-path <groot_lerobot_dataset> \
  --output-dir <output_dir> \
  [--base-model-path nvidia/GR00T-N1.7-3B] \
  [--experiment-name g1-spatial-ref-rollout] \
  [--modality-config-path examples/G1Spatial/g1_spatial_config.py]

Useful env:
  NUM_GPUS=1 MAX_STEPS=10000 GLOBAL_BATCH_SIZE=32 RUN_STATS=1 USE_WANDB=0
  SKIP_WEIGHT_LOADING=0 TUNE_VISUAL=0 TUNE_LLM=0
  G1_SPATIAL_DRY_RUN=1
EOF
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        --base-model-path)
            BASE_MODEL_PATH="$2"
            shift 2
            ;;
        --dataset-path)
            DATASET_PATH="$2"
            shift 2
            ;;
        --output-dir)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        --experiment-name)
            EXPERIMENT_NAME="$2"
            shift 2
            ;;
        --modality-config-path)
            MODALITY_CONFIG_PATH="$2"
            shift 2
            ;;
        --help|-h)
            usage
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            usage >&2
            exit 1
            ;;
    esac
done

if [ -z "$DATASET_PATH" ] || [ -z "$OUTPUT_DIR" ]; then
    usage >&2
    exit 1
fi

export G1_SPATIAL_REF_HEAD="${G1_SPATIAL_REF_HEAD:-1}"
export G1_SPATIAL_MAX_STATE_DIM="${G1_SPATIAL_MAX_STATE_DIM:-132}"
export G1_SPATIAL_MAX_ACTION_DIM="${G1_SPATIAL_MAX_ACTION_DIM:-62}"
export G1_SPATIAL_ACTION_HORIZON="${G1_SPATIAL_ACTION_HORIZON:-15}"
export G1_SPATIAL_STATE_DELTA_INDICES="${G1_SPATIAL_STATE_DELTA_INDICES:--4,-3,-2,-1,0}"
export G1_SPATIAL_STATE_HISTORY_LENGTH="${G1_SPATIAL_STATE_HISTORY_LENGTH:-5}"
export G1_SPATIAL_ALLOW_HISTORY_PADDING="${G1_SPATIAL_ALLOW_HISTORY_PADDING:-1}"
export G1_SPATIAL_CONDITION_DIM="${G1_SPATIAL_CONDITION_DIM:-79}"
export G1_SPATIAL_CONDITION_SLICE="${G1_SPATIAL_CONDITION_SLICE:-0:79}"
export G1_SPATIAL_ZERO_INIT_CONDITIONER="${G1_SPATIAL_ZERO_INIT_CONDITIONER:-0}"
export G1_SPATIAL_USE_RELATIVE_ACTION="${G1_SPATIAL_USE_RELATIVE_ACTION:-0}"
export G1_SPATIAL_ACTION_GROUPS_JSON="${G1_SPATIAL_ACTION_GROUPS_JSON:-{\"future_heading_xy_world_z_key_pos\":18,\"future_heading_key_rot\":24,\"extra_control_target\":20}}"
export G1_SPATIAL_ACTION_LOSS_WEIGHTS_JSON="${G1_SPATIAL_ACTION_LOSS_WEIGHTS_JSON:-{\"future_heading_xy_world_z_key_pos\":1.0,\"future_heading_key_rot\":0.5,\"extra_control_target\":1.0}}"
export G1_SPATIAL_REQUIRE_FULL_HORIZON_SUPERVISION="${G1_SPATIAL_REQUIRE_FULL_HORIZON_SUPERVISION:-1}"
export G1_SPATIAL_FLOW_LOSS_WEIGHT="${G1_SPATIAL_FLOW_LOSS_WEIGHT:-0.0}"
export G1_SPATIAL_QUAT_GROUP="${G1_SPATIAL_QUAT_GROUP:-future_heading_key_rot}"
export G1_SPATIAL_STATE_ROTATION_START="${G1_SPATIAL_STATE_ROTATION_START:-47}"
export G1_SPATIAL_STATE_ROTATION_END="${G1_SPATIAL_STATE_ROTATION_END:-71}"
export G1_SPATIAL_STATE_GRIPPER_START="${G1_SPATIAL_STATE_GRIPPER_START:-77}"
export G1_SPATIAL_STATE_GRIPPER_END="${G1_SPATIAL_STATE_GRIPPER_END:-79}"
export G1_SPATIAL_ROTATION_BASE_NOISE_STD_RAD="${G1_SPATIAL_ROTATION_BASE_NOISE_STD_RAD:-0.5}"
export G1_SPATIAL_QUAT_WIDTH="${G1_SPATIAL_QUAT_WIDTH:-4}"
export G1_SPATIAL_PROJECT_QUAT_ACTIONS="${G1_SPATIAL_PROJECT_QUAT_ACTIONS:-1}"
export G1_SPATIAL_PHYSICS_LOSS_WEIGHT="${G1_SPATIAL_PHYSICS_LOSS_WEIGHT:-0.05}"
export G1_SPATIAL_QUAT_UNIT_LOSS_WEIGHT="${G1_SPATIAL_QUAT_UNIT_LOSS_WEIGHT:-0.0}"
export G1_SPATIAL_QUAT_SMOOTH_LOSS_WEIGHT="${G1_SPATIAL_QUAT_SMOOTH_LOSS_WEIGHT:-0.0}"
export G1_SPATIAL_TEMPORAL_ACCEL_LOSS_WEIGHT="${G1_SPATIAL_TEMPORAL_ACCEL_LOSS_WEIGHT:-0.01}"
export G1_SPATIAL_KEYPOINT_POSITION_LOSS_WEIGHT="${G1_SPATIAL_KEYPOINT_POSITION_LOSS_WEIGHT:-8.5}"
export G1_SPATIAL_KEYPOINT_PAIR_LOSS_WEIGHT="${G1_SPATIAL_KEYPOINT_PAIR_LOSS_WEIGHT:-0.25}"
export G1_SPATIAL_ROTATION_FLOW_LOSS_WEIGHT="${G1_SPATIAL_ROTATION_FLOW_LOSS_WEIGHT:-1.0}"
export G1_SPATIAL_ROTATION_GEODESIC_LOSS_WEIGHT="${G1_SPATIAL_ROTATION_GEODESIC_LOSS_WEIGHT:-0.10}"
export G1_SPATIAL_ROTATION_RELATIVE_LOSS_WEIGHT="${G1_SPATIAL_ROTATION_RELATIVE_LOSS_WEIGHT:-0.05}"
export G1_SPATIAL_ROTATION_QUAT_NORM_LOSS_WEIGHT="${G1_SPATIAL_ROTATION_QUAT_NORM_LOSS_WEIGHT:-0.0}"
export G1_SPATIAL_EXTRA_CONTROL_LOSS_WEIGHT="${G1_SPATIAL_EXTRA_CONTROL_LOSS_WEIGHT:-1.0}"
export G1_SPATIAL_EXTRA_CONTROL_WRIST_DIM="${G1_SPATIAL_EXTRA_CONTROL_WRIST_DIM:-6}"
export G1_SPATIAL_EXTRA_CONTROL_WRIST_LOSS_WEIGHT="${G1_SPATIAL_EXTRA_CONTROL_WRIST_LOSS_WEIGHT:-1.0}"
export G1_SPATIAL_HAND_JOINT_LOSS_WEIGHT="${G1_SPATIAL_HAND_JOINT_LOSS_WEIGHT:-1.0}"
export G1_SPATIAL_ASYNC_CONSISTENCY_ENABLED="${G1_SPATIAL_ASYNC_CONSISTENCY_ENABLED:-1}"
export G1_SPATIAL_REFERENCE_STEP_S="${G1_SPATIAL_REFERENCE_STEP_S:-0.1}"
# These are robust-loss scales, not the 3 cm / 5 degree open-loop acceptance
# limits.  They follow the p95 overlap stability of same-stage collection
# chunks; causal stage boundaries are excluded by the dataset validity bit.
export G1_SPATIAL_CONSISTENCY_POSITION_TOLERANCE_M="${G1_SPATIAL_CONSISTENCY_POSITION_TOLERANCE_M:-0.01}"
export G1_SPATIAL_CONSISTENCY_ROTATION_TOLERANCE_DEG="${G1_SPATIAL_CONSISTENCY_ROTATION_TOLERANCE_DEG:-2.0}"
export G1_SPATIAL_CONSISTENCY_WRIST_TOLERANCE_RAD="${G1_SPATIAL_CONSISTENCY_WRIST_TOLERANCE_RAD:-0.03}"
export G1_SPATIAL_CONSISTENCY_HAND_JOINT_TOLERANCE_RAD="${G1_SPATIAL_CONSISTENCY_HAND_JOINT_TOLERANCE_RAD:-0.10}"
export G1_SPATIAL_CONSISTENCY_DECAY_S="${G1_SPATIAL_CONSISTENCY_DECAY_S:-0.5}"
export G1_SPATIAL_CONSISTENCY_POSITION_LOSS_WEIGHT="${G1_SPATIAL_CONSISTENCY_POSITION_LOSS_WEIGHT:-0.05}"
export G1_SPATIAL_CONSISTENCY_ROTATION_LOSS_WEIGHT="${G1_SPATIAL_CONSISTENCY_ROTATION_LOSS_WEIGHT:-0.05}"
export G1_SPATIAL_CONSISTENCY_WRIST_LOSS_WEIGHT="${G1_SPATIAL_CONSISTENCY_WRIST_LOSS_WEIGHT:-0.05}"
export G1_SPATIAL_CONSISTENCY_HAND_JOINT_LOSS_WEIGHT="${G1_SPATIAL_CONSISTENCY_HAND_JOINT_LOSS_WEIGHT:-0.02}"
export G1_SPATIAL_CONSISTENCY_WARMUP_STEPS="${G1_SPATIAL_CONSISTENCY_WARMUP_STEPS:-0}"
export G1_SPATIAL_CONSISTENCY_RAMP_STEPS="${G1_SPATIAL_CONSISTENCY_RAMP_STEPS:-0}"
export G1_SPATIAL_CONSISTENCY_MAX_PRIMARY_FRACTION="${G1_SPATIAL_CONSISTENCY_MAX_PRIMARY_FRACTION:-0.0}"
export G1_SPATIAL_LOG_UNOPTIMIZED_FLOW_DIAGNOSTICS="${G1_SPATIAL_LOG_UNOPTIMIZED_FLOW_DIAGNOSTICS:-0}"

STATS_CMD=(
    python -m gr00t.data.stats
    --dataset-path "$DATASET_PATH"
    --embodiment-tag NEW_EMBODIMENT
    --modality-config-path "$MODALITY_CONFIG_PATH"
)

FINETUNE_CMD=(
    bash examples/finetune.sh
    --base-model-path "$BASE_MODEL_PATH"
    --dataset-path "$DATASET_PATH"
    --embodiment-tag NEW_EMBODIMENT
    --output-dir "$OUTPUT_DIR"
    --experiment-name "$EXPERIMENT_NAME"
    --modality-config-path "$MODALITY_CONFIG_PATH"
)

EXTRA_FINETUNE_ARGS=()
if [ "$SKIP_WEIGHT_LOADING" = "1" ]; then
    EXTRA_FINETUNE_ARGS+=(--skip-weight-loading)
fi
if [ "$TUNE_VISUAL" = "1" ]; then
    EXTRA_FINETUNE_ARGS+=(--tune-visual)
fi
if [ "$TUNE_LLM" = "1" ]; then
    EXTRA_FINETUNE_ARGS+=(--tune-llm)
fi
if [ "${#EXTRA_FINETUNE_ARGS[@]}" -gt 0 ]; then
    FINETUNE_CMD+=(-- "${EXTRA_FINETUNE_ARGS[@]}")
fi

echo "[g1-spatial] dataset: $DATASET_PATH"
echo "[g1-spatial] output: $OUTPUT_DIR"
echo "[g1-spatial] max_state_dim/action_dim/horizon: ${G1_SPATIAL_MAX_STATE_DIM}/${G1_SPATIAL_MAX_ACTION_DIM}/${G1_SPATIAL_ACTION_HORIZON}"
echo "[g1-spatial] state history: delta_indices=${G1_SPATIAL_STATE_DELTA_INDICES}, length=${G1_SPATIAL_STATE_HISTORY_LENGTH}, padding=${G1_SPATIAL_ALLOW_HISTORY_PADDING}"
echo "[g1-spatial] condition slice: ${G1_SPATIAL_CONDITION_SLICE}"
echo "[g1-spatial] losses: flow_weight=${G1_SPATIAL_FLOW_LOSS_WEIGHT}, keypoint_position_weight=${G1_SPATIAL_KEYPOINT_POSITION_LOSS_WEIGHT}, pair_weight=${G1_SPATIAL_KEYPOINT_PAIR_LOSS_WEIGHT}, rotation_weight=${G1_SPATIAL_ROTATION_GEODESIC_LOSS_WEIGHT}, physics_weight=${G1_SPATIAL_PHYSICS_LOSS_WEIGHT}, async_consistency=${G1_SPATIAL_ASYNC_CONSISTENCY_ENABLED}, consistency_position_weight=${G1_SPATIAL_CONSISTENCY_POSITION_LOSS_WEIGHT}, consistency_rotation_weight=${G1_SPATIAL_CONSISTENCY_ROTATION_LOSS_WEIGHT}, consistency_wrist_weight=${G1_SPATIAL_CONSISTENCY_WRIST_LOSS_WEIGHT}, consistency_hand_joint_weight=${G1_SPATIAL_CONSISTENCY_HAND_JOINT_LOSS_WEIGHT}"
echo "[g1-spatial] consistency robust scales (same-stage p95): position_m=${G1_SPATIAL_CONSISTENCY_POSITION_TOLERANCE_M}, rotation_deg=${G1_SPATIAL_CONSISTENCY_ROTATION_TOLERANCE_DEG}, wrist_rad=${G1_SPATIAL_CONSISTENCY_WRIST_TOLERANCE_RAD}, hand_joint_rad=${G1_SPATIAL_CONSISTENCY_HAND_JOINT_TOLERANCE_RAD}; open-loop acceptance remains 0.03m/5deg"
echo "[g1-spatial] consistency schedule: warmup_steps=${G1_SPATIAL_CONSISTENCY_WARMUP_STEPS}, ramp_steps=${G1_SPATIAL_CONSISTENCY_RAMP_STEPS}, max_primary_fraction=${G1_SPATIAL_CONSISTENCY_MAX_PRIMARY_FRACTION}"
echo "[g1-spatial] skip checkpoint action-head weight loading: ${SKIP_WEIGHT_LOADING}"
echo "[g1-spatial] tune visual/llm: ${TUNE_VISUAL}/${TUNE_LLM}"

if [ "${G1_SPATIAL_DRY_RUN:-0}" = "1" ]; then
    printf '[g1-spatial] stats command:'
    printf ' %q' "${STATS_CMD[@]}"
    printf '\n[g1-spatial] finetune command:'
    printf ' %q' "${FINETUNE_CMD[@]}"
    printf '\n'
    exit 0
fi

if [ "$RUN_STATS" = "1" ]; then
    "${STATS_CMD[@]}"
fi

USE_WANDB="$USE_WANDB" "${FINETUNE_CMD[@]}"
