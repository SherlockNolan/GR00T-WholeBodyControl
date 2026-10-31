#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_root"

BASE_MODEL_PATH="${BASE_MODEL_PATH:-nvidia/GR00T-N1.7-3B}"
DATASET_PATH="${DATASET_PATH:-}"
OUTPUT_DIR="${OUTPUT_DIR:-}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-g1-spatial-receding-v2}"
RUN_STATS="${RUN_STATS:-0}"
USE_WANDB="${USE_WANDB:-0}"
SKIP_WEIGHT_LOADING="${SKIP_WEIGHT_LOADING:-0}"
TUNE_VISUAL="${TUNE_VISUAL:-0}"
TUNE_LLM="${TUNE_LLM:-0}"
RESUME_FROM_CHECKPOINT="${RESUME_FROM_CHECKPOINT:-0}"

usage() {
    cat <<'EOF'
Usage: bash examples/G1Spatial/finetune_g1_spatial_receding_v2.sh \
  --dataset-path <g1_spatial_receding_v2_dataset> \
  --output-dir <output_dir> \
  [--base-model-path nvidia/GR00T-N1.7-3B] \
  [--experiment-name g1-spatial-receding-v2]

The dataset must carry the g1_groot_spatial_receding_horizon_v2_hand_joints manifest.
This launcher never loads the fixed-window 15x62 Spatial v1 modality/head.

Useful env:
  NUM_GPUS=1 GLOBAL_BATCH_SIZE=32 MAX_STEPS=30000 LEARNING_RATE=4e-5
  G1_SPATIAL_V2_OVERLAP_ENABLED=0   # low-weight baseline first
  G1_SPATIAL_DRY_RUN=1

The v2 exporter already writes per-horizon masked action stats. RUN_STATS=1
only revalidates them; generic gr00t.data.stats must not overwrite padded-tail
aware statistics.
EOF
}

while [ "$#" -gt 0 ]; do
    case "$1" in
        --base-model-path) BASE_MODEL_PATH="$2"; shift 2 ;;
        --dataset-path) DATASET_PATH="$2"; shift 2 ;;
        --output-dir) OUTPUT_DIR="$2"; shift 2 ;;
        --experiment-name) EXPERIMENT_NAME="$2"; shift 2 ;;
        --help|-h) usage; exit 0 ;;
        *) echo "Unknown argument: $1" >&2; usage >&2; exit 1 ;;
    esac
done

if [ -z "$DATASET_PATH" ] || [ -z "$OUTPUT_DIR" ]; then
    usage >&2
    exit 1
fi

IFS=: read -r -a G1_SPATIAL_DATASET_PATHS <<<"$DATASET_PATH"
for dataset_path in "${G1_SPATIAL_DATASET_PATHS[@]}"; do
    if [ -z "$dataset_path" ]; then
        continue
    fi
    python examples/G1Spatial/validate_g1_spatial_receding_v2_dataset.py \
        --dataset-path "$dataset_path" \
        --base-model-path "$BASE_MODEL_PATH" >/dev/null
done

# New ABI selector. The generic Spatial switch is enabled inside
# launch_finetune.py only after these exact 60/62/79 assertions pass.
export G1_SPATIAL_RECEDING_V2_HEAD=1
export G1_SPATIAL_V2_TRACKER_WINDOW_HORIZON="${G1_SPATIAL_V2_TRACKER_WINDOW_HORIZON:-10}"
case "$G1_SPATIAL_V2_TRACKER_WINDOW_HORIZON" in
    10) expected_action_horizon=60 ;;
    20) expected_action_horizon=70 ;;
    30) expected_action_horizon=80 ;;
    *) echo "Unsupported G1_SPATIAL_V2_TRACKER_WINDOW_HORIZON=$G1_SPATIAL_V2_TRACKER_WINDOW_HORIZON" >&2; exit 2 ;;
esac
export G1_SPATIAL_MAX_STATE_DIM="${G1_SPATIAL_MAX_STATE_DIM:-80}"
export G1_SPATIAL_MAX_ACTION_DIM=62
export G1_SPATIAL_ACTION_HORIZON="${G1_SPATIAL_ACTION_HORIZON:-$expected_action_horizon}"
if [ "$G1_SPATIAL_ACTION_HORIZON" -ne "$expected_action_horizon" ]; then
    echo "Tracker/action ABI mismatch: tracker=$G1_SPATIAL_V2_TRACKER_WINDOW_HORIZON requires action horizon $expected_action_horizon" >&2
    exit 2
fi
export G1_SPATIAL_STATE_DELTA_INDICES="${G1_SPATIAL_STATE_DELTA_INDICES:--4,-3,-2,-1,0}"
export G1_SPATIAL_STATE_HISTORY_LENGTH="${G1_SPATIAL_STATE_HISTORY_LENGTH:-5}"
export G1_SPATIAL_ALLOW_HISTORY_PADDING=1
export G1_SPATIAL_CONDITION_DIM="${G1_SPATIAL_CONDITION_DIM:-79}"
export G1_SPATIAL_CONDITION_SLICE="${G1_SPATIAL_CONDITION_SLICE:-0:79}"
export G1_SPATIAL_ZERO_INIT_CONDITIONER="${G1_SPATIAL_ZERO_INIT_CONDITIONER:-0}"
export G1_SPATIAL_USE_RELATIVE_ACTION=0
export G1_SPATIAL_ACTION_GROUPS_JSON='{"future_heading_xy_world_z_key_pos":18,"future_heading_key_rot":24,"extra_control_target":20}'
export G1_SPATIAL_ACTION_LOSS_WEIGHTS_JSON='{"future_heading_xy_world_z_key_pos":1.0,"future_heading_key_rot":0.5,"extra_control_target":1.0}'
export G1_SPATIAL_GRASP_PAIR_REPEAT="${G1_SPATIAL_GRASP_PAIR_REPEAT:-3}"
export G1_SPATIAL_GRASP_PAIR_PRE_STEPS="${G1_SPATIAL_GRASP_PAIR_PRE_STEPS:-4}"
export G1_SPATIAL_GRASP_PAIR_POST_STEPS="${G1_SPATIAL_GRASP_PAIR_POST_STEPS:-0}"
export G1_SPATIAL_WRIST_MOTION_THRESHOLD_DEG="${G1_SPATIAL_WRIST_MOTION_THRESHOLD_DEG:-5.0}"
export G1_SPATIAL_EXTRA_CONTROL_WRIST_LOSS_WEIGHT="${G1_SPATIAL_EXTRA_CONTROL_WRIST_LOSS_WEIGHT:-4.0}"
export G1_SPATIAL_REQUIRE_FULL_HORIZON_SUPERVISION=0
export G1_SPATIAL_REFERENCE_STEP_S=0.02
export G1_SPATIAL_QUAT_GROUP=future_heading_key_rot
export G1_SPATIAL_QUAT_WIDTH=4
export G1_SPATIAL_PROJECT_QUAT_ACTIONS=1

# Existing physical objectives supervise the new random action head. Dense
# finite differences are dt-aware, so their coefficient is intentionally not
# copied from the 100 ms v1 trajectory unchanged.
export G1_SPATIAL_FLOW_LOSS_WEIGHT="${G1_SPATIAL_FLOW_LOSS_WEIGHT:-0.0}"
export G1_SPATIAL_PHYSICS_LOSS_WEIGHT="${G1_SPATIAL_PHYSICS_LOSS_WEIGHT:-0.05}"
export G1_SPATIAL_QUAT_UNIT_LOSS_WEIGHT="${G1_SPATIAL_QUAT_UNIT_LOSS_WEIGHT:-0.0}"
export G1_SPATIAL_QUAT_SMOOTH_LOSS_WEIGHT="${G1_SPATIAL_QUAT_SMOOTH_LOSS_WEIGHT:-0.0}"
export G1_SPATIAL_TEMPORAL_ACCEL_LOSS_WEIGHT="${G1_SPATIAL_TEMPORAL_ACCEL_LOSS_WEIGHT:-1e-6}"
export G1_SPATIAL_KEYPOINT_POSITION_LOSS_WEIGHT="${G1_SPATIAL_KEYPOINT_POSITION_LOSS_WEIGHT:-8.5}"
export G1_SPATIAL_KEYPOINT_PAIR_LOSS_WEIGHT="${G1_SPATIAL_KEYPOINT_PAIR_LOSS_WEIGHT:-0.25}"
export G1_SPATIAL_ROTATION_FLOW_LOSS_WEIGHT="${G1_SPATIAL_ROTATION_FLOW_LOSS_WEIGHT:-1.0}"
export G1_SPATIAL_ROTATION_GEODESIC_LOSS_WEIGHT="${G1_SPATIAL_ROTATION_GEODESIC_LOSS_WEIGHT:-0.10}"
export G1_SPATIAL_ROTATION_RELATIVE_LOSS_WEIGHT="${G1_SPATIAL_ROTATION_RELATIVE_LOSS_WEIGHT:-0.05}"
export G1_SPATIAL_ROTATION_QUAT_NORM_LOSS_WEIGHT=0.0
export G1_SPATIAL_EXTRA_CONTROL_LOSS_WEIGHT="${G1_SPATIAL_EXTRA_CONTROL_LOSS_WEIGHT:-1.0}"
export G1_SPATIAL_EXTRA_CONTROL_WRIST_DIM=6
export G1_SPATIAL_HAND_JOINT_LOSS_WEIGHT="${G1_SPATIAL_HAND_JOINT_LOSS_WEIGHT:-1.0}"

# Pairing is opt-in for the first v2 baseline. When enabled, adjacent dataset
# rows are 20 control ticks apart and the existing timestamp-aware overlap
# routine compares both predictions only in their common world-time interval.
export G1_SPATIAL_V2_OVERLAP_ENABLED="${G1_SPATIAL_V2_OVERLAP_ENABLED:-0}"
export G1_SPATIAL_ASYNC_CONSISTENCY_ENABLED="$G1_SPATIAL_V2_OVERLAP_ENABLED"
export G1_SPATIAL_CONSISTENCY_POSITION_LOSS_WEIGHT="${G1_SPATIAL_CONSISTENCY_POSITION_LOSS_WEIGHT:-0.01}"
export G1_SPATIAL_CONSISTENCY_ROTATION_LOSS_WEIGHT="${G1_SPATIAL_CONSISTENCY_ROTATION_LOSS_WEIGHT:-0.01}"
export G1_SPATIAL_CONSISTENCY_WRIST_LOSS_WEIGHT="${G1_SPATIAL_CONSISTENCY_WRIST_LOSS_WEIGHT:-0.01}"
export G1_SPATIAL_CONSISTENCY_HAND_JOINT_LOSS_WEIGHT="${G1_SPATIAL_CONSISTENCY_HAND_JOINT_LOSS_WEIGHT:-0.005}"

finetune_cmd=(
    bash examples/finetune.sh
    --base-model-path "$BASE_MODEL_PATH"
    --dataset-path "$DATASET_PATH"
    --embodiment-tag NEW_EMBODIMENT
    --output-dir "$OUTPUT_DIR"
    --experiment-name "$EXPERIMENT_NAME"
    --modality-config-path examples/G1Spatial/g1_spatial_receding_v2_config.py
    --shortest-image-edge "${SHORTEST_IMAGE_EDGE:-320}" --crop-fraction "${CROP_FRACTION:-1.0}"
)
extra_args=()
if [ "$SKIP_WEIGHT_LOADING" = 1 ]; then extra_args+=(--skip-weight-loading); fi
if [ "$TUNE_VISUAL" = 1 ]; then extra_args+=(--tune-visual); fi
if [ "$TUNE_LLM" = 1 ]; then extra_args+=(--tune-llm); fi
if [ "${#extra_args[@]}" -gt 0 ]; then finetune_cmd+=(-- "${extra_args[@]}"); fi
if [ "$RESUME_FROM_CHECKPOINT" = 1 ]; then
    finetune_cmd+=(--resume-from-checkpoint)
fi

echo "[g1-spatial-v2] ABI: ${G1_SPATIAL_ACTION_HORIZON}x62 -> tracker ${G1_SPATIAL_V2_TRACKER_WINDOW_HORIZON} at 0.02 s; ${G1_SPATIAL_STATE_HISTORY_LENGTH} current/history ${G1_SPATIAL_CONDITION_DIM}-D state frames"
echo "[g1-spatial-v2] dataset: $DATASET_PATH"
echo "[g1-spatial-v2] output: $OUTPUT_DIR"
echo "[g1-spatial-v2] overlap consistency: $G1_SPATIAL_V2_OVERLAP_ENABLED"

if [ "${G1_SPATIAL_DRY_RUN:-0}" = 1 ]; then
    printf '[g1-spatial-v2] train command:'; printf ' %q' "${finetune_cmd[@]}"; printf '\n'
    exit 0
fi
if [ "$RUN_STATS" = 1 ]; then
    for dataset_path in "${G1_SPATIAL_DATASET_PATHS[@]}"; do
        if [ -z "$dataset_path" ]; then
            continue
        fi
        python examples/G1Spatial/validate_g1_spatial_receding_v2_dataset.py \
            --dataset-path "$dataset_path" \
            --base-model-path "$BASE_MODEL_PATH" >/dev/null
    done
fi
USE_WANDB="$USE_WANDB" "${finetune_cmd[@]}"

