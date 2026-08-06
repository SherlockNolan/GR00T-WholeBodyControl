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
  SKIP_WEIGHT_LOADING=0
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
export G1_SPATIAL_MAX_ACTION_DIM="${G1_SPATIAL_MAX_ACTION_DIM:-80}"
export G1_SPATIAL_ACTION_HORIZON="${G1_SPATIAL_ACTION_HORIZON:-15}"
export G1_SPATIAL_CONDITION_DIM="${G1_SPATIAL_CONDITION_DIM:-122}"
export G1_SPATIAL_CONDITION_SLICE="${G1_SPATIAL_CONDITION_SLICE:-0:122}"
export G1_SPATIAL_ZERO_INIT_CONDITIONER="${G1_SPATIAL_ZERO_INIT_CONDITIONER:-1}"
export G1_SPATIAL_USE_RELATIVE_ACTION="${G1_SPATIAL_USE_RELATIVE_ACTION:-0}"
export G1_SPATIAL_ACTION_GROUPS_JSON="${G1_SPATIAL_ACTION_GROUPS_JSON:-{\"future_dif_local_key_pos\":18,\"future_local_key_pos\":18,\"future_local_key_rot\":24,\"extra_control_target_q\":20}}"
export G1_SPATIAL_ACTION_LOSS_WEIGHTS_JSON="${G1_SPATIAL_ACTION_LOSS_WEIGHTS_JSON:-{\"future_dif_local_key_pos\":1.0,\"future_local_key_pos\":1.0,\"future_local_key_rot\":0.5,\"extra_control_target_q\":1.0}}"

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

if [ "$SKIP_WEIGHT_LOADING" = "1" ]; then
    FINETUNE_CMD+=(-- --skip_weight_loading)
fi

echo "[g1-spatial] dataset: $DATASET_PATH"
echo "[g1-spatial] output: $OUTPUT_DIR"
echo "[g1-spatial] max_state_dim/action_dim/horizon: ${G1_SPATIAL_MAX_STATE_DIM}/${G1_SPATIAL_MAX_ACTION_DIM}/${G1_SPATIAL_ACTION_HORIZON}"
echo "[g1-spatial] condition slice: ${G1_SPATIAL_CONDITION_SLICE}"
echo "[g1-spatial] skip checkpoint action-head weight loading: ${SKIP_WEIGHT_LOADING}"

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
