#!/usr/bin/env bash
set -euo pipefail

# Generic task x normalized-progress adaptive sampling.  This deliberately
# replaces the old hand-written close/wrist-motion repetition: every task and
# every trajectory segment competes using the same physical quality score.
: "${G1_SPATIAL_IMPORTANCE_STATE_PATH:?set a run-specific importance state path}"
export G1_SPATIAL_ADAPTIVE_IMPORTANCE_SAMPLING=1
export G1_SPATIAL_IMPORTANCE_PROGRESS_BINS="${G1_SPATIAL_IMPORTANCE_PROGRESS_BINS:-20}"
export G1_SPATIAL_IMPORTANCE_UNIFORM_FRACTION="${G1_SPATIAL_IMPORTANCE_UNIFORM_FRACTION:-0.30}"
export G1_SPATIAL_IMPORTANCE_UPDATE_STEPS="${G1_SPATIAL_IMPORTANCE_UPDATE_STEPS:-500}"
export G1_SPATIAL_IMPORTANCE_EMA="${G1_SPATIAL_IMPORTANCE_EMA:-0.90}"
export G1_SPATIAL_IMPORTANCE_ETA="${G1_SPATIAL_IMPORTANCE_ETA:-0.70}"
export G1_SPATIAL_IMPORTANCE_MIN_WEIGHT="${G1_SPATIAL_IMPORTANCE_MIN_WEIGHT:-0.50}"
export G1_SPATIAL_IMPORTANCE_MAX_WEIGHT="${G1_SPATIAL_IMPORTANCE_MAX_WEIGHT:-4.00}"

# Disable the legacy fixed close-event / wrist-motion repetition.  The 30%
# uniform floor above keeps every group represented while the remaining 70%
# follows measured model quality.
export G1_SPATIAL_GRASP_PAIR_REPEAT=1

echo "[g1-spatial-adaptive] granularity=${G1_SPATIAL_IMPORTANCE_GRANULARITY:-progress} uniform=$G1_SPATIAL_IMPORTANCE_UNIFORM_FRACTION weight=[$G1_SPATIAL_IMPORTANCE_MIN_WEIGHT,$G1_SPATIAL_IMPORTANCE_MAX_WEIGHT] update=$G1_SPATIAL_IMPORTANCE_UPDATE_STEPS"

exec bash "$(dirname "${BASH_SOURCE[0]}")/finetune_g1_spatial_receding_v2_temporal3_absolute_previous40.sh" "$@"
