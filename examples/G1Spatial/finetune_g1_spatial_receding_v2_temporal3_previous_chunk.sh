#!/usr/bin/env bash
set -euo pipefail

# Independent temporal-vision Spatial v2 ABI.  The base v2 launcher remains
# single-image unless these explicit opt-ins are present.
export G1_SPATIAL_PREVIOUS_CHUNK_CONDITIONING=1
export G1_SPATIAL_PREVIOUS_CHUNK_DROPOUT_PROB="${G1_SPATIAL_PREVIOUS_CHUNK_DROPOUT_PROB:-0.10}"
export G1_SPATIAL_VISUAL_HISTORY_FRAMES=3
export G1_SPATIAL_TEMPORAL_IMAGE_DROPOUT_PROBS="${G1_SPATIAL_TEMPORAL_IMAGE_DROPOUT_PROBS:-0.15,0.10,0.0}"

exec bash "$(dirname "${BASH_SOURCE[0]}")/finetune_g1_spatial_receding_v2.sh" "$@"
