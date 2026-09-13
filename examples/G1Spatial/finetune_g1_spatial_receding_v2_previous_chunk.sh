#!/usr/bin/env bash
set -euo pipefail

# Opt-in recurrent Spatial v2 launcher. It delegates the established physical
# losses and optimizer settings to the original v2 launcher; old launchers and
# checkpoints remain unconditional.
export G1_SPATIAL_PREVIOUS_CHUNK_CONDITIONING=1
export G1_SPATIAL_PREVIOUS_CHUNK_DROPOUT_PROB="${G1_SPATIAL_PREVIOUS_CHUNK_DROPOUT_PROB:-0.10}"

exec bash "$(dirname "${BASH_SOURCE[0]}")/finetune_g1_spatial_receding_v2.sh" "$@"
