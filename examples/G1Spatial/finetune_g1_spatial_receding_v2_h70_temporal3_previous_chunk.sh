#!/usr/bin/env bash
set -euo pipefail

# Independent 70-row top-level ABI for the 20-row low-level tracker.  The
# existing 60/10 launchers retain their defaults and checkpoint compatibility.
export G1_SPATIAL_V2_TRACKER_WINDOW_HORIZON=20
export G1_SPATIAL_ACTION_HORIZON=70

exec bash "$(dirname "${BASH_SOURCE[0]}")/finetune_g1_spatial_receding_v2_temporal3_previous_chunk.sh" "$@"
