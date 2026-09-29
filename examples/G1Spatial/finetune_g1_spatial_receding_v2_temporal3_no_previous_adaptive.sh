#!/usr/bin/env bash
set -euo pipefail

export G1_SPATIAL_ADAPTIVE_IMPORTANCE_SAMPLING="${G1_SPATIAL_ADAPTIVE_IMPORTANCE_SAMPLING:-1}"
exec bash "$(dirname "${BASH_SOURCE[0]}")/finetune_g1_spatial_receding_v2_temporal3_no_previous.sh" "$@"
