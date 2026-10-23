#!/usr/bin/env bash
set -euo pipefail
# Owner-selected RTC20 +12% fresh demand predictions; existing trainer/producer.
export G1_SPATIAL_RTC_ENABLED=1 G1_SPATIAL_RTC_PREDICTED_PREFIX=1
export G1_SPATIAL_FEEDBACK_FRACTION=0.12
export G1_SPATIAL_PREVIOUS_CHUNK_NOISE_PROBABILITY=0
export G1_SPATIAL_PREVIOUS_CHUNK_CLEAN_PROB=1 G1_SPATIAL_PREVIOUS_CHUNK_DROPOUT_PROB=0
exec bash "$(dirname "${BASH_SOURCE[0]}")/finetune_g1_spatial_receding_v2_temporal3_absolute_previous40_uniform_feedback.sh" "$@"
