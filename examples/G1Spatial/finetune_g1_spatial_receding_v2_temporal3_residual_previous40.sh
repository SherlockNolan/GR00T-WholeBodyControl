#!/usr/bin/env bash
set -euo pipefail

# Independent H60 residual-recurrent ABI.  Existing v2 launchers retain their
# original 60-token previous_chunk_v1 contract and checkpoint semantics.
if [ "${1:-}" = "--help" ] || [ "${1:-}" = "-h" ]; then
    exec bash "$(dirname "${BASH_SOURCE[0]}")/finetune_g1_spatial_receding_v2.sh" "$@"
fi
export G1_SPATIAL_V2_TRACKER_WINDOW_HORIZON=10
export G1_SPATIAL_ACTION_HORIZON=60
export G1_SPATIAL_PREVIOUS_CHUNK_CONDITIONING=1
export G1_SPATIAL_RESIDUAL_PREVIOUS40=1
export G1_SPATIAL_PREVIOUS_CHUNK_HORIZON=40
export G1_SPATIAL_VISUAL_HISTORY_FRAMES=3
export G1_SPATIAL_TEMPORAL_IMAGE_DROPOUT_PROBS="${G1_SPATIAL_TEMPORAL_IMAGE_DROPOUT_PROBS:-0.15,0.10,0.0}"
export G1_SPATIAL_V2_OVERLAP_ENABLED=1

# One categorical choice is drawn per available preceding plan.  Noise is
# calibrated by the four-step open-loop evaluator; it is not read from a
# machine-local profile path, so the resulting checkpoint config is portable.
export G1_SPATIAL_PREVIOUS_CHUNK_NOISE_PROBABILITY="${G1_SPATIAL_PREVIOUS_CHUNK_NOISE_PROBABILITY:-0.70}"
export G1_SPATIAL_PREVIOUS_CHUNK_CLEAN_PROB="${G1_SPATIAL_PREVIOUS_CHUNK_CLEAN_PROB:-0.20}"
export G1_SPATIAL_PREVIOUS_CHUNK_DROPOUT_PROB="${G1_SPATIAL_PREVIOUS_CHUNK_DROPOUT_PROB:-0.10}"
export G1_SPATIAL_PREVIOUS_NOISE_TEMPORAL_KERNEL="${G1_SPATIAL_PREVIOUS_NOISE_TEMPORAL_KERNEL:-7}"

required_noise_values=(
    G1_SPATIAL_PREVIOUS_POSITION_NOISE_STD_M
    G1_SPATIAL_PREVIOUS_POSITION_NOISE_CLIP_M
    G1_SPATIAL_PREVIOUS_ROTATION_NOISE_STD_RAD
    G1_SPATIAL_PREVIOUS_ROTATION_NOISE_CLIP_RAD
    G1_SPATIAL_PREVIOUS_WRIST_NOISE_STD_RAD
    G1_SPATIAL_PREVIOUS_WRIST_NOISE_CLIP_RAD
    G1_SPATIAL_PREVIOUS_HAND_JOINT_NOISE_STD_RAD
    G1_SPATIAL_PREVIOUS_HAND_JOINT_NOISE_CLIP_RAD
)
for name in "${required_noise_values[@]}"; do
    if [ -z "${!name:-}" ]; then
        echo "Missing numeric open-loop calibration: $name" >&2
        echo "Run eval_g1_spatial_receding_v2_open_loop.py and copy values from suggested_checkpoint_config." >&2
        exit 2
    fi
    export "$name"
done

export G1_SPATIAL_CONSISTENCY_ACTIVATION_STEP=20
export G1_SPATIAL_CONSISTENCY_PRE_ACTIVATION_WEIGHT="${G1_SPATIAL_CONSISTENCY_PRE_ACTIVATION_WEIGHT:-0.25}"
export G1_SPATIAL_CONSISTENCY_POSITION_VELOCITY_TOLERANCE_M_S="${G1_SPATIAL_CONSISTENCY_POSITION_VELOCITY_TOLERANCE_M_S:-0.10}"
export G1_SPATIAL_CONSISTENCY_POSITION_ACCELERATION_TOLERANCE_M_S2="${G1_SPATIAL_CONSISTENCY_POSITION_ACCELERATION_TOLERANCE_M_S2:-1.0}"
export G1_SPATIAL_CONSISTENCY_ROTATION_VELOCITY_TOLERANCE_RAD_S="${G1_SPATIAL_CONSISTENCY_ROTATION_VELOCITY_TOLERANCE_RAD_S:-0.35}"
export G1_SPATIAL_CONSISTENCY_POSITION_VELOCITY_LOSS_WEIGHT="${G1_SPATIAL_CONSISTENCY_POSITION_VELOCITY_LOSS_WEIGHT:-0.002}"
export G1_SPATIAL_CONSISTENCY_POSITION_ACCELERATION_LOSS_WEIGHT="${G1_SPATIAL_CONSISTENCY_POSITION_ACCELERATION_LOSS_WEIGHT:-0.001}"
export G1_SPATIAL_CONSISTENCY_ROTATION_VELOCITY_LOSS_WEIGHT="${G1_SPATIAL_CONSISTENCY_ROTATION_VELOCITY_LOSS_WEIGHT:-0.002}"
# Let absolute position/SO(3)/control imitation settle before the auxiliary
# overlap objectives become active, then cap their aggregate magnitude.  This
# prevents a late consistency increase from buying smoothness by degrading the
# primary 3 cm / 5 degree objectives.
export G1_SPATIAL_CONSISTENCY_WARMUP_STEPS="${G1_SPATIAL_CONSISTENCY_WARMUP_STEPS:-2000}"
export G1_SPATIAL_CONSISTENCY_RAMP_STEPS="${G1_SPATIAL_CONSISTENCY_RAMP_STEPS:-8000}"
export G1_SPATIAL_CONSISTENCY_MAX_PRIMARY_FRACTION="${G1_SPATIAL_CONSISTENCY_MAX_PRIMARY_FRACTION:-0.20}"
# Residual diffusion velocity is an internal parameterization. All optimized
# action terms are evaluated after absolute, physical-space reconstruction.
export G1_SPATIAL_ROTATION_FLOW_LOSS_WEIGHT=0.0

echo "[g1-spatial-v2-residual] previous=40x62, base=hold-last-to-60, rotation=right-multiplicative-SO3"
echo "[g1-spatial-v2-residual] previous modes: noisy=${G1_SPATIAL_PREVIOUS_CHUNK_NOISE_PROBABILITY}, clean=${G1_SPATIAL_PREVIOUS_CHUNK_CLEAN_PROB}, dropout=${G1_SPATIAL_PREVIOUS_CHUNK_DROPOUT_PROB}"
echo "[g1-spatial-v2-residual] consistency: warmup=${G1_SPATIAL_CONSISTENCY_WARMUP_STEPS}, ramp=${G1_SPATIAL_CONSISTENCY_RAMP_STEPS}, max_primary_fraction=${G1_SPATIAL_CONSISTENCY_MAX_PRIMARY_FRACTION}"

exec bash "$(dirname "${BASH_SOURCE[0]}")/finetune_g1_spatial_receding_v2.sh" "$@"
