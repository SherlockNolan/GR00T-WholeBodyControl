#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_root"

MODE="${MODE:-action-head}"
if [ -z "${OUTPUT_JSON:-}" ]; then
    if [ "$MODE" = "policy" ]; then
        OUTPUT_JSON=/data/cgy/vla-humanoid/data/groot_spatial_latency/g1_groot_policy_e2e_latency.json
    else
        OUTPUT_JSON=/data/cgy/vla-humanoid/data/groot_spatial_latency/g1_spatial_action_head_latency.json
    fi
fi
PRESET="${PRESET:-real}"
DEVICE="${DEVICE:-cuda:0}"
WARMUP="${WARMUP:-5}"
ITERS="${ITERS:-50}"
BATCH_SIZE="${BATCH_SIZE:-1}"
NUM_VL_TOKENS="${NUM_VL_TOKENS:-128}"
SAFETY_MARGIN_S="${SAFETY_MARGIN_S:-0.02}"
PYTHON_BIN="${PYTHON_BIN:-}"

if [ -z "$PYTHON_BIN" ]; then
    if [ -x /data/cgy/envs/clot_cai_vla/bin/python ]; then
        PYTHON_BIN=/data/cgy/envs/clot_cai_vla/bin/python
    else
        PYTHON_BIN=python
    fi
fi

"$PYTHON_BIN" examples/G1Spatial/benchmark_g1_spatial_latency.py \
    --mode "$MODE" \
    --preset "$PRESET" \
    --device "$DEVICE" \
    --batch-size "$BATCH_SIZE" \
    --warmup "$WARMUP" \
    --iters "$ITERS" \
    --num-vl-tokens "$NUM_VL_TOKENS" \
    --safety-margin-s "$SAFETY_MARGIN_S" \
    --output-json "$OUTPUT_JSON" \
    "$@"
