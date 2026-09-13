#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$repo_root"

python_bin="${PYTHON_BIN:-python}"
mode="${MODE:-policy}"
iters="${ITERS:-500}"
warmup="${WARMUP:-10}"

args=(
    --mode "$mode"
    --receding-v2
    --action-horizon 60
    --action-dim 62
    --state-history-length 5
    --state-dim 80
    --condition-dim 79
    --num-inference-timesteps "${NUM_INFERENCE_TIMESTEPS:-4}"
    --warmup "$warmup"
    --iters "$iters"
    --output-json "${OUTPUT_JSON:-logs/g1_spatial_receding_v2_latency.json}"
)
if [ "$mode" = policy ]; then
    if [ -z "${MODEL_PATH:-}" ]; then
        echo "MODEL_PATH is required when MODE=policy" >&2
        exit 2
    fi
    args+=(--model-path "$MODEL_PATH" --strict)
fi

"$python_bin" examples/G1Spatial/benchmark_g1_spatial_latency.py "${args[@]}" "$@"
