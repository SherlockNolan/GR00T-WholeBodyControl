#!/usr/bin/env bash
set -euo pipefail

entry=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
spatial_root=$(cd -- "$entry/../.." && pwd)
local_root=$(cd -- "$spatial_root/../.." && pwd)
scalegen_root=${SCALEGEN_ROOT:-"$spatial_root/../ScaleGen"}
collection=${COLLECTION_DIR:-"$local_root/DATASET/ScaleGen/ravenna-2000"}
packed=${PACKED_DIR:-"$local_root/DATASET/ScaleGen/ravenna-2000-spatial"}
run=${RUN_DIR:-}
base=${BASE_MODEL_DIR:-"$local_root/models/GR00T-N1.7-3B"}
cosmos=${COSMOS_MODEL_DIR:-"$local_root/models/Cosmos-Reason2-2B"}

export SPATIAL_PYTHON=${SPATIAL_PYTHON:-"$spatial_root/.venv/bin/python"}
export GROOT_BACKBONE_INIT_CONFIG_MODEL="$cosmos"
export GROOT_BACKBONE_PROCESSOR_MODEL="$cosmos"
export HF_HUB_OFFLINE=1 PYTHONUNBUFFERED=1 NO_ALBUMENTATIONS_UPDATE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export WANDB_PROJECT=${WANDB_PROJECT:-spatialvla-ravenna}
# The container only has 64 MiB of shared memory for all eight ranks.
export DATA_WORKERS=${DATA_WORKERS:-0}

require_file() {
    if [[ ! -s $1 ]]; then
        echo "Missing required file: $1" >&2
        exit 1
    fi
}

require_file "$collection/dataset_manifest.json"
require_file "$collection/rendered/render_manifest.json"
require_file "$base/model.safetensors.index.json"
require_file "$base/processor_config.json"
require_file "$cosmos/config.json"
require_file "$cosmos/tokenizer.json"

if [[ -z $run ]]; then
    output_root="$spatial_root/outputs/ravenna-gr00t"
    mkdir -p -- "$output_root"
    run="$output_root/$(date -u +%Y%m%dT%H%M%SZ)_seed42_$(openssl rand -hex 4)"
    mkdir -- "$run"
fi
mkdir -p -- "$run/logs"
export SWANLAB_LOG_DIR=${SWANLAB_LOG_DIR:-"$run/metrics/swanlab"}
exec 9>"$run/.ravenna_pipeline.lock"
flock -n 9 || { echo "Ravenna pipeline is already running in $run" >&2; exit 1; }
exec > >(tee -a "$run/logs/pipeline.log") 2>&1

if [[ ! -s $packed/dataset_summary.json ]]; then
    scalegen_python=${SCALEGEN_PYTHON:-"$SPATIAL_PYTHON"}
    printf '%s Packing %s into %s\n' "$(date -Is)" "$collection" "$packed"
    (
        cd -- "$scalegen_root"
        export PYTHONPATH="$scalegen_root/.ravenna-python:$scalegen_root/src:$entry"
        "$scalegen_python" -m scalegen.tools.pack_ravenna_spatial \
            --collection "$collection" --output "$packed" --workers "${PACK_WORKERS:-4}"
    )
fi

printf '%s Preparing CPU geometry and normalization\n' "$(date -Is)"
bash "$entry/train_ravenna.sh" prepare "$packed" "$run"

printf '%s Starting eight-GPU training in %s\n' "$(date -Is)" "$run"
bash "$entry/train_ravenna.sh" train "$packed" "$run" "$base" "$@"
