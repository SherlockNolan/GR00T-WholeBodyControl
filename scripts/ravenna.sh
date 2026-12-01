#!/usr/bin/env bash
set -euo pipefail

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
experiment="$repo/experiments/ravenna-gr00t"
if [[ ${1:-} == --help || ${1:-} == -h || $# -eq 0 ]]; then
    cat <<'USAGE'
Usage:
  scripts/ravenna.sh eval [OPTIONS]
  scripts/ravenna.sh eval-watch [OPTIONS]
  scripts/ravenna.sh run [GPU_IDS] [EXTRA_TRAIN_ARGS...]
  scripts/ravenna.sh pack COLLECTION_DIR PACKED_DIR
  scripts/ravenna.sh prepare PACKED_DIR RUN_DIR
  scripts/ravenna.sh prepare-rgb PACKED_DIR
  scripts/ravenna.sh train PACKED_DIR RUN_DIR BASE_MODEL [GPU_IDS] [EXTRA_TRAIN_ARGS...]

Paths provided as positional arguments must be absolute.
run reads COLLECTION_DIR, PACKED_DIR, BASE_MODEL_DIR, COSMOS_MODEL_DIR,
SCALEGEN_ROOT, RUN_DIR and OUTPUT_ROOT from the environment. Set PREPARED_FROM
to reuse an existing Run's prepared dataset and normalization.
Set RAVENNA_CONFIG to select a different experiment TOML. Overrides include GPU_IDS,
GLOBAL_PAIRS, MAX_STEPS, LEARNING_RATE, WEIGHT_DECAY, SAVE_STEPS, DATA_WORKERS,
PACK_WORKERS, PREP_WORKERS, LOGGING_STEPS, SWANLAB_PROJECT and WANDB_MODE.
RGB_CACHE_WORKERS controls offline RGB preparation. RGB_CACHE_DIR overrides
PACKED_DIR/decoded_rgb. RAVENNA_WORKER_IPC_LIB selects the local DataLoader IPC library.
USAGE
    exit 0
fi

mode=$1
shift
export PYTHONPATH="$repo/src:$repo${PYTHONPATH:+:$PYTHONPATH}"
if [[ $mode == eval || $mode == eval-watch ]]; then
    entry=evaluate.py
    [[ $mode == eval ]] || entry=evaluate_async.py
    exec "${SPATIAL_PYTHON:-"$repo/.venv/bin/python"}" "$experiment/$entry" "$@"
fi
case $mode in
    pack) [[ $# == 2 && $1 == /* && $2 == /* ]] ;;
    prepare) [[ $# == 2 && $1 == /* && $2 == /* ]] ;;
    prepare-rgb) [[ $# == 1 && $1 == /* ]] ;;
    train) [[ $# -ge 3 && $1 == /* && $2 == /* && $3 == /* ]] ;;
    run) true ;;
    *) echo "Expected eval, eval-watch, run, pack, prepare, prepare-rgb or train" >&2; exit 2 ;;
esac || { echo "Expected absolute paths. See scripts/ravenna.sh --help." >&2; exit 2; }

python=${SPATIAL_PYTHON:-"$repo/.venv/bin/python"}
config=$(realpath -m -- "${RAVENNA_CONFIG:-"$experiment/configs/default.toml"}")
settings=$("$python" -m g1_reference_spatial.ravenna_run settings "$config")
while IFS='=' read -r key value; do
    export "$key=$value"
done <<< "$settings"
export RAVENNA_CONFIG="$config" SPATIAL_PYTHON="$python"
scalegen_root=${SCALEGEN_ROOT:-"$repo/../ScaleGen"}

pack_dataset() {
    local collection=$1 output=$2
    local scalegen_python=${SCALEGEN_PYTHON:-"$python"}
    (
        cd -- "$scalegen_root"
        OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 \
            PYTHONPATH="$repo/src:$scalegen_root/.ravenna-python:$scalegen_root/src${PYTHONPATH:+:$PYTHONPATH}" \
            "$scalegen_python" -m scalegen.tools.pack_ravenna_spatial \
            --collection "$collection" --output "$output" --workers "$PACK_WORKERS"
    )
}

prepare_dataset() {
    local dataset=$1 run=$2
    local prepared="$run/prepared_ravenna"
    local calibration="$dataset/camera_parameters.json"
    if [[ ! -f $dataset/dataset_summary.json || ! -f $dataset/manifest.train.jsonl || ! -f $calibration ]]; then
        echo "Run scripts/ravenna.sh pack first" >&2
        return 1
    fi
    mkdir -p -- "$run"
    (
        flock -n 9
        local scratch
        trap 'if [[ -n ${scratch:-} ]]; then rm -rf -- "$scratch"; fi' EXIT
        sha256sum "$dataset/manifest.train.jsonl" "$calibration" > "$run/ravenna_source.current"
        if [[ -f $prepared/manifest.jsonl ]]; then
            cmp "$run/ravenna_source.current" "$run/ravenna_source.sha256"
        else
            scratch=$(mktemp -d "$run/.ravenna-prepare.XXXXXX")
            OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$python" -m g1_reference_spatial.prepare \
                --source-manifest "$dataset/manifest.train.jsonl" \
                --output "$scratch/cache" --preserve-queries --workers "$PREP_WORKERS"
            cp -- "$run/ravenna_source.current" "$run/ravenna_source.sha256"
            mv -T -- "$scratch/cache" "$prepared"
            rmdir -- "$scratch"
            scratch=
        fi
        if [[ ! -f $run/data_contract.json ]]; then
            scratch=$(mktemp -d "$run/.ravenna-stats.XXXXXX")
            CUDA_VISIBLE_DEVICES="" "$python" -m g1_reference_spatial.train \
                --manifest "$prepared/manifest.jsonl" --calibration "$calibration" \
                --output "$scratch" --camera-spatial --prepare-only
            mv -- "$scratch"/camera_spatial_normalization.json \
                "$scratch"/camera_spatial_loss_normalization.json \
                "$scratch"/camera_parameters.json "$run/"
            mv -- "$scratch/data_contract.json" "$run/data_contract.json"
            rmdir -- "$scratch"
            scratch=
        fi
    ) 9>"$run/.ravenna_prepare.lock"
}

prepare_rgb() {
    local dataset=$1
    printf '%s Preparing CPU RGB cache for %s\n' "$(date -Is)" "$dataset"
    CUDA_VISIBLE_DEVICES="" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
        "$python" -m g1_reference_spatial.prepare_rgb \
        --manifest "$dataset/manifest.train.jsonl" \
        --output "${RGB_CACHE_DIR:-"$dataset/decoded_rgb"}" \
        --workers "${RGB_CACHE_WORKERS:-"$PREP_WORKERS"}"
}

reuse_prepared() {
    local source=$1 run=$2
    if [[ $source == "$run" ]]; then
        echo "PREPARED_FROM must refer to a different Run" >&2
        return 2
    fi
    (
        flock -n 9
        local source_cache="$source/prepared_ravenna" dest_cache="$run/prepared_ravenna"
        if [[ -L $dest_cache && $(readlink -- "$dest_cache") == "$source_cache" ]]; then
            if [[ -f $run/data_contract.json ]]; then return 0; fi
        elif [[ -e $run/data_contract.json || -e $dest_cache || -L $dest_cache ]]; then
            echo "PREPARED_FROM requires a fresh destination Run" >&2
            exit 2
        else
            if [[ ! -f $source_cache/manifest.jsonl || ! -f $source/data_contract.json ]]; then
                echo "PREPARED_FROM has no completed preparation: $source" >&2
                exit 1
            fi
            ln -s -- "$source_cache" "$dest_cache"
        fi
        cp -- "$source"/{camera_parameters,camera_spatial_normalization,camera_spatial_loss_normalization}.json "$run/"
        cp -- "$source/data_contract.json" "$run/.data_contract.json.tmp"
        mv -- "$run/.data_contract.json.tmp" "$run/data_contract.json"
    ) 9>"$run/.ravenna_prepare.lock"
}

train_model() {
    local dataset=$1 run=$2 base_model=$3
    shift 3
    local gpu_ids=$GPU_IDS
    if [[ $# -gt 0 && $1 != --* ]]; then
        gpu_ids=$1
        shift
    fi
    if [[ ! $gpu_ids =~ ^[0-9]+(,[0-9]+)*$ ]]; then
        echo "Expected a comma-separated list of GPU indices" >&2
        return 2
    fi
    local -a gpu_list
    local -A seen
    local gpu
    IFS=, read -ra gpu_list <<< "$gpu_ids"
    for gpu in "${gpu_list[@]}"; do
        if [[ ${seen[$gpu]:-} ]]; then
            echo "Duplicate GPU index: $gpu" >&2
            return 2
        fi
        seen[$gpu]=1
    done
    if [[ ! -d $base_model ]]; then
        echo "Expected a local base-model directory: $base_model" >&2
        return 2
    fi
    if [[ ! -f $run/prepared_ravenna/manifest.jsonl || ! -f $run/data_contract.json ]]; then
        echo "Run scripts/ravenna.sh prepare first" >&2
        return 1
    fi

    mkdir -p -- "$run/logs"
    # The pipeline already holds this lock through preparation and training.
    if [[ $mode == train ]]; then
        exec 9>"$run/.ravenna_pipeline.lock"
        flock -n 9 || { echo "Ravenna pipeline is already running in $run" >&2; return 1; }
        exec > >(tee -a "$run/logs/pipeline.log") 2>&1
    fi
    local cosmos=${COSMOS_MODEL_DIR:-"${GROOT_BACKBONE_INIT_CONFIG_MODEL:-}"}
    if [[ $mode == run ]]; then
        cosmos=${cosmos:-"$repo/../../models/Cosmos-Reason2-2B"}
        export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1}
    fi
    if [[ -n $cosmos ]]; then
        export GROOT_BACKBONE_INIT_CONFIG_MODEL="$cosmos"
        export GROOT_BACKBONE_PROCESSOR_MODEL=${GROOT_BACKBONE_PROCESSOR_MODEL:-"$cosmos"}
    fi
    export PYTHONUNBUFFERED=1 NO_ALBUMENTATIONS_UPDATE=1
    export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
    local run_name
    run_name=$(basename -- "$run")
    export WANDB_MODE=${WANDB_MODE:-disabled}
    local -a tracker_args=(--swanlab-project "$SWANLAB_PROJECT" --swanlab-run "$run_name")
    if [[ $WANDB_MODE != disabled ]]; then
        if [[ $WANDB_MODE != offline ]]; then
            if WANDB_MODE=online timeout -k 2s 12s \
                "$python" -m g1_reference_spatial.wandb_logging </dev/null >/dev/null 2>&1; then
                export WANDB_MODE=online
            else
                export WANDB_MODE=offline
                echo "W&B authorization unavailable. Continuing with offline logging." >&2
            fi
        fi
        tracker_args+=(--wandb-project "${WANDB_PROJECT:-spatialvla-ravenna}" --wandb-run "${WANDB_NAME:-"$run_name"}")
    fi
    export SWANLAB_LOG_DIR=${SWANLAB_LOG_DIR:-"$run/metrics/swanlab"}
    export CAMERA_PREVIOUS_QUOTA_PROFILE=${CAMERA_PREVIOUS_QUOTA_PROFILE:-"$experiment/configs/quota_profile.json"}
    export CAMERA_PREVIOUS_CONSUMER_CAP_FILE=${CAMERA_PREVIOUS_CONSUMER_CAP_FILE:-"$experiment/configs/consumer_cap.json"}
    export RAVENNA_REPO="$repo" RAVENNA_PACKED_DIR="$dataset"
    export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$gpu_ids"
    local decoded_rgb="${RGB_CACHE_DIR:-"$dataset/decoded_rgb"}/ready"
    if [[ -z ${GROOT_DECODED_VIDEO_CACHE_ROOT:-} && -f $decoded_rgb/READY.json ]]; then
        GROOT_DECODED_VIDEO_CACHE_ROOT=$(realpath -e -- "$decoded_rgb")
        export GROOT_DECODED_VIDEO_CACHE_ROOT GROOT_DECODED_VIDEO_CACHE_STRICT=1
        echo "Using prepared Ravenna RGB from $GROOT_DECODED_VIDEO_CACHE_ROOT"
    fi
    if [[ -n ${RAVENNA_WORKER_IPC_LIB:-} ]]; then
        local ipc_lib
        ipc_lib=$(realpath -e -- "$RAVENNA_WORKER_IPC_LIB")
        if [[ ! -f $ipc_lib ]]; then
            echo "Expected a local DataLoader IPC library: $ipc_lib" >&2
            return 2
        fi
        if [[ -z ${CGY_PSI0_IPC_DIR:-} ]]; then
            CGY_PSI0_IPC_DIR=$(mktemp -d "${TMPDIR:-/tmp}/ravenna-worker-ipc.XXXXXX")
        fi
        export CGY_PSI0_IPC_DIR LD_PRELOAD="$ipc_lib${LD_PRELOAD:+:$LD_PRELOAD}"
    fi
    echo "Starting ${#gpu_list[@]} Ravenna training ranks"
    unset SWANLAB_PROJECT
    exec "$python" -m torch.distributed.run --standalone --nproc-per-node "${#gpu_list[@]}" \
        --module g1_reference_spatial.train --manifest "$run/prepared_ravenna/manifest.jsonl" \
        --calibration "$run/camera_parameters.json" --output "$run" --camera-spatial \
        --base-model "$base_model" --backbone gr00t \
        --global-batch-size "$GLOBAL_PAIRS" --max-steps "$MAX_STEPS" \
        --learning-rate "$LEARNING_RATE" --weight-decay "$WEIGHT_DECAY" \
        --save-steps "$SAVE_STEPS" --workers "$DATA_WORKERS" --logging-steps "$LOGGING_STEPS" \
        --feedback-root "$run/previous_feedback" "${tracker_args[@]}" "$@"
}

cd -- "$repo"
case $mode in
    pack) pack_dataset "$@" ;;
    prepare)
        prepare_dataset "$1" "$(realpath -m -- "$2")"
        prepare_rgb "$1"
        ;;
    prepare-rgb) prepare_rgb "$1" ;;
    train) train_model "$1" "$(realpath -m -- "$2")" "${@:3}" ;;
    run)
        local_root=$(cd -- "$repo/../.." && pwd)
        data_root="$local_root/DATASET/ScaleGen"
        if [[ -d $repo/datasets ]]; then data_root="$repo/datasets"; fi
        collection=${COLLECTION_DIR:-"$data_root/ravenna-2000"}
        packed=${PACKED_DIR:-"$data_root/ravenna-2000-spatial"}
        base=${BASE_MODEL_DIR:-"$local_root/models/GR00T-N1.7-3B"}
        if [[ ! -d $base ]]; then
            echo "Expected a local base-model directory: $base" >&2
            exit 2
        fi
        run=${RUN_DIR:-}
        if [[ -z $run ]]; then
            root=${OUTPUT_ROOT:-"$repo/outputs"}
            mkdir -p -- "$root/ravenna-gr00t"
            run="$root/ravenna-gr00t/$(date -u +%Y%m%dT%H%M%SZ)_seed42_$(openssl rand -hex 4)"
            mkdir -- "$run"
        fi
        run=$(realpath -m -- "$run")
        mkdir -p -- "$run/logs"
        exec 9>"$run/.ravenna_pipeline.lock"
        flock -n 9 || { echo "Ravenna pipeline is already running in $run" >&2; exit 1; }
        exec > >(tee -a "$run/logs/pipeline.log") 2>&1
        if [[ -n ${PREPARED_FROM:-} ]]; then
            PREPARED_FROM=$(realpath -e -- "$PREPARED_FROM")
            export PREPARED_FROM
            printf '%s Reusing preparation from %s\n' "$(date -Is)" "$PREPARED_FROM"
            reuse_prepared "$PREPARED_FROM" "$run"
        elif [[ ! -f $run/data_contract.json ]]; then
            if [[ ! -f $packed/dataset_summary.json ]]; then
                printf '%s Packing %s into %s\n' "$(date -Is)" "$collection" "$packed"
                pack_dataset "$collection" "$packed"
            fi
            printf '%s Preparing CPU geometry and normalization\n' "$(date -Is)"
            prepare_dataset "$packed" "$run"
        fi
        if [[ -z ${GROOT_DECODED_VIDEO_CACHE_ROOT:-} && -f $packed/manifest.train.jsonl &&
            ! -f ${RGB_CACHE_DIR:-"$packed/decoded_rgb"}/ready/READY.json ]]; then
            prepare_rgb "$packed"
        fi
        export COLLECTION_DIR="$collection"
        train_model "$packed" "$run" "$base" "$@"
        ;;
esac
