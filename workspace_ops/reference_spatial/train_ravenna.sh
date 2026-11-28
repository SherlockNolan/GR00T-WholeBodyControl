#!/usr/bin/env bash
set -euo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd -- "$here/../.." && pwd)
if [[ ${1:-} == --help || ${1:-} == -h || $# -eq 0 ]]; then
    cat <<'USAGE'
Usage:
  train_ravenna.sh prepare DATASET_DIR RUN_DIR
  train_ravenna.sh train DATASET_DIR RUN_DIR BASE_MODEL [GPU_IDS] [EXTRA_TRAIN_ARGS...]

DATASET_DIR, RUN_DIR and BASE_MODEL are absolute paths.
GPU_IDS defaults to 0,1,2,3,4,5,6,7 and can be overridden for a short run.
Optional env: SPATIAL_PYTHON, GLOBAL_PAIRS (32), MAX_STEPS (50000),
              LEARNING_RATE (2e-5), SAVE_STEPS (5000), DATA_WORKERS (4),
              PREP_WORKERS (4).
W&B: WANDB_PROJECT (spatialvla-ravenna), WANDB_NAME, WANDB_ENTITY and WANDB_API_KEY.
WANDB_MODE=offline skips the online auth probe. WANDB_MODE=disabled disables W&B.
Additional train flags may include --resume-from-checkpoint or --swanlab-project.
USAGE
    exit 0
fi
if [[ $# -lt 3 || $2 != /* || $3 != /* ]]; then
    echo "Expected mode, absolute dataset directory and absolute run directory" >&2
    exit 2
fi
mode=$1
dataset=$2
run=$3
shift 3
python=${SPATIAL_PYTHON:-"$repo/.venv/bin/python"}
calibration="$dataset/camera_parameters.json"
prepared="$run/prepared_ravenna"
manifest="$prepared/manifest.jsonl"
feedback="$run/previous_feedback"
if [[ ! -f $dataset/dataset_summary.json || ! -f $dataset/manifest.train.jsonl || ! -f $calibration ]]; then
    echo "Run pack_ravenna_spatial.py on the downloaded collection first" >&2
    exit 1
fi
cd "$repo"
common=(--manifest "$manifest" --calibration "$calibration" --output "$run" --camera-spatial)
case $mode in
    prepare)
        if (( $# != 0 )); then exit 2; fi
        mkdir -p -- "$run"
        (
            flock -n 9
            sha256sum "$dataset/manifest.train.jsonl" "$calibration" > "$run/ravenna_source.current"
            if [[ -f $prepared/manifest.jsonl ]]; then
                cmp "$run/ravenna_source.current" "$run/ravenna_source.sha256"
            else
                scratch=$(mktemp -d "$run/.ravenna-prepare.XXXXXX")
                OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 "$python" "$here/prepare.py" \
                    --source-manifest "$dataset/manifest.train.jsonl" \
                    --output "$scratch/cache" --preserve-queries --workers "${PREP_WORKERS:-4}"
                cp -- "$run/ravenna_source.current" "$run/ravenna_source.sha256"
                mv -T -- "$scratch/cache" "$prepared"
                rmdir -- "$scratch"
            fi
            if [[ ! -f $run/data_contract.json ]]; then
                # Stage stats together so a failed CPU preparation can be retried.
                scratch=$(mktemp -d "$run/.ravenna-stats.XXXXXX")
                CUDA_VISIBLE_DEVICES="" "$python" "$here/train.py" \
                    --manifest "$manifest" --calibration "$calibration" \
                    --output "$scratch" --camera-spatial --prepare-only
                mv -- "$scratch"/camera_spatial_normalization.json \
                    "$scratch"/camera_spatial_loss_normalization.json \
                    "$scratch"/camera_parameters.json "$run/"
                mv -- "$scratch/data_contract.json" "$run/data_contract.json"
                rmdir -- "$scratch"
            fi
        ) 9>"$run/.ravenna_prepare.lock"
        ;;
    train)
        if [[ $# -lt 1 || $1 != /* || ! -d $1 ]]; then
            echo "Expected a local base-model directory" >&2
            exit 2
        fi
        base_model=$1
        shift
        gpu_ids=0,1,2,3,4,5,6,7
        if [[ $# -gt 0 && $1 != --* ]]; then
            gpu_ids=$1
            shift
        fi
        if [[ ! $gpu_ids =~ ^[0-9]+(,[0-9]+)*$ ]]; then
            echo "Expected a comma-separated list of GPU indices" >&2
            exit 2
        fi
        if [[ ! -f $manifest || ! -f $run/data_contract.json ]]; then
            echo "Run the prepare stage first" >&2
            exit 1
        fi
        sha256sum --check --status "$run/ravenna_source.sha256"
        IFS=, read -ra gpu_list <<< "$gpu_ids"
        declare -A seen
        for gpu in "${gpu_list[@]}"; do
            if [[ ${seen[$gpu]:-} ]]; then
                echo "Duplicate GPU index: $gpu" >&2
                exit 2
            fi
            seen[$gpu]=1
        done
        case ${WANDB_MODE:-online} in
            offline|disabled)
                export WANDB_MODE
                ;;
            *)
                if WANDB_MODE=online timeout -k 2s 12s \
                    "$python" "$here/g1_reference_spatial/wandb_logging.py" </dev/null >/dev/null 2>&1; then
                    export WANDB_MODE=online
                else
                    export WANDB_MODE=offline
                    echo "W&B authorization unavailable. Continuing with offline logging." >&2
                fi
                ;;
        esac
        echo "Starting ${#gpu_list[@]} training ranks with W&B mode $WANDB_MODE."
        export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$gpu_ids"
        exec "$python" -m torch.distributed.run --standalone --nproc-per-node "${#gpu_list[@]}" \
            "$here/train.py" "${common[@]}" --base-model "$base_model" --backbone gr00t \
            --global-batch-size "${GLOBAL_PAIRS:-32}" --max-steps "${MAX_STEPS:-50000}" \
            --learning-rate "${LEARNING_RATE:-2e-5}" --weight-decay 7e-5 \
            --save-steps "${SAVE_STEPS:-5000}" --workers "${DATA_WORKERS:-4}" \
            --feedback-root "$feedback" --wandb-project "${WANDB_PROJECT:-spatialvla-ravenna}" \
            --wandb-run "${WANDB_NAME:-$(basename -- "$run")}" "$@"
        ;;
    *)
        echo "Expected prepare or train" >&2
        exit 2
        ;;
esac
