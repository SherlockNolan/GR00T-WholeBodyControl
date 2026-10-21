#!/usr/bin/env bash
set -Eeuo pipefail

W=/mnt/workspace/users/dtc/3d-vla/vla-work
RUN=${RUN_OVERRIDE:-g1-spatial-room50-nested-uniform-demand12-batch132-50k-20261012}
ROOT=$W/runs/$RUN
OUT=$W/outputs/$RUN
DATA=${DATA_OVERRIDE:-$W/training_views/g1_room_random50_nested_20261011/datasets}
TASKS=${TRAIN_TASKS:-1 2 3 4 5 6}
EXPECTED_EPISODES=${EXPECTED_EPISODES:-50}
FIRST_CACHE_STEP=${FIRST_CACHE_STEP:-5000}
[[ "$FIRST_CACHE_STEP" == 5000 ]]
REPO=$W/code_snapshots/Isaac-GR00T-spatial-g1_uniform_feedback_swr_20261008
BASE=$W/models/huggingface/nvidia__GR00T-N1.7-3B
PY=$W/.pixi/envs/groot/bin/python

test "$(hostname)" = nb-8fvwwk5cke-0
test -s "$BASE/config.json"
test -s "$REPO/examples/G1Spatial/finetune_g1_spatial_receding_v2_temporal3_absolute_previous40.sh"

mkdir -p "$ROOT/feedback_requests" "$ROOT/predicted_previous" "$W/.locks" "$OUT/$RUN"
exec 9>"$W/.locks/$RUN.lock"
flock -n 9 || exit 73
exec >"$ROOT/train_controller.log" 2>&1
stage() { printf '%s %s\n' "$(date -Is)" "$1" | tee "$ROOT/status"; }
trap 'rc=$?; if ((rc)); then stage "failed:$rc"; fi' EXIT
printf '%s\n' "$$" >"$ROOT/train.pid"
if test -s "$ROOT/run_contract.json"; then
  "$PY" - "$W" "$ROOT/run_contract.json" <<'PY'
import hashlib,json,sys
from pathlib import Path
w, path = map(Path, sys.argv[1:])
contract = json.loads(path.read_text())
for section in ('file_sha256', 'training_code_sha256'):
    for relative, expected in contract.get(section, {}).items():
        actual = hashlib.sha256((w / relative).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f'Training contract code mismatch: {relative}')
print('Training contract code hashes verified', flush=True)
PY
fi
stage waiting_for_validated_datasets
until test -s "$DATA/READY"; do sleep 30; done
for task in $TASKS; do
  [[ "$task" =~ ^[1-7]$ ]]
  test "$(jq -r .total_episodes "$DATA/task$task/meta/info.json")" -eq "$EXPECTED_EPISODES"
done
test ! -s "$ROOT/train.log"
# A fresh model has no self-generated checkpoint yet. Start with demonstrated
# previous, then ramp real feedback after this run's first saved checkpoint.
# Never relabel a historical model's predictions as checkpoint zero.
for lane in 0 1; do test ! -e "$ROOT/predicted_previous/lane$lane/manifest.json"; done
stage waiting_for_four_idle_gpus

good=0
while ((good < 3)); do
  row=$(vmstat 1 2 | tail -1)
  cpu=$(awk '{print 100-$15}' <<<"$row")
  runnable=$(awk '{print $1}' <<<"$row")
  blocked=$(awk '{print $2}' <<<"$row")
  load=$(awk '{print int($1)}' /proc/loadavg)
  mem=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)
  if ((cpu < 60 && runnable < 96 && blocked < 8 && load < 96 && mem > 67108864)) &&
     test -z "$(nvidia-smi -i 0,1,2,3 --query-compute-apps=pid --format=csv,noheader,nounits)"; then
    good=$((good+1))
  else good=0; fi
  ((good >= 3)) || sleep 20
done

paths=(); for task in $TASKS; do paths+=("$DATA/task$task"); done
dataset_path=$(IFS=:; printf '%s' "${paths[*]}")
export CUDA_VISIBLE_DEVICES=0,1,2,3 NUM_GPUS=4 USE_DDP=1 MASTER_PORT=29986
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
export PYTHONNOUSERSITE=1 NO_ALBUMENTATIONS_UPDATE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export HF_HOME=$W/.cache/huggingface TORCH_HOME=$W/.cache/torch
export GROOT_BACKBONE_INIT_CONFIG_MODEL=$W/models/huggingface/cosmos_config_only
export GROOT_BACKBONE_PROCESSOR_MODEL=$W/models/huggingface/cosmos_config_only
export GROOT_DISABLE_UNUSED_DEEPSPEED=1 GROOT_DDP_FIND_UNUSED_PARAMETERS=1 PYTHONPATH=$REPO
export GROOT_RANK_STARTUP_STAGGER_SECONDS=20 GROOT_MODEL_INITIALIZATION_LOCK=$ROOT/model_initialization.lock
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True PATH=$W/.pixi/envs/groot/bin:$PATH
export GLOBAL_BATCH_SIZE=132 GRADIENT_ACCUMULATION_STEPS=1 MAX_STEPS=50000
export SAVE_STEPS=5000 SAVE_TOTAL_LIMIT=12 LOGGING_STEPS=10 GROOT_ENFORCE_CONFIGURED_BATCH=1
export LEARNING_RATE=2e-5 LR_SCHEDULER_TYPE=cosine_with_min_lr LR_SCHEDULER_MIN_LR=0
export WARMUP_RATIO=0.02 WEIGHT_DECAY=7e-5 DATALOADER_NUM_WORKERS=8 SHARD_SIZE=1024 NUM_SHARDS_PER_EPOCH=100000 EPISODE_SAMPLING_RATE=1.0
export RUN_STATS=0 USE_WANDB=1 TUNE_VISUAL=0 TUNE_LLM=0 G1_ACTION_HEAD_ONLY=1
export G1_SPATIAL_ADAPTIVE_IMPORTANCE_SAMPLING=0 G1_SPATIAL_GRASP_PAIR_REPEAT=1
unset G1_SPATIAL_IMPORTANCE_STATE_PATH G1_SPATIAL_IMPORTANCE_GRANULARITY RESUME_FROM_CHECKPOINT GROOT_RESUME_CHECKPOINT_PATH GROOT_EXPECTED_RESUME_STEP
export G1_SPATIAL_PREDICTED_PREVIOUS_CACHE=$ROOT/predicted_previous/lane0:$ROOT/predicted_previous/lane1
export G1_SPATIAL_FEEDBACK_REQUESTS=$ROOT/feedback_requests G1_SPATIAL_FEEDBACK_STEP_PATH=$ROOT/feedback_step.json
export G1_SPATIAL_FEEDBACK_FRACTION=0.12 G1_SPATIAL_FEEDBACK_PREFETCH_MARGIN=0.08 G1_SPATIAL_FEEDBACK_REQUIRE_LATEST_CHECKPOINT=0
export G1_SPATIAL_FEEDBACK_LOOKAHEAD_STEPS=500 G1_SPATIAL_FEEDBACK_MAX_AGE=6500 G1_SPATIAL_FEEDBACK_PRODUCER_MAX_AGE=6500
export G1_SPATIAL_PREDICTED_PREVIOUS_RAMP_START_STEP=$FIRST_CACHE_STEP G1_SPATIAL_PREDICTED_PREVIOUS_RAMP_STEPS=5000 G1_SPATIAL_PREDICTED_PREVIOUS_PROBABILITY=0
export G1_SPATIAL_PREVIOUS_POSITION_NOISE_STD_M=0.03 G1_SPATIAL_PREVIOUS_POSITION_NOISE_CLIP_M=0.09
export G1_SPATIAL_PREVIOUS_ROTATION_NOISE_STD_RAD=0.075 G1_SPATIAL_PREVIOUS_ROTATION_NOISE_CLIP_RAD=0.225
export G1_SPATIAL_PREVIOUS_WRIST_NOISE_STD_RAD=0.03 G1_SPATIAL_PREVIOUS_WRIST_NOISE_CLIP_RAD=0.09
export G1_SPATIAL_PREVIOUS_HAND_JOINT_NOISE_STD_RAD=0.045 G1_SPATIAL_PREVIOUS_HAND_JOINT_NOISE_CLIP_RAD=0.15
export WANDB_MODE=offline WANDB_PROJECT=g1-vla-six-task-absolute-spatial WANDB_NAME=$RUN WANDB_RUN_ID=$RUN WANDB_RESUME=never WANDB_SILENT=true
unset G1_SPATIAL_MOE G1_SPATIAL_MOE_ENABLED
stage launching_from_step_zero
cd "$REPO"
G1_SPATIAL_FEEDBACK_GUARD_START_STEP=$((FIRST_CACHE_STEP+5500)) \
  bash "$W/experiments/room_randomization_20261009/guard_previous_injection_4gpu.sh" "$RUN" "$ROOT/train.log" 0 &
guard_pid=$!
trap 'rc=$?; kill "$guard_pid" 2>/dev/null || true; if ((rc)); then stage "failed:$rc"; fi' EXIT
bash examples/G1Spatial/finetune_g1_spatial_receding_v2_temporal3_absolute_previous40.sh \
  --base-model-path "$BASE" --dataset-path "$dataset_path" \
  --output-dir "$OUT" --experiment-name "$RUN" >>"$ROOT/train.log" 2>&1
test "$(jq -r .global_step "$OUT/$RUN/checkpoint-50000/trainer_state.json")" -eq 50000
test ! -e "$ROOT/injection_guard_failure"
"$PY" - "$ROOT" <<'PY'
import json,re,sys
from pathlib import Path
r=Path(sys.argv[1]);s=(r/'train.log').read_text(errors='replace')
values=[float(v) for v in re.findall(r"'component/metric/previous/predicted_fraction': ([0-9.eE+-]+)",s)]
assert len(values)>=50 and sum(values[-50:])/50>=0.096, 'Final feedback window failed'
for lane in ('lane0','lane1'):
    m=json.loads((r/'predicted_previous'/lane/'manifest.json').read_text())
    assert 0<=50000-int(m['feedback_policy']['latest_checkpoint_step'])<=6500
PY
stage complete
