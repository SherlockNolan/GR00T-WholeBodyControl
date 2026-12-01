#!/usr/bin/env bash
set -Eeuo pipefail

W=${WORK_ROOT:-/mnt/workspace/users/dtc/3d-vla/vla-work}
RUN=${RUN_OVERRIDE:-g1-spatial-recollect600-stereo320-current-gravityhands23-refanchor-full-demand12-fast-eb132-50k-20261019}
ROOT=$W/runs/$RUN
if test -e "$ROOT/OWNER_PAUSED"; then
  echo "Owner paused this run; explicit resume required: $ROOT/OWNER_PAUSED" >&2
  exit 75
fi
OUT=$W/outputs/$RUN
DATA=${DATA_OVERRIDE:-$W/incoming/digua_atomic_skills_20261018/gr00t600_stereo_currentstate_20261019/datasets}
TASKS=${TRAIN_TASKS:-1}
EXPECTED_EPISODES=${EXPECTED_EPISODES:-600}
FIRST_CACHE_STEP=${FIRST_CACHE_STEP:-5000}
[[ "$FIRST_CACHE_STEP" == 5000 ]]
REPO=${TRAIN_REPO_OVERRIDE:-$W/code_snapshots/Isaac-GR00T-spatial-g1_stereo600_full_state23_20261019}
RESOURCE=${TRAIN_RESOURCE_ROOT:-$W/incoming/digua_atomic_skills_20261018/resource_upgrade_20261019}
BASE=$W/models/huggingface/nvidia__GR00T-N1.7-3B
RESUME_CHECKPOINT=${TRAIN_RESUME_CHECKPOINT:-}
RESUME_STEP=${TRAIN_RESUME_STEP:-0}
if [[ -n "$RESUME_CHECKPOINT" ]]; then
  (( RESUME_STEP > 0 && RESUME_STEP < 50000 && RESUME_STEP % 5000 == 0 ))
  test "$(jq -r .global_step "$RESUME_CHECKPOINT/trainer_state.json")" -eq "$RESUME_STEP"
  test "$(jq -r .max_steps "$RESUME_CHECKPOINT/trainer_state.json")" -eq 50000
  for required in config.json optimizer.pt scheduler.pt trainer_state.json; do
    test -s "$RESUME_CHECKPOINT/$required"
  done
  for ((rank=0; rank<${TRAIN_SOURCE_GPU_COUNT:-4}; rank++)); do test -s "$RESUME_CHECKPOINT/rng_state_$rank.pth"; done
  BASE=$RESUME_CHECKPOINT
fi
GPU_GUARD=${TRAIN_GPU_GUARD_SCRIPT:-$W/incoming/digua_atomic_skills_20261018/workspace/scripts/guard_shared_export_gpu.py}
GPU_GUARD_MODE=${TRAIN_GPU_GUARD_MODE:-continuous}
[[ "$GPU_GUARD_MODE" == continuous || "$GPU_GUARD_MODE" == startup_only ]]
PY=$W/.pixi/envs/groot/bin/python
REQUESTED_GPUS=${TRAIN_GPUS:-auto}
GPU_COUNT=${TRAIN_GPU_COUNT:-4}
EXPECTED_HOST=${TRAIN_EXPECTED_HOST:-nb-8fvwwk5cke-0}
HOST_GPU_COUNT=${TRAIN_HOST_GPU_COUNT:-6}
[[ "$GPU_COUNT" == 4 || ( "$GPU_COUNT" == 2 && "$EXPECTED_HOST" == nb-0vbevnvfe4-0 && "$HOST_GPU_COUNT" == 2 ) ]]

test "$(hostname)" = "$EXPECTED_HOST"
test -s "$BASE/config.json"
test -s "$REPO/examples/G1Spatial/finetune_g1_spatial_receding_v2_temporal3_absolute_previous40.sh"

mkdir -p "$W/.locks" "$OUT/$RUN"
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
if [[ -n "${TRAIN_DATA_GATE:-}" ]]; then
  until test -s "$TRAIN_DATA_GATE"; do sleep 30; done
fi
if [[ -n "${TRAIN_EVAL_GATE:-}" ]]; then
  stage waiting_for_complete_preceding_evaluation
  until [[ "$(cat "$TRAIN_EVAL_GATE/status" 2>/dev/null || true)" == *' complete' ]]; do
    predecessor=$(cat "$TRAIN_EVAL_GATE/status" 2>/dev/null || true)
    [[ "$predecessor" != *failed* && "$predecessor" != *blocked* ]] || exit 30
    sleep 30
  done
  jq -e '.num_cases == 180 and (.tasks|length)==6 and all(.tasks[]; .num_cases==30 and .num_runtime_invalid==0)' \
    "$TRAIN_EVAL_GATE/report/results.json" >/dev/null
fi
for task in $TASKS; do
  [[ "$task" =~ ^[1-7]$ ]]
  test "$(jq -r .total_episodes "$DATA/task$task/meta/info.json")" -eq "$EXPECTED_EPISODES"
done
test ! -s "$ROOT/train.log"
# A fresh model has no self-generated checkpoint yet. Start with demonstrated
# previous, then ramp real feedback after this run's first saved checkpoint.
# Never relabel a historical model's predictions as checkpoint zero.
for ((lane=0; lane<${PSI0_CACHE_LANES:-1}; lane++)); do test ! -e "$ROOT/predicted_previous/lane$lane/manifest.json"; done
stage "waiting_for_${GPU_COUNT}_idle_gpus"

good=0
selected_gpus=''
allow_startup_cpu=${TRAIN_ALLOW_STARTUP_CPU_OVERLOAD:-0}
allow_shared_gpu=${TRAIN_ALLOW_SHARED_GPU:-0}
[[ "$allow_startup_cpu" == 0 || "$allow_startup_cpu" == 1 ]]
[[ "$allow_shared_gpu" == 0 || "$allow_shared_gpu" == 1 ]]
if [[ "$allow_shared_gpu" == 1 ]]; then
  [[ "$GPU_GUARD_MODE" == startup_only ]]
  [[ ( "$REQUESTED_GPUS" == 0,1,2,3 && "$EXPECTED_HOST" == nb-8fvwwk5cke-0 ) || ( "$REQUESTED_GPUS" == 0,1 && "$EXPECTED_HOST" == nb-0vbevnvfe4-0 && "$GPU_COUNT" == 2 ) ]]
fi
required_good=3
if [[ "$allow_startup_cpu" == 1 ]]; then required_good=1; fi
while ((good < required_good)); do
  row=$(vmstat 1 2 | tail -1)
  cpu=$(awk '{print 100-$15}' <<<"$row")
  runnable=$(awk '{print $1}' <<<"$row")
  blocked=$(awk '{print $2}' <<<"$row")
  load=$(awk '{print int($1)}' /proc/loadavg)
  mem=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)
  if ! candidate=$($PY - "$REQUESTED_GPUS" "$GPU_COUNT" "$HOST_GPU_COUNT" <<'PY'
import subprocess,sys,xml.etree.ElementTree as ET
import os
requested=sys.argv[1]
width,host_count=map(int,sys.argv[2:])
result=subprocess.run(['nvidia-smi','-q','-x'],capture_output=True,text=True,timeout=10,check=True)
root=ET.fromstring(result.stdout);gpus=root.findall('gpu')
if len(gpus)!=host_count:raise ValueError('Unexpected GPU count')
idle=[]
for gpu in gpus:
    used=gpu.findtext('fb_memory_usage/used','999999 MiB').split()[0]
    if os.environ.get('TRAIN_ALLOW_SHARED_GPU')=='1':
        free=int(gpu.findtext('fb_memory_usage/free','0 MiB').split()[0])
        idle.append(free>=int(os.environ.get('TRAIN_SHARED_GPU_MIN_FREE_MIB','98304')))
    else:idle.append(not gpu.findall('processes/process_info') and int(used)<=128)
if requested=='auto':groups=[[i for i,available in enumerate(idle) if available][:width]]
elif requested=='auto_contiguous':groups=[list(range(start,start+width)) for start in range(host_count-width+1)]
else:
    group=[int(x) for x in requested.split(',')]
    if len(group)!=width or len(set(group))!=width or any(i not in range(host_count) for i in group):
        raise ValueError('TRAIN_GPUS must select the requested number of distinct physical cards')
    groups=[group]
print(next((','.join(map(str,g)) for g in groups if len(g)==width and all(idle[i] for i in g)),''))
PY
  ); then candidate='';fi
  if ((blocked < 8 && mem > 67108864 && (allow_startup_cpu == 1 || (cpu < 60 && runnable < 96 && load < 96)))) && [[ -n "$candidate" ]]; then
    if [[ "$selected_gpus" == "$candidate" ]]; then good=$((good+1));
    else selected_gpus=$candidate;good=1;fi
  else selected_gpus='';good=0;fi
  ((good >= required_good)) || sleep 20
done
export SELECTED_TRAIN_GPUS="$selected_gpus"
export SELECTED_TRAIN_HOST="$EXPECTED_HOST"
"$PY" - "$ROOT" <<'PY'
import pathlib,json,os,sys,datetime
r=pathlib.Path(sys.argv[1]);gpus=[int(x) for x in os.environ['SELECTED_TRAIN_GPUS'].split(',')]
assignment={'host':os.environ['SELECTED_TRAIN_HOST'],'gpus':gpus,'checked_at':datetime.datetime.now().isoformat(),
            'admission':'three healthy idle samples, compute and graphics processes checked'}
if os.environ.get('TRAIN_ALLOW_STARTUP_CPU_OVERLOAD')=='1':
    assignment['admission']='explicit owner startup CPU-overload override; all selected GPUs idle; memory/D-state gates retained'
if os.environ.get('TRAIN_ALLOW_SHARED_GPU')=='1':
    assignment.update(owner_authorized_gpu_sharing=True,minimum_free_mib=98304,
        admission='explicit owner sharing of selected GPUs; free VRAM>=96GiB per GPU; RAM/blocked gates retained')
(r/'gpu_assignment.json').write_text(json.dumps(assignment,indent=2)+'\n')
if (r/'run_contract.json').is_file():
    d=json.loads((r/'run_contract.json').read_text());d['train_gpus']={os.environ['SELECTED_TRAIN_HOST']:gpus}
    (r/'run_contract.json').write_text(json.dumps(d,ensure_ascii=False,indent=2)+'\n')
PY

if [[ "${TRAIN_BACKBONE:-gr00t}" == psi0 ]]; then
  export PSI0_CHAIN_MODE=gr00t_parity PSI0_RUN_NAME_OVERRIDE="$RUN"
  export PSI0_DATA_OVERRIDE="$DATA" PSI0_ADMITTED_GPUS="$selected_gpus"
  bash "$W/scripts/queue_psi0_latestatomic_task200_after_groot50_remote.sh"
  exit 0
fi

paths=(); for task in $TASKS; do paths+=("$DATA/task$task"); done
dataset_path=$(IFS=:; printf '%s' "${paths[*]}")
source "$RESOURCE/training_env600.sh"
if [[ -n "$RESUME_CHECKPOINT" ]]; then
  export RESUME_FROM_CHECKPOINT=1 GROOT_RESUME_CHECKPOINT_PATH="$RESUME_CHECKPOINT" GROOT_EXPECTED_RESUME_STEP="$RESUME_STEP"
  # This is interrupted-run recovery, NOT a new tail LR schedule.
  unset GROOT_RESUME_TAIL_ORIGIN_STEP GROOT_RESUME_TAIL_INITIAL_LR GROOT_RESUME_TAIL_MIN_LR
  "$PY" - "$ROOT/feedback_step.json" "$RESUME_STEP" <<'PY'
import json,sys
from pathlib import Path
p=Path(sys.argv[1]);step=int(sys.argv[2]);assert not p.exists()
p.write_text(json.dumps({'global_step':step})+'\n')
PY
fi
guard_pid=''
cleanup() {
  local rc=$?
  if [[ -n "$guard_pid" ]]; then kill -TERM "$guard_pid" 2>/dev/null || true; wait "$guard_pid" 2>/dev/null || true; fi
  if ((rc)); then stage "failed:$rc"; fi
}
trap cleanup EXIT
if [[ "${TRAIN_PREVIOUS_INJECTION:-1}" == 1 || "${TRAIN_RTC_PREDICTED_PREFIX:-0}" == 1 ]]; then
  test ! -e "$ROOT/predicted_previous/lane0/manifest.json"
  G1_SPATIAL_FEEDBACK_GUARD_START_STEP=$((FIRST_CACHE_STEP+5000+500)) \
    bash "$RESOURCE/guard_previous600.sh" \
    "$RUN" "$ROOT/train.log" "$RESUME_STEP" &
  guard_pid=$!
fi
stage "launching_from_step_$RESUME_STEP"
cd "$REPO"
training_command=(bash examples/G1Spatial/finetune_g1_spatial_receding_v2_temporal3_absolute_previous40.sh \
  --base-model-path "$BASE" --dataset-path "$dataset_path" \
  --output-dir "$OUT" --experiment-name "$RUN")
# Admit only after the canonical three healthy idle samples above. The guard
# must not wrap the waiting controller and mistake existing users for a failure.
IFS=, read -ra selected_gpu_ids <<<"$selected_gpus"
for ((index=${#selected_gpu_ids[@]}-1; index>=0; index--)); do
  gpu=${selected_gpu_ids[$index]}
  host_guard=(); if ((index==0)); then host_guard=(--host-load-guard); fi
  if ((index==0)) && [[ "$allow_startup_cpu" == 1 ]]; then
    host_guard+=(--startup-cpu-grace-s 300 --startup-ready-log "$ROOT/train.log")
  fi
  if [[ "$allow_shared_gpu" == 1 ]]; then
    host_guard+=(--allow-shared-gpu)
    if ((index==0)); then host_guard+=(--allow-shared-host-thread-queues); fi
  fi
  ownership_guard=(); if [[ "$GPU_GUARD_MODE" == startup_only ]]; then ownership_guard=(--startup-only-gpu-check); fi
  training_command=("$PY" "$GPU_GUARD" \
    "${ownership_guard[@]}" \
    --gpu "$gpu" --status "$ROOT/train_guard$gpu.json" "${host_guard[@]}" -- "${training_command[@]}")
done
"${training_command[@]}" >>"$ROOT/train.log" 2>&1
test "$(jq -r .global_step "$OUT/$RUN/checkpoint-50000/trainer_state.json")" -eq 50000
"$PY" - "$ROOT" <<'PY'
import re,sys
from pathlib import Path
text=(Path(sys.argv[1])/'train.log').read_text(errors='replace')
values=[float(v) for v in re.findall(r"'component/metric/previous/predicted_fraction': ([0-9.eE+-]+)",text)]
if __import__('os').environ.get('TRAIN_RTC_ENABLED')=='1':
    prefix=[float(v) for v in re.findall(r"'component/metric/rtc/prefix_steps_mean': ([0-9.eE+-]+)",text)]
    assert len(prefix)>=100 and sum(prefix[-100:])/100>=15,'RTC prefix conditioning missing'
    if __import__('os').environ.get('TRAIN_RTC_PREDICTED_PREFIX')=='1':
        assert len(values)>=100 and sum(values[-100:])/100>=.096,'RTC predicted prefix injection below80% of12% target'
        assert not (Path(sys.argv[1])/'injection_guard_failure').exists(),'RTC prediction injection guard failed'
    else:
        assert not values,'External predicted cache metrics must not appear in demonstrated-prefix RTC run'
else:
    assert len(values)>=100 and sum(values[-100:])/100>=.096, 'Final rolling previous injection below80% of12% target'
    assert not (Path(sys.argv[1])/'injection_guard_failure').exists(),'Previous injection guard failed'
PY
stage complete

