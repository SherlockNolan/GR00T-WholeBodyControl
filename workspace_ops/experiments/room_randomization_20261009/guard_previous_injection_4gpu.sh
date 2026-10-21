#!/usr/bin/env bash
set -Eeuo pipefail

W=/mnt/workspace/users/dtc/3d-vla/vla-work
RUN=${1:?run required}
LOG=${2:?training log required}
RESUME_STEP=${3:?resume step required}
ROOT=$W/runs/$RUN
CONTROLLER=$(cat "$ROOT/train_controller_4gpu.pid" 2>/dev/null || cat "$ROOT/train.pid")
TARGET=${G1_SPATIAL_FEEDBACK_FRACTION:-0.12}
START_STEP=${G1_SPATIAL_FEEDBACK_GUARD_START_STEP:-5500}
test "$(hostname)" = nb-8fvwwk5cke-0
[[ "$(ps -p "$CONTROLLER" -o args=)" == *train_room_random200_4gpu.sh* || "$(ps -p "$CONTROLLER" -o args=)" == *resume_g1_room2000_tail20k_previous18_warmcache_4gpu_20261011.sh* || "$(ps -p "$CONTROLLER" -o args=)" == *start_g1_room50_nested_demand12_4gpu_20261012.sh* ]]
exec >>"$ROOT/injection_guard.log" 2>&1

# Evaluate 500 optimizer steps (50 metric reports) against the configured target.  After a
# resumed run, allow 500 steps for initialization, then enforce 80% of target.
# Two bad windows stop only this run's exact torchrun process.
bad=0
last_checked=0
while :; do
  status=$(cat "$ROOT/status" 2>/dev/null || true)
  [[ "$status" == *' complete' || "$status" == *failed* ]] && exit 0
  if test -s "$LOG"; then
    result=$("$W/.pixi/envs/groot/bin/python" - "$LOG" <<'PY'
import re,sys
with open(sys.argv[1],'rb') as f:
    f.seek(max(0,f.seek(0,2)-8_000_000))
    s=f.read().decode(errors='ignore')
fractions=[float(v) for v in re.findall(r"'component/metric/previous/predicted_fraction': ([0-9.eE+-]+)",s)]
steps=[int(float(v)) for v in re.findall(r"'component/metric/consistency/trainer_step': ([0-9.eE+-]+)",s)]
recent=fractions[-50:]
print(steps[-1] if steps else 0,len(recent),sum(recent)/len(recent) if recent else 0)
PY
    )
    read -r step count mean <<<"$result"
    printf '%s step=%s samples=%s mean_previous=%s\n' "$(date -Is)" "$step" "$count" "$mean"
    threshold=$(awk -v target="$TARGET" 'BEGIN {print target*0.8}')
    # Count independent 500-step windows, not repeated polls of one window.
    if ((step < START_STEP || step < RESUME_STEP+500 || count < 50 || step < last_checked+500)); then
      sleep 60
      continue
    fi
    last_checked=$step
    if
       awk -v x="$mean" -v floor="$threshold" 'BEGIN {exit !(x < floor)}'; then
      bad=$((bad+1))
    else
      bad=0
    fi
    if ((bad >= 2)); then
      trainer=$(ps -eo pid=,args= | awk -v run="$RUN" '$0 ~ /torchrun/ && index($0,run) && $0 !~ /awk/ {print $1}')
      [[ "$trainer" =~ ^[0-9]+$ ]] || exit 74
      args=$(ps -p "$trainer" -o args=)
      [[ "$args" == *torchrun* && "$args" == *"$RUN"* ]] || exit 74
      printf '%s below_%s_fraction_stopping_exact_pid=%s\n' "$(date -Is)" "$threshold" "$trainer" | tee "$ROOT/injection_guard_failure"
      kill -TERM "$trainer"
      exit 75
    fi
  fi
  sleep 60
done
