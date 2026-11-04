#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
workspace_root="${WORKSPACE_ROOT:-$(cd "$repo_root/.." && pwd)}"
runtime_repo="${GROOT_SPATIAL_RUNTIME_REPO:-$repo_root}"
default_pixi_manifest="$workspace_root/pixi.vla.toml"
if [ ! -f "$default_pixi_manifest" ]; then
    default_pixi_manifest="$workspace_root/pixi.toml"
fi
pixi_manifest="${PIXI_MANIFEST_PATH:-$default_pixi_manifest}"
pixi_bin="${PIXI_BIN:-pixi}"
groot_repo="${GROOT_SPATIAL_REPO:-$workspace_root/Isaac-GR00T-spatial-g1}"
model_path="${GROOT_SPATIAL_V2_MODEL_PATH:-}"
lowlevel_onnx="${CHECKPOINT_PATH:-}"
runtime_manifest="${GROOT_SPATIAL_V2_RUNTIME_MANIFEST:-}"
gripper_template_version="${GROOT_SPATIAL_V2_GRIPPER_TEMPLATE_VERSION:-}"
robot_config="${G1_ROBOT_CONFIG:-}"
policy_host="${GROOT_SPATIAL_V2_POLICY_HOST:-127.0.0.1}"
policy_port="${GROOT_SPATIAL_V2_POLICY_PORT:-5555}"
task="${GROOT_SPATIAL_V2_TASK:-pick up the bottle}"
gpu="${GROOT_SPATIAL_GPU:-0}"
policy_log="${GROOT_SPATIAL_V2_POLICY_LOG:-$repo_root/logs/g1_spatial_receding_v2_policy_server.log}"
external_policy_server="${GROOT_SPATIAL_V2_EXTERNAL_POLICY_SERVER:-false}"
tracker_window_horizon="${G1_SPATIAL_V2_TRACKER_WINDOW_HORIZON:-10}"
case "$tracker_window_horizon" in
    10) vla_prediction_horizon=45 ;;
    20) vla_prediction_horizon=70 ;;
    30) vla_prediction_horizon=80 ;;
    *) echo "[g1-vla-v2] unsupported tracker horizon: $tracker_window_horizon" >&2; exit 2 ;;
esac

for value_name in model_path lowlevel_onnx runtime_manifest gripper_template_version robot_config; do
    if [ -z "${!value_name}" ]; then
        echo "[g1-vla-v2] required setting is empty: $value_name" >&2
        exit 2
    fi
done
if [ ! -f "$pixi_manifest" ] || [ ! -d "$groot_repo" ] || [ ! -d "$model_path" ] \
    || [ ! -f "$lowlevel_onnx" ] || [ ! -f "$runtime_manifest" ]; then
    echo "[g1-vla-v2] a required pixi/repository/checkpoint/manifest path does not exist" >&2
    exit 2
fi
if command -v "$pixi_bin" >/dev/null 2>&1; then
    groot_python_cmd=("$pixi_bin" run --manifest-path "$pixi_manifest" -e groot python)
    clot_python_cmd=("$pixi_bin" run --manifest-path "$pixi_manifest" -e clot python)
    clot_python="$("$pixi_bin" run --manifest-path "$pixi_manifest" -e clot which python)"
else
    # Some offline deployments retain the resolved pixi prefixes but not the
    # pixi CLI binary. Running their exact interpreters remains inside those
    # locked environments and never falls back to Conda or system CUDA.
    groot_python="$workspace_root/.pixi/envs/groot/bin/python"
    clot_python="$workspace_root/.pixi/envs/clot/bin/python"
    groot_python_cmd=("$groot_python")
    clot_python="$workspace_root/.pixi/envs/clot/bin/python"
    clot_python_cmd=("$clot_python")
fi
if [ ! -x "$clot_python" ]; then
    echo "[g1-vla-v2] clot pixi Python is unavailable" >&2
    exit 2
fi

requested_rollout_profile="${G1_MUJOCO_RUNTIME_PROFILE:-}"
lowlevel_validation_json="$(
    PYTHONPATH="$repo_root${PYTHONPATH:+:$PYTHONPATH}" "${clot_python_cmd[@]}" \
        "$repo_root/scripts/validate_g1_lowlevel_receding_v2_deployment.py" \
        "$lowlevel_onnx"
)"
readarray -t simulation_rollout_contract < <(
    VALIDATION_JSON="$lowlevel_validation_json" "${clot_python_cmd[@]}" -c \
        'import json, os; r=json.loads(os.environ["VALIDATION_JSON"])["simulation_rollout_contract"]; print(r["profile"]); print(r["sim_fps"]); print(r["control_decimation"]); print(str(bool(r["hardware_ankle_limits_enabled"])).lower()); print(str(bool(r["disable_nativeccd"])).lower())'
)
rollout_profile="${requested_rollout_profile:-${simulation_rollout_contract[0]}}"
simulation_fps="${simulation_rollout_contract[1]}"
control_decimation="${simulation_rollout_contract[2]}"
simulation_hardware_ankle_limits="${simulation_rollout_contract[3]}"
disable_nativeccd="${G1_CONTACT_DISABLE_NATIVECCD:-${simulation_rollout_contract[4]}}"
case "$rollout_profile" in
    g1_digua_bottle_preview_final_20260922_v1|g1_digua_native_preview_final_20260922_v1) ;;
    *) echo "[g1-vla-v2] unsupported explicit rollout profile: $rollout_profile" >&2; exit 2 ;;
esac
echo "[g1-vla-v2] rollout_profile=$rollout_profile physics=${simulation_fps}Hz/${control_decimation} hardware_ankle_limits=$simulation_hardware_ankle_limits nativeccd_disabled=$disable_nativeccd"

cd "$repo_root"
if [[ "$external_policy_server" == "1" || "$external_policy_server" == "true" || "$external_policy_server" == "yes" ]]; then
    echo "[g1-vla-v2] using externally managed policy server at ${policy_host}:${policy_port}"
else
PYTHONPATH="$repo_root${PYTHONPATH:+:$PYTHONPATH}" "${clot_python_cmd[@]}" \
    scripts/validate_g1_spatial_vla_receding_v2_runtime.py \
    --runtime-manifest "$runtime_manifest" \
    --vla-checkpoint "$model_path" \
    --lowlevel-onnx "$lowlevel_onnx" \
    --gripper-template-version "$gripper_template_version" >/dev/null

mkdir -p "$(dirname "$policy_log")"
echo "[g1-vla-v2] validated ${vla_prediction_horizon}/${tracker_window_horizon} ABI; starting v2 policy server"
(
    cd "$groot_repo"
    CUDA_VISIBLE_DEVICES="$gpu" "${groot_python_cmd[@]}" -m gr00t.eval.run_gr00t_server \
        --model-path "$model_path" \
        --embodiment-tag new_embodiment \
        --device cuda:0 \
        --host "$policy_host" \
        --port "$policy_port" \
        --strict
) >"$policy_log" 2>&1 &
policy_pid=$!

cleanup() {
    if kill -0 "$policy_pid" 2>/dev/null; then
        kill "$policy_pid" 2>/dev/null || true
        wait "$policy_pid" 2>/dev/null || true
    fi
}
trap cleanup EXIT INT TERM

ready=0
for _ in $(seq 1 "${GROOT_SPATIAL_V2_POLICY_READY_ATTEMPTS:-600}"); do
    if ! kill -0 "$policy_pid" 2>/dev/null; then
        echo "[g1-vla-v2] policy server exited; see $policy_log" >&2
        tail -n 80 "$policy_log" >&2 || true
        exit 1
    fi
    if "$clot_python" - "$policy_host" "$policy_port" <<'PY' >/dev/null 2>&1
import socket
import sys
with socket.create_connection((sys.argv[1], int(sys.argv[2])), timeout=0.2):
    pass
PY
    then
        ready=1
        break
    fi
    sleep 1
done
if [ "$ready" != 1 ]; then
    echo "[g1-vla-v2] policy server readiness timed out; see $policy_log" >&2
    exit 1
fi
fi

if [[ "$external_policy_server" == "1" || "$external_policy_server" == "true" || "$external_policy_server" == "yes" ]]; then
    # The external server may use a non-GR00T checkpoint layout (for example
    # Psi0/OpenPI).  Its adapter owns loading the weights, so retain the
    # explicitly supplied, manifest-bound identity instead of hashing the
    # compatibility MODEL_PATH directory below.
    vla_hash="${GROOT_SPATIAL_V2_VLA_CHECKPOINT_SHA256:-}"
    if [ -z "$vla_hash" ]; then
        echo "[g1-vla-v2] external policy server requires GROOT_SPATIAL_V2_VLA_CHECKPOINT_SHA256" >&2
        exit 2
    fi
else
vla_hash="$("${clot_python_cmd[@]}" - "$model_path" <<'PY'
import sys
from humanoidverse.utils.g1_spatial_vla_receding_v2_contract import sha256_artifact
print(sha256_artifact(sys.argv[1]))
PY
)"
fi

echo "[g1-vla-v2] policy ready; starting 50 Hz current-inclusive tracker"
env \
    MUJOCO_GL="${GROOT_SPATIAL_RUNTIME_MUJOCO_GL:-${MUJOCO_GL:-egl}}" \
    PYOPENGL_PLATFORM="${GROOT_SPATIAL_RUNTIME_PYOPENGL_PLATFORM:-${PYOPENGL_PLATFORM:-egl}}" \
    MUJOCO_EGL_DEVICE_ID="${GROOT_SPATIAL_RUNTIME_MUJOCO_EGL_DEVICE_ID-${MUJOCO_EGL_DEVICE_ID:-}}" \
    CUDA_VISIBLE_DEVICES="${GROOT_SPATIAL_RUNTIME_CUDA_VISIBLE_DEVICES-${CUDA_VISIBLE_DEVICES:-}}" \
    LD_LIBRARY_PATH="${GROOT_SPATIAL_RUNTIME_LD_LIBRARY_PATH:-${LD_LIBRARY_PATH:-}}" \
    MOTION_REQUEST_PYTHON="$clot_python" \
    CHECKPOINT_PATH="$lowlevel_onnx" \
    G1_HARDWARE_ANKLE_LIMITS_ENABLED="$simulation_hardware_ankle_limits" \
    G1_MUJOCO_SIM_FPS="$simulation_fps" \
    G1_MUJOCO_CONTROL_DECIMATION="$control_decimation" \
    G1_CONTACT_DISABLE_NATIVECCD="$disable_nativeccd" \
    POLICY_CONTROL_GAINS_SOURCE=checkpoint \
    GROOT_LOWLEVEL_ORT_INTRA_OP_THREADS=8 \
    GROOT_LOWLEVEL_ORT_INTER_OP_THREADS=1 \
    G1_ROBOT_CONFIG="$robot_config" \
    GROOT_SPATIAL_VLA_CONTROL_ENABLED=false \
    GROOT_SPATIAL_VLA_RECEDING_V2_ENABLED=true \
    GROOT_SPATIAL_V2_RUNTIME_MANIFEST="$runtime_manifest" \
    GROOT_SPATIAL_V2_VLA_CHECKPOINT_SHA256="$vla_hash" \
    GROOT_SPATIAL_V2_GRIPPER_TEMPLATE_VERSION="$gripper_template_version" \
    GROOT_SPATIAL_V2_POLICY_HOST="$policy_host" \
    GROOT_SPATIAL_V2_POLICY_PORT="$policy_port" \
    GROOT_SPATIAL_V2_POLICY_TIMEOUT_MS="${GROOT_SPATIAL_V2_POLICY_TIMEOUT_MS:-15000}" \
    GROOT_SPATIAL_V2_TASK="$task" \
    GROOT_SPATIAL_VLA_REALTIME="${GROOT_SPATIAL_VLA_REALTIME:-1}" \
    GROOT_SPATIAL_VLA_STAND_REFERENCE_FROM_MOTION_FRAME0=true \
    GROOT_NATIVE_SONIC_CONTROL_ENABLED=false \
    G1_NATIVE_CONTROL_ENABLED=false \
    GROOT_SPATIAL_REQUIRE_EGO_IMAGE="${GROOT_SPATIAL_REQUIRE_EGO_IMAGE:-1}" \
    GROOT_SPATIAL_EGO_WIDTH="${GROOT_SPATIAL_EGO_WIDTH:-320}" \
    GROOT_SPATIAL_EGO_HEIGHT="${GROOT_SPATIAL_EGO_HEIGHT:-320}" \
    USE_MOTION_SERVER=0 \
    PICK_PLACE_SEQUENCE_ENABLED=false \
    PICK_PLACE_USE_INITIAL_MOTION_FILE=true \
    MOTION_FILE="${GROOT_SPATIAL_BOOTSTRAP_MOTION_FILE:-data/kimodo_motions/g1/bootstrap_default_stand_23dof.pkl}" \
    MOTION_TIME_ADVANCE_ENABLED=false \
    PICK_PLACE_CLOSE_JOINT_PID_ENABLED=false \
    WEB_UI_ENABLED="${WEB_UI_ENABLED:-false}" \
    MUJOCO_RENDER="${MUJOCO_RENDER:-false}" \
    bash "$runtime_repo/run_urci_g1_gripper_runtime.sh"
