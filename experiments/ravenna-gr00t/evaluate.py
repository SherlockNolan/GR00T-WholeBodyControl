"""Evaluate a held-out Ravenna scene with live Isaac Sim RGB and ScaleGen physics."""

import argparse
import csv
import hashlib
import json
import math
import os
import re
import secrets
import signal
import socket
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
from pathlib import Path

import zmq

from g1_reference_spatial.transport import MsgSerializer

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
RGB_RENDERER = "Isaac Sim RTX RealTimePathTracing"
ACTION_REJECTIONS = {
    "Invalid/divergent camera-Spatial reference",
    "Reference angular step exceeds90deg/20ms",
    "Reference linear step exceeds1m/20ms",
    "Non-finite world reference",
}
LAUNCH_RUNTIME = r"""
python() {
    if [[ "$1 $2 $3" == "-u -m scalegen.urci_gripper" ]]; then
        shift 3
        "$MOTION_REQUEST_PYTHON" -u "$RAVENNA_EVAL_RUNTIME" "$@"
    else
        "$MOTION_REQUEST_PYTHON" "$@"
    fi
}
export -f python
exec bash "$SCALEGEN_ROOT/src/scalegen/runtime_launchers/run_urci_g1_gripper_runtime.sh"
"""


def read_json(path):
    return json.loads(path.read_text())


def save_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")


def prepare_scene(args, output, resident_renderer=None, policy_session=None):
    with (args.packed / "manifest.val.jsonl").open() as stream:
        entries = map(json.loads, stream)
        entry = next((row for row in entries if args.episode in (None, row["episode_id"])), None)
    if entry is None or set(entry["images"]) != {"mono"}:
        raise ValueError("Select a monocular episode from manifest.val.jsonl")
    identity = read_json(args.packed / Path(entry["dense_npz"]).parent / "episode.json")
    replay = Path(identity["replay"])
    parts = replay.parts
    source = args.collection.joinpath(*parts[parts.index("rollouts"):-1])
    calibration = args.checkpoint / "camera_parameters.json"
    if hashlib.sha256(calibration.read_bytes()).hexdigest() != entry["calibration_sha256"]:
        raise ValueError("The held-out episode calibration differs from the checkpoint")
    if not (args.checkpoint / "CAMERA_RUNTIME_READY.json").is_file():
        raise ValueError("The checkpoint is still being saved or has no camera runtime metadata")
    source_rgb = args.collection / "rendered" / "episodes" / entry["episode_id"] / "render.json"
    render = read_json(source_rgb)
    if (
        render["renderer"] != RGB_RENDERER
        or render["scene_profile"] != "ravenna"
        or Path(render["source"]) != replay
        or render["fps"] != 10
        or [render["width"], render["height"]]
        != read_json(calibration)["eyes"]["mono"]["source_resolution_wh"]
    ):
        raise ValueError("The held-out episode does not have matching Ravenna Isaac RGB provenance")
    source_runtime = source / "runtime"
    runtime = output / "runtime"
    runtime.mkdir()
    scene = ET.parse(source_runtime / "scene_with_authored_assets.xml")
    for element in scene.iter():
        asset = element.get("file")
        if not asset or Path(asset).is_file():
            continue
        asset_parts = Path(asset).parts
        if "assets" not in asset_parts:
            raise FileNotFoundError(asset)
        local = args.scalegen.joinpath(*asset_parts[asset_parts.index("assets"):])
        if not local.is_file():
            raise FileNotFoundError(local)
        element.set("file", str(local))
    scene.write(runtime / "scene.xml", encoding="utf-8")
    metadata = source_runtime / "scene_metadata_with_semantic_aliases.json"
    plan = read_json(source_runtime / "interactive_task_segments.runtime.json")
    plan["execution_context"]["scene_metadata_path"] = str(metadata)
    # The task plan is consumed solely by the post-rollout scorer.
    save_json(runtime / "interactive_task_segments.runtime.json", plan)
    manifest = output / "runtime_manifest.json"
    save_json(manifest, {
        "camera_calibration": str(calibration),
        "evaluation_session": policy_session,
        "isaac_renderer": {
            "python": str(args.isaac_python),
            "materials": str(args.render_materials),
            "seed": int(render["seed"]),
            "source_metadata": str(source_rgb),
            "device": args.render_device_index if args.render_device_index is not None else args.gpu,
            "timeout": args.timeout,
            **(resident_renderer or {}),
        },
        "keypoint_names": [
            "pelvis", "left_hand_link", "right_hand_link", "head_link",
            "left_ankle_roll_link", "right_ankle_roll_link",
        ],
    })
    return entry, identity, source_runtime, runtime, metadata, manifest


def wait_for_policy(server, port, timeout):
    deadline = time.monotonic() + timeout
    with zmq.Context() as context:
        while time.monotonic() < deadline and (server is None or server.poll() is None):
            with context.socket(zmq.REQ) as client:
                client.linger = 0
                client.connect(f"tcp://127.0.0.1:{port}")
                client.send(MsgSerializer.to_bytes({"endpoint": "ping"}))
                if client.poll(1000):
                    response = MsgSerializer.from_bytes(client.recv())
                    if response.get("status") == "ok":
                        return
    raise RuntimeError("Policy server failed to start. See logs/policy.log.")


def reset_policy(port, seed, timeout, session=None):
    options = {"evaluation_seed": seed}
    if session is not None:
        options["evaluation_session"] = session
    with zmq.Context() as context, context.socket(zmq.REQ) as client:
        client.linger = 0
        client.connect(f"tcp://127.0.0.1:{port}")
        client.send(MsgSerializer.to_bytes({
            "endpoint": "reset", "data": {"options": options},
        }))
        if not client.poll(int(timeout * 1000)):
            raise TimeoutError("Policy did not reset for the next scene")
        reply = MsgSerializer.from_bytes(client.recv())
        if reply.get("evaluation_seed") != seed:
            raise RuntimeError(f"Policy failed to reset: {reply}")


def stop_process(process, timeout=10):
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        process.wait()
        return
    try:
        process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()


@contextmanager
def gpu_samples(output):
    path = output / "metrics" / "gpu.csv"
    command = [
        "nvidia-smi",
        "--query-gpu=timestamp,index,memory.used,memory.free,utilization.gpu",
        "--format=csv",
        "-lms",
        "250",
    ]
    with path.open("w") as stream:
        process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT,
                                   start_new_session=True)
        try:
            yield
        finally:
            stop_process(process)
            summarize_gpu_samples(path)


def summarize_gpu_samples(path):
    devices = {}
    with path.open() as stream:
        for row in csv.DictReader(stream, skipinitialspace=True):
            if not row.get("memory.free [MiB]") or not row["memory.free [MiB]"].endswith(" MiB"):
                continue
            used = int(row["memory.used [MiB]"].split()[0])
            free = int(row["memory.free [MiB]"].split()[0])
            stats = devices.setdefault(row["index"], {
                "initial_used_mib": used, "peak_used_mib": used, "min_free_mib": free,
            })
            stats["peak_used_mib"] = max(stats["peak_used_mib"], used)
            stats["min_free_mib"] = min(stats["min_free_mib"], free)
    save_json(path.with_suffix(".json"), devices)


def policy_environment(args):
    env = os.environ | {
        "CUDA_VISIBLE_DEVICES": str(args.gpu),
        "HF_HUB_OFFLINE": "1",
        "OMP_NUM_THREADS": "2",
        "OPENBLAS_NUM_THREADS": "2",
        "PYTHONPATH": os.pathsep.join([str(REPO / "src"), str(REPO)]),
    }
    if args.cosmos:
        env["GROOT_BACKBONE_INIT_CONFIG_MODEL"] = str(args.cosmos)
    return env


@contextmanager
def launch_policy(args, log_path, *, shared=False):
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    with log_path.open("w") as policy_log:
        entry = [str(HERE / "eval_policy.py")] if shared else ["-m", "g1_reference_spatial.serve"]
        server = subprocess.Popen(
            [sys.executable, "-u", *entry,
             "--model-path", str(args.checkpoint), "--port", str(port)],
            cwd=REPO, env=policy_environment(args), stdout=policy_log, stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            yield server, port
        finally:
            stop_process(server)


@contextmanager
def start_policy(args, log_path):
    with launch_policy(args, log_path) as (server, port):
        wait_for_policy(server, port, args.timeout)
        yield port


def run_rollout(args, output, scale_env):
    with (output / "logs" / "runtime.log").open("w") as runtime_log:
        simulation = subprocess.Popen(
            ["bash", "-c", LAUNCH_RUNTIME], env=scale_env, stdout=runtime_log,
            stderr=subprocess.STDOUT, start_new_session=True,
        )
        try:
            return simulation.wait(timeout=args.timeout)
        finally:
            stop_process(simulation)


def run(
    args, *, output=None, resident_policy_port=None, resident_renderer=None,
    policy_session=None, evaluation_seed=None,
):
    if output is None:
        now = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        output = args.output_root / f"{now}_ravenna_closed_loop_{secrets.token_hex(4)}"
    (output / "logs").mkdir(parents=True)
    (output / "metrics").mkdir()
    print(output, flush=True)
    entry, identity, source, runtime, metadata, manifest = prepare_scene(
        args, output, resident_renderer, policy_session
    )
    seed = int(identity["seed"]) if evaluation_seed is None else int(evaluation_seed)
    initial_motion = source / "segment_00_sonic.pkl"
    settings = {key: str(value) if isinstance(value, Path) else value
                for key, value in vars(args).items()}
    save_json(output / "config.json", settings | {"episode": entry["episode_id"]})
    with args.lowlevel.open("rb") as stream:
        lowlevel_sha = hashlib.file_digest(stream, "sha256").hexdigest()
    save_json(output / "metadata.json", {
        "checkpoint": str(args.checkpoint), "scene_index": identity["scene_index"],
        "scene_seed": identity["seed"], "lowlevel": str(args.lowlevel),
        "evaluation_seed": seed if resident_policy_port is not None else None,
        "lowlevel_sha256": lowlevel_sha,
        "rgb_renderer": RGB_RENDERER,
    })
    scale_env = policy_environment(args) | {
        "PYTHONPATH": os.pathsep.join([str(args.scalegen / "src"), str(HERE)]),
        "SCALEGEN_ROOT": str(args.scalegen),
        "SCALEGEN_ACTIVE_RUN": str(output),
        "MOTION_REQUEST_PYTHON": str(args.scalegen_python),
        "RAVENNA_EVAL_RUNTIME": str(HERE / "eval_runtime.py"),
        "MUJOCO_GL": "egl",
        "PYOPENGL_PLATFORM": "egl",
        "CHECKPOINT_PATH": str(args.lowlevel),
        "GROOT_LOWLEVEL_ORT_PROVIDER": "cpu",
        "GROOT_LOWLEVEL_ORT_INTRA_OP_THREADS": "2",
        "GROOT_SPATIAL_VLA_CONTROL_ENABLED": "false",
        "GROOT_SPATIAL_VLA_RECEDING_V2_ENABLED": "true",
        "GROOT_NATIVE_SONIC_CONTROL_ENABLED": "false",
        "G1_NATIVE_CONTROL_ENABLED": "false",
        "GROOT_SPATIAL_V2_POLICY_TIMEOUT_MS": "60000",
        "GROOT_SPATIAL_V2_RUNTIME_MANIFEST": str(manifest),
        "GROOT_SPATIAL_V2_TASK": entry["language"],
        "GROOT_SPATIAL_V2_SKIP_UNUSED_MOTIONLIB_FUTURE": "true",
        "G1_MUJOCO_RUNTIME_PROFILE": read_json(source.parent / "prepared_task.json")[
            "mujoco_runtime_profile"
        ],
        "G1_POLICY_GAIN_PROFILE": "beyondmimic",
        "POLICY_CONTROL_GAINS_SOURCE": "checkpoint",
        "G1_ROBOT_CONFIG": "g1/g1_23dof_real_hand_task17_full_close",
        "G1_ROBOT_TYPE": "g1_23dof_real_hand",
        "ACTUATOR_PROFILE_ROBOT_TYPE": "g1_23dof_real_hand",
        "G1_SCENE_ROBOT_PROFILE": "g1_23dof_real_hand",
        "G1_RUNTIME_ASSET_ROOT": str(runtime),
        "G1_RUNTIME_XML_FILE": "scene.xml",
        "SCENE_METADATA_PATH": str(metadata),
        "SCENE_METADATA_PRESERVE": "true",
        "MOTION_FILE": str(initial_motion),
        "INITIAL_STAND_MOTION_FILE": str(initial_motion),
        "STAND_MOTION_REGENERATE": "false",
        "ALIGN_SCENE_ROOT_TO_INITIAL_MOTION": "false",
        "USE_MOTION_SERVER": "0",
        "PICK_PLACE_USE_INITIAL_MOTION_FILE": "true",
        "PICK_PLACE_SEQUENCE_ENABLED": "false",
        "POST_MOTION_HAND_SEQUENCE_ENABLED": "false",
        "GRIPPER_SCHEDULE_ENABLED": "false",
        "GRASP_SCENE_ENABLED": "false",
        "PICK_PLACE_GRASP_CONSTRAINT_ENABLED": "false",
        "GRIPPER_SCHEDULE_GRASP_CONSTRAINT_ENABLED": "false",
        "G1_MOTION_EMBEDDED_GRIPPER_REFERENCE_ENABLED": "false",
        "WRIST_REFERENCE_PID_ENABLED": "true",
        "MOTION_TIME_ADVANCE_ENABLED": "false",
        "MUJOCO_RENDER": "false",
        "OFFSCREEN_VIDEO": "false",
        "MUJOCO_REPLAY_CAPTURE_ENABLED": "true",
        "MUJOCO_REPLAY_OUTPUT_PATH": str(output / "actual_replay.npz"),
        "GROOT_SPATIAL_ROLLOUT_RECORD": "true",
        "GROOT_SPATIAL_ROLLOUT_DIR": str(output / "rollout"),
        "GROOT_SPATIAL_ROLLOUT_TASK": entry["language"],
        "GROOT_SPATIAL_ROLLOUT_EVERY_N_STEPS": "1",
        "GROOT_SPATIAL_ROLLOUT_MIN_STEPS": "1",
        "GROOT_SPATIAL_ROLLOUT_MAX_STEPS": str(round(args.duration * 50)),
        "GROOT_SPATIAL_ROLLOUT_STOP_ON_MAX_STEPS": "true",
        "GROOT_SPATIAL_ROLLOUT_SUCCESS_ONLY": "false",
        "GROOT_SPATIAL_REQUIRE_EGO_IMAGE": "false",
        "GROOT_SPATIAL_REQUIRE_SCENE_OBJECT_STATE": "false",
        "G1_ROLLOUT_MAX_EPISODE_ATTEMPTS": "1",
    }
    for variable in ("G1_INTERACTIVE_TASK_PLAN_FILE", "G1_PHASE_KEYPOINT_PLAN_FILE"):
        scale_env.pop(variable, None)
    sample = gpu_samples(output) if resident_policy_port is None else nullcontext()
    policy = (
        start_policy(args, output / "logs" / "policy.log")
        if resident_policy_port is None
        else nullcontext(resident_policy_port)
    )
    with sample, policy as port:
        if resident_policy_port is not None:
            reset_policy(port, seed, args.timeout, session=policy_session)
        scale_env["GROOT_SPATIAL_V2_POLICY_PORT"] = str(port)
        code = run_rollout(args, output, scale_env)
    save_json(
        output / "metrics" / "result.json",
        score_rollout(output, entry["episode_id"], args.scalegen_python, scale_env, code),
    )


def score_rollout(output, episode, scalegen_python, scale_env, code):
    log = (output / "logs" / "runtime.log").read_text()
    queries = re.findall(r"^RAVENNA_QUERY step=(\d+) inference_s=([.\d]+)", log, re.M)
    failures = re.findall(r"^\[g1-vla-v2\] fail-closed: (.+)$", log, re.M)
    rejection = None
    if len(failures) == 1 and failures[0].startswith("Ravenna RuntimeError: "):
        reason = failures[0].removeprefix("Ravenna RuntimeError: ")
        if reason in ACTION_REJECTIONS:
            rejection = reason
    if code or (rejection is None and (failures or not queries)):
        raise RuntimeError(
            f"Simulation did not complete valid closed-loop control (exit {code}). "
            "See logs/runtime.log and logs/isaac.log."
        )
    render = read_json(output / "metrics" / "renderer.json")
    settings = read_json(output / "runtime_manifest.json")["isaac_renderer"]
    if (
        render["renderer"] != RGB_RENDERER
        or render["appearance_seed"] != settings["seed"]
        or render["frames"] < len(queries) + int(rejection is not None)
    ):
        raise RuntimeError("Missing valid live Isaac RGB for the rollout")
    scorer = (
        "import json, sys; "
        "from scalegen.task_generation.physical_success import evaluate_compiled_task_replay; "
        "print(json.dumps(evaluate_compiled_task_replay(sys.argv[1])))"
    )
    result = json.loads(subprocess.check_output(
        [str(scalegen_python), "-c", scorer, str(output)], env=scale_env, text=True
    ))
    if not result["available"]:
        raise RuntimeError(f"No Ravenna physical score available: {result}")
    checks = [result["terminal_check"], *result["persistent_terminal_checks"]]
    return {
        "episode": episode, "policy_queries": len(queries),
        "query_wall_s": [float(seconds) for _, seconds in queries],
        "rgb_renderer": render["renderer"], "rgb_frames": render["frames"],
        "success": rejection is None and result["passed"], "policy_rejection": rejection,
        "lamps_placed": sum(check["passed"] for check in checks),
        "lamps_total": len(checks), "physical_result": result,
    }


def terminate_on_signal(signum, _frame):
    # Unwind run() so both independently grouped child processes are stopped.
    raise SystemExit(128 + signum)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "checkpoint", "collection", "packed", "scalegen", "scalegen-python", "lowlevel",
        "isaac-python", "render-materials",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--cosmos", type=Path)
    parser.add_argument("--episode", help="Episode ID from the held-out split")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--render-device-index", type=int, help="Vulkan GPU index visible to Kit")
    parser.add_argument("--duration", type=float, default=90, help="Simulation seconds")
    parser.add_argument("--timeout", type=float, default=1800, help="Wall seconds per process")
    parser.add_argument("--output-root", type=Path, default=REPO / "outputs" / "_checks")
    args = parser.parse_args()
    if not all(math.isfinite(value) and value > 0 for value in (args.duration, args.timeout)):
        parser.error("Duration and timeout must be positive.")
    for name, value in vars(args).items():
        if isinstance(value, Path):
            # Preserve an interpreter symlink so Python finds its environment.
            interpreter = name in {"scalegen_python", "isaac_python"}
            setattr(args, name, value.absolute() if interpreter else value.resolve())
    if not args.isaac_python.is_file() or not os.access(args.isaac_python, os.X_OK):
        parser.error(f"Isaac Sim Python is not executable: {args.isaac_python}")
    if not args.render_materials.is_dir():
        parser.error(f"NVIDIA MDL material directory is missing: {args.render_materials}")
    signal.signal(signal.SIGTERM, terminate_on_signal)
    signal.signal(signal.SIGHUP, terminate_on_signal)
    run(args)


if __name__ == "__main__":
    main()
