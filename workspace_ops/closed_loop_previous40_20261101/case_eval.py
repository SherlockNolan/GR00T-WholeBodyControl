#!/usr/bin/env python3
"""Local real_deploy GR00T closed loop with explicit, fail-closed camera alignment.

Run with the clot interpreter. Default is a CPU-only preflight; --run starts
five sequential seeds and writes physical scores and optional MP4s. Calibration
must describe the explicitly selected head camera in MuJoCo optical coordinates.
Nominal intrinsics and stereo geometry uncertainty are reported explicitly.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROBOT = Path(os.environ["G1_EVAL_RUNTIME_REPO"])
WORK = Path(os.environ["G1_EVAL_WORKSPACE"])
GROOT = HERE.parents[1]
STANDARD = HERE
POLICY_PYTHON = Path(os.environ["G1_EVAL_POLICY_PYTHON"])
os.environ.update(
    G1_SPATIAL_STATE_GRAVITY_HANDS_ONLY="1",
    G1_SPATIAL_STATE_PELVIS_ANCHOR_POSE="1",
    G1_SPATIAL_STATE_MEASURED_SIXPOINT_POSE="1",
    G1_SPATIAL_STATE_BODY_JOINT_ANGLES="1",
    G1_SPATIAL_STATE_HISTORY_LENGTH="3",
)
sys.path.insert(0, str(ROBOT))
from humanoidverse.deploy_gripper.bottle_grasp_profile import bottle_grasp_env_defaults
from humanoidverse.deploy_gripper.real_deploy_camera import install_camera, load_profile
from humanoidverse.utils.g1_spatial_vla_receding_v2_contract import (
    ABSOLUTE_PREVIOUS40_ABI,
    STATE_DIM,
    STATE_HISTORY,
    validate_lowlevel_onnx_session,
    validate_runtime_manifest,
    write_runtime_manifest,
)

REAL_DEPLOY_COLLECTION_RUNTIME_PROFILE = "g1_real_deploy_collection_20260919_v1"


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def base_env():
    env = os.environ.copy()
    env.update(
        PYTHONPATH=f"{ROBOT}:{ROBOT}/humanoidverse/isaac_utils:{os.environ.get('G1_EVAL_EXTRA_PYTHONPATH', '')}",
        MUJOCO_GL="egl",
        PYOPENGL_PLATFORM="egl",
        OMP_NUM_THREADS="2",
        PYTHONDONTWRITEBYTECODE="1",
        OPENBLAS_NUM_THREADS="2",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        ALBUMENTATIONS_OFFLINE="1",
        NO_PROXY="127.0.0.1,localhost",
        GROOT_BACKBONE_PROCESSOR_MODEL=os.environ.get(
            "GROOT_BACKBONE_PROCESSOR_MODEL",
            str(WORK / "vla-foundation-models/models/qwen3_vl_2b_processor"),
        ),
        GROOT_BACKBONE_INIT_CONFIG_MODEL=os.environ.get(
            "GROOT_BACKBONE_INIT_CONFIG_MODEL",
            str(WORK / "vla-foundation-models/models/qwen3_vl_2b_processor"),
        ),
    )
    return env


def terminate(process):
    if process.poll() is None:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=15)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()


def score_case(case):
    if os.environ.get("G1_EVAL_SCORE_IN_SUBPROCESS") != "1":
        spec = importlib.util.spec_from_file_location(
            "real_deploy_scorer", os.environ.get("G1_EVAL_SCORER", str(HERE / "score.py"))
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module._score_case(case)
    # Keep the proven current physical scorer in its own import namespace.
    # A historical deployment package must not shadow its completion checks.
    code = (
        "import importlib.util,json,sys; from pathlib import Path; "
        's=importlib.util.spec_from_file_location("scorer",sys.argv[1]); '
        "m=importlib.util.module_from_spec(s);s.loader.exec_module(m); "
        "print(json.dumps(m._score_case(Path(sys.argv[2]))))"
    )
    env = base_env()
    env["PYTHONPATH"] = str(ROBOT)
    return json.loads(
        subprocess.check_output(
            [
                sys.executable,
                "-c",
                code,
                os.environ.get("G1_EVAL_SCORER", str(HERE / "score.py")),
                str(case),
            ],
            env=env,
            cwd=WORK,
            text=True,
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera-profile", required=True, type=Path)
    parser.add_argument(
        "--stereo-camera-profiles",
        type=Path,
        help="Explicit ego_left/ego_right profile mapping; never duplicate monocular RGB",
    )
    parser.add_argument("--prepared-manifest", type=Path, required=True)
    parser.add_argument(
        "--prepared-manifests",
        type=Path,
        nargs="+",
        help="One immutable prepared scene per seed, in order",
    )
    parser.add_argument(
        "--bootstrap-motion", type=Path, help="Exact original initial reference, if relocated"
    )
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--lowlevel", type=Path, required=True)
    parser.add_argument(
        "--runtime-manifest",
        type=Path,
        help="Optional existing manifest; otherwise generate from the actual local weights/ABI",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[101, 102, 103, 104, 105])
    parser.add_argument("--gpu", type=int, default=7)
    parser.add_argument(
        "--sim-gpu",
        type=int,
        help="Separate live-camera GPU, following the proven two-GPU topology",
    )
    parser.add_argument("--port", type=int, default=7967)
    parser.add_argument("--duration-s", type=float, default=120)
    parser.add_argument("--timeout-s", type=float, default=3600)
    parser.add_argument("--run", action="store_true")
    parser.add_argument(
        "--resume", action="store_true", help="Rescore and retain exact completed physical attempts"
    )
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--scene-id", default="single_scene")
    parser.add_argument(
        "--require-training-camera-label",
        action="store_true",
        help="Reject a camera profile not matching the recorded training stream",
    )
    parser.add_argument("--policy-metadata", required=True, type=Path)
    parser.add_argument("--worker-port", required=True, type=int)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--vlm-assets", type=Path)
    args = parser.parse_args()
    policy_metadata = json.loads(args.policy_metadata.read_text())
    if Path(policy_metadata["checkpoint"]) != args.model.resolve():
        raise ValueError("Native metadata belongs to another checkpoint")
    for name in (
        "camera_profile",
        "prepared_manifest",
        "bootstrap_motion",
        "model",
        "lowlevel",
        "runtime_manifest",
    ):
        path = getattr(args, name)
        if path is not None:
            setattr(args, name, path.expanduser().resolve())
    args.output = args.output.resolve()
    errors = []
    profile = prepared = manifest = None
    processor_contract = None
    stereo_paths = (
        json.loads(args.stereo_camera_profiles.read_text()) if args.stereo_camera_profiles else None
    )
    stereo_profiles = (
        {key: load_profile(path) for key, path in stereo_paths.items()} if stereo_paths else None
    )
    if stereo_profiles:
        assert set(stereo_profiles) == {"ego_left", "ego_right"}
        for key, p in stereo_profiles.items():
            assert p["source_camera"] == "head_camera_" + key.removeprefix("ego_")
            assert p.get("video_source_crop_profile") == "stereo_outer_square_v1"
        os.environ["GROOT_SPATIAL_STEREO_CAMERA_PROFILES"] = json.dumps(stereo_paths)
    if args.prepared_manifests:
        if len(args.prepared_manifests) != len(args.seeds):
            raise ValueError("Need exactly one scene per seed")
        args.prepared_manifests = [p.resolve() for p in args.prepared_manifests]
        args.prepared_manifest = args.prepared_manifests[0]
    if args.runtime_manifest is None:
        args.runtime_manifest = args.output / "runtime_manifest.json"
        try:
            import onnxruntime as ort

            abi = json.loads(Path(str(args.lowlevel) + ".abi.json").read_text())["contract"]
            validate_lowlevel_onnx_session(
                ort.InferenceSession(str(args.lowlevel), providers=["CPUExecutionProvider"])
            )
            manifest = write_runtime_manifest(
                args.runtime_manifest,
                vla_checkpoint=policy_metadata["artifact"],
                lowlevel_onnx=args.lowlevel,
                lowlevel_manifest=abi,
                keypoint_names=[
                    "pelvis",
                    "left_hand_link",
                    "right_hand_link",
                    "head_link",
                    "left_ankle_roll_link",
                    "right_ankle_roll_link",
                ],
                gripper_template_version="g1_bottle_compliant_v2",
                previous_chunk_conditioning=True,
                previous_chunk_abi=ABSOLUTE_PREVIOUS40_ABI,
                visual_history_frames=3,
                query_anchor_source="reference_pelvis",
            )
            manifest["native_policy"] = policy_metadata
            save(args.runtime_manifest, manifest)
        except Exception as exc:
            errors.append(f"runtime manifest generation failed: {exc}; see manifest_generation.log")
    for label, path in (
        ("camera_profile", args.camera_profile),
        ("prepared_task", args.prepared_manifest),
        ("runtime_manifest", args.runtime_manifest),
    ):
        try:
            value = (
                load_profile(path) if label == "camera_profile" else json.loads(path.read_text())
            )
            if label == "camera_profile":
                profile = value
            elif label == "prepared_task":
                prepared = value
            else:
                manifest = value
        except Exception as exc:
            errors.append(f"{label}: {exc}")
    # Run the same complete low-level deployment validator used by the physical
    # launcher before allocating a policy GPU. ONNX+ABI alone are insufficient:
    # actuator gains and simulation contract come from original config.yaml.
    try:
        check_env = base_env()
        check_env["CUDA_VISIBLE_DEVICES"] = ""
        with (args.output / "lowlevel_preflight.log").open("w") as log:
            subprocess.run(
                [
                    sys.executable,
                    str(ROBOT / "scripts/validate_g1_lowlevel_receding_v2_deployment.py"),
                    str(args.lowlevel),
                ],
                cwd=ROBOT,
                env=check_env,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=True,
                timeout=120,
            )
    except Exception as exc:
        errors.append(
            f"low-level training-config/deployment validation failed: {exc}; see lowlevel_preflight.log"
        )
    if manifest:
        try:
            validate_runtime_manifest(manifest)
            if manifest.get("native_policy") != policy_metadata:
                raise ValueError("Runtime manifest belongs to another native policy/config")
        except Exception as exc:
            errors.append(f"runtime_manifest ABI: {exc}")
    if (
        profile
        and args.require_training_camera_label
        and profile["source_camera"] != "head_camera_right"
    ):
        errors.append("Historical training selected head_camera_right; camera stream mismatch")
    if prepared:
        if prepared.get("mujoco_runtime_profile") not in (
            os.environ.get(
                "G1_EVAL_EXPECTED_RUNTIME_PROFILE", REAL_DEPLOY_COLLECTION_RUNTIME_PROFILE
            ),
            "g1_digua_bottle_preview_final_20260922_v1",
        ):
            errors.append(
                "real_deploy evaluation must use its original collection physics profile, not the later preview profile"
            )
        motion = args.bootstrap_motion or Path(prepared["initial_motion_file"])
        if not args.bootstrap_motion and not motion.is_file():
            # The cleaned historical runtime may have lost its PKL, while the
            # immutable original replay bundle still preserves that SAME ref.
            original = (
                Path(prepared["source_scene_mjcf_path"]).parent
                / "reference_segments/segment_00_sonic.pkl"
            )
            if original.is_file():
                motion = original
        for name, path in (
            ("scene", Path(prepared["scene_mjcf_path"])),
            ("metadata", Path(prepared["scene_metadata_path"])),
            ("task_plan", Path(prepared["task_plan_file"])),
            ("original_bootstrap", motion),
        ):
            if not path.is_file():
                errors.append(f"{name}: missing {path}")
        if prepared.get("physical_contact_profile") != os.environ.get(
            "G1_EVAL_EXPECTED_CONTACT_PROFILE", "g1_bottle_compliant_v2"
        ):
            errors.append(
                "Unexpected contact profile; this entry targets real_deploy bottle-to-box"
            )
    # Native config, saved normalization and processor were verified in the
    # backbone interpreter by worker.py --inspect-output. Never synthesize a
    # GR00T checkpoint config for Psi0 or Pi0.5.
    config = policy_metadata["config"]
    processor_contract = {}
    modalities = {"video": {"modality_keys": ["ego_left", "ego_right"]}}
    if not stereo_profiles:
        errors.append("Current profile requires two explicit physical eye camera profiles")
    for path in (args.lowlevel, POLICY_PYTHON, HERE / "worker.py", HERE / "bridge.py"):
        if not path.is_file():
            errors.append("Missing runtime dependency " + str(path))
    if not shutil.which("ffmpeg"):
        errors.append("ffmpeg is unavailable")
    if args.duration_s <= 0 or args.timeout_s <= 0:
        errors.append("Durations must be positive")
    if len(set(args.seeds)) != len(args.seeds):
        errors.append("Seeds must be distinct")
    report = dict(
        passed=not errors,
        errors=errors,
        model=str(args.model),
        lowlevel=str(args.lowlevel),
        camera_profile=str(args.camera_profile.resolve()),
        input_rgb_shape=[1, 2, 3, 320, 320, 3],
        bootstrap_motion=str(motion) if prepared else None,
        source_camera=profile.get("source_camera") if profile else None,
        training_file_label_parity=(profile["source_camera"] == "head_camera_right")
        if profile
        else None,
        intrinsics_quality=profile.get("intrinsics_quality", "legacy_fovy") if profile else None,
        training_eye_parity=profile.get("training_eye_parity", True) if profile else None,
        training_eye_parity_basis=profile.get(
            "training_eye_parity_basis", "legacy source-camera label"
        )
        if profile
        else None,
        state_history=STATE_HISTORY,
        state_dim=STATE_DIM,
        previous_rows=40,
        query_interval_ticks=20,
        rtc_enabled=config.get("g1_spatial_rtc_enabled", False),
        rtc_prefix_steps=config.get("g1_spatial_rtc_prefix_steps", 0),
        video_keys=modalities["video"]["modality_keys"],
        query_anchor_source=manifest.get("query_anchor_source"),
        saved_processor_geometry={
            key: processor_contract.get(key)
            for key in (
                "image_crop_size",
                "image_target_size",
                "shortest_image_edge",
                "crop_fraction",
            )
        }
        if processor_contract
        else None,
        camera_geometry_calibration_required=True,
        stereo_profiles=stereo_paths,
        stereo_crop_profile=processor_contract.get("g1_spatial_video_source_crop_profile")
        if processor_contract
        else None,
        rendering_domain="MuJoCo; Isaac shading and H264 compression are NOT reproduced",
        gpu_training_processes_untouched=True,
    )
    save(args.output / "preflight.json", report)
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    if errors:
        return 2
    if not args.run:
        return 0
    for requested_port in (args.port, args.worker_port):
        with socket.socket() as check_port:
            check_port.bind(("127.0.0.1", requested_port))
    env = base_env()
    # Validate the actual weights and ABI before starting any policy process.
    subprocess.run(
        [
            sys.executable,
            str(HERE / "validate_artifacts.py"),
            "--runtime-manifest",
            str(args.runtime_manifest),
            "--vla-checkpoint",
            policy_metadata["artifact"],
            "--lowlevel-onnx",
            str(args.lowlevel),
            "--gripper-template-version",
            "g1_bottle_compliant_v2",
        ],
        cwd=ROBOT,
        env=env,
        check=True,
    )
    results = []
    for case_index, seed in enumerate(args.seeds):
        if args.prepared_manifests:
            prepared = json.loads(args.prepared_manifests[case_index].read_text())
            motion = Path(prepared["initial_motion_file"])
        case = args.output / f"seed_{seed}"
        if (
            args.resume
            and (case / "returncode.txt").is_file()
            and (case / "actual_replay.npz").is_file()
            and (case / "actual_replay.mjb").is_file()
        ):
            scored = score_case(case)
            save(case / "score.json", scored)
            results.append(scored)
            save(
                args.output / "summary.json",
                dict(
                    completed=len(results),
                    requested=len(args.seeds),
                    successes=sum(r["success"] for r in results),
                    success_rate=sum(r["success"] for r in results) / len(results),
                    cases=results,
                ),
            )
            continue
        if case.exists():
            raise FileExistsError(f"Refusing to overwrite an existing evaluation: {case}")
        runtime = case / "runtime"
        shutil.copytree(Path(prepared["task_plan_file"]).parent, runtime)
        # Rewrite only paths local to the copied runtime, never source scenes.
        old_root = str(Path(prepared["task_plan_file"]).parent)
        for path in runtime.iterdir():
            if path.suffix in {".json", ".xml"}:
                path.write_text(path.read_text().replace(old_root, str(runtime)))
        scene = runtime / "scene_input_aligned.xml"
        copied_scene = runtime / Path(prepared["scene_mjcf_path"]).name
        # New collection snapshots already contain a calibrated camera. Replace
        # ONLY that visual node in the private case copy; source MJCF, physics,
        # body transforms and all collision parameters remain untouched.
        visual_tree = ET.parse(copied_scene)
        for body in visual_tree.iter("body"):
            for camera in list(body.findall("camera")):
                if camera.get("name") in {
                    p["camera_name"] for p in (stereo_profiles or {"mono": profile}).values()
                }:
                    body.remove(camera)
        visual_tree.write(copied_scene, encoding="unicode")
        source = copied_scene
        cameras = list((stereo_profiles or {"mono": profile}).values())
        for index, p in enumerate(cameras):
            destination = (
                scene if index == len(cameras) - 1 else runtime / f"scene_camera_{index}.xml"
            )
            install_camera(
                source, destination, p, asset_base=Path(prepared["source_scene_mjcf_path"]).parent
            )
            source = destination
        shutil.copy2(motion, runtime / "segment_00_sonic.pkl")
        save(
            case / "case.json",
            dict(
                task_id=int(os.environ.get("G1_EVAL_TASK_ID", "1")),
                task_semantic=os.environ.get(
                    "G1_EVAL_TASK_SEMANTIC", "real_deploy_coke_to_green_box"
                ),
                seed=seed,
                scene_id=args.scene_id,
                prompt=prepared["language_prompt"],
                camera_profile=report["camera_profile"],
                source_camera=profile["source_camera"],
                initial_pose_randomization=prepared.get("initial_pose_randomization"),
                robot_spawn_variant=bool(prepared.get("eval_expected_robot_spawn")),
                expected_robot_spawn=prepared.get("eval_expected_robot_spawn"),
                model=str(args.model),
                lowlevel_checkpoint=str(args.lowlevel),
                backbone=policy_metadata["backbone"],
                native_bindings=policy_metadata["bindings"],
            ),
        )
        policy_env = env.copy()
        policy_env.update(CUDA_VISIBLE_DEVICES=str(args.gpu))
        worker_command = [
            str(POLICY_PYTHON),
            str(HERE / "worker.py"),
            "--checkpoint",
            str(args.model),
            "--device",
            "cuda:0",
            "--port",
            str(args.worker_port),
            "--audit-dir",
            str(case / "camera_audit"),
            "--ready-file",
            str(case / "worker_ready.json"),
        ]
        for key in ("weights", "tokenizer", "vlm_assets"):
            if getattr(args, key):
                worker_command.extend(["--" + key.replace("_", "-"), str(getattr(args, key))])
        worker = None
        server = None
        try:
            with (case / "policy.log").open("w") as log:
                worker = subprocess.Popen(
                    worker_command,
                    cwd=GROOT,
                    env=policy_env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            deadline = time.monotonic() + 600
            while True:
                if worker.poll() is not None:
                    raise RuntimeError("Native worker exited; see " + str(case / "policy.log"))
                ready = case / "worker_ready.json"
                if ready.is_file() and json.loads(ready.read_text())["pid"] == worker.pid:
                    break
                if time.monotonic() > deadline:
                    raise TimeoutError("Native worker startup timed out")
                time.sleep(1)
            with (case / "bridge.log").open("w") as log:
                server = subprocess.Popen(
                    [
                        sys.executable,
                        str(HERE / "bridge.py"),
                        "--port",
                        str(args.port),
                        "--worker-port",
                        str(args.worker_port),
                        "--ready-file",
                        str(case / "bridge_ready.json"),
                    ],
                    cwd=HERE,
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
        except BaseException:
            if worker is not None:
                terminate(worker)
            if server is not None:
                terminate(server)
            raise
        try:
            deadline = time.monotonic() + 600
            while True:
                if server.poll() is not None:
                    raise RuntimeError(f"Policy server exited; see {case}/policy.log")
                ready = case / "bridge_ready.json"
                if ready.is_file() and json.loads(ready.read_text())["pid"] == server.pid:
                    break
                if time.monotonic() > deadline:
                    raise TimeoutError("Policy startup timed out")
                time.sleep(1)
            subprocess.run(
                [
                    sys.executable,
                    str(HERE / "reset_seed.py"),
                    str(args.port),
                    str(seed),
                    str(case / "evaluation_seed.json"),
                    str(seed),
                ],
                env=env,
                check=True,
            )
            runtime_env = env.copy()
            runtime_env.update(bottle_grasp_env_defaults())
            # Exact native-other-hand adapter from run_g1_interactive_task_rollout.sh.
            if prepared["physical_contact_profile"] == "g1_bottle_grasp_native_other_hand_v1":
                runtime_env["PICK_PLACE_NATIVE_HAND_CONTACT_ALL_SIDES"] = "false"
                runtime_env["G1_NATIVE_INTERACTION_HAND_SIDES"] = (
                    "left" if prepared["gripper_side"] == "right" else "right"
                )
            runtime_env.update(
                WORKSPACE_ROOT=str(WORK),
                PIXI_BIN=str(WORK / ".pixi/direct-interpreter-only"),
                PIXI_MANIFEST_PATH=str(WORK / "pixi.toml"),
                GROOT_SPATIAL_REPO=str(GROOT),
                GROOT_SPATIAL_RUNTIME_REPO=str(ROBOT),
                GROOT_SPATIAL_V2_MODEL_PATH=str(args.model),
                CHECKPOINT_PATH=str(args.lowlevel),
                GROOT_SPATIAL_V2_RUNTIME_MANIFEST=str(args.runtime_manifest),
                GROOT_SPATIAL_V2_GRIPPER_TEMPLATE_VERSION="g1_bottle_compliant_v2",
                G1_ROBOT_CONFIG="g1/g1_23dof_real_hand_task17_full_close",
                G1_ROBOT_TYPE="g1_23dof_real_hand",
                ACTUATOR_PROFILE_ROBOT_TYPE="g1_23dof_real_hand",
                G1_SCENE_ROBOT_PROFILE="g1_23dof_real_hand",
                G1_RUNTIME_ASSET_ROOT=str(runtime),
                G1_RUNTIME_XML_FILE=scene.name,
                SCENE_RUNTIME_ROOT=str(runtime),
                SCENE_METADATA_PATH=str(runtime / Path(prepared["scene_metadata_path"]).name),
                SCENE_METADATA_PRESERVE="true",
                G1_MUJOCO_RUNTIME_PROFILE=prepared["mujoco_runtime_profile"],
                G1_CONTACT_DISABLE_NATIVECCD="true",
                TARGET_OBJECT_NAME=prepared["target_object_name"],
                GRIPPER_SIDE=prepared["gripper_side"],
                GROOT_SPATIAL_V2_EXTERNAL_POLICY_SERVER="true",
                GROOT_SPATIAL_V2_POLICY_PORT=str(args.port),
                GROOT_SPATIAL_V2_VLA_CHECKPOINT_SHA256=manifest["vla_checkpoint_sha256"],
                GROOT_SPATIAL_V2_POLICY_TIMEOUT_MS="60000",
                GROOT_SPATIAL_V2_WAIT_FOR_BOUNDARY_RESPONSE="true",
                GROOT_SPATIAL_V2_TASK=prepared["language_prompt"],
                G1_SONIC_RANDOM_SEED=str(seed),
                GROOT_SPATIAL_EGO_CAMERA_PROFILE=str(args.camera_profile.resolve()),
                GROOT_SPATIAL_BOOTSTRAP_MOTION_FILE=str(runtime / "segment_00_sonic.pkl"),
                ALIGN_SCENE_ROOT_TO_INITIAL_MOTION="false",
                GRASP_SCENE_ENABLED="false",
                PICK_PLACE_GRASP_CONSTRAINT_ENABLED="false",
                GRIPPER_SCHEDULE_ENABLED="false",
                GRIPPER_SCHEDULE_GRASP_CONSTRAINT_ENABLED="false",
                GROOT_SPATIAL_VLA_REALTIME="0",
                GROOT_SPATIAL_V2_STAND_MIN_S="0",
                GROOT_SPATIAL_V2_STAND_STABLE_S="0",
                GROOT_SPATIAL_V2_SKIP_UNUSED_MOTIONLIB_FUTURE="true",
                GROOT_SPATIAL_ROLLOUT_RECORD="1",
                GROOT_SPATIAL_ROLLOUT_DIR=str(case / "rollout"),
                GROOT_SPATIAL_ROLLOUT_TASK=prepared["language_prompt"],
                GROOT_SPATIAL_ROLLOUT_SUCCESS_ONLY="0",
                GROOT_SPATIAL_ROLLOUT_FLUSH_ON_SUCCESS="0",
                GROOT_SPATIAL_ROLLOUT_EVERY_N_STEPS="2",
                GROOT_SPATIAL_ROLLOUT_MIN_STEPS="8",
                GROOT_SPATIAL_ROLLOUT_MAX_STEPS=str(int(args.duration_s * 25)),
                GROOT_SPATIAL_ROLLOUT_STOP_ON_MAX_STEPS="1",
                GROOT_SPATIAL_REQUIRE_EGO_IMAGE="0",
                GROOT_SPATIAL_INLINE_EGO_RENDER_ENABLED="0",
                GROOT_SPATIAL_REQUIRE_SCENE_OBJECT_STATE="1",
                MUJOCO_REPLAY_CAPTURE_ENABLED="true",
                MUJOCO_REPLAY_OUTPUT_PATH=str(case / "actual_replay.npz"),
                G1_ROLLOUT_MAX_EPISODE_ATTEMPTS="1",
                RECORDING_ENABLED="false",
                GROOT_SPATIAL_RUNTIME_CUDA_VISIBLE_DEVICES=str(
                    args.sim_gpu if args.sim_gpu is not None else args.gpu
                ),
                GROOT_SPATIAL_RUNTIME_MUJOCO_EGL_DEVICE_ID=str(
                    args.sim_gpu if args.sim_gpu is not None else args.gpu
                ),
                CUDA_VISIBLE_DEVICES=str(args.sim_gpu if args.sim_gpu is not None else args.gpu),
                MUJOCO_EGL_DEVICE_ID=str(args.sim_gpu if args.sim_gpu is not None else args.gpu),
            )
            with (case / "runtime.log").open("w") as log:
                process = subprocess.Popen(
                    ["bash", str(ROBOT / "run_g1_groot_spatial_receding_v2.sh")],
                    cwd=ROBOT,
                    env=runtime_env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                try:
                    code = process.wait(timeout=args.timeout_s)
                except subprocess.TimeoutExpired:
                    terminate(process)
                    code = 124
                finally:
                    terminate(process)
            (case / "returncode.txt").write_text(str(code) + "\n")
            scored = score_case(case)
            save(case / "score.json", scored)
            results.append(scored)
            save(
                args.output / "summary.json",
                dict(
                    completed=len(results),
                    requested=len(args.seeds),
                    successes=sum(row["success"] for row in results),
                    success_rate=sum(row["success"] for row in results) / len(results),
                    cases=results,
                ),
            )
            if (
                os.environ.get("G1_EVAL_REQUIRE_VALID_FIRST_CASE") == "1"
                and len(results) == 1
                and not results[-1]["runtime_valid"]
            ):
                raise RuntimeError(
                    "First-case control-chain validation failed; remaining cases not launched"
                )
            if args.render and (case / "actual_replay.npz").is_file():
                subprocess.run(
                    [
                        sys.executable,
                        str(ROBOT / "scripts/render_g1_replay.py"),
                        str(case / "actual_replay.npz"),
                        "--output",
                        str(case / "actual.mp4"),
                        "--vla-targets",
                        results[-1]["rollout_npz"],
                    ],
                    cwd=ROBOT,
                    env=runtime_env,
                    check=True,
                )
        finally:
            terminate(server)
            terminate(worker)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
