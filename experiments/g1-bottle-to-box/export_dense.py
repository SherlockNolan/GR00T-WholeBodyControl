#!/usr/bin/env python3
"""Reuse the native command exporter and exact replay FK for camera-frame data.

Writes geometry only. Original dense stereo video or its native replay render
must be linked in the training manifest; legacy 2.5Hz query videos are too sparse.
"""

import argparse
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from g1_reference_spatial.runtime import (
    load_camera_calibration,
    measured_camera_pose,
    measured_torso_fk,
)


def export_dense(
    rollout,
    vla_repo,
    calibration,
    output,
    kinematic_model=None,
    metadata_path=None,
    *,
    camera_spatial=False,
):
    if camera_spatial:
        from g1_reference_spatial.geometry import CONTRACT, build_sample
    else:
        from g1_reference_spatial.history_geometry import CONTRACT, build_sample
    # Reuse the established command interpretation, including its local-Z
    # semantics. Reimplementing this from raw arrays caused historical bugs.
    sys.path.insert(0, str(vla_repo))
    sys.path.insert(0, str(vla_repo / "scripts"))
    module_path = vla_repo / "scripts/export_g1_rollout_refs_to_groot_receding_v2_dataset.py"
    spec = importlib.util.spec_from_file_location(
        "native_workhorse_reference_exporter", module_path
    )
    native = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(native)
    meta = json.loads((metadata_path or rollout.with_suffix(".json")).read_text())
    with np.load(rollout, allow_pickle=False) as data:
        raw = {key: data[key] for key in data.files}
    n = len(raw["root_pos"])
    dt = float(meta.get("dt", np.asarray(raw.get("dt", [0.02])).reshape(-1)[0]))
    dt *= int(meta.get("record_every_n_steps", 1))
    if not np.isclose(dt, 0.02, atol=1e-6):
        raise ValueError("Native 50Hz recording required")
    if "extra_control_q" not in raw:
        raw["extra_control_q"] = native.recover_actual_replay_extra_control_q(
            rollout, meta["extra_control_dof_names"]
        )
    if (
        "extra_control_state_valid" in raw
        and not np.asarray(raw["extra_control_state_valid"]).all()
    ):
        raise ValueError("Recording contains invalid measured auxiliary state")
    indices = meta["key_point_indices"]
    if tuple(indices) != (0, 24, 25, 26, 6, 12):
        raise ValueError("Native measured link ordering differs from the calibrated six-point ABI")
    measured_positions = np.asarray(raw["body_pos_extend"]).reshape(n, -1, 3)[:, indices]
    local = np.asarray(raw["local_key_rot"]).reshape(n, 6, 4)
    root = np.asarray(raw["root_quat_xyzw"])
    x, y, z, w = root.T
    yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    measured_quaternions = (
        (
            Rotation.from_euler("z", np.repeat(yaw, 6)[:, None])
            * Rotation.from_quat(local.reshape(-1, 4))
        )
        .as_quat()
        .reshape(n, 6, 4)
    )
    command_positions, command_quaternions, command_controls = native.command_reference_trace(
        raw, native.infer_widths(raw)
    )

    # No camera pose is inferred from the intended trajectory. Exact actual
    # replay qpos supplies waist FK and this calibrated mount's world motion.
    import mujoco

    replay_dir = rollout.parent.parent
    extrinsic, calibration_hash = load_camera_calibration(calibration)
    camera_positions, camera_quaternions = [], []
    if kinematic_model is not None:
        transforms = measured_torso_fk(
            raw["root_pos"], root, raw["dof_pos"], meta["dof_names"], kinematic_model
        )
        camera_positions, camera_quaternions = measured_camera_pose(transforms, extrinsic)
        mount_source = dict(
            kind="measured_root_and_named_waist_FK",
            model_sha256=hashlib.sha256(kinematic_model.read_bytes()).hexdigest(),
        )
    else:
        model = mujoco.MjModel.from_binary_path(str(replay_dir / "actual_replay.mjb"))
        state = mujoco.MjData(model)
        torso = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
        if torso < 0:
            raise ValueError("Exact replay model lacks the calibrated torso_link mount")
        with np.load(replay_dir / "actual_replay.npz", allow_pickle=False) as replay:
            qpos = np.asarray(replay["qpos"])
            if qpos.shape != (n, model.nq):
                raise ValueError(
                    "Raw recorder and replay lengths differ; explicit trim alignment required"
                )
            for row in qpos:
                state.qpos[:] = row
                mujoco.mj_kinematics(model, state)
                transform = np.eye(4)
                transform[:3, :3] = state.xmat[torso].reshape(3, 3)
                transform[:3, 3] = state.xpos[torso]
                p, q = measured_camera_pose(transform, extrinsic)
                camera_positions.append(p)
                camera_quaternions.append(q)
        if not np.allclose(qpos[:, :3], raw["root_pos"], atol=1e-4):
            raise ValueError("Raw pelvis and actual replay root do not share the same world")
        mount_source = dict(kind="exact_actual_replay_FK")
    times = np.arange(n) * dt
    dense = dict(
        measured_times=times,
        measured_positions=measured_positions,
        measured_quaternions=measured_quaternions,
        measured_controls=raw["extra_control_q"],
        command_times=times,
        command_positions=command_positions,
        command_quaternions=command_quaternions,
        command_controls=command_controls,
        camera_times=times,
        camera_positions=np.asarray(camera_positions),
        camera_quaternions=np.asarray(camera_quaternions),
    )
    if camera_spatial:
        from g1_reference_spatial.body import BODY_JOINT_NAMES

        names = meta["dof_names"]
        if len(names) != len(set(names)) or any(name not in names for name in BODY_JOINT_NAMES):
            raise ValueError("Recording lacks unambiguous measured body23 joints")
        dense["measured_body_joints"] = np.asarray(raw["dof_pos"])[
            :, [names.index(name) for name in BODY_JOINT_NAMES]
        ]
    # Both start-state bootstrap and an interior/full-horizon sample must pass.
    for t0 in (0.0, min(1.0, times[-1] - (CONTRACT.horizon - 1) * dt)):
        build_sample(dense, t0)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    np.savez_compressed(output, **dense)
    receipt = dict(
        contract=CONTRACT.to_dict(),
        calibration_sha256=calibration_hash,
        raw=str(rollout.resolve()),
        rows=n,
        reference_exporter=str(module_path.resolve()),
        source="exact recorded references and measured FK",
        mount_source=mount_source,
    )
    output.with_suffix(".json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera-spatial", action="store_true")
    parser.add_argument("--rollout", type=Path, required=True)
    parser.add_argument("--vla-repo", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--kinematic-model",
        type=Path,
        help="Explicit calibrated G1 XML when archived full replay is unavailable",
    )
    parser.set_defaults(camera_spatial=True)
    args = parser.parse_args()
    print(
        json.dumps(
            export_dense(
                args.rollout,
                args.vla_repo,
                args.calibration,
                args.output,
                args.kinematic_model,
                camera_spatial=args.camera_spatial,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
