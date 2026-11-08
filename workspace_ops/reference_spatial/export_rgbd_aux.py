#!/usr/bin/env python3
"""Export calibrated optical-Z/rigid-part masks from native recorded replay.

No simulation steps, policy calls, geometry changes or rollout regeneration.
Default samples every15 50Hz frames, matching the new300ms image/query grid.
The RGB source must be the same scene/state/camera, in the same physical eye
order. --fixture-rgb writes native320 images ONLY for augmentation diagnostics,
not a claim that MuJoCo RGB is pixel-identical to the existing Isaac renderer.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def export(args):
    os.environ.setdefault("MUJOCO_GL", args.backend)
    import mujoco

    from g1_reference_spatial.augmentation import PART_SCHEMA

    output = args.output
    if output.exists():
        raise FileExistsError("Use a new auxiliary output directory")
    calibration_raw = args.calibration.read_bytes()
    calibration = json.loads(calibration_raw)
    model_path = args.replay_dir / "actual_replay.mjb"
    replay_path = args.replay_dir / "actual_replay.npz"
    model = mujoco.MjModel.from_binary_path(str(model_path))
    data = mujoco.MjData(model)
    torso = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")
    if torso < 0:
        raise ValueError("Exact scene lacks calibrated torso_link")
    with np.load(replay_path, allow_pickle=False) as replay:
        qpos = replay["qpos"]
        indices = (
            np.array([int(v) for v in args.frame_indices.split(",")])
            if args.frame_indices
            else np.arange(0, len(qpos), 15)
        )
        if (
            indices.ndim != 1
            or not len(indices)
            or (np.diff(indices) <= 0).any()
            or indices[0] < 0
            or indices[-1] >= len(qpos)
        ):
            raise ValueError("Invalid exact replay frame indices")
        if qpos.shape[1] != model.nq:
            raise ValueError("Replay and model qpos ABIs differ")
        qpos = np.asarray(qpos[indices], np.float64)
        mocap_p = replay["mocap_pos"][indices] if "mocap_pos" in replay else None
        mocap_q = replay["mocap_quat"][indices] if "mocap_quat" in replay else None
    # End-effector descendants move with their link's smaller history walk.
    roots = {}
    for part, name in (
        (2, "left_wrist_roll_link"),
        (3, "right_wrist_roll_link"),
        (4, "left_ankle_roll_link"),
        (5, "right_ankle_roll_link"),
    ):
        roots[part] = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        if roots[part] < 0:
            raise ValueError(f"Replay lacks expected rigid-part root {name}")
    pelvis = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "pelvis")
    body_parts = np.zeros(model.nbody, np.uint8)
    for body in range(1, model.nbody):
        ancestor = body
        while ancestor:
            matched = next((part for part, root in roots.items() if root == ancestor), None)
            if matched:
                body_parts[body] = matched
                break
            if ancestor == pelvis:
                body_parts[body] = 1
                break
            ancestor = model.body_parentid[ancestor]
    geom_parts = body_parts[model.geom_bodyid]
    if args.held_parts_json:
        # Per SOURCE frame, map actual held object body names to hand2/3.
        # Do not infer grasp/carry from visual proximity.
        held = json.loads(args.held_parts_json.read_text())
    else:
        held = {}
    model.vis.global_.offwidth, model.vis.global_.offheight = 320, 320
    eyes, camera_ids = {}, {}
    for eye in ("left", "right"):
        info = calibration["eyes"][eye]
        camera_id = next(
            (
                i
                for i in range(model.ncam)
                if eye in (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_CAMERA, i) or "")
            ),
            -1,
        )
        if camera_id < 0:
            raise ValueError(f"Native replay has no {eye} camera slot")
        camera_ids[eye] = camera_id
        transform = np.asarray(info["torso_T_optical"])
        model.cam_bodyid[camera_id] = torso
        model.cam_pos[camera_id] = transform[:3, 3]
        quat = Rotation.from_matrix(transform[:3, :3] @ np.diag([1.0, -1.0, -1.0])).as_quat()
        model.cam_quat[camera_id] = quat[[3, 0, 1, 2]]
        k = info["outer_crop320"]["intrinsics"]
        model.cam_resolution[camera_id] = [320, 320]
        model.cam_sensorsize[camera_id] = [1.28, 1.28]
        model.cam_intrinsic[camera_id] = [
            k["fx"] * 0.004,
            k["fy"] * 0.004,
            (159.5 - k["cx"]) * 0.004,
            (159.5 - k["cy"]) * 0.004,
        ]
        model.cam_fovy[camera_id] = np.degrees(2 * np.arctan(160 / k["fy"]))
        eyes[eye] = {}
    output.mkdir(parents=True)
    arrays = {}
    for eye in eyes:
        for name, dtype, shape in (
            ("depth", np.float16, (len(indices), 320, 320)),
            ("parts", np.uint8, (len(indices), 320, 320)),
        ):
            arrays[eye, name] = np.lib.format.open_memmap(
                output / f"{eye}_{name}.npy", mode="w+", dtype=dtype, shape=shape
            )
        if args.fixture_rgb:
            arrays[eye, "rgb"] = np.lib.format.open_memmap(
                output / f"{eye}_fixture_rgb.npy",
                mode="w+",
                dtype=np.uint8,
                shape=(len(indices), 320, 320, 3),
            )
    with mujoco.Renderer(model, height=320, width=320) as renderer:
        for row, frame in enumerate(indices):
            data.qpos[:] = qpos[row]
            if mocap_p is not None:
                data.mocap_pos[:], data.mocap_quat[:] = mocap_p[row], mocap_q[row]
            mujoco.mj_forward(model, data)  # Kinematics/render state only; no mj_step.
            frame_parts = geom_parts.copy()
            for name, part in held.get(str(int(frame)), {}).items():
                if part not in (2, 3):
                    raise ValueError("Held object must follow left/right hand part")
                root = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
                if root < 0:
                    raise ValueError(f"Unknown held body {name}")
                for geom, body in enumerate(model.geom_bodyid):
                    ancestor = body
                    while ancestor:
                        if ancestor == root:
                            frame_parts[geom] = part
                            break
                        ancestor = model.body_parentid[ancestor]
            for eye, camera_id in camera_ids.items():
                renderer.update_scene(data, camera=camera_id)
                if args.fixture_rgb:
                    arrays[eye, "rgb"][row] = renderer.render()
                renderer.enable_depth_rendering()
                depth = renderer.render()
                renderer.disable_depth_rendering()
                if not np.isfinite(depth).all() or (depth <= 0).any():
                    raise ValueError("Invalid native optical depth")
                arrays[eye, "depth"][row] = np.minimum(depth, 65000.0).astype(np.float16)
                renderer.enable_segmentation_rendering()
                segmentation = renderer.render()
                renderer.disable_segmentation_rendering()
                geom = segmentation[..., 0]
                valid = (segmentation[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)) & (geom >= 0)
                labels = np.zeros((320, 320), np.uint8)
                labels[valid] = frame_parts[geom[valid]]
                arrays[eye, "parts"][row] = labels
    for array in arrays.values():
        array.flush()
    for eye in eyes:
        eyes[eye] = dict(
            depth=dict(path=f"{eye}_depth.npy", convention="optical_z_m"),
            parts=dict(path=f"{eye}_parts.npy", schema=PART_SCHEMA),
        )
    result = dict(
        calibration_sha256=hashlib.sha256(calibration_raw).hexdigest(),
        source_model=str(model_path.resolve()),
        source_replay=str(replay_path.resolve()),
        source_indices=indices.tolist(),
        timestamps=(indices * 0.02).tolist(),
        eyes=eyes,
        held_parts_supplied=bool(args.held_parts_json),
        fixture_rgb_is_training_rgb=False,
        renderer_backend=args.backend,
    )
    (output / "auxiliary_manifest.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replay-dir", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frame-indices")
    parser.add_argument("--held-parts-json", type=Path)
    parser.add_argument("--fixture-rgb", action="store_true")
    parser.add_argument("--backend", default="osmesa", choices=["osmesa", "egl"])
    args = parser.parse_args()
    print(json.dumps(export(args), indent=2))


if __name__ == "__main__":
    main()
