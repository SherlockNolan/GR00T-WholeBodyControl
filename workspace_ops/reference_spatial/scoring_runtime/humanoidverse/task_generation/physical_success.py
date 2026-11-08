"""Read-only physical success checks for programmatically compiled rollouts."""

from __future__ import annotations

import itertools
import json
from pathlib import Path
from typing import Any

import mujoco
import numpy as np


def _name_id(model: mujoco.MjModel, object_type: mujoco.mjtObj, name: str) -> int:
    index = int(mujoco.mj_name2id(model, object_type, str(name)))
    if index < 0:
        raise KeyError(f"MuJoCo {object_type.name} {name!r} is unavailable")
    return index


def _scene_objects(metadata: dict[str, Any]) -> dict[str, dict[str, Any]]:
    objects = metadata.get("scene_graph", {}).get("objects", [])
    return {str(item["name"]): item for item in objects}


def _enrich_scene_objects_from_pose_contract(
    objects: dict[str, dict[str, Any]], plan: dict[str, Any]
) -> dict[str, dict[str, Any]]:
    """Add initialization-time MJCF aliases without changing replay state.

    Older scene metadata records sometimes carry the semantic object name and
    geometry but omit the corresponding MJCF body.  The compiled task export
    already records that mapping in its initialization-only pose contract.
    Merge only missing identification fields so archived replays can be
    evaluated by the same read-only success checks as newly prepared ones.
    """

    contract = plan.get("execution_context", {}).get("scene_object_pose_contract", {})
    for frame in contract.get("object_frames", []):
        if not isinstance(frame, dict):
            continue
        name = str(frame.get("name", "")).strip()
        if not name:
            continue
        record = objects.setdefault(name, {"name": name})
        if not record.get("body_name") and not record.get("mjcf_body_name"):
            body_name = frame.get("mjcf_body_name")
            if body_name:
                record["mjcf_body_name"] = str(body_name)
        record.setdefault("type", frame.get("object_type"))
    return objects


def _body_name(record: dict[str, Any]) -> str:
    name = str(record.get("body_name") or record.get("mjcf_body_name") or "")
    if not name:
        raise KeyError(f"Scene object {record.get('name')!r} has no physical body")
    return name


def _full_object_containment(
    *,
    model: mujoco.MjModel,
    data: mujoco.MjData,
    replay_qpos: np.ndarray,
    objects: dict[str, dict[str, Any]],
    metadata: dict[str, Any],
    object_name: str,
    container_name: str,
    tolerance_m: float,
) -> dict[str, Any]:
    object_record = objects[object_name]
    container_record = objects[container_name]
    bounds = object_record.get("local_bounds")
    containment_record = container_record
    containment = containment_record.get("containment")
    if not isinstance(containment, dict):
        target_name = str(metadata.get("success", {}).get("containment_target", ""))
        target_record = objects.get(target_name)
        if isinstance(target_record, dict) and isinstance(target_record.get("containment"), dict):
            containment_record = target_record
            containment = target_record["containment"]
    if not isinstance(bounds, dict) or not isinstance(containment, dict):
        raise KeyError(
            "Containment verification requires object local_bounds and container containment"
        )
    object_id = _name_id(model, mujoco.mjtObj.mjOBJ_BODY, _body_name(object_record))
    lower = np.asarray(bounds["min"], dtype=np.float64)
    upper = np.asarray(bounds["max"], dtype=np.float64)
    corners_local = np.asarray(
        list(itertools.product(*zip(lower, upper, strict=True))), dtype=np.float64
    )
    object_rotation = np.asarray(data.xmat[object_id], dtype=np.float64).reshape(3, 3)
    corners_world = data.xpos[object_id] + corners_local @ object_rotation.T
    geometry_source = "conservative_local_bounds_corners"
    containment_frame = str(containment.get("frame", "")).strip().lower()
    if not containment_frame:
        containment_frame = (
            "object"
            if containment_record is container_record
            and (container_record.get("body_name") or container_record.get("mjcf_body_name"))
            else "world"
        )
    if containment_frame == "object":
        containment_body = str(
            containment.get("bin_body")
            or containment.get("drawer_body")
            or _body_name(container_record)
        )
        container_id = _name_id(model, mujoco.mjtObj.mjOBJ_BODY, containment_body)
        container_rotation = np.asarray(data.xmat[container_id], dtype=np.float64).reshape(3, 3)
    elif containment_frame == "world":
        container_rotation = np.eye(3)
    else:
        raise KeyError(f"Unsupported containment frame {containment_frame!r}")
    from humanoidverse.task_generation.success_geometry import (
        material_points,
        real_deploy_drawer_interior,
    )

    points, source = material_points(
        model,
        data,
        object_id,
        container_rotation,
        cavity_union="supported_cavity_union" in containment,
    )
    if points is not None:
        corners_world, geometry_source = points, source
    observed_corners = (
        (corners_world - data.xpos[container_id]) @ container_rotation
        if containment_frame == "object"
        else corners_world
    )
    containment_min = np.asarray(containment["min"], dtype=np.float64)
    containment_max = np.asarray(containment["max"], dtype=np.float64)
    interior_correction = None
    if (
        containment.get("source")
        in (
            "real_deploy_upper_drawer_collision_interior_v1",
            "real_deploy_upper_drawer_collision_interior_v2",
        )
        and containment_frame == "object"
        and containment_body == "real_deploy_drawer_upper_drawer"
    ):
        containment_min, containment_max, faces = real_deploy_drawer_interior(
            model, data, container_id
        )
        interior_correction = {
            "profile": "real_deploy_upper_drawer_collision_interior_v2",
            "authored_bounds": {"min": containment["min"], "max": containment["max"]},
            "collision_inner_faces": faces,
        }
    observed_min = observed_corners.min(axis=0)
    observed_max = observed_corners.max(axis=0)
    open_top = bool(containment.get("open_top", False))
    # A pedal bin is only successful after the complete object has crossed
    # the rim.  Generic open boxes may intentionally accept a tall object
    # protruding above their opening, so preserve that behavior unless the
    # metadata requests a below-rim check or exposes the pedal/lid mechanism.
    require_below_rim = bool(
        containment.get(
            "require_below_rim",
            bool(containment.get("pedal_joint") and containment.get("lid_joint")),
        )
    )
    if open_top:
        # An open box/drawer contains the complete horizontal footprint while
        # legitimately allowing a tall object to protrude above the rim.  The
        # object's lowest point must be supported inside the vertical volume;
        # merely hovering above the opening is not accepted.
        containment_passed = bool(
            np.all(observed_min[:2] >= containment_min[:2] - float(tolerance_m))
            and np.all(observed_max[:2] <= containment_max[:2] + float(tolerance_m))
            and observed_min[2] >= containment_min[2] - float(tolerance_m)
            and observed_min[2] <= containment_max[2] + float(tolerance_m)
            and (
                not require_below_rim or observed_max[2] <= containment_max[2] + float(tolerance_m)
            )
        )
    else:
        containment_passed = bool(
            np.all(observed_min >= containment_min - float(tolerance_m))
            and np.all(observed_max <= containment_max + float(tolerance_m))
        )
    cavity_union = None
    if "supported_cavity_union" in containment:
        if open_top:
            raise ValueError("Supported cavity union requires a closed primary volume")
        from humanoidverse.task_generation.containment_regions import supported_cavity_union

        primary_inside = np.all(
            observed_corners >= containment_min - float(tolerance_m), axis=1
        ) & np.all(observed_corners <= containment_max + float(tolerance_m), axis=1)
        cavity_union = supported_cavity_union(
            model=model,
            data=data,
            replay_qpos=replay_qpos,
            points_world=corners_world,
            primary_inside=primary_inside,
            object_id=object_id,
            profile=containment["supported_cavity_union"],
            tolerance_m=float(tolerance_m),
        )
        containment_passed = cavity_union["passed"]
    mechanism_checks: dict[str, Any] = {}
    mechanism_passed = True
    pedal_joint = containment.get("pedal_joint")
    lid_joint = containment.get("lid_joint")
    if pedal_joint and lid_joint:
        pedal_id = _name_id(model, mujoco.mjtObj.mjOBJ_JOINT, str(pedal_joint))
        lid_id = _name_id(model, mujoco.mjtObj.mjOBJ_JOINT, str(lid_joint))
        pedal_values = replay_qpos[:, int(model.jnt_qposadr[pedal_id])]
        lid_values = replay_qpos[:, int(model.jnt_qposadr[lid_id])]
        required_pedal_angle = float(containment.get("minimum_pedal_angle_rad", 0.40))
        required_lid_angle = float(containment.get("maximum_lid_angle_rad", -1.20))
        pedal_passed = float(np.max(pedal_values)) >= required_pedal_angle
        lid_passed = float(np.min(lid_values)) <= required_lid_angle
        mechanism_passed = bool(pedal_passed and lid_passed)
        mechanism_checks["pedal_lid"] = {
            "passed": mechanism_passed,
            "pedal_joint": str(pedal_joint),
            "maximum_pedal_angle_rad": float(np.max(pedal_values)),
            "required_minimum_pedal_angle_rad": required_pedal_angle,
            "lid_joint": str(lid_joint),
            "minimum_lid_angle_rad": float(np.min(lid_values)),
            "required_maximum_lid_angle_rad": required_lid_angle,
        }
    drawer_joint = containment.get("drawer_joint")
    if drawer_joint:
        drawer_id = _name_id(model, mujoco.mjtObj.mjOBJ_JOINT, str(drawer_joint))
        drawer_values = replay_qpos[:, int(model.jnt_qposadr[drawer_id])]
        require_opening = bool(containment.get("require_opening", True))
        required_open_angle = (
            float(containment.get("minimum_open_angle_rad", 1.30)) if require_opening else None
        )
        maximum_closed_angle = float(containment.get("maximum_closed_angle_rad", 0.12))
        drawer_opened = (
            float(np.max(drawer_values)) >= required_open_angle if require_opening else True
        )
        drawer_closed = float(drawer_values[-1]) <= maximum_closed_angle
        drawer_passed = bool(drawer_opened and drawer_closed)
        mechanism_passed = bool(mechanism_passed and drawer_passed)
        mechanism_checks["drawer_open_close"] = {
            "passed": drawer_passed,
            "drawer_joint": str(drawer_joint),
            "maximum_drawer_angle_rad": float(np.max(drawer_values)),
            "required_minimum_open_angle_rad": required_open_angle,
            "opening_required": require_opening,
            "final_drawer_angle_rad": float(drawer_values[-1]),
            "required_maximum_closed_angle_rad": maximum_closed_angle,
        }
    passed = bool(containment_passed and mechanism_passed)
    return {
        "type": "full_object_containment",
        "passed": passed,
        "object": object_name,
        "container": container_name,
        "containment_geometry_source": str(containment_record.get("name", container_name)),
        "containment_body": (containment_body if containment_frame == "object" else None),
        "containment_frame": containment_frame,
        "object_geometry_source": geometry_source,
        "observed_bounds_containment_frame": {
            "min": observed_min.tolist(),
            "max": observed_max.tolist(),
        },
        "required_bounds_containment_frame": {
            "min": containment_min.tolist(),
            "max": containment_max.tolist(),
        },
        "interior_geometry_audit": interior_correction,
        "tolerance_m": float(tolerance_m),
        "containment_passed": containment_passed,
        "supported_cavity_union": cavity_union,
        "open_top": open_top,
        "require_below_rim": require_below_rim,
        "mechanism_checks": mechanism_checks,
        "mechanism_passed": mechanism_passed,
    }


def _stable_grasp(
    *,
    model: mujoco.MjModel,
    replay_qpos: np.ndarray,
    objects: dict[str, dict[str, Any]],
    object_name: str,
    hand: str,
) -> dict[str, Any]:
    object_id = _name_id(model, mujoco.mjtObj.mjOBJ_BODY, _body_name(objects[object_name]))
    site_id = _name_id(model, mujoco.mjtObj.mjOBJ_SITE, f"{hand}_gripper_center")
    data = mujoco.MjData(model)
    sample_count = min(25, len(replay_qpos))
    distances: list[float] = []
    heights: list[float] = []
    for qpos in replay_qpos[-sample_count:]:
        data.qpos[:] = qpos
        mujoco.mj_forward(model, data)
        distances.append(float(np.linalg.norm(data.xpos[object_id] - data.site_xpos[site_id])))
        heights.append(float(data.xpos[object_id, 2]))
    bounds = objects[object_name].get("local_bounds", {})
    half_height = 0.5 * float(
        np.asarray(bounds.get("max", [0.0, 0.0, 0.25]))[2]
        - np.asarray(bounds.get("min", [0.0, 0.0, 0.0]))[2]
    )
    maximum_distance_m = max(0.13, half_height)
    minimum_center_height_m = half_height + 0.08
    passed = bool(max(distances) <= maximum_distance_m and min(heights) >= minimum_center_height_m)
    return {
        "type": "stable_grasp",
        "passed": passed,
        "object": object_name,
        "hand": hand,
        "sample_frames": sample_count,
        "maximum_object_to_gripper_distance_m": max(distances),
        "allowed_distance_m": maximum_distance_m,
        "minimum_object_center_height_m": min(heights),
        "required_center_height_m": minimum_center_height_m,
    }


def _articulation_position(
    *,
    model: mujoco.MjModel,
    replay_qpos: np.ndarray,
    replay_qvel: np.ndarray | None,
    metadata: dict[str, Any],
    object_name: str,
    desired_state: str,
) -> dict[str, Any]:
    """Check a passive articulated interaction and its declared task region.

    Door metadata already owns the physical joint names and thresholds.  This
    evaluator only reads the completed replay; it neither advances MuJoCo nor
    changes the mechanism state.
    """

    if desired_state != "open":
        raise KeyError(
            f"articulation_position currently has no declared evaluator for {desired_state!r}"
        )
    door = metadata.get("door")
    success = metadata.get("success")
    if not isinstance(door, dict) or not isinstance(success, dict):
        raise KeyError("Door articulation verification requires door/success metadata")
    hinge_name = str(door["hinge_joint_name"])
    handle_name = str(door["handle_joint_name"])
    hinge_id = _name_id(model, mujoco.mjtObj.mjOBJ_JOINT, hinge_name)
    handle_id = _name_id(model, mujoco.mjtObj.mjOBJ_JOINT, handle_name)
    hinge_values = replay_qpos[:, int(model.jnt_qposadr[hinge_id])]
    handle_values = replay_qpos[:, int(model.jnt_qposadr[handle_id])]
    minimum_handle = float(success["minimum_handle_angle_rad"])
    minimum_hinge = float(success["minimum_door_angle_rad"])
    handle_indices = np.flatnonzero(handle_values >= minimum_handle)
    causal_hinge_max = (
        float(np.max(hinge_values[handle_indices[0] :])) if len(handle_indices) else float("-inf")
    )
    root_x = float(replay_qpos[-1, 0])
    root_y = float(replay_qpos[-1, 1])
    root_region_passed = bool(
        root_x >= float(success["minimum_final_root_x_m"])
        and abs(root_y) <= float(success["maximum_final_abs_root_y_m"])
    )
    stable_steps = min(int(success.get("required_stable_steps", 1)), len(replay_qpos))
    terminal_root_speed_max_m_s: float | None = None
    stable_passed = True
    if replay_qvel is not None and replay_qvel.ndim == 2 and len(replay_qvel):
        terminal_root_speed_max_m_s = float(
            np.max(np.linalg.norm(replay_qvel[-stable_steps:, :2], axis=1))
        )
        # This is the existing Task18 terminal stability intent.  Keep the
        # bound explicit and diagnostic rather than inventing a controller.
        stable_passed = terminal_root_speed_max_m_s <= 0.35
    handle_passed = bool(float(np.max(handle_values)) >= minimum_handle)
    hinge_passed = bool(causal_hinge_max >= minimum_hinge)
    passed = bool(handle_passed and hinge_passed and root_region_passed and stable_passed)
    return {
        "type": "articulation_position",
        "passed": passed,
        "object": object_name,
        "desired_state": desired_state,
        "handle_joint": handle_name,
        "door_joint": hinge_name,
        "maximum_handle_angle_rad": float(np.max(handle_values)),
        "required_handle_angle_rad": minimum_handle,
        "maximum_causal_door_angle_rad": causal_hinge_max,
        "required_door_angle_rad": minimum_hinge,
        "final_root_xy_m": [root_x, root_y],
        "required_final_root_region": {
            "minimum_x_m": float(success["minimum_final_root_x_m"]),
            "maximum_abs_y_m": float(success["maximum_final_abs_root_y_m"]),
        },
        "root_region_passed": root_region_passed,
        "terminal_stable_steps": stable_steps,
        "terminal_root_speed_max_m_s": terminal_root_speed_max_m_s,
        "terminal_root_speed_allowed_m_s": 0.35,
        "terminal_stability_passed": stable_passed,
        "causal_handle_before_door_check": True,
    }


def evaluate_compiled_task_replay(
    output_dir: str | Path, *, verify_completion: bool = False
) -> dict[str, Any]:
    """Evaluate the grounded terminal success contract without mutating physics."""

    root = Path(output_dir).expanduser().resolve()
    task_path = root / "runtime" / "interactive_task_segments.runtime.json"
    replay_path = root / "actual_replay.npz"
    model_path = root / "actual_replay.mjb"
    if not task_path.is_file():
        return {"available": False, "reason": "compiled_task_plan_unavailable"}
    plan = json.loads(task_path.read_text(encoding="utf-8"))
    contract = plan.get("physical_success_contract")
    if not isinstance(contract, dict):
        prepared_path = root / "prepared_task.json"
        if prepared_path.is_file():
            prepared = json.loads(prepared_path.read_text(encoding="utf-8"))
            source_target = Path(str(prepared.get("source_target", "")))
            if source_target.is_file():
                source_plan = json.loads(source_target.read_text(encoding="utf-8"))
                contract = source_plan.get("physical_success_contract")
    if not isinstance(contract, dict):
        return {"available": False, "reason": "physical_success_contract_unavailable"}
    if contract.get("schema") != "g1_physical_success_contract_v1":
        raise ValueError(f"Unsupported physical success schema {contract.get('schema')!r}")
    metadata_path = Path(plan["execution_context"]["scene_metadata_path"])
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    objects = _enrich_scene_objects_from_pose_contract(_scene_objects(metadata), plan)
    model = mujoco.MjModel.from_binary_path(str(model_path))
    with np.load(replay_path, allow_pickle=False) as replay:
        qpos = np.asarray(replay["qpos"], dtype=np.float64)
        qvel = np.asarray(replay["qvel"], dtype=np.float64) if "qvel" in replay.files else None
    if qpos.ndim != 2 or qpos.shape[1] != model.nq or len(qpos) < 1:
        raise ValueError(f"Replay qpos shape {qpos.shape} does not match model nq={model.nq}")
    data = mujoco.MjData(model)
    data.qpos[:] = qpos[-1]
    mujoco.mj_forward(model, data)
    results = []
    checks = [contract.get("terminal_check", {}), *contract.get("persistent_terminal_checks", [])]
    for check in checks:
        check_type = str(check.get("type", ""))
        if check_type == "full_object_containment":
            result = _full_object_containment(
                model=model,
                data=data,
                replay_qpos=qpos,
                objects=objects,
                metadata=metadata,
                object_name=str(check["object"]),
                container_name=str(check["container"]),
                tolerance_m=float(check.get("tolerance_m", 0.01)),
            )
        elif check_type == "stable_grasp":
            result = _stable_grasp(
                model=model,
                replay_qpos=qpos,
                objects=objects,
                object_name=str(check["object"]),
                hand=str(check["hand"]),
            )
        elif check_type == "articulation_position":
            result = _articulation_position(
                model=model,
                replay_qpos=qpos,
                replay_qvel=qvel,
                metadata=metadata,
                object_name=str(check.get("object", "door")),
                desired_state=str(check["desired_state"]),
            )
        else:
            return {
                "available": False,
                "reason": "unsupported_physical_success_type",
                "type": check_type,
            }
        if verify_completion:
            from humanoidverse.task_generation.success_completion import (
                verify_completion as completion_check,
            )

            completion = completion_check(
                model=model,
                data=data,
                qpos=qpos,
                objects=objects,
                check=check,
                geometric_result=result,
            )
            result["geometric_contract_passed"] = bool(result["passed"])
            result["completion_verification"] = completion
            result["passed"] = bool(result["passed"] and completion["passed"])
        results.append(result)
    return {
        "available": True,
        "passed": all(bool(item["passed"]) for item in results),
        "contract": contract,
        "terminal_check": results[0],
        "persistent_terminal_checks": results[1:],
        "read_only_replay_evaluation": True,
        "completion_verification_enabled": bool(verify_completion),
    }
