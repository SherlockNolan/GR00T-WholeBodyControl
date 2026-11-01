"""Standalone per-object interaction-binding authoring support.

The authoring draft is deliberately not an interactive-task project and is not
accepted by the rollout runtime.  It adapts into the existing IK project schema
only for browser preview, then publishes geometry to the existing global
binding library and interaction-template YAML after an explicit user action.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile
import time
from typing import Any, Mapping

import numpy as np
import yaml

from scripts.g1_interactive_ik_planner_core import (
    GLOBAL_KEYPOINT_BINDING_LIBRARY_PATH,
    GROUNDED_DEFAULT_POSE_RECOVERY_MODE,
    KEYPOINT_ORDER,
    PHASE_START_POSTURE_HOLD_KEYPOINTS,
    annotate_object_frame_permissions,
    apply_reference,
    create_project,
    ensure_phase_schema,
    frame_pose,
    inherit_hand_only_phase_body_endpoint,
    interaction_start_quaternion_wxyz,
    load_global_keypoint_binding_library,
    matrix_to_wxyz,
    normalize_wxyz,
    save_global_keypoint_binding_library,
    solve_project_keyframes,
    synchronize_unconstrained_keypoint_poses,
    wxyz_to_matrix,
    yaw_from_wxyz,
    yaw_wxyz,
    validate_phase_start_posture_holds,
)
from scripts.generate_g1_task18_door_motion import VLA_PICKER_DOF_NAMES
from humanoidverse.deploy_gripper.motion_reference_postprocess import (
    G1_LOWER_BODY_JOINTS,
)

from .scene_graph import SceneGraph
from .schemas import (
    InteractionSemantic,
    InteractionTemplate,
    PhaseType,
    Pose,
    SceneInstance,
)


AUTHORING_SCHEMA = "g1_interaction_binding_authoring_v7"
LEGACY_AUTHORING_SCHEMA = "g1_interaction_binding_authoring_v1"
INTERMEDIATE_AUTHORING_SCHEMA = "g1_interaction_binding_authoring_v2"
PREVIOUS_AUTHORING_SCHEMA = "g1_interaction_binding_authoring_v3"
LAST_FLAT_AUTHORING_SCHEMA = "g1_interaction_binding_authoring_v4"
PREVIOUS_SEGMENT_AUTHORING_SCHEMA = "g1_interaction_binding_authoring_v5"
PREVIOUS_EXPLICIT_SELECTION_AUTHORING_SCHEMA = "g1_interaction_binding_authoring_v6"
GLOBAL_BINDING_SCHEMA = "g1_global_object_keypoint_bindings_v1"
JOINT_POSTURE_PRIOR_REPRESENTATION = "phase_start_relative_full_dof_delta"
POSTURE_REFERENCE_CAPTURED = "captured_phase_relative"
POSTURE_REFERENCE_DEFAULT = "default_robot_pose"
POSTURE_REFERENCE_INHERIT = "inherit_previous"
# The authoring pose and object-relative target traverse two inverse SE(3)
# compositions and a JSON round trip.  Keep this gate far tighter than any IK
# or UI precision, but above unavoidable double-precision quaternion noise.
BOUND_AUTHORING_POSITION_TOLERANCE_M = 1.0e-6
BOUND_AUTHORING_ROTATION_TOLERANCE_DEG = 1.0e-4
DEFAULT_SEGMENT_HANDOFF_DURATION_S = 1.0
SONIC_UPPER_BODY_JOINT_NAMES = tuple(
    name for name in VLA_PICKER_DOF_NAMES if name not in set(G1_LOWER_BODY_JOINTS)
)

SEMANTIC_PHASE_PRESETS: dict[InteractionSemantic, tuple[str, ...]] = {
    InteractionSemantic.GRASP: ("pregrasp", "grasp", "lift"),
    InteractionSemantic.PLACE_IN: ("preplace", "place", "retract"),
    InteractionSemantic.PLACE_ON: ("preplace", "place", "retract"),
    InteractionSemantic.PRESS: ("hover", "contact", "depress", "retract"),
    InteractionSemantic.PULL: ("approach", "contact", "pull", "retract"),
    InteractionSemantic.PUSH: ("approach", "contact", "push", "retract"),
    InteractionSemantic.ROTATE: ("approach", "contact", "rotate", "retract"),
    InteractionSemantic.OPEN: ("approach", "contact", "actuate", "release"),
    InteractionSemantic.CLOSE: ("approach", "contact", "actuate", "release"),
    InteractionSemantic.TRAVERSE: ("pre_traverse", "post_traverse"),
    InteractionSemantic.HANDOVER: ("approach", "transfer", "retract"),
}


def _default_sonic_upper_body_reference(full_dof: Any) -> dict[str, Any]:
    values = np.asarray(full_dof, dtype=np.float64).reshape(
        len(VLA_PICKER_DOF_NAMES)
    )
    index = {name: offset for offset, name in enumerate(VLA_PICKER_DOF_NAMES)}
    return {
        "enabled": False,
        "representation": "absolute_named_joint_position",
        "joint_names": list(SONIC_UPPER_BODY_JOINT_NAMES),
        "target_rad": [float(values[index[name]]) for name in SONIC_UPPER_BODY_JOINT_NAMES],
        "reference_generation_only": True,
    }


def _next_segment_id(segments: list[dict[str, Any]], segment_type: str) -> str:
    prefix = "sonic" if segment_type == "sonic" else "ik"
    used = {str(item.get("segment_id", "")) for item in segments}
    counter = 1
    while f"{prefix}_{counter:03d}" in used:
        counter += 1
    return f"{prefix}_{counter:03d}"


def authoring_segments(draft: Mapping[str, Any]) -> list[dict[str, Any]]:
    return draft["segments"]  # type: ignore[return-value]


def active_authoring_segment(draft: Mapping[str, Any]) -> dict[str, Any]:
    segment_id = str(draft["active_segment_id"])
    return next(
        item for item in authoring_segments(draft) if str(item["segment_id"]) == segment_id
    )


def _nearest_segment(
    draft: Mapping[str, Any], *, segment_type: str, prefer_after: bool
) -> dict[str, Any]:
    segments = authoring_segments(draft)
    active = active_authoring_segment(draft)
    index = segments.index(active)
    offsets = (
        list(range(index, len(segments))) + list(range(index - 1, -1, -1))
        if prefer_after
        else list(range(index, -1, -1)) + list(range(index + 1, len(segments)))
    )
    return next(
        segments[item_index]
        for item_index in offsets
        if str(segments[item_index]["segment_type"]) == segment_type
    )


def _attach_active_compatibility_aliases(draft: dict[str, Any]) -> None:
    """Point legacy helper fields at the currently edited segment payloads."""

    active = active_authoring_segment(draft)
    navigation_segment = (
        active
        if active["segment_type"] == "sonic"
        else _nearest_segment(draft, segment_type="sonic", prefer_after=False)
    )
    ik_segment = (
        active
        if active["segment_type"] == "ik"
        else _nearest_segment(draft, segment_type="ik", prefer_after=True)
    )
    draft["navigation"] = navigation_segment["navigation"]
    draft["phases"] = ik_segment["phases"]


def activate_authoring_segment(draft: dict[str, Any], segment_id: str) -> dict[str, Any]:
    segment = next(
        item
        for item in authoring_segments(draft)
        if str(item["segment_id"]) == str(segment_id)
    )
    draft["active_segment_id"] = str(segment["segment_id"])
    _attach_active_compatibility_aliases(draft)
    draft.pop("preview", None)
    return segment


def _repo_path(value: str | Path, repo_root: str | Path) -> Path:
    path = Path(value).expanduser()
    return (path if path.is_absolute() else Path(repo_root) / path).resolve()


def _portable_authoring_path(value: Any, *, source_path: Path) -> Any:
    """Rebase a stale checkout-absolute authoring path onto this repository.

    Authoring files are portable data assets, but older UI saves recorded the
    checkout root (for example ``/data/cgy/vla-humanoid``).  Keep an existing
    absolute path authoritative.  Only when it no longer exists do we recover
    the suffix below ``vla-humanoid`` against the repository containing the
    authoring file.  Unknown absolute paths remain unchanged and therefore
    still fail closed in the normal loader.
    """

    if not isinstance(value, str) or not value:
        return value
    path = Path(value).expanduser()
    if not path.is_absolute() or path.exists():
        return value
    try:
        marker_index = path.parts.index("vla-humanoid")
    except ValueError:
        return value
    relative = Path(*path.parts[marker_index + 1 :])
    repo_root = next(
        (
            parent
            for parent in source_path.parents
            if (parent / "humanoidverse").is_dir()
            and (parent / "data/g1_task_generation").is_dir()
        ),
        None,
    )
    if repo_root is None:
        return value
    candidate = (repo_root / relative).resolve()
    return str(candidate) if candidate.exists() else value


def _safe_id(value: str) -> str:
    normalized = re.sub(r"[^a-zA-Z0-9_]+", "_", str(value)).strip("_").lower()
    if not normalized:
        raise ValueError("Authoring identifier cannot be empty")
    return normalized


def _finite_vector(value: Any, length: int, context: str) -> list[float]:
    try:
        result = np.asarray(value, dtype=np.float64).reshape(length)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{context} must contain exactly {length} numbers") from exc
    if not np.isfinite(result).all():
        raise ValueError(f"{context} must be finite")
    return result.tolist()


def _atomic_json(path: Path, payload: Mapping[str, Any]) -> Path:
    path = path.expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, ensure_ascii=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        json.loads(temporary.read_text(encoding="utf-8"))
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return path


def _atomic_yaml(path: Path, payload: Mapping[str, Any]) -> Path:
    path = path.expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent)
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            yaml.safe_dump(
                dict(payload),
                stream,
                sort_keys=False,
                allow_unicode=True,
                default_flow_style=False,
            )
            stream.flush()
            os.fsync(stream.fileno())
        yaml.safe_load(temporary.read_text(encoding="utf-8"))
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return path


def _object_relative_pose(object_pose: Pose, world_position: Any, world_quaternion: Any) -> Pose:
    object_rotation = wxyz_to_matrix(object_pose.quaternion_wxyz)
    world_rotation = wxyz_to_matrix(world_quaternion)
    relative_position = object_rotation.T @ (
        np.asarray(world_position, dtype=np.float64) - np.asarray(object_pose.xyz)
    )
    relative_quaternion = matrix_to_wxyz(object_rotation.T @ world_rotation)
    return Pose(tuple(relative_position.tolist()), tuple(relative_quaternion.tolist()))


def _relative_pose(parent_pose: Pose, world_position: Any, world_quaternion: Any) -> Pose:
    parent_rotation = wxyz_to_matrix(parent_pose.quaternion_wxyz)
    world_rotation = wxyz_to_matrix(world_quaternion)
    relative_position = parent_rotation.T @ (
        np.asarray(world_position, dtype=np.float64) - np.asarray(parent_pose.xyz)
    )
    relative_quaternion = matrix_to_wxyz(parent_rotation.T @ world_rotation)
    return Pose(tuple(relative_position.tolist()), tuple(relative_quaternion.tolist()))


def _compose_relative_pose(parent_pose: Pose, relative: Mapping[str, Any]) -> Pose:
    parent_rotation = wxyz_to_matrix(parent_pose.quaternion_wxyz)
    relative_rotation = wxyz_to_matrix(relative["relative_quaternion_wxyz"])
    position = np.asarray(parent_pose.xyz) + parent_rotation @ np.asarray(
        relative["relative_position"], dtype=np.float64
    )
    return Pose(
        tuple(position.tolist()),
        tuple(matrix_to_wxyz(parent_rotation @ relative_rotation).tolist()),
    )


def resolve_target_world_pose(
    draft: Mapping[str, Any], phase_index: int, keypoint: str
) -> Pose:
    targets = draft["phases"][int(phase_index)]["targets"]
    if str(keypoint) not in targets:
        raise KeyError(
            f"Phase {phase_index} has no explicit {keypoint!r} target; it is solved by IK rules"
        )
    target = targets[str(keypoint)]
    object_pose = Pose.from_dict(draft["object_pose"], "authoring.object_pose")
    relative = Pose(
        tuple(
            (
                np.asarray(target["relative_position"], dtype=np.float64)
                + np.asarray(target.get("extra_offset_object_m", [0.0, 0.0, 0.0]))
            ).tolist()
        ),
        tuple(normalize_wxyz(target["relative_quaternion_wxyz"]).tolist()),
    )
    from .scene_graph import compose_pose

    return compose_pose(object_pose, relative)


def update_target_from_world_pose(
    draft: dict[str, Any],
    phase_index: int,
    keypoint: str,
    *,
    world_position: Any,
    world_quaternion_wxyz: Any,
) -> None:
    targets = draft["phases"][int(phase_index)]["targets"]
    if str(keypoint) not in targets:
        targets[str(keypoint)] = {
            "orientation_enabled": "hand" in str(keypoint) or "foot" in str(keypoint),
            "binding_id": "",
            "display_name": f"{draft['template_id']} / {draft['phases'][int(phase_index)]['name']} / {keypoint}",
            "relative_position": [0.0, 0.0, 0.0],
            "relative_quaternion_wxyz": [1.0, 0.0, 0.0, 0.0],
            "extra_offset_object_m": [0.0, 0.0, 0.0],
        }
    target = targets[str(keypoint)]
    object_pose = Pose.from_dict(draft["object_pose"], "authoring.object_pose")
    relative = _object_relative_pose(
        object_pose, world_position, world_quaternion_wxyz
    )
    extra = np.asarray(
        target.get("extra_offset_object_m", [0.0, 0.0, 0.0]), dtype=np.float64
    )
    target["relative_position"] = (
        np.asarray(relative.xyz, dtype=np.float64) - extra
    ).tolist()
    target["relative_quaternion_wxyz"] = list(relative.quaternion_wxyz)
    binding_id = str(target.get("binding_id", "")).strip()
    if binding_id:
        # One global binding may be reused by several phases with different
        # per-phase offsets.  Editing its base SE(3) in any phase must update
        # every draft reference to that same authority.
        for phase in draft["phases"]:
            for candidate in phase["targets"].values():
                if str(candidate.get("binding_id", "")).strip() == binding_id:
                    candidate["relative_position"] = list(target["relative_position"])
                    candidate["relative_quaternion_wxyz"] = list(
                        target["relative_quaternion_wxyz"]
                    )
        for candidate_phase_index, candidate_phase in enumerate(draft["phases"]):
            for candidate_keypoint, candidate in candidate_phase["targets"].items():
                if str(candidate.get("binding_id", "")).strip() == binding_id:
                    _synchronize_bound_authoring_pose(
                        draft, candidate_phase_index, candidate_keypoint
                    )
    else:
        _synchronize_bound_authoring_pose(draft, phase_index, str(keypoint))
    draft.pop("preview", None)


def update_target_metadata(
    draft: dict[str, Any],
    phase_index: int,
    keypoint: str,
    *,
    orientation_enabled: bool,
    display_name: str,
) -> None:
    target = draft["phases"][int(phase_index)]["targets"][str(keypoint)]
    target["orientation_enabled"] = bool(orientation_enabled)
    target["display_name"] = str(display_name).strip()
    binding_id = str(target.get("binding_id", "")).strip()
    if binding_id:
        for phase in draft["phases"]:
            for candidate in phase["targets"].values():
                if str(candidate.get("binding_id", "")).strip() == binding_id:
                    candidate["orientation_enabled"] = bool(orientation_enabled)
                    candidate["display_name"] = str(display_name).strip()
    draft.pop("preview", None)


def resolve_authoring_keypoint_world_pose(
    draft: Mapping[str, Any], phase_index: int, keypoint: str
) -> Pose:
    phase = draft["phases"][int(phase_index)]
    if str(keypoint) in phase["targets"]:
        return resolve_target_world_pose(draft, phase_index, keypoint)
    authored = phase["authoring_keypoints"].get(str(keypoint))
    if authored is None:
        raise KeyError(f"Phase {phase_index} has no authoring pose for {keypoint!r}")
    return _compose_relative_pose(resolve_stance_world_pose(draft), authored)


def _synchronize_bound_authoring_pose(
    draft: dict[str, Any], phase_index: int, keypoint: str
) -> None:
    """Keep the UI authoring pose identical to its bound runtime target."""

    phase = draft["phases"][int(phase_index)]
    keypoint = str(keypoint)
    if keypoint not in phase["targets"]:
        return
    world = resolve_target_world_pose(draft, phase_index, keypoint)
    relative = _relative_pose(
        resolve_stance_world_pose(draft), world.xyz, world.quaternion_wxyz
    )
    authored = phase["authoring_keypoints"].setdefault(keypoint, {})
    authored.update(
        {
            "active": True,
            "orientation_enabled": bool(
                phase["targets"][keypoint]["orientation_enabled"]
            ),
            "relative_position": list(relative.xyz),
            "relative_quaternion_wxyz": list(relative.quaternion_wxyz),
        }
    )


def _assert_bound_authoring_consistency(draft: Mapping[str, Any]) -> None:
    """Fail closed if the page would publish a pose different from its gizmo."""

    stance = resolve_stance_world_pose(draft)
    for phase_index, phase in enumerate(draft["phases"]):
        for keypoint in phase["targets"]:
            authored = phase["authoring_keypoints"].get(keypoint)
            if authored is None:
                # Headless draft publication may not have opened the preview
                # page and therefore has no redundant authoring-frame cache.
                # The object-relative target remains the sole authority.
                continue
            shown = _compose_relative_pose(stance, authored)
            published = resolve_target_world_pose(draft, phase_index, keypoint)
            position_error = float(
                np.linalg.norm(np.asarray(shown.xyz) - np.asarray(published.xyz))
            )
            quaternion_dot = abs(
                float(
                    np.dot(
                        normalize_wxyz(shown.quaternion_wxyz),
                        normalize_wxyz(published.quaternion_wxyz),
                    )
                )
            )
            rotation_error_deg = math.degrees(
                2.0 * math.acos(float(np.clip(quaternion_dot, -1.0, 1.0)))
            )
            if (
                position_error > BOUND_AUTHORING_POSITION_TOLERANCE_M
                or rotation_error_deg > BOUND_AUTHORING_ROTATION_TOLERANCE_DEG
            ):
                raise ValueError(
                    f"Phase {phase['name']!r} bound keypoint {keypoint!r} diverges "
                    f"between the authoring gizmo and object-relative target: "
                    f"position={position_error * 1000.0:.3f} mm, "
                    f"rotation={rotation_error_deg:.6f} deg"
                )


def update_authoring_keypoint_from_world_pose(
    draft: dict[str, Any],
    phase_index: int,
    keypoint: str,
    *,
    world_position: Any,
    world_quaternion_wxyz: Any,
    activate: bool = True,
) -> None:
    phase = draft["phases"][int(phase_index)]
    relative = _relative_pose(
        resolve_stance_world_pose(draft), world_position, world_quaternion_wxyz
    )
    authored = phase["authoring_keypoints"].setdefault(str(keypoint), {})
    authored.update(
        {
            "active": bool(activate),
            "orientation_enabled": bool(
                authored.get(
                    "orientation_enabled",
                    "hand" in str(keypoint) or "foot" in str(keypoint),
                )
            ),
            "relative_position": list(relative.xyz),
            "relative_quaternion_wxyz": list(relative.quaternion_wxyz),
        }
    )
    if str(keypoint) in phase["targets"]:
        update_target_from_world_pose(
            draft,
            phase_index,
            keypoint,
            world_position=world_position,
            world_quaternion_wxyz=world_quaternion_wxyz,
        )
    draft.pop("preview", None)


def bind_manually_edited_keypoint_from_world_pose(
    draft: dict[str, Any],
    phase_index: int,
    keypoint: str,
    *,
    world_position: Any,
    world_quaternion_wxyz: Any,
) -> None:
    """Record a human gizmo edit as an object-relative runtime binding."""

    previous = resolve_authoring_keypoint_world_pose(
        draft, phase_index, keypoint
    )
    requested_quaternion = normalize_wxyz(world_quaternion_wxyz)
    rotation_dot = float(
        np.clip(
            abs(np.dot(previous.quaternion_wxyz, requested_quaternion)), 0.0, 1.0
        )
    )
    rotation_changed = 2.0 * math.acos(rotation_dot) > 1.0e-5
    update_authoring_keypoint_from_world_pose(
        draft,
        phase_index,
        keypoint,
        world_position=world_position,
        world_quaternion_wxyz=world_quaternion_wxyz,
        activate=True,
    )
    if str(keypoint) not in draft["phases"][int(phase_index)]["targets"]:
        set_keypoint_object_binding(draft, phase_index, keypoint, enabled=True)
    authored = draft["phases"][int(phase_index)]["authoring_keypoints"][str(keypoint)]
    if rotation_changed:
        authored["orientation_enabled"] = True
    target = draft["phases"][int(phase_index)]["targets"][str(keypoint)]
    target["orientation_enabled"] = bool(authored["orientation_enabled"])


def set_keypoint_object_binding(
    draft: dict[str, Any], phase_index: int, keypoint: str, *, enabled: bool
) -> None:
    phase = draft["phases"][int(phase_index)]
    keypoint = str(keypoint)
    if enabled:
        # A newly authored Cartesian target supersedes a phase-level request
        # to recover the untouched default robot posture.
        phase["posture_reference_mode"] = POSTURE_REFERENCE_CAPTURED
        if keypoint in PHASE_START_POSTURE_HOLD_KEYPOINTS:
            phase["phase_start_posture_holds"] = [
                item
                for item in phase.get("phase_start_posture_holds", [])
                if item != keypoint
            ]
        world = resolve_authoring_keypoint_world_pose(draft, phase_index, keypoint)
        update_target_from_world_pose(
            draft,
            phase_index,
            keypoint,
            world_position=world.xyz,
            world_quaternion_wxyz=world.quaternion_wxyz,
        )
        phase["authoring_keypoints"][keypoint]["active"] = True
    else:
        if keypoint in phase["targets"]:
            world = resolve_target_world_pose(draft, phase_index, keypoint)
            update_authoring_keypoint_from_world_pose(
                draft,
                phase_index,
                keypoint,
                world_position=world.xyz,
                world_quaternion_wxyz=world.quaternion_wxyz,
                activate=True,
            )
            phase["targets"].pop(keypoint, None)
        selected = [
            name
            for name in phase.get("runtime_compensation_keypoints", [])
            if name != keypoint
        ]
        phase["runtime_compensation_keypoints"] = selected
        phase["runtime_compensation"] = bool(selected)
    draft.pop("preview", None)


def hands_for_phase(phase_type: str, scope: str = "right") -> dict[str, str]:
    """Return the only supported hand-state map for an authoring phase."""

    if phase_type == "spatial_motion":
        return {"left": "hold", "right": "hold"}
    if phase_type not in {"open_hand", "close_hand"}:
        raise ValueError(f"Unsupported phase type {phase_type!r}")
    if scope not in {"left", "right", "both"}:
        raise ValueError(f"Unsupported hand scope {scope!r}")
    action = "open" if phase_type == "open_hand" else "closed"
    return {
        "left": action if scope in {"left", "both"} else "hold",
        "right": action if scope in {"right", "both"} else "hold",
    }


def hand_scope_for_phase(phase: Mapping[str, Any]) -> str:
    """Recover left/right/both from a hand-only phase payload."""

    phase_type = str(phase["phase_type"])
    if phase_type == "spatial_motion":
        return "right"
    action = "open" if phase_type == "open_hand" else "closed"
    left = phase.get("hands", {}).get("left") == action
    right = phase.get("hands", {}).get("right") == action
    if left and right:
        return "both"
    if left:
        return "left"
    return "right"


def reset_keypoint_to_default_reference(
    draft: dict[str, Any],
    preview_project: Mapping[str, Any],
    model: Any,
    data: Any,
    phase_index: int,
    keypoint: str,
) -> Pose:
    """Restore one point and make a hand keep its Phase-entry arm posture."""

    root_position = np.asarray(
        preview_project["robot"]["interaction_start"]["position"],
        dtype=np.float64,
    )
    root_quaternion = interaction_start_quaternion_wxyz(dict(preview_project))
    full_dof = np.asarray(
        preview_project["robot"]["default_full_dof"], dtype=np.float64
    )
    apply_reference(
        model,
        data,
        root_position=root_position,
        root_quaternion_wxyz=root_quaternion,
        full_dof=full_dof,
    )
    position, quaternion = frame_pose(
        model,
        data,
        preview_project["robot"]["keypoint_bindings"][str(keypoint)],
    )
    set_keypoint_object_binding(
        draft, phase_index, keypoint, enabled=False
    )
    update_authoring_keypoint_from_world_pose(
        draft,
        phase_index,
        keypoint,
        world_position=position,
        world_quaternion_wxyz=quaternion,
        activate=True,
    )
    if str(keypoint) in PHASE_START_POSTURE_HOLD_KEYPOINTS:
        holds = validate_phase_start_posture_holds(
            draft["phases"][int(phase_index)].get(
                "phase_start_posture_holds"
            ),
            context=(
                f"phases[{int(phase_index)}].phase_start_posture_holds"
            ),
        )
        if str(keypoint) not in holds:
            holds.append(str(keypoint))
        draft["phases"][int(phase_index)][
            "phase_start_posture_holds"
        ] = validate_phase_start_posture_holds(
            holds,
            context=(
                f"phases[{int(phase_index)}].phase_start_posture_holds"
            ),
        )
    return Pose(tuple(position.tolist()), tuple(quaternion.tolist()))


def capture_phase_joint_posture_prior(
    draft: dict[str, Any],
    phase_index: int,
    *,
    phase_start_full_dof: Any,
    solved_full_dof: Any,
) -> dict[str, Any]:
    start = np.asarray(phase_start_full_dof, dtype=np.float64).reshape(
        len(VLA_PICKER_DOF_NAMES)
    )
    solved = np.asarray(solved_full_dof, dtype=np.float64).reshape(
        len(VLA_PICKER_DOF_NAMES)
    )
    delta = solved - start
    if not np.isfinite(delta).all():
        raise ValueError("Solved phase posture delta must be finite")
    prior = {
        "enabled": True,
        "representation": JOINT_POSTURE_PRIOR_REPRESENTATION,
        "joint_names": list(VLA_PICKER_DOF_NAMES),
        "delta_rad": delta.tolist(),
        "soft_constraint_only": True,
        "regularization_source": "shared_whole_body_ik_joint_regularization",
    }
    draft["phases"][int(phase_index)]["joint_posture_prior"] = prior
    return copy.deepcopy(prior)


def resolve_stance_world_pose(draft: Mapping[str, Any]) -> Pose:
    object_pose = Pose.from_dict(draft["object_pose"], "authoring.object_pose")
    navigation = draft["navigation"]
    offset = wxyz_to_matrix(object_pose.quaternion_wxyz) @ np.asarray(
        navigation["root_object_relative_xyz"], dtype=np.float64
    )
    position = np.asarray(object_pose.xyz, dtype=np.float64) + offset
    position[2] = float(draft["robot_root_height_m"])
    mode = str(navigation["yaw_mode"])
    if mode == "face_object":
        yaw = math.atan2(
            float(object_pose.xyz[1]) - float(position[1]),
            float(object_pose.xyz[0]) - float(position[0]),
        )
    elif mode == "object_yaw":
        yaw = object_pose.yaw_rad
    elif mode == "fixed_world":
        yaw = 0.0
    else:
        raise ValueError(f"Unsupported yaw mode {mode!r}")
    yaw += math.radians(float(navigation["yaw_offset_deg"]))
    return Pose(tuple(position.tolist()), tuple(yaw_wxyz(yaw).tolist()))


def update_stance_from_world_pose(
    draft: dict[str, Any], *, world_position: Any, world_yaw_rad: float
) -> None:
    object_pose = Pose.from_dict(draft["object_pose"], "authoring.object_pose")
    object_rotation = wxyz_to_matrix(object_pose.quaternion_wxyz)
    position = np.asarray(world_position, dtype=np.float64).reshape(3)
    relative = object_rotation.T @ (position - np.asarray(object_pose.xyz))
    relative[2] = 0.0
    mode = str(draft["navigation"]["yaw_mode"])
    if mode == "face_object":
        base_yaw = math.atan2(
            float(object_pose.xyz[1]) - float(position[1]),
            float(object_pose.xyz[0]) - float(position[0]),
        )
    elif mode == "object_yaw":
        base_yaw = object_pose.yaw_rad
    elif mode == "fixed_world":
        base_yaw = 0.0
    else:
        raise ValueError(f"Unsupported yaw mode {mode!r}")
    offset = math.degrees(math.atan2(math.sin(world_yaw_rad - base_yaw), math.cos(world_yaw_rad - base_yaw)))
    draft["navigation"]["root_object_relative_xyz"] = relative.tolist()
    draft["navigation"]["yaw_offset_deg"] = float(offset)
    # Only an immediately following IK block starts from this SONIC terminal.
    # ``draft['phases']`` is a compatibility alias and, for a trailing SONIC,
    # may point backward to the preceding IK block.  Updating that alias here
    # would incorrectly re-express already-authored IK gizmos in the *later*
    # SONIC stance while leaving their object-relative runtime targets intact.
    segments = authoring_segments(draft)
    active = active_authoring_segment(draft)
    active_index = segments.index(active)
    following = (
        segments[active_index + 1]
        if active_index + 1 < len(segments)
        and segments[active_index + 1]["segment_type"] == "ik"
        else None
    )
    if following is not None:
        draft["phases"] = following["phases"]
        for phase_index, phase in enumerate(following["phases"]):
            for keypoint in phase["targets"]:
                _synchronize_bound_authoring_pose(draft, phase_index, keypoint)
        _attach_active_compatibility_aliases(draft)
    draft.pop("preview", None)


def _default_phase_names(template: InteractionTemplate) -> tuple[str, ...]:
    spatial = tuple(
        phase.name for phase in template.phases if phase.phase_type is PhaseType.SPATIAL
    )
    return spatial or SEMANTIC_PHASE_PRESETS[template.semantic]


def _draft_phase_type(phase_type: PhaseType) -> str:
    return "spatial_motion" if phase_type is PhaseType.SPATIAL else phase_type.value


def _empty_phase_payload(
    *,
    name: str,
    phase_type: str,
    duration_s: float,
    hands: Mapping[str, str],
    runtime_compensation: bool = False,
    replan_attempts: int = 1,
) -> dict[str, Any]:
    return {
        "name": str(name),
        "phase_type": str(phase_type),
        "duration_s": float(duration_s),
        "hands": (
            hands_for_phase("spatial_motion")
            if str(phase_type) == "spatial_motion"
            else hands_for_phase(
                str(phase_type),
                "both"
                if (
                    str(hands.get("left", "hold"))
                    == ("open" if str(phase_type) == "open_hand" else "closed")
                    and str(hands.get("right", "hold"))
                    == ("open" if str(phase_type) == "open_hand" else "closed")
                )
                else (
                    "left"
                    if str(hands.get("left", "hold"))
                    == ("open" if str(phase_type) == "open_hand" else "closed")
                    else "right"
                ),
            )
        ),
        "runtime_compensation": bool(runtime_compensation),
        "runtime_compensation_keypoints": [],
        "replan_attempts": int(replan_attempts),
        "targets": {},
        "authoring_keypoints": {},
        "joint_posture_prior": {"enabled": False},
        "phase_start_posture_holds": [],
        "posture_reference_mode": (
            POSTURE_REFERENCE_CAPTURED
            if str(phase_type) == "spatial_motion"
            else POSTURE_REFERENCE_INHERIT
        ),
    }


def add_authoring_segment(
    draft: dict[str, Any],
    segment_type: str,
    *,
    after_segment_id: str,
    default_full_dof: Any,
) -> dict[str, Any]:
    if segment_type not in {"sonic", "ik"}:
        raise ValueError(f"Unsupported authoring segment type {segment_type!r}")
    segments = authoring_segments(draft)
    insert_index = next(
        index + 1
        for index, item in enumerate(segments)
        if str(item["segment_id"]) == str(after_segment_id)
    )
    segment_id = _next_segment_id(segments, segment_type)
    count = 1 + sum(item["segment_type"] == segment_type for item in segments)
    if segment_type == "sonic":
        source = _nearest_segment(draft, segment_type="sonic", prefer_after=False)
        segment = {
            "segment_id": segment_id,
            "segment_type": "sonic",
            "name": f"SONIC 导航 {count}",
            "handoff_duration_s": DEFAULT_SEGMENT_HANDOFF_DURATION_S,
            "navigation": copy.deepcopy(source["navigation"]),
            "upper_body_reference": _default_sonic_upper_body_reference(
                default_full_dof
            ),
        }
    else:
        phase = _empty_phase_payload(
            name=f"new_phase_{count}",
            phase_type="spatial_motion",
            duration_s=3.0,
            hands=hands_for_phase("spatial_motion"),
        )
        segment = {
            "segment_id": segment_id,
            "segment_type": "ik",
            "name": f"IK 操作 {count}",
            "handoff_duration_s": DEFAULT_SEGMENT_HANDOFF_DURATION_S,
            "phases": [phase],
        }
    segments.insert(insert_index, segment)
    activate_authoring_segment(draft, segment_id)
    return segment


def move_authoring_segment(
    draft: dict[str, Any], segment_id: str, offset: int
) -> int:
    segments = authoring_segments(draft)
    index = next(
        index
        for index, item in enumerate(segments)
        if str(item["segment_id"]) == str(segment_id)
    )
    destination = index + int(offset)
    if index == 0 or destination <= 0 or destination >= len(segments):
        return index
    segments[index], segments[destination] = segments[destination], segments[index]
    activate_authoring_segment(draft, segment_id)
    return destination


def delete_authoring_segment(draft: dict[str, Any], segment_id: str) -> dict[str, Any]:
    segments = authoring_segments(draft)
    index = next(
        index
        for index, item in enumerate(segments)
        if str(item["segment_id"]) == str(segment_id)
    )
    if index == 0:
        raise ValueError("第一段 SONIC 是 interaction 起点，不能删除")
    target = segments[index]
    if sum(item["segment_type"] == target["segment_type"] for item in segments) <= 1:
        raise ValueError(f"至少保留一个 {str(target['segment_type']).upper()} 段")
    removed = segments.pop(index)
    replacement = segments[min(index, len(segments) - 1)]
    activate_authoring_segment(draft, str(replacement["segment_id"]))
    return removed


def set_sonic_upper_body_reference(
    draft: dict[str, Any], segment_id: str, target_full_dof: Any
) -> dict[str, Any]:
    segment = next(
        item
        for item in authoring_segments(draft)
        if str(item["segment_id"]) == str(segment_id)
    )
    if segment["segment_type"] != "sonic":
        raise ValueError("Only a SONIC segment can own an upper-body reference")
    reference = _default_sonic_upper_body_reference(target_full_dof)
    reference["enabled"] = True
    segment["upper_body_reference"] = reference
    draft.pop("preview", None)
    return copy.deepcopy(reference)


def _binding_records_by_id(binding_library_path: Path) -> dict[str, dict[str, Any]]:
    payload = load_global_keypoint_binding_library(binding_library_path)
    return {str(item["binding_id"]): item for item in payload["records"]}


def create_authoring_draft(
    *,
    scene_instance_path: str | Path,
    interaction_template_path: str | Path,
    object_name: str,
    object_argument: str,
    project_path: str | Path,
    repo_root: str | Path,
    binding_library_path: str | Path = GLOBAL_KEYPOINT_BINDING_LIBRARY_PATH,
) -> dict[str, Any]:
    repo = Path(repo_root).expanduser().resolve()
    scene_path = _repo_path(scene_instance_path, repo)
    template_path = _repo_path(interaction_template_path, repo)
    binding_path = _repo_path(binding_library_path, repo)
    scene = SceneInstance.from_path(scene_path)
    graph = SceneGraph(scene)
    obj = graph.get_object(object_name)
    object_pose = graph.world_pose(object_name)
    template = InteractionTemplate.from_path(template_path)
    existing_bindings = _binding_records_by_id(binding_path)
    seed_project = create_project(
        scene_mjcf_path=_repo_path(scene.base_mjcf_path, repo),
        scene_metadata_path=_repo_path(
            scene.derived_scene_metadata_path or scene.scene_metadata_path, repo
        ),
        project_path=Path(project_path).expanduser().resolve().with_name(
            "authoring_seed_project.json"
        ),
    )

    def authoring_navigation_payload(navigation: Any | None) -> dict[str, Any]:
        if navigation is None:
            return {
            "required": True,
            "object_argument": str(object_argument),
            "root_object_relative_xyz": [-0.65, 0.0, 0.0],
            "preserve_carried_upper_body": False,
            "terminal_hold_s": 0.0,
            "yaw_mode": "face_object",
            "yaw_offset_deg": 0.0,
            "terminal_xy_tolerance_m": 0.05,
            "terminal_yaw_tolerance_deg": 10.0,
            "planning_obstacle_exclusions": [],
        }
        return {
            "required": bool(navigation.required),
            "object_argument": str(navigation.object_argument),
            "root_object_relative_xyz": list(navigation.root_object_relative_xyz),
            "preserve_carried_upper_body": bool(navigation.preserve_carried_upper_body),
            "terminal_hold_s": navigation.terminal_hold_s,
            "yaw_mode": navigation.yaw_mode,
            "yaw_offset_deg": navigation.yaw_offset_deg,
            "terminal_xy_tolerance_m": navigation.terminal_xy_tolerance_m,
            "terminal_yaw_tolerance_deg": navigation.terminal_yaw_tolerance_deg,
            "planning_obstacle_exclusions": list(
                navigation.planning_obstacle_exclusions
            ),
        }

    navigation_payload = authoring_navigation_payload(template.navigation)

    phases: list[dict[str, Any]] = []
    source_sequence: list[Any] = list(template.phases)
    if not source_sequence:
        source_sequence = [None] * len(_default_phase_names(template))
    fallback_names = iter(_default_phase_names(template))
    current_hands = {"left": "hold", "right": "hold"}
    for source_phase in source_sequence:
        phase_name = source_phase.name if source_phase is not None else next(fallback_names)
        phase_type = (
            _draft_phase_type(source_phase.phase_type)
            if source_phase is not None
            else "spatial_motion"
        )
        if source_phase is not None:
            current_hands.update(source_phase.hands)
        targets: dict[str, Any] = {}
        source_targets = (
            source_phase.targets
            if source_phase is not None and source_phase.phase_type is PhaseType.SPATIAL
            else {}
        )
        for keypoint, source_target in source_targets.items():
            binding_id = "" if source_target is None else source_target.binding.binding_id
            record = existing_bindings.get(binding_id)
            targets[keypoint] = {
                "orientation_enabled": bool(
                    record.get("orientation_enabled", "hand" in keypoint or "foot" in keypoint)
                    if record is not None
                    else ("hand" in keypoint or "foot" in keypoint)
                ),
                "binding_id": binding_id,
                "display_name": str(
                    record.get("display_name", f"{template.template_id} / {phase_name} / {keypoint}")
                    if record is not None
                    else f"{template.template_id} / {phase_name} / {keypoint}"
                ),
                "relative_position": list(record["relative_position"]) if record else [0.0, 0.0, 0.0],
                "relative_quaternion_wxyz": list(record["relative_quaternion_wxyz"]) if record else [1.0, 0.0, 0.0, 0.0],
                "extra_offset_object_m": list(source_target.extra_offset_object_m) if source_target else [0.0, 0.0, 0.0],
            }
        payload = _empty_phase_payload(
            name=phase_name,
            phase_type=phase_type,
            duration_s=float(source_phase.duration_s if source_phase else 3.0),
            hands=(
                hands_for_phase("spatial_motion")
                if phase_type == "spatial_motion"
                else current_hands
            ),
            runtime_compensation=bool(
                source_phase.runtime_compensation
                if source_phase is not None and source_phase.phase_type is PhaseType.SPATIAL
                else False
            ),
            replan_attempts=int(source_phase.replan_attempts if source_phase else 1),
        )
        payload["targets"] = targets
        # Loading a binding never authorizes rollout correction. Templates
        # written with the explicit selection field may restore it; legacy
        # phase-wide booleans intentionally migrate to no selected points.
        selected_compensation_keypoints = list(
            source_phase.runtime_compensation_keypoints
            if source_phase is not None
            else ()
        )
        payload["runtime_compensation_keypoints"] = [
            name
            for name in KEYPOINT_ORDER
            if name in selected_compensation_keypoints and name in targets
        ]
        payload["runtime_compensation"] = bool(
            payload["runtime_compensation_keypoints"]
        )
        if source_phase is not None:
            if source_phase.body_heading_reference is not None:
                payload["body_heading_reference"] = source_phase.body_heading_reference
            payload["phase_start_posture_holds"] = list(
                source_phase.phase_start_posture_holds
            )
            if source_phase.default_pose_recovery_mode is not None:
                # The interaction schema stores the concrete grounded recovery
                # contract, while the authoring UI represents that contract as
                # a posture-reference choice.  Preserve it when opening an
                # existing template so a no-op authoring/publish round trip
                # cannot turn a recover phase into a captured-pose hold.
                payload["posture_reference_mode"] = POSTURE_REFERENCE_DEFAULT
        if source_phase is not None and source_phase.joint_posture_prior is not None:
            # The published interaction schema represents presence/absence by
            # omitting the field, while an authoring draft needs an explicit
            # switch for the UI.  Keep those two wire formats separate.
            payload["joint_posture_prior"] = {
                "enabled": True,
                **copy.deepcopy(source_phase.joint_posture_prior),
            }
        else:
            payload["joint_posture_prior"] = {"enabled": False}
        phases.append(payload)

    segments: list[dict[str, Any]] = []
    if template.uses_explicit_sequence:
        phase_cursor = 0
        for source_segment in template.sequence:
            segment_id = _next_segment_id(segments, source_segment.segment_type)
            if source_segment.segment_type == "sonic":
                upper = _default_sonic_upper_body_reference(
                    seed_project["robot"]["default_full_dof"]
                )
                if source_segment.upper_body_reference is not None:
                    upper.update(source_segment.upper_body_reference.to_dict())
                    upper["enabled"] = True
                segments.append(
                    {
                        "segment_id": segment_id,
                        "segment_type": "sonic",
                        "name": str(source_segment.name),
                        "handoff_duration_s": float(source_segment.handoff_duration_s),
                        "navigation": authoring_navigation_payload(
                            source_segment.navigation
                        ),
                        "upper_body_reference": upper,
                    }
                )
                continue
            phase_count = len(source_segment.phases)
            segments.append(
                {
                    "segment_id": segment_id,
                    "segment_type": "ik",
                    "name": str(source_segment.name),
                    "handoff_duration_s": float(source_segment.handoff_duration_s),
                    "phases": phases[phase_cursor : phase_cursor + phase_count],
                }
            )
            phase_cursor += phase_count
    else:
        segments.extend(
            (
                {
                    "segment_id": "sonic_001",
                    "segment_type": "sonic",
                    "name": "接近物体",
                    "handoff_duration_s": DEFAULT_SEGMENT_HANDOFF_DURATION_S,
                    "navigation": navigation_payload,
                    "upper_body_reference": _default_sonic_upper_body_reference(
                        seed_project["robot"]["default_full_dof"]
                    ),
                },
                {
                    "segment_id": "ik_001",
                    "segment_type": "ik",
                    "name": "交互 IK",
                    "handoff_duration_s": DEFAULT_SEGMENT_HANDOFF_DURATION_S,
                    "phases": phases,
                },
            )
        )
    active_segment_id = str(segments[0]["segment_id"])
    project = {
        "schema": AUTHORING_SCHEMA,
        "project_path": str(Path(project_path).expanduser().resolve()),
        "scene_instance_path": str(scene_path),
        "scene_instance_id": scene.scene_instance_id,
        "scene_mjcf_path": str(_repo_path(scene.base_mjcf_path, repo)),
        "scene_metadata_path": str(
            _repo_path(scene.derived_scene_metadata_path or scene.scene_metadata_path, repo)
        ),
        "interaction_template_path": str(template_path),
        "template_id": template.template_id,
        "template_status": template.status.value,
        "semantic": template.semantic.value,
        "ik_rule_profile": "g1_whole_body_sparse_keypoints_v1",
        "object_name": str(object_name),
        "object_category": obj.category,
        "object_argument": str(object_argument),
        "object_pose": object_pose.to_dict(),
        "robot_root_height_m": float(scene.robot_spawn.xyz[2]),
        "active_segment_id": active_segment_id,
        "segments": segments,
        "navigation": navigation_payload,
        "phases": phases,
        "binding_library_path": str(binding_path),
        "created_unix_time": time.time(),
        "updated_unix_time": time.time(),
    }
    _attach_active_compatibility_aliases(project)
    validate_authoring_draft(project)
    return project


def validate_authoring_draft(draft: Mapping[str, Any]) -> None:
    required = {
        "schema", "project_path", "scene_instance_path", "scene_instance_id",
        "scene_mjcf_path", "scene_metadata_path", "interaction_template_path",
        "template_id", "template_status", "semantic", "ik_rule_profile", "object_name",
        "object_category", "object_argument", "object_pose", "robot_root_height_m",
        "active_segment_id", "segments", "navigation", "phases",
        "binding_library_path", "created_unix_time",
        "updated_unix_time",
    }
    optional = {"preview", "last_publish"}
    unknown = set(draft) - required - optional
    missing = required - set(draft)
    if missing or unknown:
        raise ValueError(f"Invalid authoring draft keys: missing={sorted(missing)}, unknown={sorted(unknown)}")
    if draft["schema"] != AUTHORING_SCHEMA:
        raise ValueError(f"Expected {AUTHORING_SCHEMA}, got {draft['schema']!r}")
    InteractionSemantic(str(draft["semantic"]))
    if draft["ik_rule_profile"] != "g1_whole_body_sparse_keypoints_v1":
        raise ValueError(f"Unsupported IK rule profile {draft['ik_rule_profile']!r}")
    Pose.from_dict(draft["object_pose"], "authoring.object_pose")
    float(draft["robot_root_height_m"])
    segments = draft["segments"]
    if not isinstance(segments, list) or len(segments) < 2:
        raise ValueError("Authoring draft needs at least one SONIC and one IK segment")
    if str(segments[0].get("segment_type")) != "sonic":
        raise ValueError("Authoring segment timeline must start with SONIC")
    segment_ids: set[str] = set()
    segment_names: set[str] = set()
    for segment_index, segment in enumerate(segments):
        if not isinstance(segment, Mapping):
            raise ValueError(f"segments[{segment_index}] must be a mapping")
        segment_type = str(segment.get("segment_type", ""))
        common = {"segment_id", "segment_type", "name", "handoff_duration_s"}
        expected = (
            common | {"navigation", "upper_body_reference"}
            if segment_type == "sonic"
            else common | {"phases"}
        )
        if segment_type not in {"sonic", "ik"} or set(segment) != expected:
            raise ValueError(
                f"segments[{segment_index}] fields/type do not match the v5 schema"
            )
        segment_id = str(segment["segment_id"]).strip()
        segment_name = str(segment["name"]).strip()
        if not segment_id or segment_id in segment_ids:
            raise ValueError(f"Invalid or duplicate segment id {segment_id!r}")
        if not segment_name or segment_name in segment_names:
            raise ValueError(f"Invalid or duplicate segment name {segment_name!r}")
        segment_ids.add(segment_id)
        segment_names.add(segment_name)
        handoff = float(segment["handoff_duration_s"])
        if not math.isfinite(handoff) or not 0.8 <= handoff <= 1.5:
            raise ValueError(
                f"Segment {segment_name!r} handoff must be within 0.8–1.5 seconds"
            )
        if segment_type == "sonic":
            segment_navigation = segment["navigation"]
            expected_navigation_fields = {
                "required",
                "object_argument",
                "root_object_relative_xyz",
                "yaw_mode",
                "yaw_offset_deg",
                "terminal_xy_tolerance_m",
                "terminal_yaw_tolerance_deg",
                "planning_obstacle_exclusions",
                "preserve_carried_upper_body", "terminal_hold_s",
            }
            if (
                not isinstance(segment_navigation, Mapping)
                or set(segment_navigation) != expected_navigation_fields
            ):
                raise ValueError(
                    f"SONIC segment {segment_name!r} navigation fields are invalid"
                )
            terminal_hold = float(segment_navigation["terminal_hold_s"])
            if not math.isfinite(terminal_hold) or not 0.0 <= terminal_hold <= 5.0:
                raise ValueError("SONIC terminal_hold_s must be finite and in [0, 5]")
            _finite_vector(
                segment_navigation["root_object_relative_xyz"],
                3,
                f"segments[{segment_index}].navigation.root_object_relative_xyz",
            )
            exclusions = segment_navigation["planning_obstacle_exclusions"]
            if (
                not isinstance(exclusions, list)
                or any(not str(item).strip() for item in exclusions)
                or len(exclusions) != len(set(str(item) for item in exclusions))
            ):
                raise ValueError(
                    f"SONIC segment {segment_name!r} planning obstacle exclusions "
                    "must be a unique list of non-empty names"
                )
            if segment_navigation["yaw_mode"] not in {
                "face_object",
                "object_yaw",
                "fixed_world",
            }:
                raise ValueError(
                    f"SONIC segment {segment_name!r} has an invalid yaw mode"
                )
            upper = segment["upper_body_reference"]
            expected_upper = {
                "enabled",
                "representation",
                "joint_names",
                "target_rad",
                "reference_generation_only",
            }
            if not isinstance(upper, Mapping) or set(upper) != expected_upper:
                raise ValueError(
                    f"SONIC segment {segment_name!r} upper-body fields are invalid"
                )
            if upper["representation"] != "absolute_named_joint_position":
                raise ValueError("Unsupported SONIC upper-body representation")
            if list(upper["joint_names"]) != list(SONIC_UPPER_BODY_JOINT_NAMES):
                raise ValueError("SONIC upper-body joint order is not the shared G1 order")
            _finite_vector(
                upper["target_rad"],
                len(SONIC_UPPER_BODY_JOINT_NAMES),
                f"segments[{segment_index}].upper_body_reference.target_rad",
            )
            if not isinstance(upper["enabled"], bool) or upper["reference_generation_only"] is not True:
                raise ValueError("SONIC upper-body reference must be offline-reference-only")
        elif not isinstance(segment["phases"], list) or not segment["phases"]:
            raise ValueError(f"IK segment {segment_name!r} needs at least one Phase")
    if str(draft["active_segment_id"]) not in segment_ids:
        raise ValueError("active_segment_id does not identify a segment")
    active = active_authoring_segment(draft)
    expected_navigation_alias = (
        active
        if active["segment_type"] == "sonic"
        else _nearest_segment(draft, segment_type="sonic", prefer_after=False)
    )["navigation"]
    expected_phases_alias = (
        active
        if active["segment_type"] == "ik"
        else _nearest_segment(draft, segment_type="ik", prefer_after=True)
    )["phases"]
    if draft["navigation"] != expected_navigation_alias or draft["phases"] != expected_phases_alias:
        raise ValueError("Authoring compatibility aliases are not synchronized to the active segment")
    navigation = draft["navigation"]
    expected_navigation = {
        "required", "object_argument", "root_object_relative_xyz", "yaw_mode",
        "yaw_offset_deg", "terminal_xy_tolerance_m", "terminal_yaw_tolerance_deg",
        "planning_obstacle_exclusions",
        "preserve_carried_upper_body", "terminal_hold_s",
    }
    if not isinstance(navigation, Mapping) or set(navigation) != expected_navigation:
        raise ValueError("Authoring navigation fields do not match the v1 schema")
    terminal_hold = float(navigation["terminal_hold_s"])
    if not math.isfinite(terminal_hold) or not 0.0 <= terminal_hold <= 5.0:
        raise ValueError("Navigation terminal_hold_s must be finite and in [0, 5]")
    _finite_vector(navigation["root_object_relative_xyz"], 3, "navigation.root_object_relative_xyz")
    if navigation["yaw_mode"] not in {"face_object", "object_yaw", "fixed_world"}:
        raise ValueError(f"Unsupported yaw mode {navigation['yaw_mode']!r}")
    all_phases = [
        phase
        for segment in segments
        if str(segment["segment_type"]) == "ik"
        for phase in segment["phases"]
    ]
    if not all_phases:
        raise ValueError("Authoring draft requires at least one IK phase")
    seen: set[str] = set()
    for index, phase in enumerate(all_phases):
        if not isinstance(phase, Mapping):
            raise ValueError(f"phases[{index}] must be a mapping")
        expected_phase = {
            "name", "phase_type", "duration_s", "hands", "runtime_compensation",
            "runtime_compensation_keypoints", "replan_attempts", "targets",
            "authoring_keypoints", "joint_posture_prior",
            "posture_reference_mode",
            "phase_start_posture_holds",
        }
        if set(phase) - {"body_heading_reference"} != expected_phase:
            raise ValueError(f"phases[{index}] fields do not match the v2 schema")
        if phase.get("body_heading_reference") is not None and (
            phase["body_heading_reference"] != "interaction_entry_v1"
            or phase.get("phase_type") != "spatial_motion"
        ):
            raise ValueError("Unsupported spatial body heading reference")
        name = str(phase["name"]).strip()
        if not name or name in seen:
            raise ValueError(f"Invalid or duplicate phase name {name!r}")
        seen.add(name)
        phase_type = str(phase["phase_type"])
        if phase_type not in {"spatial_motion", "open_hand", "close_hand"}:
            raise ValueError(f"Unsupported binding-workbench phase type {phase_type!r}")
        if float(phase["duration_s"]) <= 0.0:
            raise ValueError("Phase duration must be positive")
        if not isinstance(phase["hands"], Mapping) or set(phase["hands"]) != {
            "left", "right"
        }:
            raise ValueError(f"Phase {name!r} hands must define left and right")
        if not set(phase["hands"].values()) <= {"hold", "open", "closed"}:
            raise ValueError(f"Phase {name!r} contains an invalid hand state")
        unknown_keypoints = set(phase["targets"]) - set(KEYPOINT_ORDER)
        if unknown_keypoints:
            raise ValueError(
                f"Phase {name!r} has unknown explicit keypoints {sorted(unknown_keypoints)}"
            )
        for keypoint, target in phase["targets"].items():
            expected_target = {
                "orientation_enabled", "binding_id", "display_name",
                "relative_position", "relative_quaternion_wxyz", "extra_offset_object_m",
            }
            if not isinstance(target, Mapping) or set(target) != expected_target:
                raise ValueError(f"Phase {name!r} target {keypoint!r} fields are invalid")
            _finite_vector(target["relative_position"], 3, f"{name}.{keypoint}.relative_position")
            normalize_wxyz(target["relative_quaternion_wxyz"])
            _finite_vector(target["extra_offset_object_m"], 3, f"{name}.{keypoint}.extra_offset_object_m")
        selected_compensation_keypoints = [
            str(keypoint)
            for keypoint in phase["runtime_compensation_keypoints"]
        ]
        if (
            len(selected_compensation_keypoints)
            != len(set(selected_compensation_keypoints))
            or not set(selected_compensation_keypoints) <= set(phase["targets"])
        ):
            raise ValueError(
                f"Phase {name!r} rollout-compensation keypoints must be a "
                "unique subset of bound targets"
            )
        if bool(phase["runtime_compensation"]) != bool(
            selected_compensation_keypoints
        ):
            raise ValueError(
                f"Phase {name!r} compensation enabled state must be derived "
                "from its explicit keypoint selection"
            )
        unknown_authoring = set(phase["authoring_keypoints"]) - set(KEYPOINT_ORDER)
        if unknown_authoring:
            raise ValueError(
                f"Phase {name!r} has unknown authoring keypoints {sorted(unknown_authoring)}"
            )
        for keypoint, target in phase["authoring_keypoints"].items():
            expected_authoring = {
                "active", "orientation_enabled", "relative_position",
                "relative_quaternion_wxyz",
            }
            if not isinstance(target, Mapping) or set(target) != expected_authoring:
                raise ValueError(
                    f"Phase {name!r} authoring keypoint {keypoint!r} fields are invalid"
                )
            _finite_vector(
                target["relative_position"], 3, f"{name}.{keypoint}.authoring_relative_position"
            )
            normalize_wxyz(target["relative_quaternion_wxyz"])
        prior = phase["joint_posture_prior"]
        posture_reference_mode = str(phase["posture_reference_mode"])
        if phase_type in {"open_hand", "close_hand"}:
            if phase["targets"] or phase["authoring_keypoints"]:
                raise ValueError(
                    f"Hand-only Phase {name!r} cannot own keypoint targets"
                )
            if bool(phase["runtime_compensation"]):
                raise ValueError(
                    f"Hand-only Phase {name!r} cannot enable runtime compensation"
                )
            required_mode = "open" if phase_type == "open_hand" else "closed"
            if required_mode not in set(phase["hands"].values()) or not set(
                phase["hands"].values()
            ) <= {"hold", required_mode}:
                raise ValueError(
                    f"Hand-only Phase {name!r} must select left, right, or both hands"
                )
            if prior != {"enabled": False}:
                raise ValueError(
                    f"Hand-only Phase {name!r} cannot own a joint posture prior"
                )
            if posture_reference_mode != POSTURE_REFERENCE_INHERIT:
                raise ValueError(
                    f"Hand-only Phase {name!r} must inherit the previous posture"
                )
            if phase["phase_start_posture_holds"]:
                raise ValueError(
                    f"Hand-only Phase {name!r} cannot own posture holds"
                )
            continue
        holds = validate_phase_start_posture_holds(
            phase["phase_start_posture_holds"],
            context=f"{name}.phase_start_posture_holds",
        )
        conflicts = sorted(set(holds).intersection(phase["targets"]))
        if conflicts:
            raise ValueError(
                f"Phase {name!r} cannot both bind and posture-hold {conflicts}"
            )
        if posture_reference_mode not in {
            POSTURE_REFERENCE_CAPTURED,
            POSTURE_REFERENCE_DEFAULT,
        }:
            raise ValueError(
                f"Spatial Phase {name!r} has invalid posture reference mode "
                f"{posture_reference_mode!r}"
            )
        if phase["hands"] != {"left": "hold", "right": "hold"}:
            raise ValueError(
                f"Spatial Phase {name!r} must keep both hand states unchanged"
            )
        if bool(phase["runtime_compensation"]) and not phase["targets"]:
            raise ValueError(
                f"Spatial Phase {name!r} runtime compensation requires a bound keypoint"
            )
        if prior == {"enabled": False}:
            continue
        expected_prior = {
            "enabled", "representation", "joint_names", "delta_rad",
            "soft_constraint_only", "regularization_source",
        }
        if not isinstance(prior, Mapping) or set(prior) != expected_prior:
            raise ValueError(f"Phase {name!r} joint posture prior fields are invalid")
        if prior["enabled"] is not True:
            raise ValueError(f"Phase {name!r} enabled joint posture prior is malformed")
        if prior["representation"] != JOINT_POSTURE_PRIOR_REPRESENTATION:
            raise ValueError(f"Phase {name!r} joint posture prior representation is invalid")
        if list(prior["joint_names"]) != list(VLA_PICKER_DOF_NAMES):
            raise ValueError(f"Phase {name!r} joint posture prior joint order is invalid")
        _finite_vector(
            prior["delta_rad"], len(VLA_PICKER_DOF_NAMES), f"{name}.joint_posture_prior.delta_rad"
        )
        if prior["soft_constraint_only"] is not True:
            raise ValueError(f"Phase {name!r} joint posture prior must remain soft")
        if prior["regularization_source"] != "shared_whole_body_ik_joint_regularization":
            raise ValueError(f"Phase {name!r} joint posture prior cannot define a custom gain")


def save_authoring_draft(draft: dict[str, Any], path: str | Path | None = None) -> Path:
    draft["updated_unix_time"] = time.time()
    _attach_active_compatibility_aliases(draft)
    validate_authoring_draft(draft)
    output = Path(path or draft["project_path"]).expanduser().resolve()
    draft["project_path"] = str(output)
    return _atomic_json(output, draft)


def _migrate_authoring_payload(payload: dict[str, Any]) -> None:
    schema = payload.get("schema")
    if schema in {
        LEGACY_AUTHORING_SCHEMA,
        INTERMEDIATE_AUTHORING_SCHEMA,
        PREVIOUS_AUTHORING_SCHEMA,
        LAST_FLAT_AUTHORING_SCHEMA,
    }:
        # Old schemas never owned a top-level segment timeline. Discard any
        # stale/partially copied future fields and rebuild from their canonical
        # navigation + phase payloads.
        payload.pop("segments", None)
        payload.pop("active_segment_id", None)
    if schema == LEGACY_AUTHORING_SCHEMA:
        for phase in payload.get("phases", []):
            phase.setdefault("authoring_keypoints", {})
            phase.setdefault("joint_posture_prior", {"enabled": False})
        schema = INTERMEDIATE_AUTHORING_SCHEMA
        payload["schema"] = schema
    if schema not in {
        INTERMEDIATE_AUTHORING_SCHEMA,
        PREVIOUS_AUTHORING_SCHEMA,
        LAST_FLAT_AUTHORING_SCHEMA,
        PREVIOUS_SEGMENT_AUTHORING_SCHEMA,
        PREVIOUS_EXPLICIT_SELECTION_AUTHORING_SCHEMA,
        AUTHORING_SCHEMA,
    }:
        return

    # v2 stored only spatial phases. Reinsert open/close phases from the
    # authoritative interaction template without touching any calibrated
    # spatial phase geometry or ordering.
    template = InteractionTemplate.from_path(payload["interaction_template_path"])
    phases = payload.get("phases", [])
    names = {str(phase.get("name", "")) for phase in phases}
    template_phases = list(template.phases)
    for template_index, source in enumerate(template_phases):
        if schema in {
            PREVIOUS_AUTHORING_SCHEMA,
            LAST_FLAT_AUTHORING_SCHEMA,
            PREVIOUS_SEGMENT_AUTHORING_SCHEMA,
            AUTHORING_SCHEMA,
        }:
            break
        if source.phase_type not in {PhaseType.OPEN_HAND, PhaseType.CLOSE_HAND}:
            continue
        if source.name in names:
            continue
        inserted = _empty_phase_payload(
            name=source.name,
            phase_type=_draft_phase_type(source.phase_type),
            duration_s=source.duration_s,
            hands={"left": "hold", "right": "hold", **dict(source.hands)},
        )
        destination = len(phases)
        for following in template_phases[template_index + 1 :]:
            match = next(
                (
                    index
                    for index, phase in enumerate(phases)
                    if str(phase.get("name", "")) == following.name
                ),
                None,
            )
            if match is not None:
                destination = match
                break
        phases.insert(destination, inserted)
        names.add(source.name)

    for phase in phases:
        phase.setdefault("authoring_keypoints", {})
        phase.setdefault("joint_posture_prior", {"enabled": False})
        phase.setdefault("phase_start_posture_holds", [])
        if "runtime_compensation_keypoints" not in phase:
            # Old drafts coupled a Phase-wide switch to every bound point.
            # Missing explicit authorization must fail closed.
            phase["runtime_compensation_keypoints"] = []
            phase["runtime_compensation"] = False
        phase_type = str(phase.get("phase_type", "spatial_motion"))
        if phase_type in {"open_hand", "close_hand"}:
            phase["posture_reference_mode"] = POSTURE_REFERENCE_INHERIT
            scope = hand_scope_for_phase(phase)
            phase["targets"] = {}
            phase["authoring_keypoints"] = {}
            phase["joint_posture_prior"] = {"enabled": False}
            phase["phase_start_posture_holds"] = []
            phase["runtime_compensation"] = False
            phase["runtime_compensation_keypoints"] = []
            phase["hands"] = hands_for_phase(phase_type, scope)
        else:
            phase.setdefault(
                "posture_reference_mode", POSTURE_REFERENCE_CAPTURED
            )
            phase["hands"] = hands_for_phase("spatial_motion")
            if not phase.get("targets"):
                phase["runtime_compensation"] = False
                phase["runtime_compensation_keypoints"] = []
    if "segments" not in payload:
        seed_project = create_project(
            scene_mjcf_path=Path(payload["scene_mjcf_path"]),
            scene_metadata_path=Path(payload["scene_metadata_path"]),
            project_path=Path(payload["project_path"]).with_name(
                "authoring_migration_seed.json"
            ),
        )
        payload["segments"] = [
            {
                "segment_id": "sonic_001",
                "segment_type": "sonic",
                "name": "接近物体",
                "handoff_duration_s": DEFAULT_SEGMENT_HANDOFF_DURATION_S,
                "navigation": payload["navigation"],
                "upper_body_reference": _default_sonic_upper_body_reference(
                    seed_project["robot"]["default_full_dof"]
                ),
            },
            {
                "segment_id": "ik_001",
                "segment_type": "ik",
                "name": "交互 IK",
                "handoff_duration_s": DEFAULT_SEGMENT_HANDOFF_DURATION_S,
                "phases": phases,
            },
        ]
        payload["active_segment_id"] = "sonic_001"
    for segment in payload["segments"]:
        if str(segment.get("segment_type")) == "sonic":
            segment["navigation"].setdefault("planning_obstacle_exclusions", [])
            segment["navigation"].setdefault("preserve_carried_upper_body", False)
            segment["navigation"].setdefault("terminal_hold_s", 0.0)
        else:
            for phase in segment.get("phases", []):
                phase.setdefault("phase_start_posture_holds", [])
                if "runtime_compensation_keypoints" not in phase:
                    phase["runtime_compensation_keypoints"] = []
                    phase["runtime_compensation"] = False
                if str(phase.get("phase_type", "spatial_motion")) in {
                    "open_hand",
                    "close_hand",
                }:
                    phase["phase_start_posture_holds"] = []
                    phase["runtime_compensation_keypoints"] = []
                    phase["runtime_compensation"] = False
    payload["schema"] = AUTHORING_SCHEMA
    _attach_active_compatibility_aliases(payload)


def load_authoring_draft(path: str | Path) -> dict[str, Any]:
    resolved = Path(path).expanduser().resolve()
    payload = json.loads(resolved.read_text(encoding="utf-8"))
    for field_name in (
        "project_path",
        "scene_instance_path",
        "scene_mjcf_path",
        "scene_metadata_path",
        "interaction_template_path",
        "binding_library_path",
    ):
        if field_name in payload:
            payload[field_name] = _portable_authoring_path(
                payload[field_name], source_path=resolved
            )
    _migrate_authoring_payload(payload)
    _attach_active_compatibility_aliases(payload)
    validate_authoring_draft(payload)
    payload["project_path"] = str(resolved)
    return payload


def initialize_unset_targets_from_preview(draft: dict[str, Any], preview_project: Mapping[str, Any]) -> None:
    """Initialize six adjustable authoring poses without binding them.

    Existing object-bound targets remain authoritative. Missing candidates are
    stored relative to the interaction root and active as posture references,
    but opening a page never adds a runtime Cartesian binding.
    """

    object_pose = Pose.from_dict(draft["object_pose"], "authoring.object_pose")
    stance = resolve_stance_world_pose(draft)
    for phase_index, phase in enumerate(draft["phases"]):
        preview_phase = preview_project["timeline"]["keyframes"][phase_index]
        if phase["phase_type"] != "spatial_motion":
            continue
        for keypoint, target in phase["targets"].items():
            if target.get("relative_position") is not None:
                continue
            pose = preview_phase["poses"][keypoint]
            relative = _object_relative_pose(object_pose, pose["position"], pose["quaternion_wxyz"])
            target["relative_position"] = list(relative.xyz)
            target["relative_quaternion_wxyz"] = list(relative.quaternion_wxyz)
        authored = phase["authoring_keypoints"]
        for keypoint in KEYPOINT_ORDER:
            if keypoint in authored:
                continue
            if keypoint in phase["targets"]:
                world = resolve_target_world_pose(draft, phase_index, keypoint)
            else:
                pose = preview_phase["poses"][keypoint]
                world = Pose(
                    tuple(float(value) for value in pose["position"]),
                    tuple(float(value) for value in pose["quaternion_wxyz"]),
                )
            relative = _relative_pose(stance, world.xyz, world.quaternion_wxyz)
            authored[keypoint] = {
                # All six points participate in authoring IK by default. This
                # is independent from the sparse human-selected object binding
                # subset published to rollout.
                "active": True,
                "orientation_enabled": bool(
                    phase["targets"].get(keypoint, {}).get(
                        "orientation_enabled", "hand" in keypoint or "foot" in keypoint
                    )
                ),
                "relative_position": list(relative.xyz),
                "relative_quaternion_wxyz": list(relative.quaternion_wxyz),
            }


def build_preview_project(draft: Mapping[str, Any]) -> dict[str, Any]:
    validate_authoring_draft(draft)
    project = create_project(
        scene_mjcf_path=Path(draft["scene_mjcf_path"]),
        scene_metadata_path=Path(draft["scene_metadata_path"]),
        project_path=Path(draft["project_path"]).with_name("preview_project.json"),
    )
    # Use the same validated speed/accuracy backend as physical runtime.  This
    # does not make the display solution a rollout input; runtime still starts
    # from its live preceding reference and resolves object-relative targets.
    project["solver"]["jacobian_mode"] = (
        "colored_kinematic_finite_difference"
    )
    scene = SceneInstance.from_path(draft["scene_instance_path"])
    graph = SceneGraph(scene)
    import mujoco

    model = mujoco.MjModel.from_xml_path(str(draft["scene_mjcf_path"]))
    data = mujoco.MjData(model)
    project["object_frames"] = annotate_object_frame_permissions(
        model, graph.object_frames()
    )
    stance = resolve_stance_world_pose(draft)
    project["robot"]["interaction_start"] = {
        "position": list(stance.xyz),
        "yaw_rad": stance.yaw_rad,
    }
    template_phase = copy.deepcopy(project["timeline"]["keyframes"][0])
    keyframes: list[dict[str, Any]] = []
    for phase_index, source in enumerate(draft["phases"]):
        phase = copy.deepcopy(template_phase)
        phase["label"] = str(source["name"])
        phase["duration_s"] = float(source["duration_s"])
        phase["time_s"] = sum(float(item["duration_s"]) for item in draft["phases"][: phase_index + 1])
        phase["phase_type"] = str(source["phase_type"])
        phase["hands"] = copy.deepcopy(source["hands"])
        phase["linked_object_name"] = str(draft["object_name"])
        selected_compensation_keypoints = [
            name
            for name in source.get("runtime_compensation_keypoints", [])
            if name in source["targets"]
        ]
        phase["runtime_compensation"]["keypoints"] = selected_compensation_keypoints
        phase["runtime_compensation"]["enabled"] = bool(
            selected_compensation_keypoints
        )
        phase["runtime_compensation"]["replan_attempts"] = int(source["replan_attempts"])
        phase["phase_start_posture_holds"] = validate_phase_start_posture_holds(
            source.get("phase_start_posture_holds"),
            context=(
                f"phases[{phase_index}].phase_start_posture_holds"
            ),
        )
        if source["phase_type"] != "spatial_motion":
            phase["runtime_compensation"]["enabled"] = False
            phase["runtime_compensation"]["keypoints"] = []
            phase.pop("joint_posture_prior", None)
            keyframes.append(phase)
            continue
        for keypoint in KEYPOINT_ORDER:
            target = source["targets"].get(keypoint)
            authored = source["authoring_keypoints"].get(keypoint)
            # Unmoved points describe the default robot posture / IK seed.
            # They are intentionally not Cartesian tasks.  A human gizmo edit
            # creates a target, and only that explicit subset owns Cartesian
            # accuracy in preview and rollout.
            active = target is not None
            if not active:
                phase["poses"][keypoint].update(
                    {
                        "constrained": False,
                        "link_enabled": False,
                        "linked_object_name": "",
                    }
                )
                continue
            world = (
                resolve_target_world_pose(draft, phase_index, keypoint)
                if target is not None
                else resolve_authoring_keypoint_world_pose(draft, phase_index, keypoint)
            )
            phase["poses"][keypoint].update(
                {
                    "position": list(world.xyz),
                    "quaternion_wxyz": list(world.quaternion_wxyz),
                    "orientation_enabled": bool(
                        authored["orientation_enabled"]
                        if authored is not None
                        else target["orientation_enabled"]
                    ),
                    "constrained": True,
                    "link_enabled": target is not None,
                    "linked_object_name": str(draft["object_name"]) if target is not None else "",
                }
            )
            if target is not None:
                phase["poses"][keypoint].update(
                    {
                        "link_frame_kind": "object_rigid_frame",
                        "link_relative_position": list(
                            (
                                np.asarray(target["relative_position"], dtype=np.float64)
                                + np.asarray(target["extra_offset_object_m"], dtype=np.float64)
                            ).tolist()
                        ),
                        "link_relative_quaternion_wxyz": list(
                            normalize_wxyz(target["relative_quaternion_wxyz"])
                        ),
                        "global_binding_id": str(target["binding_id"]),
                        "object_category": str(draft["object_category"]),
                    }
                )
        if source.get("body_heading_reference") is not None:
            phase["body_heading_reference"] = source["body_heading_reference"]
        if source["posture_reference_mode"] == POSTURE_REFERENCE_DEFAULT:
            phase["default_pose_recovery_mode"] = (
                GROUNDED_DEFAULT_POSE_RECOVERY_MODE
            )
            phase["joint_posture_prior"] = {
                "enabled": True,
                "representation": "absolute_full_dof_nominal",
                "joint_names": list(VLA_PICKER_DOF_NAMES),
                "target_full_dof": list(project["robot"]["default_full_dof"]),
                "soft_constraint_only": True,
                "regularization_source": "shared_whole_body_ik_joint_regularization",
            }
        else:
            phase["joint_posture_prior"] = copy.deepcopy(
                source["joint_posture_prior"]
            )
        keyframes.append(phase)
    project["timeline"]["keyframes"] = keyframes
    synchronize_unconstrained_keypoint_poses(project, model=model, data=data)
    for phase_index, phase in enumerate(keyframes):
        if phase["phase_type"] in {"open_hand", "close_hand"}:
            inherit_hand_only_phase_body_endpoint(
                project, phase_index, model=model, data=data
            )
    # Preview and physical export must inspect the same canonical binding:
    # the selected interaction part remains metadata, while the stored SE(3)
    # is rebased once to the owning top-level asset body.
    ensure_phase_schema(project)
    return project


def materialize_default_posture_priors(
    draft: dict[str, Any],
) -> dict[str, Any]:
    """Adapt explicit default-pose intent to the relative-prior rollout ABI.

    The absolute target exists only while solving in frozen authoring time.
    Persistence and runtime execution continue to use a phase-entry-relative
    29-DoF soft prior, never a direct joint command or stored trajectory.
    """

    indices = [
        index
        for index, phase in enumerate(draft["phases"])
        if (
            phase["phase_type"] == "spatial_motion"
            and phase["posture_reference_mode"] == POSTURE_REFERENCE_DEFAULT
        )
    ]
    project = build_preview_project(draft)
    solution = solve_project_keyframes(project)
    for index in indices:
        capture_phase_joint_posture_prior(
            draft,
            index,
            phase_start_full_dof=solution["phase_start_full_dof"][index],
            solved_full_dof=solution["solved_full_dof"][index],
        )
    return {"indices": indices, "project": project, "solution": solution}


def _binding_id_for(draft: Mapping[str, Any], phase_name: str, keypoint: str) -> str:
    digest = hashlib.sha256(
        f"{draft['template_id']}|{phase_name}|{keypoint}|{draft['object_category']}".encode("utf-8")
    ).hexdigest()[:16]
    return f"binding_{digest}"


def publish_authoring_geometry(
    draft: dict[str, Any],
    *,
    template_path: str | Path | None = None,
    binding_library_path: str | Path | None = None,
) -> dict[str, Any]:
    """Publish calibrated geometry without certifying physical readiness."""

    validate_authoring_draft(draft)
    original_segment_id = str(draft["active_segment_id"])
    # Every IK segment has its own entry reference. Re-resolve default recovery
    # and redundant gizmo consistency independently for each block.
    for source_segment in authoring_segments(draft):
        if source_segment["segment_type"] != "ik":
            continue
        activate_authoring_segment(draft, str(source_segment["segment_id"]))
        materialize_default_posture_priors(draft)
        _assert_bound_authoring_consistency(draft)
    activate_authoring_segment(draft, original_segment_id)
    target_template_path = Path(
        template_path or draft["interaction_template_path"]
    ).expanduser().resolve()
    target_binding_path = Path(
        binding_library_path or draft["binding_library_path"]
    ).expanduser().resolve()
    raw_template = yaml.safe_load(target_template_path.read_text(encoding="utf-8"))
    template = InteractionTemplate.from_dict(
        raw_template, source_path=str(target_template_path)
    )
    if template.template_id != draft["template_id"]:
        raise ValueError("Draft/template id mismatch; refusing to publish")
    if template.semantic.value != draft["semantic"]:
        raise ValueError("Draft/template semantic mismatch; refusing to publish")

    library = load_global_keypoint_binding_library(target_binding_path)
    if library.get("schema") != GLOBAL_BINDING_SCHEMA:
        raise ValueError("Global binding library schema mismatch")
    records = {str(item["binding_id"]): item for item in library["records"]}
    published_ids: list[str] = []
    yaml_phases_by_segment: dict[str, list[dict[str, Any]]] = {}
    enabled_count = 0
    for source_segment in authoring_segments(draft):
        if source_segment["segment_type"] != "ik":
            continue
        yaml_phases: list[dict[str, Any]] = []
        for phase in source_segment["phases"]:
            if phase["phase_type"] in {"open_hand", "close_hand"}:
                yaml_phases.append(
                    {
                        "type": str(phase["phase_type"]),
                        "name": str(phase["name"]),
                        "duration_s": float(phase["duration_s"]),
                        "hands": copy.deepcopy(phase["hands"]),
                    }
                )
                continue
            yaml_targets: dict[str, Any] = {}
            for keypoint in KEYPOINT_ORDER:
                target = phase["targets"].get(keypoint)
                if target is None:
                    continue
                enabled_count += 1
                binding_id = str(target["binding_id"]).strip() or _binding_id_for(
                    draft, str(phase["name"]), keypoint
                )
                target["binding_id"] = binding_id
                record = records.get(binding_id, {"binding_id": binding_id})
                record.update(
                    {
                        "display_name": str(target["display_name"]).strip()
                        or f"{draft['template_id']} / {phase['name']} / {keypoint}",
                        "object_category": str(draft["object_category"]),
                        "keypoint": keypoint,
                        "relative_position": _finite_vector(
                            target["relative_position"], 3, "relative_position"
                        ),
                        "relative_quaternion_wxyz": normalize_wxyz(
                            target["relative_quaternion_wxyz"]
                        ).tolist(),
                        # Workbench calibration is expressed in the selected
                        # semantic interaction object. The task exporter later
                        # preserves its world pose and canonicalizes it to the
                        # immutable top-level asset base for physical rollout.
                        "binding_frame_kind": "interaction_object_rigid_frame_v1",
                        "orientation_enabled": bool(target["orientation_enabled"]),
                        "source_task_profile": "interaction_binding_authoring",
                        "source_project_path": str(draft["project_path"]),
                        "source_phase_label": str(phase["name"]),
                        "source_object_name": str(draft["object_name"]),
                        "source_scene_instance_id": str(draft["scene_instance_id"]),
                    }
                )
                records[binding_id] = record
                published_ids.append(binding_id)
                yaml_target: dict[str, Any] = {
                    "source": "object_relative_binding",
                    "object_argument": str(draft["object_argument"]),
                    "binding_template": {
                        "binding_id": binding_id,
                        "category": str(draft["object_category"]),
                        "keypoint": keypoint,
                    },
                }
                extra = _finite_vector(
                    target["extra_offset_object_m"], 3, "extra_offset_object_m"
                )
                if np.linalg.norm(extra) > 1.0e-12:
                    yaml_target["extra_offset_object_m"] = extra
                yaml_targets[keypoint] = yaml_target
            yaml_phase: dict[str, Any] = {
                "type": "spatial",
                "name": str(phase["name"]),
                "duration_s": float(phase["duration_s"]),
                "hands": copy.deepcopy(phase["hands"]),
                "targets": yaml_targets,
            }
            if phase.get("body_heading_reference") is not None:
                yaml_phase["body_heading_reference"] = phase["body_heading_reference"]
            if phase["posture_reference_mode"] == POSTURE_REFERENCE_DEFAULT:
                yaml_phase["default_pose_recovery_mode"] = (
                    GROUNDED_DEFAULT_POSE_RECOVERY_MODE
                )
            holds = validate_phase_start_posture_holds(
                phase.get("phase_start_posture_holds"),
                context=f"{phase['name']}.phase_start_posture_holds",
            )
            if holds:
                yaml_phase["phase_start_posture_holds"] = holds
            prior = phase["joint_posture_prior"]
            if prior.get("enabled", False):
                yaml_phase["joint_posture_prior"] = {
                    "representation": str(prior["representation"]),
                    "joint_names": list(prior["joint_names"]),
                    "delta_rad": _finite_vector(
                        prior["delta_rad"],
                        len(VLA_PICKER_DOF_NAMES),
                        f"{phase['name']}.joint_posture_prior.delta_rad",
                    ),
                    "soft_constraint_only": True,
                    "regularization_source": "shared_whole_body_ik_joint_regularization",
                }
            if phase["runtime_compensation"]:
                yaml_phase["runtime_compensation"] = True
                yaml_phase["runtime_compensation_keypoints"] = list(
                    phase["runtime_compensation_keypoints"]
                )
                yaml_phase["replan_attempts"] = int(phase["replan_attempts"])
            yaml_phases.append(yaml_phase)
        yaml_phases_by_segment[str(source_segment["segment_id"])] = yaml_phases
    if enabled_count == 0:
        raise ValueError("No enabled keypoint binding; refusing to publish")
    if template.status.value == "ready":
        empty_ready_phases = [
            str(phase["name"])
            for source_segment in authoring_segments(draft)
            if source_segment["segment_type"] == "ik"
            for phase in source_segment["phases"]
            if (
                phase["phase_type"] == "spatial_motion"
                and not phase["targets"]
                and not phase["joint_posture_prior"].get("enabled", False)
            )
        ]
        if empty_ready_phases:
            raise ValueError(
                "A ready template cannot publish empty spatial phases: "
                f"{empty_ready_phases}"
            )

    def navigation_yaml(navigation: Mapping[str, Any]) -> dict[str, Any]:
        return {
            "preserve_carried_upper_body": bool(navigation.get("preserve_carried_upper_body", False)),
            "terminal_hold_s": float(navigation.get("terminal_hold_s", 0.0)),
            "required": bool(navigation["required"]),
            "object_argument": str(navigation["object_argument"]),
            "root_object_relative": {
                "xyz": _finite_vector(
                    navigation["root_object_relative_xyz"], 3, "navigation root"
                ),
                "yaw_mode": str(navigation["yaw_mode"]),
                "yaw_offset_deg": float(navigation["yaw_offset_deg"]),
            },
            "terminal_xy_tolerance_m": float(navigation["terminal_xy_tolerance_m"]),
            "terminal_yaw_tolerance_deg": float(navigation["terminal_yaw_tolerance_deg"]),
            "planning_obstacle_exclusions": [
                str(item) for item in navigation["planning_obstacle_exclusions"]
            ],
        }

    segments = authoring_segments(draft)
    legacy_shape = (
        len(segments) == 2
        and [item["segment_type"] for item in segments] == ["sonic", "ik"]
        and not bool(segments[0]["upper_body_reference"]["enabled"])
    )
    if legacy_shape:
        raw_template.pop("sequence", None)
        raw_template["navigation"] = navigation_yaml(segments[0]["navigation"])
        raw_template["manipulation"] = {
            "phases": yaml_phases_by_segment[str(segments[1]["segment_id"])]
        }
    else:
        raw_template.pop("navigation", None)
        raw_template.pop("manipulation", None)
        sequence: list[dict[str, Any]] = []
        for segment in segments:
            if segment["segment_type"] == "sonic":
                item: dict[str, Any] = {
                    "segment_type": "sonic",
                    "name": str(segment["name"]),
                    "handoff_duration_s": float(segment["handoff_duration_s"]),
                    "navigation": navigation_yaml(segment["navigation"]),
                }
                upper = segment["upper_body_reference"]
                if bool(upper["enabled"]):
                    item["upper_body_reference"] = {
                        key: copy.deepcopy(value)
                        for key, value in upper.items()
                        if key != "enabled"
                    }
                sequence.append(item)
            else:
                sequence.append(
                    {
                        "segment_type": "ik",
                        "name": str(segment["name"]),
                        "handoff_duration_s": float(segment["handoff_duration_s"]),
                        "phases": yaml_phases_by_segment[str(segment["segment_id"])],
                    }
                )
        raw_template["sequence"] = sequence
    # Geometry authoring is not physical certification. Preserve status and
    # remaining authoring requirements exactly as they were.
    raw_template["status"] = template.status.value
    raw_template["required_authoring"] = list(template.required_authoring)

    candidate_library = {
        **library,
        "records": sorted(records.values(), key=lambda item: str(item["binding_id"])),
    }
    with tempfile.TemporaryDirectory(prefix="g1_binding_publish_validate_") as temporary:
        temp_root = Path(temporary)
        temp_binding = temp_root / "bindings.json"
        temp_template = temp_root / "template.yaml"
        save_global_keypoint_binding_library(candidate_library, temp_binding)
        _atomic_yaml(temp_template, raw_template)
        InteractionTemplate.from_path(temp_template)

    save_global_keypoint_binding_library(candidate_library, target_binding_path)
    _atomic_yaml(target_template_path, raw_template)
    result = {
        "published_unix_time": time.time(),
        "template_path": str(target_template_path),
        "binding_library_path": str(target_binding_path),
        "binding_ids": published_ids,
        "template_status_preserved": template.status.value,
        "physical_readiness_certified": False,
    }
    draft["last_publish"] = result
    save_authoring_draft(draft)
    return copy.deepcopy(result)
