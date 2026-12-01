"""Adapter from compiler IR to the existing interactive-task rollout ABI."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any

from .schemas import FailureCode, PhaseType, Pose, TaskGenerationError
from .task_compiler import CompiledTask


CONTROL_HZ = 50
HANDOFF_DURATION_S = 1.0
KEYPOINT_ORDER = (
    "pelvis",
    "left_hand",
    "right_hand",
    "head",
    "left_foot",
    "right_foot",
)
DEFAULT_POSE_PATH = Path(
    "data/g1_interactive_ik_projects/shared/manual_route_default_pose_g1.json"
)
ASSET_BASE_BINDING_FRAME_KIND = "asset_base_rigid_frame_v1"


def _canonical_asset_base_target(compiled: CompiledTask, target: Any) -> dict[str, Any]:
    """Freeze one interaction target in its owning asset-base frame."""

    source_relative = Pose(
        target.relative_position, target.relative_quaternion_wxyz
    )
    if str(target.binding_frame_kind) == ASSET_BASE_BINDING_FRAME_KIND:
        base_name = compiled.scene.asset_base_name(target.object_name)
        relative = source_relative
        world = compiled.scene.resolve_object_relative_pose(base_name, relative)
    else:
        base_name, relative, world = compiled.scene.canonical_binding_pose(
            target.object_name,
            source_relative,
        )
    return {
        "interaction_object_name": target.object_name,
        "object_name": base_name,
        "binding_frame_kind": ASSET_BASE_BINDING_FRAME_KIND,
        "relative_position": list(relative.xyz),
        "relative_quaternion_wxyz": list(relative.quaternion_wxyz),
        "world_pose": world,
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _repo_path(value: str, repo_root: Path) -> Path:
    path = Path(value).expanduser()
    return (path if path.is_absolute() else repo_root / path).resolve()


def load_default_full_dof(path: str | Path) -> list[float]:
    resolved = Path(path).expanduser().resolve()
    try:
        payload = json.loads(resolved.read_text(encoding="utf-8"))
        cache = payload["shared_default_pose"]["mujoco_dof_cache"]
        values = [float(value) for value in cache["values"]]
    except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
        raise TaskGenerationError(
            FailureCode.EXTERNAL_ARTIFACT_MISSING,
            f"Cannot load shared 29-DoF default pose cache from {resolved}: {exc}",
            stage="export_adapter",
        ) from exc
    if cache.get("schema") != "g1_mujoco_29dof_cache_v1" or len(values) != 29 or any(
        not math.isfinite(value) for value in values
    ):
        raise TaskGenerationError(
            FailureCode.SCHEMA_MISMATCH,
            f"Invalid shared 29-DoF cache in {resolved}",
            stage="export_adapter",
        )
    return values


def _phase_contract() -> dict[str, Any]:
    return {
        "planning_freezes_simulation_time": True,
        "planning_mode": "just_in_time_one_phase_at_a_time",
        "preview_joint_results_must_be_ignored": True,
        "project_solution_cache_must_be_ignored": True,
        "execution_order": "navigation_terminal_to_operation_default_then_phase_by_phase",
        "phase_target_semantics": "phase_end_cartesian_pose",
        "phase_seed_source": "previous_phase_current_reference_endpoint",
        "reference_switch_start": "current_tracked_reference_endpoint",
        "position_and_joint_interpolation": "quintic_smootherstep_c2",
        "quaternion_interpolation": "slerp_with_quintic_time_parameter",
        "hand_reference_interpolation": "quintic_smootherstep_c2",
        "reference_seam_failure_policy": "reject_active_motion_switch",
        "plan_next_phase_only_after_previous_phase_execution": True,
        "bound_target_resolution": (
            "live_asset_base_pose_times_immutable_base_relative_pose"
        ),
        "binding_frame_kind": ASSET_BASE_BINDING_FRAME_KIND,
        "compensation_error": (
            "immutable_preset_target_minus_actual_same_name_keypoint"
        ),
        "compensated_target_role": "temporary_next_ik_target_only",
        "correction_scope": "same_keypoint_current_and_all_remaining_phases_only",
        "correction_measurement": "single_sample_at_phase_terminal",
        "correction_update_rule": "current_cumulative_offset_plus_gain_times_immutable_preset_error",
        "correction_accumulation": True,
        "correction_error_accumulation": False,
        "correction_target_offset_accumulation": True,
        "compensation_stop_rule": "bounded_replan_on_physical_phase_failure",
        "compensation_trigger": "independent_physical_phase_failure_only",
        "compensation_error_role": "next_ik_target_and_diagnostic_only",
        "compensation_has_position_or_rotation_gate": False,
        "correction_storage": "current_cumulative_offset_per_keypoint",
        "clear_corrections_before_sonic_reference": True,
        "downstream_replan": "invalidate_corrected_phase_and_all_remaining_references_then_replan_in_order_from_updated_previous_reference_endpoint",
        "correction_domain": "cartesian_keypoint_target",
        "direct_joint_offset_used": False,
        "joint_posture_prior_semantics": "phase_entry_relative_soft_ik_nominal_only",
        "joint_posture_prior_uses_shared_regularization": True,
        "joint_posture_prior_is_rollout_reference": False,
        "physical_state_write_used": False,
    }


def _runtime_compensation(
    enabled: bool,
    attempts: int,
    keypoints: tuple[str, ...] | list[str] = (),
) -> dict[str, Any]:
    selected = [name for name in KEYPOINT_ORDER if name in set(keypoints)]
    return {
        "enabled": bool(enabled and selected),
        "keypoints": selected,
        "gain": 1.0,
        "replan_attempts": int(attempts),
        "stop_rule": "bounded_replan_on_physical_phase_failure",
        "freeze_simulation_time": True,
        "seed_source": "current_phase_reference",
        "algorithm": "humanoidverse.deploy_gripper.phase_keypoint_runtime.live_bound_base_single_sample_compensation",
        "direct_joint_offset_used": False,
    }


def _ik_plan(
    compiled: CompiledTask,
    segment_index: int,
    *,
    default_pose_path: Path,
    default_full_dof: list[float],
    backend_project_path: Path,
) -> dict[str, Any]:
    segment = compiled.segments[segment_index]
    if segment.interaction_start is None:
        raise AssertionError("IK segment has no interaction-start reference")
    phases: list[dict[str, Any]] = []
    for phase_index, phase in enumerate(segment.phases):
        keypoints: dict[str, Any] = {}
        for keypoint in KEYPOINT_ORDER:
            target = phase.targets.get(keypoint)
            if target is None:
                keypoints[keypoint] = {
                    "active": False,
                    "orientation_enabled": False,
                    "representation": "unconstrained",
                }
            else:
                canonical = _canonical_asset_base_target(compiled, target)
                keypoints[keypoint] = {
                    "active": True,
                    "orientation_enabled": target.orientation_enabled,
                    "representation": "object_relative",
                    "object_name": canonical["object_name"],
                    "interaction_object_name": canonical[
                        "interaction_object_name"
                    ],
                    "binding_frame_kind": canonical["binding_frame_kind"],
                    "object_category": target.object_category,
                    "global_binding_id": target.binding_id,
                    "relative_position": canonical["relative_position"],
                    "relative_quaternion_wxyz": canonical[
                        "relative_quaternion_wxyz"
                    ],
                }
        phase_type = (
            "spatial_motion" if phase.phase_type is PhaseType.SPATIAL else phase.phase_type.value
        )
        phases.append(
            {
                "index": phase_index,
                "name": phase.name,
                "phase_type": phase_type,
                "duration_s": phase.duration_s,
                "hands": dict(phase.hands),
                "keypoints": keypoints,
                "runtime_compensation": _runtime_compensation(
                    phase.runtime_compensation,
                    phase.replan_attempts,
                    phase.runtime_compensation_keypoints,
                ),
                "phase_start_posture_holds": list(
                    phase.phase_start_posture_holds
                ),
                **({"body_heading_reference": phase.body_heading_reference}
                   if phase.body_heading_reference is not None else {}),
                **(
                    {
                        "default_pose_recovery_mode": (
                            phase.default_pose_recovery_mode
                        )
                    }
                    if phase.default_pose_recovery_mode is not None
                    else {}
                ),
                **(
                    {"joint_posture_prior": copy.deepcopy(phase.joint_posture_prior)}
                    if phase.joint_posture_prior is not None
                    else {}
                ),
            }
        )
    root = segment.interaction_start.root_pose
    return {
        "schema": "g1_interactive_phase_keypoints_v2",
        "artifact_role": "authoring_targets_only",
        "contains_rollout_joint_reference": False,
        "preview_solution_is_runtime_input": False,
        "project_schema": "g1_semantic_task_v1",
        "project_path": str(backend_project_path),
        "world_frame": "mujoco_scene_world_z_up",
        "quaternion_convention": "wxyz",
        "keypoint_order": list(KEYPOINT_ORDER),
        "robot": {
            "interaction_start": {
                "position": list(root.xyz),
                "yaw_rad": root.yaw_rad,
            },
            "auto_route_default_pose_path": str(default_pose_path),
            "auto_route_default_full_dof": list(default_full_dof),
            "operation_initial_full_dof": list(default_full_dof),
            "operation_initial_pose_edited": False,
            "handoff_duration_s": 0.0,
        },
        "objects_at_authoring_time": compiled.scene.object_frames(),
        "phases": phases,
        "runtime_execution_contract": _phase_contract(),
    }


def _transition(index: int, source: dict[str, Any], target: dict[str, Any]) -> dict[str, Any]:
    duration_s = float(target.get("handoff_duration_s", HANDOFF_DURATION_S))
    return {
        "transition_index": index,
        "from_segment_id": source["segment_id"],
        "from_segment_type": source["segment_type"],
        "to_segment_id": target["segment_id"],
        "to_segment_type": target["segment_type"],
        "reference_owner_change": f"{source['reference_ownership']}_to_{target['reference_ownership']}",
        "source_endpoint": "current_tracked_reference_endpoint_after_source_settle",
        "target_start": "destination_segment_reference_start",
        "duration_s": duration_s,
        "fps": CONTROL_HZ,
        "frame_count": int(round(duration_s * CONTROL_HZ)),
        "interpolation": {
            "root_position": "quintic_smootherstep",
            "root_quaternion_wxyz": "shortest_path_slerp",
            "joint_q_29dof": "quintic_smootherstep",
            "gripper_target": "preserve_source_then_follow_destination_event_schedule",
            "shared_time_parameter": True,
            "zero_endpoint_velocity": True,
            "zero_endpoint_acceleration": True,
        },
        "seam_validation": {
            "new_motion_frame0_equals_active_reference_last_frame": True,
            "source_endpoint_kept_once": True,
            "destination_endpoint_kept_once": True,
            "strictly_continuous_timestamps": True,
            "quaternions_normalized_after_slerp": True,
            "fail_closed_before_reference_activation": True,
        },
        "planning_freezes_simulation_time": True,
        "clear_ik_corrections_before_target": source["segment_type"] == "ik" and target["segment_type"] == "sonic",
    }


def _ground_interaction_success(interaction) -> dict[str, Any]:
    success = dict(interaction.success)
    grounded: dict[str, Any] = {"type": str(success.pop("type"))}
    for key, value in success.items():
        if key.endswith("_argument"):
            argument_name = str(value)
            if argument_name not in interaction.call.arguments:
                raise TaskGenerationError(
                    FailureCode.SCHEMA_VALIDATION_FAILED,
                    f"Success contract refers to missing argument {argument_name!r}",
                    stage="export_adapter",
                )
            grounded[key.removesuffix("_argument")] = interaction.call.arguments[
                argument_name
            ]
        else:
            grounded[key] = copy.deepcopy(value)
    return grounded


def _terminal_physical_success_contract(compiled: CompiledTask) -> dict[str, Any]:
    """Check all persistent outcomes, not merely the last bottle in a chain."""
    grounded = _ground_interaction_success(compiled.interactions[-1])
    persistent = []
    state = compiled.final_symbolic_state
    for interaction in compiled.interactions[:-1]:
        check = _ground_interaction_success(interaction)
        if check == grounded or check in persistent:
            continue
        if (
            check['type'] == 'full_object_containment'
            and state.object_container.get(check['object']) == check['container']
        ) or (
            check['type'] == 'articulation_position'
            and state.articulation_state.get(check['object']) == check['desired_state']
        ):
            persistent.append(check)
    return {
        "schema": "g1_physical_success_contract_v1",
        "evaluation": "post_rollout_replay_state",
        "terminal_check": grounded,
        **({"persistent_terminal_checks": persistent} if persistent else {}),
    }


def build_existing_task_export(
    compiled: CompiledTask,
    *,
    repo_root: str | Path,
    default_pose_path: str | Path = DEFAULT_POSE_PATH,
    compiler_version: str = "g1_task_compiler_v1",
    backend_project_path: str | Path | None = None,
) -> dict[str, Any]:
    root = Path(repo_root).expanduser().resolve()
    default_path = _repo_path(str(default_pose_path), root)
    scene_path = _repo_path(compiled.scene.instance.base_mjcf_path, root)
    metadata_path = _repo_path(compiled.scene.instance.scene_metadata_path, root)
    for label, path in (("scene MJCF", scene_path), ("scene metadata", metadata_path), ("default pose", default_path)):
        if not path.is_file():
            raise TaskGenerationError(FailureCode.EXTERNAL_ARTIFACT_MISSING, f"Generated export {label} is unavailable: {path}", stage="export_adapter", details={"path": str(path)})
    default_full_dof = load_default_full_dof(default_path)
    backend_path = (
        Path(backend_project_path).expanduser().resolve()
        if backend_project_path is not None
        else Path(compiled.task.source_path).expanduser().resolve()
    )
    if not backend_path.is_file() or backend_path.suffix.lower() != ".json":
        raise TaskGenerationError(
            FailureCode.EXTERNAL_ARTIFACT_MISSING,
            f"Compiler backend project snapshot is unavailable: {backend_path}",
            stage="export_adapter",
            details={"path": str(backend_path)},
        )
    segments: list[dict[str, Any]] = []
    for index, segment in enumerate(compiled.segments):
        if segment.segment_type == "sonic":
            if segment.navigation is None:
                raise AssertionError("SONIC segment has no navigation intent")
            target = segment.navigation.target_root_pose
            navigation: dict[str, Any] = {
                "planner": "sonic_target_velocity_v2_offline",
                "target_object_name": segment.navigation.target_object,
                "goal_root_position": list(target.xyz),
                "goal_facing_yaw_rad": target.yaw_rad,
                "required_via_points_xy_m": [list(point) for point in segment.navigation.required_via_points_xy_m],
                "nominal_speed_m_s": segment.navigation.nominal_speed_m_s,
                "departure_retreat_m": segment.navigation.departure_retreat_m,
                "terminal_hold_s": segment.navigation.terminal_hold_s,
                "upper_body_reference_source": (
                    "previous_reference_terminal" if segment.navigation.preserve_carried_upper_body else
                    "shared_auto_route_default" if segment.navigation.upper_body_reference is None
                    else "authored_named_joints"
                ),
                "allow_goal_inside_target_obstacle": segment.navigation.allow_goal_inside_target_obstacle,
                "planning_obstacle_exclusions": list(
                    segment.navigation.planning_obstacle_exclusions
                ),
                "carry_reference": {
                    "enabled": bool(segment.navigation.carried_objects),
                    "held_objects": [
                        {"hand": hand, "object": object_name}
                        for hand, object_name in segment.navigation.carried_objects
                    ],
                    "upper_body_source": "previous_reference_terminal",
                    "implementation": "offline_reference_generation",
                },
                "start_pose_source": "authored_task_initial_root_pose" if index == 0 else "previous_segment_terminal_reference",
                "global_route_source": "scene_collision_aware_route_planner",
                "reference_ownership": "sonic_navigation",
                "clear_ik_corrections_before_start": True,
                "offline_planning_freezes_simulation_time": True,
                "uses_sonic_online_controller": False,
            }
            if segment.navigation.upper_body_reference is not None:
                navigation["upper_body_reference"] = copy.deepcopy(
                    segment.navigation.upper_body_reference
                )
            if index == 0:
                spawn = compiled.scene.instance.robot_spawn
                navigation["start_root_position"] = list(spawn.xyz)
                navigation["start_facing_yaw_rad"] = spawn.yaw_rad
            record = {
                "index": index,
                "segment_id": segment.segment_id,
                "segment_type": "sonic",
                "name": segment.name,
                "reference_ownership": "sonic_navigation",
                "handoff_duration_s": segment.handoff_duration_s,
                "navigation": navigation,
            }
        elif segment.segment_type == "ik":
            record = {
                "index": index,
                "segment_id": segment.segment_id,
                "segment_type": "ik",
                "name": segment.name,
                "reference_ownership": "manipulation_ik",
                "handoff_duration_s": segment.handoff_duration_s,
                "ik_plan": _ik_plan(
                    compiled,
                    index,
                    default_pose_path=default_path,
                    default_full_dof=default_full_dof,
                    backend_project_path=backend_path,
                ),
                "interaction_object_names": sorted({
                    target.object_name for phase in segment.phases
                    for target in phase.targets.values()
                }),
            }
        else:
            raise AssertionError(segment.segment_type)
        segments.append(record)
    interaction_templates = [
        {"id": item.template_id, "hash": item.template_hash}
        for item in compiled.interactions
    ]
    return {
        "schema": "g1_interactive_task_segments_v1",
        "artifact_role": "task_level_authoring_targets_only",
        "project_schema": "g1_semantic_task_v1",
        "project_path": str(backend_path),
        "execution_context": {
            "task_id": compiled.task.task_id,
            "language_prompt": compiled.task.description or compiled.task.task_id,
            "scene_mjcf_path": str(scene_path),
            "scene_metadata_path": str(metadata_path),
            "navigation_default_full_dof_mujoco": default_full_dof,
            "auto_route_default_pose_path": str(default_path),
            "scene_object_pose_contract": {
                "schema": "g1_scene_object_initial_poses_v1",
                "initialization_only": True,
                "runtime_state_override_allowed": False,
                "object_frames": compiled.scene.object_frames(),
            },
            **(
                {
                    "ego_camera_profile": copy.deepcopy(
                        compiled.scene.instance.provenance["ego_camera_profile"]
                    )
                }
                if compiled.scene.instance.provenance.get("ego_camera_profile")
                else {}
            ),
            **(
                {
                    "runtime_ik_profile": copy.deepcopy(
                        compiled.scene.instance.provenance["runtime_ik_profile"]
                    )
                }
                if compiled.scene.instance.provenance.get("runtime_ik_profile")
                else {}
            ),
            **(
                {
                    "stag_randomization": copy.deepcopy(
                        compiled.scene.instance.provenance["stag_randomization"]
                    )
                }
                if compiled.scene.instance.provenance.get("stag_randomization")
                else {}
            ),
        },
        "world_frame": "mujoco_scene_world_z_up",
        "quaternion_convention": "wxyz",
        "segments": segments,
        "transitions": [_transition(index, segments[index], segments[index + 1]) for index in range(len(segments) - 1)],
        "runtime_execution_contract": {
            "execute_segments_in_order": True,
            "planning_freezes_simulation_time": True,
            "ik_segment_execution": "just_in_time_phase_by_phase",
            "sonic_segment_execution": "offline_sonic_motion_generation_then_trained_lowlevel_tracking",
            "sonic_is_global_route_planner": False,
            "uses_sonic_online_controller": False,
            "reference_handoff": "quintic_smootherstep_positions_and_joints_plus_slerp_quaternion",
            "reference_handoff_default_duration_s": HANDOFF_DURATION_S,
            "reference_handoff_records": "top_level_transitions",
            "all_segment_boundaries_require_handoff": True,
            "handoff_validation_failure_action": "refuse_reference_activation",
            "clear_ik_corrections_on_ik_to_sonic": True,
            "next_ik_seed": "previous_segment_current_tracked_reference_endpoint",
            "direct_joint_offset_used": False,
            "physical_state_write_used": False,
        },
        "physical_success_contract": _terminal_physical_success_contract(compiled),
        "generator_provenance": {
            "generator_schema": compiler_version,
            "scene_template": compiled.scene.instance.template_id,
            "scene_template_hash": compiled.scene.instance.template_hash,
            "scene_instance": compiled.scene.instance.scene_instance_id,
            "scene_instance_source": compiled.scene.instance.source_path,
            "semantic_task": compiled.task.source_path,
            "backend_project_snapshot": str(backend_path),
            "interaction_templates": interaction_templates,
            "compiler_version": compiler_version,
            "seed": compiled.scene.instance.sampler_seed,
            "source_asset_hashes": dict(compiled.scene.instance.asset_hashes),
            "generation_success": True,
            "physical_task_success": None,
        },
    }


def build_backend_project_snapshot(
    compiled: CompiledTask,
    *,
    repo_root: str | Path,
    project_path: str | Path,
) -> dict[str, Any]:
    """Build the read-only editor-project scaffold still required by JIT IK.

    The existing phase runtime uses this scaffold only for robot bindings,
    solver settings, and per-phase pose containers.  Exported object-relative
    targets remain authoritative and are resolved from live object poses.
    """

    from scripts.g1_interactive_ik_planner_core import create_project

    root = Path(repo_root).expanduser().resolve()
    destination = Path(project_path).expanduser().resolve()
    scene_path = _repo_path(compiled.scene.instance.base_mjcf_path, root)
    metadata_path = _repo_path(compiled.scene.instance.scene_metadata_path, root)
    project = create_project(
        scene_mjcf_path=scene_path,
        scene_metadata_path=metadata_path,
        project_path=destination,
    )
    project["project_path"] = str(destination)
    project["task_profile"] = {
        "profile_id": compiled.task.task_id,
        "source": "g1_task_compiler_v1",
    }
    project["object_frames"] = compiled.scene.object_frames()
    project["robot"]["initial_root_position"] = list(
        compiled.scene.instance.robot_spawn.xyz
    )
    project["robot"]["initial_root_quaternion_wxyz"] = list(
        compiled.scene.instance.robot_spawn.quaternion_wxyz
    )
    project["robot"]["interaction_start"] = {
        "position": list(compiled.scene.instance.robot_spawn.xyz),
        "yaw_rad": compiled.scene.instance.robot_spawn.yaw_rad,
    }
    base_phase = copy.deepcopy(project["timeline"]["keyframes"][0])
    project_segments: list[dict[str, Any]] = []
    for segment in compiled.segments:
        if segment.segment_type == "sonic":
            assert segment.navigation is not None
            target = segment.navigation.target_root_pose
            navigation = {
                "planner": "sonic_target_velocity_v2_offline",
                "goal_root_position": list(target.xyz),
                "goal_facing_yaw_rad": target.yaw_rad,
                "required_via_points_xy_m": [
                    list(point)
                    for point in segment.navigation.required_via_points_xy_m
                ],
                "nominal_speed_m_s": segment.navigation.nominal_speed_m_s,
                "departure_retreat_m": segment.navigation.departure_retreat_m,
                "terminal_hold_s": segment.navigation.terminal_hold_s,
                "upper_body_reference_source": (
                    "previous_reference_terminal" if segment.navigation.preserve_carried_upper_body else
                    "shared_auto_route_default" if segment.navigation.upper_body_reference is None
                    else "authored_named_joints"
                ),
                "allow_goal_inside_target_obstacle": segment.navigation.allow_goal_inside_target_obstacle,
                "planning_obstacle_exclusions": list(
                    segment.navigation.planning_obstacle_exclusions
                ),
                "carry_reference": {
                    "enabled": bool(segment.navigation.carried_objects),
                    "held_objects": [
                        {"hand": hand, "object": object_name}
                        for hand, object_name in segment.navigation.carried_objects
                    ],
                    "upper_body_source": "previous_reference_terminal",
                    "implementation": "offline_reference_generation",
                },
                "start_pose_source": (
                    "authored_task_initial_root_pose"
                    if not project_segments
                    else "previous_segment_terminal_reference"
                ),
                "global_route_source": "scene_collision_aware_route_planner",
                "reference_ownership": "sonic_navigation",
                "clear_ik_corrections_before_start": True,
                "offline_planning_freezes_simulation_time": True,
                "uses_sonic_online_controller": False,
            }
            if segment.navigation.upper_body_reference is not None:
                navigation["upper_body_reference"] = copy.deepcopy(
                    segment.navigation.upper_body_reference
                )
            if not project_segments:
                spawn = compiled.scene.instance.robot_spawn
                navigation["start_root_position"] = list(spawn.xyz)
                navigation["start_facing_yaw_rad"] = spawn.yaw_rad
            project_segments.append(
                {
                    "segment_id": segment.segment_id,
                    "segment_type": "sonic",
                    "name": segment.name,
                    "navigation": navigation,
                    "handoff_duration_s": segment.handoff_duration_s,
                    "reference_ownership": "sonic_navigation",
                }
            )
            continue
        assert segment.interaction_start is not None
        phases: list[dict[str, Any]] = []
        elapsed = 0.0
        previous_poses = copy.deepcopy(base_phase["poses"])
        for compiled_phase in segment.phases:
            elapsed += compiled_phase.duration_s
            phase = copy.deepcopy(base_phase)
            phase["label"] = compiled_phase.name
            phase["phase_type"] = (
                "spatial_motion"
                if compiled_phase.phase_type is PhaseType.SPATIAL
                else compiled_phase.phase_type.value
            )
            phase["duration_s"] = compiled_phase.duration_s
            phase["time_s"] = elapsed
            phase["hands"] = dict(compiled_phase.hands)
            phase["runtime_compensation"] = _runtime_compensation(
                compiled_phase.runtime_compensation,
                compiled_phase.replan_attempts,
                compiled_phase.runtime_compensation_keypoints,
            )
            phase["phase_start_posture_holds"] = list(
                compiled_phase.phase_start_posture_holds
            )
            if compiled_phase.body_heading_reference is not None:
                phase["body_heading_reference"] = compiled_phase.body_heading_reference
            else:
                phase.pop("body_heading_reference", None)
            if compiled_phase.default_pose_recovery_mode is not None:
                phase["default_pose_recovery_mode"] = (
                    compiled_phase.default_pose_recovery_mode
                )
            else:
                phase.pop("default_pose_recovery_mode", None)
            if compiled_phase.joint_posture_prior is not None:
                phase["joint_posture_prior"] = copy.deepcopy(
                    compiled_phase.joint_posture_prior
                )
            else:
                phase.pop("joint_posture_prior", None)
            phase["poses"] = copy.deepcopy(previous_poses)
            for keypoint, pose in phase["poses"].items():
                pose["constrained"] = False
                pose["link_enabled"] = False
                pose.pop("global_binding_id", None)
                pose.pop("object_category", None)
            for keypoint, target in compiled_phase.targets.items():
                canonical = _canonical_asset_base_target(compiled, target)
                world = canonical["world_pose"]
                phase["poses"][keypoint].update(
                    {
                        "position": list(world.xyz),
                        "quaternion_wxyz": list(world.quaternion_wxyz),
                        "orientation_enabled": target.orientation_enabled,
                        "constrained": True,
                        "link_enabled": True,
                        "linked_object_name": canonical["object_name"],
                        "interaction_object_name": canonical[
                            "interaction_object_name"
                        ],
                        "link_frame_kind": canonical["binding_frame_kind"],
                        "link_relative_position": canonical[
                            "relative_position"
                        ],
                        "link_relative_quaternion_wxyz": canonical[
                            "relative_quaternion_wxyz"
                        ],
                        "global_binding_id": target.binding_id,
                        "object_category": target.object_category,
                    }
                )
            phase["linked_object_name"] = next(
                (
                    _canonical_asset_base_target(compiled, target)["object_name"]
                    for target in compiled_phase.targets.values()
                ),
                str(project["object_frames"][0]["name"]),
            )
            phases.append(phase)
            previous_poses = copy.deepcopy(phase["poses"])
        timeline = {
            "fps": CONTROL_HZ,
            "default_phase_duration_s": 3.0,
            "duration_defaults_version": "phase_default_3s_v1",
            "keyframes": phases,
        }
        start = segment.interaction_start.root_pose
        project_segments.append(
            {
                "segment_id": segment.segment_id,
                "segment_type": "ik",
                "name": segment.name,
                "timeline": timeline,
                "interaction_start": {
                    "position": list(start.xyz),
                    "yaw_rad": start.yaw_rad,
                },
                "selected_interaction_frame": str(
                    project.get("selected_interaction_frame", "")
                ),
                "grasp_match": copy.deepcopy(project["grasp_match"]),
                "handoff_duration_s": segment.handoff_duration_s,
                "reference_ownership": "manipulation_ik",
            }
        )
    project["task_timeline"] = {
        "schema": "g1_interactive_task_timeline_v2",
        "active_segment_id": project_segments[0]["segment_id"],
        "segments": project_segments,
    }
    project["generator_provenance"] = {
        "generator_schema": "g1_task_compiler_backend_project_v1",
        "semantic_task": compiled.task.source_path,
        "scene_instance": compiled.scene.instance.scene_instance_id,
        "contains_baked_motion": False,
        "physical_state_write_used": False,
    }
    return project


def write_backend_project_snapshot(project: dict[str, Any], output_path: str | Path) -> Path:
    return write_existing_task_export(project, output_path, expected_schema="g1_interactive_ik_project_v1")


def write_existing_task_export(
    plan: dict[str, Any],
    output_path: str | Path,
    *,
    expected_schema: str = "g1_interactive_task_segments_v1",
) -> Path:
    resolved = Path(output_path).expanduser().resolve()
    resolved.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(prefix=f".{resolved.name}.", suffix=".tmp", dir=str(resolved.parent))
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(plan, stream, indent=2, ensure_ascii=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        reloaded = json.loads(temporary.read_text(encoding="utf-8"))
        if reloaded.get("schema") != expected_schema:
            raise TaskGenerationError(FailureCode.SCHEMA_MISMATCH, "Temporary export failed schema reload", stage="export_adapter")
        os.replace(temporary, resolved)
    finally:
        if temporary.exists():
            temporary.unlink()
    return resolved
