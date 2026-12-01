"""Fail-closed validation pipeline for sampled G1 scene instances."""

from __future__ import annotations

import inspect
import json
import math
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .interaction_registry import InteractionRegistry
from .scene_graph import SceneGraph
from .schemas import FailureCode, Pose, SceneInstance, SemanticTask, TaskGenerationError
from .task_compiler import CompiledTask, compile_semantic_task


@dataclass(frozen=True)
class SceneValidationResult:
    scene_instance_id: str
    valid: bool
    checks: tuple[dict[str, Any], ...]
    failure: dict[str, Any] | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "g1_scene_validation_report_v1",
            "scene_instance_id": self.scene_instance_id,
            "valid": self.valid,
            "checks": list(self.checks),
            "failure": self.failure,
            "formal_rollout_time_advanced": False,
        }


def _rotated_xy_half_extents(size: tuple[float, float, float], yaw: float) -> tuple[float, float]:
    hx, hy = 0.5 * size[0], 0.5 * size[1]
    cosine, sine = abs(math.cos(yaw)), abs(math.sin(yaw))
    return cosine * hx + sine * hy, sine * hx + cosine * hy


def _geometric_support_and_overlap(scene: SceneGraph) -> dict[str, Any]:
    supported: list[str] = []
    room_profile = scene.instance.provenance.get("room_randomization") or {}
    room_support = room_profile.get("support", {}) if isinstance(room_profile, dict) else {}
    physical_support_pairs = {
        (str(object_name), str(record["table"]))
        for object_name, record in room_support.items()
        if isinstance(record, dict) and isinstance(record.get("table"), str)
    }
    roots = [
        obj
        for obj in scene.instance.objects.values()
        if obj.parent is None and obj.size_xyz_m is not None
    ]
    for obj in roots:
        if obj.support is None:
            continue
        support = scene.get_object(obj.support)
        if not support.support_surface or support.size_xyz_m is None:
            raise TaskGenerationError(
                FailureCode.OBJECT_SUPPORT_FAILED,
                f"Object {obj.name!r} support {support.name!r} is not a sized support surface",
                stage="scene_validator",
            )
        pose = scene.world_pose(obj.name)
        support_pose = scene.world_pose(support.name)
        ohx, ohy = _rotated_xy_half_extents(obj.size_xyz_m, pose.yaw_rad)
        shx, shy = _rotated_xy_half_extents(support.size_xyz_m, support_pose.yaw_rad)
        margin = 0.005
        if (
            abs(pose.xyz[0] - support_pose.xyz[0]) + ohx > shx - margin
            or abs(pose.xyz[1] - support_pose.xyz[1]) + ohy > shy - margin
        ):
            raise TaskGenerationError(
                FailureCode.OBJECT_SUPPORT_FAILED,
                f"Object {obj.name!r} footprint is outside support {support.name!r}",
                stage="scene_validator",
            )
        object_bottom = pose.xyz[2] - 0.5 * obj.size_xyz_m[2]
        support_top = support_pose.xyz[2] + 0.5 * support.size_xyz_m[2]
        if abs(object_bottom - support_top) > 0.03:
            raise TaskGenerationError(
                FailureCode.OBJECT_SUPPORT_FAILED,
                f"Object {obj.name!r} bottom is not on support {support.name!r}",
                stage="scene_validator",
                details={"vertical_error_m": object_bottom - support_top},
            )
        supported.append(obj.name)
    compared = 0
    for index, first in enumerate(roots):
        for second in roots[index + 1 :]:
            if first.support == second.name or second.support == first.name:
                continue
            if (first.name, second.name) in physical_support_pairs or (
                second.name,
                first.name,
            ) in physical_support_pairs:
                # Room boxes use an MJCF body origin away from their actual
                # footprint. The room runtime gate checks exact support geoms.
                continue
            first_pose, second_pose = scene.world_pose(first.name), scene.world_pose(second.name)
            fxy = _rotated_xy_half_extents(first.size_xyz_m, first_pose.yaw_rad)  # type: ignore[arg-type]
            sxy = _rotated_xy_half_extents(second.size_xyz_m, second_pose.yaw_rad)  # type: ignore[arg-type]
            overlap_x = fxy[0] + sxy[0] - abs(first_pose.xyz[0] - second_pose.xyz[0])
            overlap_y = fxy[1] + sxy[1] - abs(first_pose.xyz[1] - second_pose.xyz[1])
            overlap_z = 0.5 * (first.size_xyz_m[2] + second.size_xyz_m[2]) - abs(
                first_pose.xyz[2] - second_pose.xyz[2]
            )  # type: ignore[index]
            compared += 1
            if overlap_x > 0.005 and overlap_y > 0.005 and overlap_z > 0.005:
                raise TaskGenerationError(
                    FailureCode.OBJECT_OVERLAP,
                    f"Objects {first.name!r} and {second.name!r} overlap",
                    stage="scene_validator",
                    details={"overlap_xyz_m": [overlap_x, overlap_y, overlap_z]},
                )
    return {
        "supported_objects": supported,
        "object_pairs_checked": compared,
        "method": "oriented_xy_conservative_aabb_plus_z",
    }


def precheck_geometric_support_and_overlap(
    instance: SceneInstance,
) -> dict[str, Any]:
    """Run the validator's exact cheap geometry gate before MuJoCo setup.

    Rejection sampling often produces an object whose footprint leaves its
    support surface.  This pure geometry check is also the first substantive
    gate in :func:`validate_scene_instance`; exposing it lets scene builders
    reject the same candidate before materializing metadata and loading MuJoCo.
    """

    return _geometric_support_and_overlap(SceneGraph(instance))


def _interaction_checks(
    compiled: CompiledTask,
    metadata: dict[str, Any],
    *,
    minimum_navigation_clearance_m: float = 0.0,
    maximum_initial_route_turn_deg: float = 180.0,
    maximum_target_bearing_deg: float = 180.0,
) -> dict[str, Any]:
    from humanoidverse.deploy_gripper.roundtrip_task_geometry import (
        SHARED_TASK_CONNECTOR_CLEARANCE_M,
        SHARED_TASK_CONNECTOR_TABLE_INFLATION_M,
        project_root_xy_outside_inflated_tables,
    )
    from humanoidverse.deploy_gripper.route_planner_2d import PlanarPose, plan_scene_route

    current = compiled.scene.instance.robot_spawn
    routes: list[dict[str, Any]] = []
    endpoints = 0

    def angle_error_deg(first: float, second: float) -> float:
        return abs(math.degrees(math.atan2(math.sin(first - second), math.cos(first - second))))

    for segment_index, segment in enumerate(compiled.segments):
        if segment.segment_type == "sonic":
            assert segment.navigation is not None
            goal = segment.navigation.target_root_pose
            planning_metadata = metadata
            if segment.navigation.planning_obstacle_exclusions:
                from humanoidverse.deploy_gripper.interactive_task_runtime import (
                    write_route_planning_metadata_view,
                )

                with tempfile.TemporaryDirectory(prefix="g1_scene_route_view_") as directory:
                    source_path = Path(directory) / "source.json"
                    output_path = Path(directory) / "planning.json"
                    source_path.write_text(json.dumps(metadata), encoding="utf-8")
                    planning_path = write_route_planning_metadata_view(
                        source_path,
                        output_path,
                        segment.navigation.planning_obstacle_exclusions,
                    )
                    planning_metadata = json.loads(planning_path.read_text(encoding="utf-8"))
            try:
                from humanoidverse.deploy_gripper.interactive_task_runtime import (
                    effective_navigation_retreat_m,
                    natural_sonic_safety_margin_m,
                )

                required_via_points = list(segment.navigation.required_via_points_xy_m)
                previous_type = (
                    compiled.segments[segment_index - 1].segment_type if segment_index > 0 else None
                )
                retreat_m = effective_navigation_retreat_m(
                    segment.navigation.departure_retreat_m,
                    previous_segment_type=previous_type,
                    has_source=segment_index > 0,
                )
                if retreat_m:
                    connector_start_xy = np.asarray(current.xyz[:2]) - retreat_m * np.asarray(
                        [math.cos(current.yaw_rad), math.sin(current.yaw_rad)]
                    )
                    connector_start = {
                        "applied": True,
                        "distance_m": retreat_m,
                        "source": "fixed_backward_departure",
                    }
                else:
                    connector_start_xy, connector_start = project_root_xy_outside_inflated_tables(
                        planning_metadata,
                        [current.xyz[0], current.xyz[1]],
                        goal_xy=[goal.xyz[0], goal.xyz[1]],
                        inflation_m=SHARED_TASK_CONNECTOR_TABLE_INFLATION_M,
                        padding_m=SHARED_TASK_CONNECTOR_CLEARANCE_M,
                    )
                if connector_start["applied"]:
                    required_via_points.insert(
                        0,
                        (
                            float(connector_start_xy[0]),
                            float(connector_start_xy[1]),
                        ),
                    )
                route_options = {
                    "safety_margin_m": natural_sonic_safety_margin_m(),
                    "start": PlanarPose(current.xyz[0], current.xyz[1], current.yaw_rad),
                    "goal": PlanarPose(goal.xyz[0], goal.xyz[1], goal.yaw_rad),
                    "required_via_points": required_via_points,
                    "heading_handle_m": 0.0,
                    "terminal_straight_m": 0.0,
                    "terminal_turn_table_clearance_m": 0.0,
                    "terminal_straight_max_m": 0.0,
                    "min_turning_radius_m": 0.0,
                    "terminal_heading_settle_m": 0.0,
                    "allow_start_inside_obstacles": bool(connector_start["applied"]),
                    "allow_goal_inside_obstacles": segment.navigation.allow_goal_inside_target_obstacle,
                }
                supported_route_options = inspect.signature(plan_scene_route).parameters
                route = plan_scene_route(
                    planning_metadata,
                    **{
                        key: value
                        for key, value in route_options.items()
                        if key in supported_route_options
                    },
                    # Match the current runtime's natural omnidirectional
                    # SONIC route contract.  The legacy fixed terminal
                    # straight corridor is intentionally disabled there.
                )
            except (RuntimeError, ValueError) as exc:
                raise TaskGenerationError(
                    FailureCode.NAVIGATION_UNREACHABLE,
                    f"No collision-aware route for {segment.segment_id}: {exc}",
                    stage="scene_validator",
                ) from exc
            reported_clearance_m = route.min_inflated_obstacle_clearance_m
            clearance_m = (
                float("inf") if reported_clearance_m is None else float(reported_clearance_m)
            )
            if clearance_m + 1e-9 < minimum_navigation_clearance_m:
                raise TaskGenerationError(
                    FailureCode.NAVIGATION_UNREACHABLE,
                    (
                        f"Route for {segment.segment_id} has only {clearance_m:.4f} m "
                        f"clearance; scene template requires {minimum_navigation_clearance_m:.4f} m"
                    ),
                    stage="scene_validator",
                    details={
                        "segment_id": segment.segment_id,
                        "minimum_clearance_m": clearance_m,
                        "required_clearance_m": minimum_navigation_clearance_m,
                    },
                )
            points = route.path_scene_xy
            initial_route_turn_deg = 0.0
            maximum_observed_target_bearing_deg = 0.0
            target_pose = compiled.scene.world_pose(segment.navigation.target_object)
            route_quality_start_index = 1 if connector_start["applied"] else 0
            for point_index in range(route_quality_start_index, max(0, len(points) - 1)):
                point = points[point_index]
                following = points[point_index + 1]
                dx = float(following[0]) - float(point[0])
                dy = float(following[1]) - float(point[1])
                if math.hypot(dx, dy) <= 1.0e-9:
                    continue
                route_heading = math.atan2(dy, dx)
                if point_index == route_quality_start_index:
                    initial_route_turn_deg = angle_error_deg(route_heading, current.yaw_rad)
                object_bearing = math.atan2(
                    target_pose.xyz[1] - float(point[1]),
                    target_pose.xyz[0] - float(point[0]),
                )
                maximum_observed_target_bearing_deg = max(
                    maximum_observed_target_bearing_deg,
                    angle_error_deg(object_bearing, route_heading),
                )
            if initial_route_turn_deg > maximum_initial_route_turn_deg + 1.0e-9:
                raise TaskGenerationError(
                    FailureCode.NAVIGATION_UNREACHABLE,
                    (
                        f"Route for {segment.segment_id} starts with a "
                        f"{initial_route_turn_deg:.1f} degree turn; scene template "
                        f"allows {maximum_initial_route_turn_deg:.1f} degrees"
                    ),
                    stage="scene_validator",
                    details={
                        "segment_id": segment.segment_id,
                        "initial_route_turn_deg": initial_route_turn_deg,
                        "allowed_deg": maximum_initial_route_turn_deg,
                        "quality_gate": "avoid_near_180_degree_turn",
                    },
                )
            if maximum_observed_target_bearing_deg > maximum_target_bearing_deg + 1.0e-9:
                raise TaskGenerationError(
                    FailureCode.NAVIGATION_UNREACHABLE,
                    (
                        f"Route for {segment.segment_id} places target "
                        f"{segment.navigation.target_object!r} as much as "
                        f"{maximum_observed_target_bearing_deg:.1f} degrees off "
                        f"the travel heading; scene template allows "
                        f"{maximum_target_bearing_deg:.1f} degrees"
                    ),
                    stage="scene_validator",
                    details={
                        "segment_id": segment.segment_id,
                        "target_object": segment.navigation.target_object,
                        "maximum_target_bearing_deg": maximum_observed_target_bearing_deg,
                        "allowed_deg": maximum_target_bearing_deg,
                        "quality_gate": "keep_interaction_target_in_forward_view",
                    },
                )
            routes.append(
                {
                    "segment_id": segment.segment_id,
                    "target_object": segment.navigation.target_object,
                    "path_length_m": route.path_length_m,
                    "minimum_clearance_m": (None if reported_clearance_m is None else clearance_m),
                    "initial_route_turn_deg": initial_route_turn_deg,
                    "departure_retreat_m": retreat_m,
                    "departure_source": connector_start.get("source"),
                    "maximum_target_bearing_deg": maximum_observed_target_bearing_deg,
                    "planning_obstacle_exclusions": list(
                        segment.navigation.planning_obstacle_exclusions
                    ),
                }
            )
            current = goal
            continue
        if segment.interaction_start is None:
            continue
        root = segment.interaction_start.root_pose
        for phase in segment.phases:
            for target in phase.targets.values():
                world = compiled.scene.resolve_object_relative_pose(
                    target.object_name,
                    Pose(target.relative_position, target.relative_quaternion_wxyz),
                )
                distance = float(np.linalg.norm(np.asarray(world.xyz) - np.asarray(root.xyz)))
                limit = 1.20 if "hand" in target.keypoint else 0.95
                if distance > limit:
                    raise TaskGenerationError(
                        FailureCode.INTERACTION_STANCE_UNREACHABLE,
                        f"Geometric endpoint screen rejects {phase.name}/{target.keypoint}: {distance:.3f} m > {limit:.3f} m",
                        stage="scene_validator",
                    )
                endpoints += 1
    return {
        "routes": routes,
        "minimum_navigation_clearance_required_m": minimum_navigation_clearance_m,
        "maximum_initial_route_turn_allowed_deg": maximum_initial_route_turn_deg,
        "maximum_target_bearing_allowed_deg": maximum_target_bearing_deg,
        "endpoint_count": endpoints,
        "endpoint_method": "conservative_root_to_keypoint_distance_screen_not_full_ik",
    }


def validate_scene_instance(
    instance: SceneInstance,
    *,
    repo_root: str | Path,
    registry: InteractionRegistry | None = None,
    semantic_task: SemanticTask | None = None,
    run_stability: bool = True,
    minimum_navigation_clearance_m: float = 0.0,
    maximum_initial_route_turn_deg: float = 180.0,
    maximum_target_bearing_deg: float = 180.0,
) -> SceneValidationResult:
    checks: list[dict[str, Any]] = []
    root = Path(repo_root).expanduser().resolve()
    scene = SceneGraph(instance)

    def fail(error: TaskGenerationError) -> SceneValidationResult:
        return SceneValidationResult(
            instance.scene_instance_id, False, tuple(checks), error.to_dict()
        )

    try:
        mjcf_path = Path(instance.base_mjcf_path)
        metadata_path = Path(instance.scene_metadata_path)
        if not mjcf_path.is_absolute():
            mjcf_path = (root / mjcf_path).resolve()
        if not metadata_path.is_absolute():
            metadata_path = (root / metadata_path).resolve()
        if not mjcf_path.is_file() or not metadata_path.is_file():
            raise TaskGenerationError(
                FailureCode.EXTERNAL_ARTIFACT_MISSING,
                "Scene MJCF or metadata is unavailable",
                stage="scene_validator",
                details={"mjcf": str(mjcf_path), "metadata": str(metadata_path)},
            )
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise TaskGenerationError(
                FailureCode.SCENE_COMPILE_FAILED,
                f"Cannot parse scene metadata: {exc}",
                stage="scene_validator",
            ) from exc
        checks.append({"name": "finite_pose_and_artifacts", "passed": True})

        support = _geometric_support_and_overlap(scene)
        checks.append({"name": "support_and_overlap", "passed": True, **support})

        if semantic_task is not None:
            if registry is None:
                raise TaskGenerationError(
                    FailureCode.SCHEMA_VALIDATION_FAILED,
                    "Semantic validation requires an interaction registry",
                    stage="scene_validator",
                )
            compiled = compile_semantic_task(semantic_task, scene, registry)
            interaction_report = _interaction_checks(
                compiled,
                metadata,
                minimum_navigation_clearance_m=minimum_navigation_clearance_m,
                maximum_initial_route_turn_deg=maximum_initial_route_turn_deg,
                maximum_target_bearing_deg=maximum_target_bearing_deg,
            )
            checks.append(
                {
                    "name": "navigation_and_basic_ik_reachability",
                    "passed": True,
                    **interaction_report,
                }
            )

        try:
            import mujoco
            from scripts.g1_interactive_ik_planner_core import write_runtime_mjcf_with_object_poses

            with tempfile.TemporaryDirectory(prefix="g1_scene_validate_") as directory:
                runtime_mjcf = Path(directory) / "scene.xml"
                summary = write_runtime_mjcf_with_object_poses(
                    source_mjcf_path=mjcf_path,
                    output_mjcf_path=runtime_mjcf,
                    object_frames=scene.object_frames(),
                    ego_camera_profile=instance.provenance.get("ego_camera_profile"),
                )
                model = mujoco.MjModel.from_xml_path(str(runtime_mjcf))
                data = mujoco.MjData(model)
                if model.nq >= 7:
                    data.qpos[:3] = np.asarray(instance.robot_spawn.xyz)
                    data.qpos[3:7] = np.asarray(instance.robot_spawn.quaternion_wxyz)
                mujoco.mj_forward(model, data)
                room_profile = instance.provenance.get("room_randomization")
                if room_profile is not None:
                    import sys

                    room_root = Path(room_profile["assets_root"]).parent.resolve()
                    if str(room_root) not in sys.path:
                        sys.path.insert(0, str(room_root))
                    from production_room_randomization import validate_runtime_scene

                    room_check = validate_runtime_scene(model, data, str(room_profile["task_id"]))
                    checks.append(
                        {
                            "name": "room_runtime_support_visibility_grounding",
                            "passed": True,
                            **room_check,
                        }
                    )
                severe: list[dict[str, Any]] = []
                allowed_support_contacts = 0
                object_body_names = {
                    str(obj.body_name) for obj in instance.objects.values() if obj.body_name
                }
                for contact_index in range(data.ncon):
                    contact = data.contact[contact_index]
                    if float(contact.dist) >= -0.01:
                        continue
                    geom1, geom2 = int(contact.geom1), int(contact.geom2)
                    body1, body2 = int(model.geom_bodyid[geom1]), int(model.geom_bodyid[geom2])
                    geom_names = {
                        str(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom1) or ""),
                        str(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom2) or ""),
                    }
                    body_names = {
                        str(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body1) or "world"),
                        str(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body2) or "world"),
                    }
                    expected_foot_support = "floor" in geom_names and any(
                        "ankle" in name or "foot" in name for name in body_names
                    )
                    if expected_foot_support:
                        allowed_support_contacts += 1
                        continue
                    severe.append(
                        {
                            "distance_m": float(contact.dist),
                            "geoms": sorted(geom_names),
                            "bodies": sorted(body_names),
                        }
                    )
                if severe:
                    robot_object_contacts = [
                        item
                        for item in severe
                        if len(set(item["bodies"]) & object_body_names) == 1
                        and any(
                            name not in object_body_names and name != "world"
                            for name in item["bodies"]
                        )
                    ]
                    code = (
                        FailureCode.ROBOT_SPAWN_COLLISION
                        if robot_object_contacts
                        else FailureCode.INITIAL_COLLISION
                    )
                    raise TaskGenerationError(
                        code,
                        f"Scene has {len(severe)} non-support initial penetrations deeper than 10 mm",
                        stage="scene_validator",
                        details={
                            "contacts": severe,
                            "robot_object_contacts": robot_object_contacts,
                        },
                    )
                checks.append(
                    {
                        "name": "mjcf_compile_initial_collision",
                        "passed": True,
                        "contacts": int(data.ncon),
                        "allowed_foot_support_contacts": allowed_support_contacts,
                        "pose_application": summary,
                    }
                )
                if run_stability:
                    from scripts.g1_interactive_ik_planner_core import (
                        validate_object_pose_physical_stability,
                    )

                    reports = []
                    for obj in instance.objects.values():
                        if not obj.movable or obj.parent is not None or obj.body_name is None:
                            continue
                        report = validate_object_pose_physical_stability(
                            mjcf_path=runtime_mjcf,
                            object_frames=scene.object_frames(),
                            object_name=obj.name,
                            duration_s=0.25,
                        )
                        reports.append(report)
                        if report.get("available") and report.get("stable") is False:
                            raise TaskGenerationError(
                                FailureCode.SCENE_UNSTABLE,
                                f"Object {obj.name!r} failed isolated stability",
                                stage="scene_validator",
                                details=report,
                            )
                    checks.append(
                        {
                            "name": "isolated_object_stability",
                            "passed": True,
                            "objects": reports,
                            "formal_rollout_time_advanced": False,
                        }
                    )
        except TaskGenerationError:
            raise
        except Exception as exc:
            raise TaskGenerationError(
                FailureCode.SCENE_COMPILE_FAILED,
                f"MuJoCo scene validation failed: {exc}",
                stage="scene_validator",
            ) from exc

        return SceneValidationResult(instance.scene_instance_id, True, tuple(checks), None)
    except TaskGenerationError as exc:
        return fail(exc)
