"""Compile one semantic interaction into backend-neutral motion authoring IR."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

from .interaction_registry import InteractionRegistry
from .scene_graph import SceneGraph
from .schemas import (
    InteractionCall,
    PhaseType,
    Pose,
    Predicate,
    TaskGenerationError,
)
from .symbolic_state import SymbolicState


@dataclass(frozen=True)
class TerminalReference:
    root_pose: Pose
    hands: Mapping[str, str]


@dataclass(frozen=True)
class CompiledNavigation:
    target_root_pose: Pose
    target_object: str
    required_via_points_xy_m: tuple[tuple[float, float], ...] = ()
    nominal_speed_m_s: float = 0.40
    terminal_xy_tolerance_m: float = 0.05
    allow_goal_inside_target_obstacle: bool = False
    planning_obstacle_exclusions: tuple[str, ...] = ()
    carried_objects: tuple[tuple[str, str], ...] = ()
    upper_body_reference: Mapping[str, Any] | None = None
    departure_retreat_m: float = 0.0
    preserve_carried_upper_body: bool = False
    terminal_hold_s: float = 0.0


@dataclass(frozen=True)
class CompiledTarget:
    keypoint: str
    object_name: str
    object_category: str
    binding_id: str
    relative_position: tuple[float, float, float]
    relative_quaternion_wxyz: tuple[float, float, float, float]
    orientation_enabled: bool
    binding_frame_kind: str = "interaction_object_rigid_frame_v1"


@dataclass(frozen=True)
class CompiledPhase:
    name: str
    phase_type: PhaseType
    duration_s: float
    hands: Mapping[str, str]
    targets: Mapping[str, CompiledTarget]
    runtime_compensation: bool
    runtime_compensation_keypoints: tuple[str, ...]
    replan_attempts: int
    joint_posture_prior: Mapping[str, Any] | None = None
    phase_start_posture_holds: tuple[str, ...] = ()
    default_pose_recovery_mode: str | None = None
    body_heading_reference: str | None = None


@dataclass(frozen=True)
class CompiledInteractionSegment:
    segment_type: str
    name: str
    navigation: CompiledNavigation | None = None
    phases: tuple[CompiledPhase, ...] = ()
    handoff_duration_s: float = 1.0


@dataclass(frozen=True)
class CompiledInteraction:
    call: InteractionCall
    template_id: str
    template_hash: str
    navigation: CompiledNavigation | None
    phases: tuple[CompiledPhase, ...]
    segments: tuple[CompiledInteractionSegment, ...]
    preconditions: tuple[Predicate, ...]
    effects: tuple[Predicate, ...]
    success: Mapping[str, Any]
    terminal_reference: TerminalReference


def _angle_error(a: float, b: float) -> float:
    return abs(math.atan2(math.sin(a - b), math.cos(a - b)))


def _needs_navigation(
    current: Pose,
    target: Pose,
    *,
    xy_tolerance_m: float,
    yaw_tolerance_deg: float,
) -> bool:
    distance = math.hypot(current.xyz[0] - target.xyz[0], current.xyz[1] - target.xyz[1])
    return distance > xy_tolerance_m or _angle_error(
        current.yaw_rad, target.yaw_rad
    ) > math.radians(yaw_tolerance_deg)


def compile_interaction(
    interaction_call: InteractionCall,
    scene: SceneGraph,
    symbolic_state: SymbolicState,
    current_terminal_reference: TerminalReference,
    *,
    registry: InteractionRegistry,
) -> CompiledInteraction:
    """Expand semantics to optional SONIC + spatial/hand authoring phases.

    This function creates no MotionLib and never reads or writes physics state.
    It mutates only the supplied symbolic state after every precondition and
    template/binding check succeeds.
    """

    template = registry.resolve(interaction_call, scene)
    arguments = dict(interaction_call.arguments)
    preconditions = tuple(item.bind(arguments) for item in template.preconditions)
    effects = tuple(item.bind(arguments) for item in template.effects)
    symbolic_state.require_all(preconditions)

    navigation: CompiledNavigation | None = None
    terminal_root = current_terminal_reference.root_pose
    compiled_phases: list[CompiledPhase] = []
    compiled_segments: list[CompiledInteractionSegment] = []
    hand_modes = {
        "left": str(current_terminal_reference.hands.get("left", "open")),
        "right": str(current_terminal_reference.hands.get("right", "open")),
    }
    sonic_upper_body_active = False
    for source_segment in template.sequence:
        if source_segment.segment_type == "sonic":
            source_navigation = source_segment.navigation
            assert source_navigation is not None
            if source_navigation.preserve_carried_upper_body and (
                source_segment.upper_body_reference is not None
                or not any(symbolic_state.holding.values())
            ):
                raise ValueError(
                    "Preserving carry posture requires a held payload and no conflicting authored posture"
                )
            object_argument = source_navigation.object_argument
            if object_argument not in arguments:
                from .schemas import FailureCode

                raise TaskGenerationError(
                    FailureCode.SCHEMA_VALIDATION_FAILED,
                    f"Template {template.template_id!r} requires navigation argument {object_argument!r}",
                    stage="interaction_compiler",
                )
            target_object = arguments[object_argument]
            target_root = scene.interaction_root_pose(
                target_object,
                source_navigation.root_object_relative_xyz,
                source_navigation.yaw_mode,
                preserve_root_z=terminal_root.xyz[2],
                yaw_offset_deg=source_navigation.yaw_offset_deg,
            )
            compiled_navigation: CompiledNavigation | None = None
            needs_root_motion = source_navigation.required and _needs_navigation(
                terminal_root,
                target_root,
                xy_tolerance_m=source_navigation.terminal_xy_tolerance_m,
                yaw_tolerance_deg=source_navigation.terminal_yaw_tolerance_deg,
            )
            # A segment-local upper-body posture is itself authored SONIC
            # reference content.  Keep a stationary SONIC segment when its root
            # stance already matches; otherwise navigation deduplication would
            # silently discard the requested door-push posture.
            clears_previous_upper_body_reference = bool(
                sonic_upper_body_active and source_segment.upper_body_reference is None
            )
            if (
                needs_root_motion
                or source_segment.upper_body_reference is not None
                or clears_previous_upper_body_reference
            ):
                compiled_navigation = CompiledNavigation(
                    target_root_pose=target_root,
                    target_object=target_object,
                    required_via_points_xy_m=tuple(
                        (
                            target_root.xyz[0]
                            + math.cos(target_root.yaw_rad) * x
                            - math.sin(target_root.yaw_rad) * y,
                            target_root.xyz[1]
                            + math.sin(target_root.yaw_rad) * x
                            + math.cos(target_root.yaw_rad) * y,
                        )
                        for x, y in source_navigation.required_via_points_goal_heading_xy_m
                    ),
                    terminal_xy_tolerance_m=source_navigation.terminal_xy_tolerance_m,
                    # Every semantic interaction navigates to the atomic
                    # skill's exact authored stance.  The shared connector may
                    # enter the conservative 2-D envelope at the final
                    # approach, but it must never move that stance or encode a
                    # scene-specific standoff in the atomic skill.
                    allow_goal_inside_target_obstacle=True,
                    planning_obstacle_exclusions=source_navigation.planning_obstacle_exclusions,
                    carried_objects=tuple(
                        sorted(
                            (str(hand), str(object_name))
                            for hand, object_name in symbolic_state.holding.items()
                            if object_name is not None
                        )
                    ),
                    upper_body_reference=(
                        None
                        if source_segment.upper_body_reference is None
                        else source_segment.upper_body_reference.to_dict()
                    ),
                    departure_retreat_m=source_navigation.departure_retreat_m,
                    preserve_carried_upper_body=source_navigation.preserve_carried_upper_body,
                    terminal_hold_s=source_navigation.terminal_hold_s,
                )
            if navigation is None and compiled_navigation is not None:
                navigation = compiled_navigation
            if compiled_navigation is not None:
                compiled_segments.append(
                    CompiledInteractionSegment(
                        segment_type="sonic",
                        name=source_segment.name,
                        navigation=compiled_navigation,
                        handoff_duration_s=source_segment.handoff_duration_s,
                    )
                )
            sonic_upper_body_active = source_segment.upper_body_reference is not None
            terminal_root = target_root
            continue

        segment_phases: list[CompiledPhase] = []
        for phase in source_segment.phases:
            phase_hands = dict(hand_modes)
            for side, mode in phase.hands.items():
                if mode != "hold":
                    phase_hands[side] = mode
            targets: dict[str, CompiledTarget] = {}
            for keypoint, target in phase.targets.items():
                object_name = arguments[target.object_argument]
                binding = registry.get_binding(target.binding.binding_id)
                base = tuple(float(value) for value in binding["relative_position"])
                relative_position = tuple(
                    base[index] + target.extra_offset_object_m[index] for index in range(3)
                )
                targets[keypoint] = CompiledTarget(
                    keypoint=keypoint,
                    object_name=object_name,
                    object_category=target.binding.category,
                    binding_id=target.binding.binding_id,
                    relative_position=relative_position,  # type: ignore[arg-type]
                    relative_quaternion_wxyz=tuple(
                        float(value) for value in binding["relative_quaternion_wxyz"]
                    ),  # type: ignore[arg-type]
                    orientation_enabled=bool(binding.get("orientation_enabled", True)),
                    binding_frame_kind=str(
                        binding.get(
                            "binding_frame_kind",
                            "interaction_object_rigid_frame_v1",
                        )
                    ),
                )
            carry_holds = {
                f"{side}_hand"
                for side, held in symbolic_state.holding.items()
                if held is not None
                and held != arguments.get("object")
                and f"{side}_hand" not in targets
                and phase.hands.get(side, "hold") == "hold"
            }
            compiled_phase = CompiledPhase(
                name=phase.name,
                phase_type=phase.phase_type,
                duration_s=phase.duration_s,
                hands=phase_hands,
                targets=targets,
                runtime_compensation=phase.runtime_compensation,
                runtime_compensation_keypoints=(phase.runtime_compensation_keypoints),
                replan_attempts=phase.replan_attempts,
                joint_posture_prior=(
                    dict(phase.joint_posture_prior)
                    if phase.joint_posture_prior is not None
                    else None
                ),
                # An unrelated manipulation must not reset the arm that is
                # carrying a previously grasped object (e.g. left-hand door
                # opening while the right hand carries a bottle). Reuse the
                # shared reference-only arm hold, never a physical constraint.
                phase_start_posture_holds=tuple(
                    sorted(set(phase.phase_start_posture_holds) | carry_holds)
                ),
                # Default recovery remains an absolute runtime intent even
                # while the other arm carries an object.  The held arm owns
                # its phase-entry joints; every non-held joint recovers to the
                # shared default.  Dropping this mode would leave only the
                # authoring-preview-relative posture delta, which is not valid
                # at a different just-in-time rollout phase entry.
                default_pose_recovery_mode=phase.default_pose_recovery_mode,
                body_heading_reference=phase.body_heading_reference,
            )
            segment_phases.append(compiled_phase)
            compiled_phases.append(compiled_phase)
            hand_modes = phase_hands
        compiled_segments.append(
            CompiledInteractionSegment(
                segment_type="ik",
                name=source_segment.name,
                phases=tuple(segment_phases),
                handoff_duration_s=source_segment.handoff_duration_s,
            )
        )

    symbolic_state.apply_all(effects)
    return CompiledInteraction(
        call=interaction_call,
        template_id=template.template_id,
        template_hash=registry.template_hash(template.template_id),
        navigation=navigation,
        phases=tuple(compiled_phases),
        segments=tuple(compiled_segments),
        preconditions=preconditions,
        effects=effects,
        success=dict(template.success),
        terminal_reference=TerminalReference(terminal_root, hand_modes),
    )
