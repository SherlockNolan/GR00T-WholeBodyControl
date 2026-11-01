"""Compile an explicit semantic program into an ordered SONIC/IK intent IR."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from .interaction_compiler import (
    CompiledInteraction,
    CompiledNavigation,
    CompiledPhase,
    TerminalReference,
    compile_interaction,
)
from .interaction_registry import InteractionRegistry
from .scene_graph import SceneGraph
from .schemas import Pose, SemanticTask
from .symbolic_state import SymbolicState


@dataclass(frozen=True)
class CompiledSegment:
    segment_id: str
    segment_type: str
    name: str
    navigation: CompiledNavigation | None = None
    phases: tuple[CompiledPhase, ...] = ()
    interaction_ids: tuple[str, ...] = ()
    interaction_start: TerminalReference | None = None
    handoff_duration_s: float = 1.0


@dataclass(frozen=True)
class CompiledTask:
    task: SemanticTask
    scene: SceneGraph
    segments: tuple[CompiledSegment, ...]
    interactions: tuple[CompiledInteraction, ...]
    final_symbolic_state: SymbolicState
    terminal_reference: TerminalReference


def compile_semantic_task(
    task: SemanticTask,
    scene: SceneGraph,
    registry: InteractionRegistry,
    *,
    initial_symbolic_state: SymbolicState | None = None,
) -> CompiledTask:
    """Compile an explicit program; automatic goal resolution is a later layer."""

    if initial_symbolic_state is not None:
        state = initial_symbolic_state.copy()
    else:
        state = SymbolicState()
        for obj in scene.instance.objects.values():
            if obj.support is not None:
                state.object_support[obj.name] = obj.support
            if obj.initial_state in {"open", "closed"}:
                state.articulation_state[obj.name] = obj.initial_state
    terminal = TerminalReference(
        scene.instance.robot_spawn,
        {"left": "open", "right": "open"},
    )
    interactions: list[CompiledInteraction] = []
    segments: list[CompiledSegment] = []
    pending_phases: list[CompiledPhase] = []
    pending_interactions: list[str] = []
    pending_start: TerminalReference | None = None
    pending_handoff_duration_s = 1.0
    sonic_count = 0
    ik_count = 0

    def flush_ik() -> None:
        nonlocal ik_count, pending_phases, pending_interactions, pending_start, pending_handoff_duration_s
        if not pending_phases:
            return
        ik_count += 1
        segments.append(
            CompiledSegment(
                segment_id=f"ik_{ik_count:03d}",
                segment_type="ik",
                name=f"Programmatic IK segment {ik_count}",
                phases=tuple(pending_phases),
                interaction_ids=tuple(pending_interactions),
                interaction_start=pending_start,
                handoff_duration_s=pending_handoff_duration_s,
            )
        )
        pending_phases = []
        pending_interactions = []
        pending_start = None
        pending_handoff_duration_s = 1.0

    for call in task.steps:
        interaction_start = terminal
        compiled = compile_interaction(
            call,
            scene,
            state,
            terminal,
            registry=registry,
        )
        interactions.append(compiled)
        state.apply_all(scene.mechanism_effects_for_call(call))
        cursor = interaction_start
        for motion_segment in compiled.segments:
            if motion_segment.segment_type == "sonic":
                flush_ik()
                assert motion_segment.navigation is not None
                sonic_count += 1
                segments.append(
                    CompiledSegment(
                        segment_id=f"sonic_{sonic_count:03d}",
                        segment_type="sonic",
                        name=motion_segment.name,
                        navigation=motion_segment.navigation,
                        interaction_ids=(compiled.template_id,),
                        handoff_duration_s=motion_segment.handoff_duration_s,
                    )
                )
                cursor = TerminalReference(
                    motion_segment.navigation.target_root_pose, cursor.hands
                )
                continue
            if not segments and not pending_phases:
                # The existing ABI always starts with SONIC. If an already
                # satisfied stance caused the authored first SONIC to dedupe,
                # preserve the ABI with a stationary reference intent.
                sonic_count += 1
                stationary = CompiledNavigation(
                    target_root_pose=cursor.root_pose,
                    target_object=call.arguments.get("object", ""),
                )
                segments.append(
                    CompiledSegment(
                        segment_id=f"sonic_{sonic_count:03d}",
                        segment_type="sonic",
                        name="Programmatic initial stationary SONIC segment",
                        navigation=stationary,
                        interaction_ids=(compiled.template_id,),
                    )
                )
            if pending_start is None:
                pending_start = cursor
                pending_handoff_duration_s = motion_segment.handoff_duration_s
            pending_phases.extend(motion_segment.phases)
            pending_interactions.append(compiled.template_id)
            if motion_segment.phases:
                cursor = TerminalReference(
                    cursor.root_pose, motion_segment.phases[-1].hands
                )
            # One authored IK timeline position remains one backend IK segment.
            # This preserves explicit SONIC/IK ordering and gives every boundary
            # its own declared smooth handoff instead of coalescing adjacent
            # authored blocks.
            flush_ik()
        terminal = compiled.terminal_reference

    flush_ik()
    if not segments or segments[0].segment_type != "sonic":
        raise AssertionError("Compiler invariant violated: first segment is not SONIC")
    return CompiledTask(
        task=task,
        scene=scene,
        segments=tuple(segments),
        interactions=tuple(interactions),
        final_symbolic_state=state,
        terminal_reference=terminal,
    )


def compiled_task_summary(compiled: CompiledTask) -> dict[str, Any]:
    return {
        "task_id": compiled.task.task_id,
        "scene_instance_id": compiled.scene.instance.scene_instance_id,
        "semantic_steps": len(compiled.task.steps),
        "segments": len(compiled.segments),
        "sonic_segments": sum(item.segment_type == "sonic" for item in compiled.segments),
        "ik_segments": sum(item.segment_type == "ik" for item in compiled.segments),
        "ik_phases": sum(len(item.phases) for item in compiled.segments),
        "interaction_templates": [item.template_id for item in compiled.interactions],
    }
