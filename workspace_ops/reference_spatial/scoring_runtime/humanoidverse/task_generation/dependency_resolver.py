"""Deterministic, bounded backward chaining for versioned G1 task goals."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

from .interaction_registry import InteractionRegistry
from .scene_graph import SceneGraph
from .schemas import (
    FailureCode,
    InteractionCall,
    InteractionTemplate,
    Predicate,
    SemanticTask,
    TaskGenerationError,
    TaskGoal,
)
from .symbolic_state import SymbolicState


@dataclass(frozen=True)
class ResolvedGoalProgram:
    goal: TaskGoal
    program: SemanticTask
    initial_state: SymbolicState
    final_state: SymbolicState


def symbolic_state_from_scene(scene: SceneGraph) -> SymbolicState:
    state = SymbolicState()
    for obj in scene.instance.objects.values():
        if obj.support is not None:
            state.object_support[obj.name] = obj.support
        if obj.initial_state in {"open", "closed"}:
            state.articulation_state[obj.name] = obj.initial_state
    return state


def _unify_effect(effect: Predicate, goal: Predicate) -> dict[str, str] | None:
    if effect.predicate != goal.predicate or set(effect.arguments) != set(goal.arguments):
        return None
    arguments: dict[str, str] = {}
    for key, value in effect.arguments.items():
        desired = goal.arguments[key]
        if value.startswith("$"):
            variable = value[1:]
            previous = arguments.get(variable)
            if previous is not None and previous != desired:
                return None
            arguments[variable] = desired
        elif value != desired:
            return None
    return arguments


def _template_call(
    template: InteractionTemplate,
    goal: Predicate,
    scene: SceneGraph,
) -> InteractionCall | None:
    for effect in template.effects:
        values = _unify_effect(effect, goal)
        if values is None:
            continue
        values.update({str(key): str(value) for key, value in template.parameters.items()})
        object_name = values.get("object")
        if object_name is None:
            continue
        try:
            if scene.get_object(object_name).category != template.object_category:
                continue
            category_match = all(
                argument in values and scene.get_object(values[argument]).category in categories
                for argument, categories in template.argument_categories.items()
            )
        except TaskGenerationError:
            continue
        if category_match:
            return InteractionCall(template.semantic, values)
    return None


def _mechanism_call(goal: Predicate, scene: SceneGraph) -> InteractionCall | None:
    if goal.predicate not in {"open", "closed"}:
        return None
    affected = goal.arguments.get("object")
    transitions = scene.instance.mechanism_dependencies.get(str(affected), {})
    if not isinstance(transitions, Mapping):
        return None
    record = transitions.get(goal.predicate)
    if not isinstance(record, Mapping):
        return None
    required = record.get("requires_interaction")
    if not isinstance(required, Mapping):
        return None
    return InteractionCall.from_dict(
        dict(required), f"mechanism_dependencies.{affected}.{goal.predicate}"
    )


def resolve_task_goal(
    goal: TaskGoal,
    scene: SceneGraph,
    registry: InteractionRegistry,
    *,
    initial_state: SymbolicState | None = None,
    max_depth: int = 32,
) -> ResolvedGoalProgram:
    """Resolve goals to a semantic program without generating motion.

    Draft templates may participate in symbolic planning.  Motion compilation
    still requires READY templates and therefore fails closed at the registry.
    """

    starting = (
        initial_state.copy() if initial_state is not None else symbolic_state_from_scene(scene)
    )
    state = starting.copy()
    plan: list[InteractionCall] = []
    stack: list[tuple[str, tuple[tuple[str, str], ...]]] = []

    def key(predicate: Predicate) -> tuple[str, tuple[tuple[str, str], ...]]:
        return predicate.predicate, tuple(sorted(predicate.arguments.items()))

    def resolve(predicate: Predicate, depth: int) -> None:
        if state.satisfies(predicate):
            return
        marker = key(predicate)
        if marker in stack or depth > max_depth:
            raise TaskGenerationError(
                FailureCode.DEPENDENCY_CYCLE,
                f"Dependency cycle while resolving {predicate.to_dict()}",
                stage="dependency_resolver",
                details={"stack": [list(item) for item in stack]},
            )
        stack.append(marker)
        mechanism = _mechanism_call(predicate, scene)
        if mechanism is not None:
            candidates = [
                item for item in registry.templates.values() if item.semantic is mechanism.semantic
            ]
            # Mechanism operations are fully grounded by scene metadata. Their
            # own symbolic preconditions are obtained from the matching draft
            # or ready template, but readiness is deliberately not required.
            matching = [
                item
                for item in candidates
                if item.object_category == scene.get_object(mechanism.arguments["object"]).category
                and all(
                    mechanism.arguments.get(name) == value
                    for name, value in item.parameters.items()
                )
            ]
            if len(matching) != 1:
                raise TaskGenerationError(
                    FailureCode.DEPENDENCY_AMBIGUOUS,
                    f"Mechanism interaction {mechanism.semantic.value} matches {[item.template_id for item in matching]}",
                    stage="dependency_resolver",
                )
            template = matching[0]
            for precondition in template.preconditions:
                resolve(precondition.bind(mechanism.arguments), depth + 1)
            plan.append(mechanism)
            state.apply_all(tuple(effect.bind(mechanism.arguments) for effect in template.effects))
            state.apply_all(scene.mechanism_effects_for_call(mechanism))
            if not state.satisfies(predicate):
                raise TaskGenerationError(
                    FailureCode.SYMBOLIC_PRECONDITION_FAILED,
                    f"Mechanism interaction did not produce {predicate.to_dict()}",
                    stage="dependency_resolver",
                )
            stack.pop()
            return

        producers: list[tuple[InteractionTemplate, InteractionCall]] = []
        for template in registry.templates.values():
            call = _template_call(template, predicate, scene)
            if call is not None:
                producers.append((template, call))
        if not producers:
            raise TaskGenerationError(
                FailureCode.TEMPLATE_NOT_FOUND,
                f"No interaction achieves {predicate.to_dict()}",
                stage="dependency_resolver",
            )
        if len(producers) != 1:
            raise TaskGenerationError(
                FailureCode.DEPENDENCY_AMBIGUOUS,
                f"Goal {predicate.to_dict()} has producers {[item.template_id for item, _ in producers]}",
                stage="dependency_resolver",
            )
        template, call = producers[0]
        bound_preconditions = tuple(item.bind(call.arguments) for item in template.preconditions)
        for precondition in bound_preconditions:
            resolve(precondition, depth + 1)
        state.require_all(bound_preconditions)
        plan.append(call)
        state.apply_all(tuple(item.bind(call.arguments) for item in template.effects))
        stack.pop()

    for desired in goal.goals:
        resolve(desired, 0)
    program = SemanticTask(
        scene_instance=goal.scene_instance,
        steps=tuple(plan),
        task_id=f"resolved_{goal.goal_id}",
        source_path=goal.source_path,
    )
    return ResolvedGoalProgram(goal, program, starting, state.copy())
