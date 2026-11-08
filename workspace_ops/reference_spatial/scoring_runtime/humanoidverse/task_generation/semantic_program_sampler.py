"""Deterministic sampling of symbolically valid semantic task programs."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from .interaction_registry import InteractionRegistry
from .scene_graph import SceneGraph
from .schemas import (
    FailureCode,
    InteractionCall,
    InteractionSemantic,
    SemanticTask,
    TaskGenerationError,
    load_yaml_or_json,
)
from .task_compiler import compile_semantic_task

COMMAND_SAMPLER_SCHEMA = "g1_semantic_command_sampler_v1"


@dataclass(frozen=True)
class SemanticCommandSamplerConfig:
    sampler_id: str
    allowed_templates: tuple[str, ...]
    minimum_steps: int
    maximum_steps: int
    stop_probability: float
    template_weights: Mapping[str, float]
    source_path: str = ""

    @classmethod
    def from_dict(cls, value: Any, *, source_path: str = "") -> "SemanticCommandSamplerConfig":
        if not isinstance(value, dict):
            raise TaskGenerationError(
                FailureCode.SCHEMA_VALIDATION_FAILED,
                "Command sampler must be a mapping",
                stage="command_sampler",
            )
        required = {"schema", "id", "allowed_templates", "program_length"}
        optional = {"stop_probability", "template_weights"}
        missing = sorted(required - set(value))
        unknown = sorted(set(value) - required - optional)
        if missing or unknown:
            raise TaskGenerationError(
                FailureCode.SCHEMA_VALIDATION_FAILED,
                f"Command sampler keys invalid: missing={missing}, unknown={unknown}",
                stage="command_sampler",
            )
        if value["schema"] != COMMAND_SAMPLER_SCHEMA:
            raise TaskGenerationError(
                FailureCode.SCHEMA_MISMATCH,
                f"Expected {COMMAND_SAMPLER_SCHEMA}, got {value['schema']!r}",
                stage="command_sampler",
            )
        sampler_id = str(value["id"]).strip()
        raw_templates = value["allowed_templates"]
        if not sampler_id or not isinstance(raw_templates, list) or not raw_templates:
            raise TaskGenerationError(
                FailureCode.SCHEMA_VALIDATION_FAILED,
                "Command sampler id and allowed_templates are required",
                stage="command_sampler",
            )
        templates = tuple(str(item).strip() for item in raw_templates)
        if any(not item for item in templates) or len(set(templates)) != len(templates):
            raise TaskGenerationError(
                FailureCode.SCHEMA_VALIDATION_FAILED,
                "allowed_templates must be unique non-empty ids",
                stage="command_sampler",
            )
        length = value["program_length"]
        if not isinstance(length, dict) or set(length) != {"min", "max"}:
            raise TaskGenerationError(
                FailureCode.SCHEMA_VALIDATION_FAILED,
                "program_length must contain exactly min/max",
                stage="command_sampler",
            )
        try:
            minimum, maximum = int(length["min"]), int(length["max"])
            stop_probability = float(value.get("stop_probability", 0.0))
        except (TypeError, ValueError) as exc:
            raise TaskGenerationError(
                FailureCode.SCHEMA_VALIDATION_FAILED,
                "Command sampler numeric fields are invalid",
                stage="command_sampler",
            ) from exc
        if minimum < 1 or maximum < minimum or not 0.0 <= stop_probability <= 1.0:
            raise TaskGenerationError(
                FailureCode.SCHEMA_VALIDATION_FAILED,
                "Command sampler length/probability is out of range",
                stage="command_sampler",
            )
        raw_weights = value.get("template_weights", {})
        if not isinstance(raw_weights, dict) or any(
            str(key) not in templates for key in raw_weights
        ):
            raise TaskGenerationError(
                FailureCode.SCHEMA_VALIDATION_FAILED,
                "template_weights may only name allowed templates",
                stage="command_sampler",
            )
        weights: dict[str, float] = {}
        for key, item in raw_weights.items():
            weight = float(item)
            if weight <= 0.0:
                raise TaskGenerationError(
                    FailureCode.SCHEMA_VALIDATION_FAILED,
                    "template weights must be positive",
                    stage="command_sampler",
                )
            weights[str(key)] = weight
        return cls(sampler_id, templates, minimum, maximum, stop_probability, weights, source_path)

    @classmethod
    def from_path(cls, path: str | Path) -> "SemanticCommandSamplerConfig":
        resolved = Path(path).expanduser().resolve()
        return cls.from_dict(load_yaml_or_json(resolved), source_path=str(resolved))


@dataclass(frozen=True)
class SampledSemanticProgram:
    task: SemanticTask
    seed: int
    selected_templates: tuple[str, ...]
    rejected_candidate_counts: Mapping[str, int]

    def report(self) -> dict[str, Any]:
        return {
            "schema": "g1_sampled_semantic_program_report_v1",
            "seed": self.seed,
            "selected_templates": list(self.selected_templates),
            "rejected_candidate_counts": dict(sorted(self.rejected_candidate_counts.items())),
        }


def _ground_template(
    template_id: str, scene: SceneGraph, registry: InteractionRegistry
) -> list[InteractionCall]:
    template = registry.get_template(template_id)
    object_candidates = scene.objects_by_category(template.object_category)
    argument_names = sorted(name for name in template.argument_categories if name != "object")
    grounded: list[InteractionCall] = []

    def expand(arguments: dict[str, str], index: int) -> None:
        if index >= len(argument_names):
            grounded.append(InteractionCall(template.semantic, arguments))
            return
        argument = argument_names[index]
        for category in template.argument_categories[argument]:
            for obj in scene.objects_by_category(category):
                expand({**arguments, argument: obj.name}, index + 1)

    for obj in object_candidates:
        arguments = {"object": obj.name, "template": template_id, **dict(template.parameters)}
        expand(arguments, 0)
    return grounded


def sample_semantic_program(
    config: SemanticCommandSamplerConfig,
    scene: SceneGraph,
    registry: InteractionRegistry,
    *,
    seed: int,
) -> SampledSemanticProgram:
    """Sample only prefixes accepted by the real compiler and symbolic state."""

    rng = random.Random(int(seed))
    calls_by_template = {
        template_id: _ground_template(template_id, scene, registry)
        for template_id in config.allowed_templates
    }
    steps: list[InteractionCall] = []
    selected_templates: list[str] = []
    rejected: dict[str, int] = {}
    for step_index in range(config.maximum_steps):
        candidates: list[tuple[str, InteractionCall, float]] = []
        for template_id, calls in calls_by_template.items():
            for call in calls:
                if call in steps:
                    continue
                trial = SemanticTask(
                    scene_instance=scene.instance.source_path or scene.instance.scene_instance_id,
                    steps=tuple([*steps, call]),
                    task_id=f"{config.sampler_id}_trial",
                )
                try:
                    compiled = compile_semantic_task(trial, scene, registry)
                except TaskGenerationError as exc:
                    rejected[exc.code.value] = rejected.get(exc.code.value, 0) + 1
                    continue
                primary = call.arguments.get("object")
                if (
                    call.semantic is InteractionSemantic.GRASP
                    and compiled.final_symbolic_state.object_container.get(primary) is not None
                ):
                    rejected[FailureCode.SYMBOLIC_PRECONDITION_FAILED.value] = (
                        rejected.get(FailureCode.SYMBOLIC_PRECONDITION_FAILED.value, 0) + 1
                    )
                    continue
                candidates.append(
                    (template_id, call, config.template_weights.get(template_id, 1.0))
                )
        if not candidates:
            if len(steps) < config.minimum_steps:
                raise TaskGenerationError(
                    FailureCode.SYMBOLIC_PRECONDITION_FAILED,
                    f"No valid semantic command reaches minimum length {config.minimum_steps}",
                    stage="command_sampler",
                    details={
                        "selected_templates": selected_templates,
                        "rejected_candidate_counts": rejected,
                    },
                )
            break
        template_id, call, _ = rng.choices(
            candidates, weights=[item[2] for item in candidates], k=1
        )[0]
        steps.append(call)
        selected_templates.append(template_id)
        if (
            len(steps) >= config.minimum_steps
            and step_index + 1 < config.maximum_steps
            and rng.random() < config.stop_probability
        ):
            break
    task = SemanticTask(
        scene_instance=scene.instance.source_path or scene.instance.scene_instance_id,
        steps=tuple(steps),
        task_id=f"{config.sampler_id}_{int(seed):016x}",
        source_path=config.source_path,
    )
    compile_semantic_task(task, scene, registry)
    return SampledSemanticProgram(task, int(seed), tuple(selected_templates), rejected)
