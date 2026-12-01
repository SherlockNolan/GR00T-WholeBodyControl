"""Reusable semantic interaction templates backed by global keypoint bindings."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Iterable

from .scene_graph import SceneGraph
from .schemas import (
    FailureCode,
    InteractionCall,
    InteractionTemplate,
    InteractionTemplateStatus,
    TaskGenerationError,
)

DEFAULT_BINDING_LIBRARY = Path(
    "data/g1_interactive_ik_projects/shared/global_object_keypoint_bindings_g1.json"
)
DEFAULT_INTERACTION_DIRECTORY = Path("data/g1_task_generation/interactions")
SUPPORTED_BINDING_FRAME_KINDS = {
    "",
    "object_rigid_frame",
    "interaction_object_rigid_frame_v1",
    "asset_base_rigid_frame_v1",
}


class InteractionRegistry:
    def __init__(
        self,
        templates: Iterable[InteractionTemplate],
        *,
        bindings: dict[str, dict],
        binding_library_path: str,
    ) -> None:
        template_list = list(templates)
        self.templates = {template.template_id: template for template in template_list}
        if len(self.templates) != len(template_list):
            raise TaskGenerationError(
                FailureCode.SCHEMA_VALIDATION_FAILED,
                "Duplicate interaction template id",
                stage="interaction_registry",
            )
        self.bindings = dict(bindings)
        self.binding_library_path = binding_library_path

    @classmethod
    def from_paths(
        cls,
        interaction_directory: str | Path = DEFAULT_INTERACTION_DIRECTORY,
        binding_library_path: str | Path = DEFAULT_BINDING_LIBRARY,
    ) -> "InteractionRegistry":
        directory = Path(interaction_directory).expanduser().resolve()
        paths = sorted([*directory.glob("*.yaml"), *directory.glob("*.yml")])
        if not paths:
            raise TaskGenerationError(
                FailureCode.TEMPLATE_NOT_FOUND,
                f"No interaction templates found in {directory}",
                stage="interaction_registry",
            )
        templates = [InteractionTemplate.from_path(path) for path in paths]
        binding_path = Path(binding_library_path).expanduser().resolve()
        try:
            payload = json.loads(binding_path.read_text(encoding="utf-8"))
        except OSError as exc:
            raise TaskGenerationError(
                FailureCode.EXTERNAL_ARTIFACT_MISSING,
                f"Cannot read binding library {binding_path}: {exc}",
                stage="interaction_registry",
            ) from exc
        if payload.get("schema") != "g1_global_object_keypoint_bindings_v1" or not isinstance(
            payload.get("records"), list
        ):
            raise TaskGenerationError(
                FailureCode.SCHEMA_MISMATCH,
                f"Invalid global binding library {binding_path}",
                stage="interaction_registry",
            )
        bindings: dict[str, dict] = {}
        for record in payload["records"]:
            binding_id = str(record.get("binding_id", "")).strip()
            if not binding_id or binding_id in bindings:
                raise TaskGenerationError(
                    FailureCode.SCHEMA_VALIDATION_FAILED,
                    f"Invalid or duplicate binding id {binding_id!r}",
                    stage="interaction_registry",
                )
            position = record.get("relative_position")
            quaternion = record.get("relative_quaternion_wxyz")
            if (
                not isinstance(position, list)
                or len(position) != 3
                or not isinstance(quaternion, list)
                or len(quaternion) != 4
            ):
                raise TaskGenerationError(
                    FailureCode.SCHEMA_VALIDATION_FAILED,
                    f"Binding {binding_id!r} has invalid geometry",
                    stage="interaction_registry",
                )
            try:
                position_values = [float(value) for value in position]
                quaternion_values = [float(value) for value in quaternion]
            except (TypeError, ValueError) as exc:
                raise TaskGenerationError(
                    FailureCode.SCHEMA_VALIDATION_FAILED,
                    f"Binding {binding_id!r} has non-numeric geometry",
                    stage="interaction_registry",
                ) from exc
            quaternion_norm = math.sqrt(sum(value * value for value in quaternion_values))
            if (
                any(not math.isfinite(value) for value in (*position_values, *quaternion_values))
                or abs(quaternion_norm - 1.0) > 1.0e-5
            ):
                raise TaskGenerationError(
                    FailureCode.SCHEMA_VALIDATION_FAILED,
                    f"Binding {binding_id!r} geometry is non-finite or quaternion is not normalized",
                    stage="interaction_registry",
                    details={"quaternion_norm": quaternion_norm},
                )
            frame_kind = str(record.get("binding_frame_kind", ""))
            if frame_kind not in SUPPORTED_BINDING_FRAME_KINDS:
                raise TaskGenerationError(
                    FailureCode.SCHEMA_VALIDATION_FAILED,
                    f"Binding {binding_id!r} has unsupported frame kind {frame_kind!r}",
                    stage="interaction_registry",
                )
            bindings[binding_id] = dict(record)
        registry = cls(templates, bindings=bindings, binding_library_path=str(binding_path))
        registry.validate_ready_templates()
        return registry

    def validate_ready_templates(self) -> None:
        for template in self.templates.values():
            if template.status is not InteractionTemplateStatus.READY:
                continue
            for phase in template.phases:
                for keypoint, target in phase.targets.items():
                    binding = self.get_binding(target.binding.binding_id)
                    if str(binding.get("object_category")) != target.binding.category:
                        raise TaskGenerationError(
                            FailureCode.BINDING_MISMATCH,
                            f"Template {template.template_id!r} binding category mismatch",
                            stage="interaction_registry",
                        )
                    if (
                        str(binding.get("keypoint")) != target.binding.keypoint
                        or keypoint != target.binding.keypoint
                    ):
                        raise TaskGenerationError(
                            FailureCode.BINDING_MISMATCH,
                            f"Template {template.template_id!r} binding keypoint mismatch",
                            stage="interaction_registry",
                        )

    def get_binding(self, binding_id: str) -> dict:
        try:
            return dict(self.bindings[str(binding_id)])
        except KeyError as exc:
            raise TaskGenerationError(
                FailureCode.BINDING_NOT_FOUND,
                f"Unknown global binding {binding_id!r}",
                stage="interaction_registry",
                details={"binding_id": str(binding_id)},
            ) from exc

    def get_template(self, template_id: str, *, require_ready: bool = True) -> InteractionTemplate:
        try:
            template = self.templates[str(template_id)]
        except KeyError as exc:
            raise TaskGenerationError(
                FailureCode.TEMPLATE_NOT_FOUND,
                f"Unknown interaction template {template_id!r}",
                stage="interaction_registry",
            ) from exc
        if require_ready and template.status is not InteractionTemplateStatus.READY:
            raise TaskGenerationError(
                FailureCode.TEMPLATE_NOT_READY,
                f"Interaction template {template_id!r} still needs human authoring",
                stage="interaction_registry",
                details={
                    "template_id": template_id,
                    "required_authoring": list(template.required_authoring),
                },
            )
        return template

    def resolve(self, call: InteractionCall, scene: SceneGraph) -> InteractionTemplate:
        if "template" in call.arguments:
            template = self.get_template(call.arguments["template"])
            if template.semantic is not call.semantic:
                raise TaskGenerationError(
                    FailureCode.BINDING_MISMATCH,
                    f"Explicit template semantic {template.semantic.value!r} does not match call {call.semantic.value!r}",
                    stage="interaction_registry",
                )
            return self._validate_application(template, call, scene)
        object_name = call.arguments.get("object")
        if object_name is None:
            raise TaskGenerationError(
                FailureCode.SCHEMA_VALIDATION_FAILED,
                f"Interaction {call.semantic.value!r} requires object",
                stage="interaction_registry",
            )
        category = scene.get_object(object_name).category
        candidates = [
            template
            for template in self.templates.values()
            if template.semantic is call.semantic
            and template.object_category == category
            and all(call.arguments.get(key) == value for key, value in template.parameters.items())
            and all(
                argument in call.arguments
                and scene.get_object(call.arguments[argument]).category in categories
                for argument, categories in template.argument_categories.items()
            )
        ]
        ready = [item for item in candidates if item.status is InteractionTemplateStatus.READY]
        if len(ready) == 1:
            return self._validate_application(ready[0], call, scene)
        if len(ready) > 1:
            raise TaskGenerationError(
                FailureCode.DEPENDENCY_AMBIGUOUS,
                f"Interaction {call.semantic.value!r} on {object_name!r} matches {[item.template_id for item in ready]}; specify template",
                stage="interaction_registry",
            )
        if candidates:
            template = sorted(candidates, key=lambda item: item.template_id)[0]
            raise TaskGenerationError(
                FailureCode.TEMPLATE_NOT_READY,
                f"Interaction {call.semantic.value!r} on category {category!r} needs human authoring",
                stage="interaction_registry",
                details={
                    "template_id": template.template_id,
                    "required_authoring": list(template.required_authoring),
                },
            )
        raise TaskGenerationError(
            FailureCode.TEMPLATE_NOT_FOUND,
            f"No template for semantic={call.semantic.value!r}, category={category!r}",
            stage="interaction_registry",
            details={"semantic": call.semantic.value, "category": category},
        )

    def _validate_application(
        self, template: InteractionTemplate, call: InteractionCall, scene: SceneGraph
    ) -> InteractionTemplate:
        object_name = call.arguments.get("object")
        if object_name is None:
            return template
        obj = scene.get_object(object_name)
        for argument, categories in template.argument_categories.items():
            candidate_name = call.arguments.get(argument)
            if candidate_name is None:
                raise TaskGenerationError(
                    FailureCode.SCHEMA_VALIDATION_FAILED,
                    f"Template {template.template_id!r} requires call argument {argument!r}",
                    stage="interaction_registry",
                )
            candidate_category = scene.get_object(candidate_name).category
            if candidate_category not in categories:
                raise TaskGenerationError(
                    FailureCode.BINDING_MISMATCH,
                    f"Argument {argument!r} object {candidate_name!r} category {candidate_category!r} is not allowed by template {template.template_id!r}",
                    stage="interaction_registry",
                    details={
                        "argument": argument,
                        "category": candidate_category,
                        "allowed_categories": list(categories),
                    },
                )
        geometry = template.valid_object_geometry
        for name, bounds, value in (
            ("radius_m", geometry.radius_m, obj.radius_m),
            ("height_m", geometry.height_m, obj.height_m),
        ):
            if bounds is None:
                continue
            if value is None or not bounds[0] <= value <= bounds[1]:
                raise TaskGenerationError(
                    FailureCode.TEMPLATE_OUT_OF_RANGE,
                    f"Object {object_name!r} {name}={value!r} is outside template {template.template_id!r} range {bounds}",
                    stage="interaction_registry",
                    details={
                        "object": object_name,
                        "field": name,
                        "value": value,
                        "range": list(bounds),
                    },
                )
        for phase in template.phases:
            for target in phase.targets.values():
                target_object = call.arguments.get(target.object_argument)
                if target_object is None:
                    raise TaskGenerationError(
                        FailureCode.SCHEMA_VALIDATION_FAILED,
                        f"Template {template.template_id!r} requires call argument {target.object_argument!r}",
                        stage="interaction_registry",
                    )
                target_category = scene.get_object(target_object).category
                if target_category != target.binding.category:
                    raise TaskGenerationError(
                        FailureCode.BINDING_MISMATCH,
                        f"Target object {target_object!r} category {target_category!r} does not match binding category {target.binding.category!r}",
                        stage="interaction_registry",
                    )
        return template

    def template_hash(self, template_id: str) -> str:
        template = self.get_template(template_id, require_ready=False)
        path = Path(template.source_path)
        return hashlib.sha256(path.read_bytes()).hexdigest()
