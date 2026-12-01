"""Strict, versioned schemas for the G1 task-generation frontend."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

INTERACTION_TEMPLATE_SCHEMA = "g1_interaction_template_v1"
SCENE_INSTANCE_SCHEMA = "g1_scene_instance_v1"
SCENE_TEMPLATE_SCHEMA = "g1_scene_template_v1"
SEMANTIC_TASK_SCHEMA = "g1_semantic_task_v1"
TASK_GOAL_SCHEMA = "g1_task_goal_v1"


class InteractionSemantic(str, Enum):
    GRASP = "grasp"
    PLACE_IN = "place_in"
    PLACE_ON = "place_on"
    PRESS = "press"
    PULL = "pull"
    PUSH = "push"
    ROTATE = "rotate"
    TRAVERSE = "traverse"
    OPEN = "open"
    CLOSE = "close"
    HANDOVER = "handover"


class InteractionTemplateStatus(str, Enum):
    READY = "ready"
    NEEDS_AUTHORING = "needs_authoring"


class PhaseType(str, Enum):
    SPATIAL = "spatial"
    CLOSE_HAND = "close_hand"
    OPEN_HAND = "open_hand"
    HOLD = "hold"


class FailureCode(str, Enum):
    SCENE_COMPILE_FAILED = "SCENE_COMPILE_FAILED"
    SCENE_UNSTABLE = "SCENE_UNSTABLE"
    INITIAL_COLLISION = "INITIAL_COLLISION"
    OBJECT_SUPPORT_FAILED = "OBJECT_SUPPORT_FAILED"
    OBJECT_OVERLAP = "OBJECT_OVERLAP"
    ROBOT_SPAWN_COLLISION = "ROBOT_SPAWN_COLLISION"
    NAVIGATION_UNREACHABLE = "NAVIGATION_UNREACHABLE"
    INTERACTION_STANCE_UNREACHABLE = "INTERACTION_STANCE_UNREACHABLE"
    TEMPLATE_NOT_FOUND = "TEMPLATE_NOT_FOUND"
    TEMPLATE_NOT_READY = "TEMPLATE_NOT_READY"
    TEMPLATE_OUT_OF_RANGE = "TEMPLATE_OUT_OF_RANGE"
    BINDING_NOT_FOUND = "BINDING_NOT_FOUND"
    BINDING_MISMATCH = "BINDING_MISMATCH"
    UNKNOWN_OBJECT = "UNKNOWN_OBJECT"
    UNKNOWN_INTERACTION = "UNKNOWN_INTERACTION"
    SCHEMA_MISMATCH = "SCHEMA_MISMATCH"
    SCHEMA_VALIDATION_FAILED = "SCHEMA_VALIDATION_FAILED"
    SYMBOLIC_PRECONDITION_FAILED = "SYMBOLIC_PRECONDITION_FAILED"
    DEPENDENCY_CYCLE = "DEPENDENCY_CYCLE"
    DEPENDENCY_AMBIGUOUS = "DEPENDENCY_AMBIGUOUS"
    IK_ENDPOINT_FAILED = "IK_ENDPOINT_FAILED"
    IK_DENSE_PATH_FAILED = "IK_DENSE_PATH_FAILED"
    GROUND_COLLISION_FAILED = "GROUND_COLLISION_FAILED"
    REF_SEAM_FAILED = "REF_SEAM_FAILED"
    PHYSICAL_GRASP_FAILED = "PHYSICAL_GRASP_FAILED"
    PHYSICAL_PLACE_FAILED = "PHYSICAL_PLACE_FAILED"
    PHYSICAL_MECHANISM_FAILED = "PHYSICAL_MECHANISM_FAILED"
    TASK_GOAL_NOT_SATISFIED = "TASK_GOAL_NOT_SATISFIED"
    EXTERNAL_ARTIFACT_MISSING = "EXTERNAL_ARTIFACT_MISSING"
    SCENE_TEMPLATE_UNCONFIRMED = "SCENE_TEMPLATE_UNCONFIRMED"
    SAMPLE_ATTEMPTS_EXHAUSTED = "SAMPLE_ATTEMPTS_EXHAUSTED"
    ROLLOUT_FAILED = "ROLLOUT_FAILED"


class TaskGenerationError(ValueError):
    """Structured fail-closed error used across generation stages."""

    def __init__(
        self,
        code: FailureCode,
        message: str,
        *,
        stage: str,
        details: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = FailureCode(code)
        self.stage = str(stage)
        self.details = dict(details or {})

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code.value,
            "stage": self.stage,
            "message": str(self),
            "details": self.details,
        }


def load_yaml_or_json(path: str | Path) -> Any:
    resolved = Path(path).expanduser().resolve()
    try:
        text = resolved.read_text(encoding="utf-8")
    except OSError as exc:
        raise TaskGenerationError(
            FailureCode.EXTERNAL_ARTIFACT_MISSING,
            f"Cannot read {resolved}: {exc}",
            stage="load",
            details={"path": str(resolved)},
        ) from exc
    try:
        return json.loads(text) if resolved.suffix.lower() == ".json" else yaml.safe_load(text)
    except (json.JSONDecodeError, yaml.YAMLError) as exc:
        raise TaskGenerationError(
            FailureCode.SCHEMA_VALIDATION_FAILED,
            f"Cannot parse {resolved}: {exc}",
            stage="load",
            details={"path": str(resolved)},
        ) from exc


def _mapping(value: Any, context: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise TaskGenerationError(
            FailureCode.SCHEMA_VALIDATION_FAILED,
            f"{context} must be a mapping",
            stage="schema",
        )
    return dict(value)


def _strict_keys(
    value: Mapping[str, Any],
    *,
    required: set[str],
    optional: set[str],
    context: str,
) -> None:
    keys = set(value)
    missing = sorted(required - keys)
    unknown = sorted(keys - required - optional)
    if missing or unknown:
        raise TaskGenerationError(
            FailureCode.SCHEMA_VALIDATION_FAILED,
            f"{context} has invalid keys: missing={missing}, unknown={unknown}",
            stage="schema",
            details={"context": context, "missing": missing, "unknown": unknown},
        )


def _text(value: Any, context: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise TaskGenerationError(
            FailureCode.SCHEMA_VALIDATION_FAILED,
            f"{context} must be a non-empty string",
            stage="schema",
        )
    return value.strip()


def _finite(value: Any, context: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise TaskGenerationError(
            FailureCode.SCHEMA_VALIDATION_FAILED,
            f"{context} must be numeric",
            stage="schema",
        ) from exc
    if not math.isfinite(result):
        raise TaskGenerationError(
            FailureCode.SCHEMA_VALIDATION_FAILED,
            f"{context} must be finite",
            stage="schema",
        )
    return result


def _boolean(value: Any, context: str) -> bool:
    if not isinstance(value, bool):
        raise TaskGenerationError(
            FailureCode.SCHEMA_VALIDATION_FAILED,
            f"{context} must be a boolean",
            stage="schema",
        )
    return value


def _vector(value: Any, length: int, context: str) -> tuple[float, ...]:
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)) or len(value) != length:
        raise TaskGenerationError(
            FailureCode.SCHEMA_VALIDATION_FAILED,
            f"{context} must contain exactly {length} numbers",
            stage="schema",
        )
    return tuple(_finite(item, f"{context}[{index}]") for index, item in enumerate(value))


def _normalized_quaternion(value: Any, context: str) -> tuple[float, float, float, float]:
    quaternion = _vector(value, 4, context)
    norm = math.sqrt(sum(component * component for component in quaternion))
    if norm <= 1.0e-12 or abs(norm - 1.0) > 1.0e-5:
        raise TaskGenerationError(
            FailureCode.SCHEMA_VALIDATION_FAILED,
            f"{context} must be a normalized wxyz quaternion",
            stage="schema",
            details={"norm": norm},
        )
    return tuple(component / norm for component in quaternion)  # type: ignore[return-value]


@dataclass(frozen=True)
class Pose:
    xyz: tuple[float, float, float]
    quaternion_wxyz: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0)

    @classmethod
    def from_dict(cls, value: Any, context: str = "pose") -> "Pose":
        data = _mapping(value, context)
        _strict_keys(
            data,
            required={"xyz"},
            optional={"quaternion_wxyz", "yaw_rad"},
            context=context,
        )
        if "quaternion_wxyz" in data and "yaw_rad" in data:
            raise TaskGenerationError(
                FailureCode.SCHEMA_VALIDATION_FAILED,
                f"{context} cannot contain both quaternion_wxyz and yaw_rad",
                stage="schema",
            )
        if "quaternion_wxyz" in data:
            quat = _normalized_quaternion(data["quaternion_wxyz"], f"{context}.quaternion_wxyz")
        else:
            yaw = _finite(data.get("yaw_rad", 0.0), f"{context}.yaw_rad")
            quat = (math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw))
        return cls(_vector(data["xyz"], 3, f"{context}.xyz"), quat)

    @property
    def yaw_rad(self) -> float:
        w, x, y, z = self.quaternion_wxyz
        return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))

    def to_dict(self) -> dict[str, Any]:
        return {"xyz": list(self.xyz), "quaternion_wxyz": list(self.quaternion_wxyz)}


@dataclass(frozen=True)
class Predicate:
    predicate: str
    arguments: Mapping[str, str] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, value: Any, context: str) -> "Predicate":
        data = _mapping(value, context)
        if "predicate" not in data:
            raise TaskGenerationError(
                FailureCode.SCHEMA_VALIDATION_FAILED,
                f"{context} is missing predicate",
                stage="schema",
            )
        predicate = _text(data.pop("predicate"), f"{context}.predicate")
        arguments: dict[str, str] = {}
        for key, item in data.items():
            arguments[_text(key, f"{context}.argument_name")] = _text(item, f"{context}.{key}")
        return cls(predicate=predicate, arguments=arguments)

    def bind(self, values: Mapping[str, str]) -> "Predicate":
        bound: dict[str, str] = {}
        for key, value in self.arguments.items():
            if value.startswith("$"):
                name = value[1:]
                if name not in values:
                    raise TaskGenerationError(
                        FailureCode.SCHEMA_VALIDATION_FAILED,
                        f"No argument supplied for predicate variable {value}",
                        stage="symbolic_validation",
                    )
                bound[key] = str(values[name])
            else:
                bound[key] = value
        return Predicate(self.predicate, bound)

    def to_dict(self) -> dict[str, Any]:
        return {"predicate": self.predicate, **dict(self.arguments)}


@dataclass(frozen=True)
class BindingSelector:
    binding_id: str
    category: str
    keypoint: str

    @classmethod
    def from_dict(cls, value: Any, context: str) -> "BindingSelector":
        data = _mapping(value, context)
        _strict_keys(
            data,
            required={"binding_id", "category", "keypoint"},
            optional=set(),
            context=context,
        )
        return cls(
            binding_id=_text(data["binding_id"], f"{context}.binding_id"),
            category=_text(data["category"], f"{context}.category"),
            keypoint=_text(data["keypoint"], f"{context}.keypoint"),
        )


@dataclass(frozen=True)
class TargetTemplate:
    source: str
    binding: BindingSelector
    object_argument: str
    extra_offset_object_m: tuple[float, float, float] = (0.0, 0.0, 0.0)

    @classmethod
    def from_dict(cls, value: Any, context: str) -> "TargetTemplate":
        data = _mapping(value, context)
        _strict_keys(
            data,
            required={"source", "binding_template", "object_argument"},
            optional={"extra_offset_object_m"},
            context=context,
        )
        source = _text(data["source"], f"{context}.source")
        if source != "object_relative_binding":
            raise TaskGenerationError(
                FailureCode.SCHEMA_VALIDATION_FAILED,
                f"{context}.source must be object_relative_binding",
                stage="schema",
            )
        return cls(
            source=source,
            binding=BindingSelector.from_dict(
                data["binding_template"], f"{context}.binding_template"
            ),
            object_argument=_text(data["object_argument"], f"{context}.object_argument"),
            extra_offset_object_m=_vector(
                data.get("extra_offset_object_m", (0.0, 0.0, 0.0)),
                3,
                f"{context}.extra_offset_object_m",
            ),
        )


@dataclass(frozen=True)
class JointPosturePrior:
    representation: str
    joint_names: tuple[str, ...]
    delta_rad: tuple[float, ...]
    soft_constraint_only: bool
    regularization_source: str

    @classmethod
    def from_dict(cls, value: Any, context: str) -> "JointPosturePrior":
        data = _mapping(value, context)
        _strict_keys(
            data,
            required={
                "representation",
                "joint_names",
                "delta_rad",
                "soft_constraint_only",
                "regularization_source",
            },
            optional=set(),
            context=context,
        )
        representation = _text(data["representation"], f"{context}.representation")
        if representation != "phase_start_relative_full_dof_delta":
            raise TaskGenerationError(
                FailureCode.SCHEMA_VALIDATION_FAILED,
                f"{context}.representation is unsupported",
                stage="schema",
            )
        names = tuple(_text(item, f"{context}.joint_names") for item in data["joint_names"])
        delta = _vector(data["delta_rad"], len(names), f"{context}.delta_rad")
        if len(names) != 29 or len(set(names)) != len(names):
            raise TaskGenerationError(
                FailureCode.SCHEMA_VALIDATION_FAILED,
                f"{context} must name exactly 29 unique joints",
                stage="schema",
            )
        soft = _boolean(data["soft_constraint_only"], f"{context}.soft_constraint_only")
        source = _text(data["regularization_source"], f"{context}.regularization_source")
        if not soft or source != "shared_whole_body_ik_joint_regularization":
            raise TaskGenerationError(
                FailureCode.SCHEMA_VALIDATION_FAILED,
                f"{context} may only use the shared soft IK regularizer",
                stage="schema",
            )
        return cls(representation, names, delta, soft, source)

    def to_dict(self) -> dict[str, Any]:
        return {
            "representation": self.representation,
            "joint_names": list(self.joint_names),
            "delta_rad": list(self.delta_rad),
            "soft_constraint_only": self.soft_constraint_only,
            "regularization_source": self.regularization_source,
        }


@dataclass(frozen=True)
class PhaseTemplate:
    phase_type: PhaseType
    name: str
    duration_s: float
    targets: Mapping[str, TargetTemplate]
    hands: Mapping[str, str]
    runtime_compensation: bool
    runtime_compensation_keypoints: tuple[str, ...]
    replan_attempts: int
    joint_posture_prior: dict[str, Any] | None
    phase_start_posture_holds: tuple[str, ...]
    default_pose_recovery_mode: str | None
    body_heading_reference: str | None = None

    @classmethod
    def from_dict(cls, value: Any, context: str) -> "PhaseTemplate":
        data = _mapping(value, context)
        _strict_keys(
            data,
            required={"type", "name"},
            optional={
                "duration_s",
                "targets",
                "hand",
                "hands",
                "runtime_compensation",
                "runtime_compensation_keypoints",
                "replan_attempts",
                "joint_posture_prior",
                "phase_start_posture_holds",
                "default_pose_recovery_mode",
                "body_heading_reference",
            },
            context=context,
        )
        try:
            phase_type = PhaseType(_text(data["type"], f"{context}.type"))
        except ValueError as exc:
            raise TaskGenerationError(
                FailureCode.SCHEMA_VALIDATION_FAILED,
                f"Unsupported phase type {data['type']!r}",
                stage="schema",
            ) from exc
        duration = _finite(data.get("duration_s", 3.0), f"{context}.duration_s")
        if duration <= 0.0:
            raise TaskGenerationError(
                FailureCode.SCHEMA_VALIDATION_FAILED,
                f"{context}.duration_s must be positive",
                stage="schema",
            )
        raw_targets = _mapping(data.get("targets", {}), f"{context}.targets")
        targets = {
            _text(name, f"{context}.target_name"): TargetTemplate.from_dict(
                target, f"{context}.targets.{name}"
            )
            for name, target in raw_targets.items()
        }
        raw_hands = _mapping(data.get("hands", {}), f"{context}.hands")
        hands = {
            str(side): _text(mode, f"{context}.hands.{side}") for side, mode in raw_hands.items()
        }
        if "hand" in data:
            hand = _text(data["hand"], f"{context}.hand")
            mode = "closed" if phase_type is PhaseType.CLOSE_HAND else "open"
            hands = {hand: mode}
        if any(side not in {"left", "right"} for side in hands):
            raise TaskGenerationError(
                FailureCode.SCHEMA_VALIDATION_FAILED,
                f"{context}.hands contains an invalid side",
                stage="schema",
            )
        if any(mode not in {"open", "closed", "hold"} for mode in hands.values()):
            raise TaskGenerationError(
                FailureCode.SCHEMA_VALIDATION_FAILED,
                f"{context}.hands contains an invalid mode",
                stage="schema",
            )
        if phase_type is not PhaseType.SPATIAL and targets:
            raise TaskGenerationError(
                FailureCode.SCHEMA_VALIDATION_FAILED,
                f"{context} non-spatial phase cannot own Cartesian targets",
                stage="schema",
            )
        raw_compensation_keypoints = data.get("runtime_compensation_keypoints", [])
        if not isinstance(raw_compensation_keypoints, list):
            raise TaskGenerationError(
                FailureCode.SCHEMA_VALIDATION_FAILED,
                f"{context}.runtime_compensation_keypoints must be a list",
                stage="schema",
            )
        compensation_keypoints = tuple(
            _text(item, f"{context}.runtime_compensation_keypoints[]")
            for item in raw_compensation_keypoints
        )
        if len(compensation_keypoints) != len(set(compensation_keypoints)) or not set(
            compensation_keypoints
        ) <= set(targets):
            raise TaskGenerationError(
                FailureCode.SCHEMA_VALIDATION_FAILED,
                f"{context}.runtime_compensation_keypoints must be a unique "
                "subset of object-relative targets",
                stage="schema",
            )
        # Legacy phase-wide booleans without an explicit keypoint list grant
        # no authority. The explicit list is the new source of truth.
        _boolean(
            data.get("runtime_compensation", False),
            f"{context}.runtime_compensation",
        )
        compensation = bool(compensation_keypoints)
        if compensation and not targets:
            raise TaskGenerationError(
                FailureCode.SCHEMA_VALIDATION_FAILED,
                f"{context} compensation requires an object-relative target",
                stage="schema",
            )
        try:
            replan_attempts = int(data.get("replan_attempts", 1))
        except (TypeError, ValueError) as exc:
            raise TaskGenerationError(
                FailureCode.SCHEMA_VALIDATION_FAILED,
                f"{context}.replan_attempts must be an integer",
                stage="schema",
            ) from exc
        if replan_attempts < 1:
            raise TaskGenerationError(
                FailureCode.SCHEMA_VALIDATION_FAILED,
                f"{context}.replan_attempts must be positive",
                stage="schema",
            )
        raw_prior = data.get("joint_posture_prior")
        prior = (
            JointPosturePrior.from_dict(raw_prior, f"{context}.joint_posture_prior").to_dict()
            if raw_prior is not None
            else None
        )
        if prior is not None and phase_type is not PhaseType.SPATIAL:
            raise TaskGenerationError(
                FailureCode.SCHEMA_VALIDATION_FAILED,
                f"{context} non-spatial phase cannot own a joint posture prior",
                stage="schema",
            )
        raw_holds = data.get("phase_start_posture_holds", [])
        if not isinstance(raw_holds, list):
            raise TaskGenerationError(
                FailureCode.SCHEMA_VALIDATION_FAILED,
                f"{context}.phase_start_posture_holds must be a list",
                stage="schema",
            )
        holds = tuple(_text(item, f"{context}.phase_start_posture_holds[]") for item in raw_holds)
        if len(holds) != len(set(holds)) or not set(holds) <= {
            "left_hand",
            "right_hand",
        }:
            raise TaskGenerationError(
                FailureCode.SCHEMA_VALIDATION_FAILED,
                f"{context}.phase_start_posture_holds must contain unique hand keypoints",
                stage="schema",
            )
        if phase_type is not PhaseType.SPATIAL and holds:
            raise TaskGenerationError(
                FailureCode.SCHEMA_VALIDATION_FAILED,
                f"{context} non-spatial phase cannot own posture holds",
                stage="schema",
            )
        if set(holds).intersection(targets):
            raise TaskGenerationError(
                FailureCode.SCHEMA_VALIDATION_FAILED,
                f"{context} cannot target and posture-hold the same hand",
                stage="schema",
            )
        heading_reference = data.get("body_heading_reference")
        if heading_reference is not None and (
            heading_reference != "interaction_entry_v1" or phase_type is not PhaseType.SPATIAL
        ):
            raise TaskGenerationError(
                FailureCode.SCHEMA_VALIDATION_FAILED,
                f"{context} has unsupported body heading reference",
                stage="schema",
            )
        recovery_mode = data.get("default_pose_recovery_mode")
        if recovery_mode is not None:
            recovery_mode = _text(recovery_mode, f"{context}.default_pose_recovery_mode")
            if recovery_mode != "phase_start_xy_yaw_grounded_shared_dof_v1":
                raise TaskGenerationError(
                    FailureCode.SCHEMA_VALIDATION_FAILED,
                    f"{context} has unsupported default-pose recovery mode",
                    stage="schema",
                )
            if phase_type is not PhaseType.SPATIAL or targets or compensation:
                raise TaskGenerationError(
                    FailureCode.SCHEMA_VALIDATION_FAILED,
                    f"{context} default-pose recovery must be an unbound spatial phase",
                    stage="schema",
                )
        return cls(
            phase_type,
            _text(data["name"], f"{context}.name"),
            duration,
            targets,
            hands,
            compensation,
            compensation_keypoints,
            replan_attempts,
            prior,
            holds,
            recovery_mode,
            heading_reference,
        )


@dataclass(frozen=True)
class NavigationAffordance:
    required: bool
    object_argument: str
    root_object_relative_xyz: tuple[float, float, float]
    yaw_mode: str
    yaw_offset_deg: float
    terminal_xy_tolerance_m: float
    terminal_yaw_tolerance_deg: float
    allow_goal_inside_target_obstacle: bool = False
    planning_obstacle_exclusions: tuple[str, ...] = ()
    departure_retreat_m: float = 0.0
    required_via_points_goal_heading_xy_m: tuple[tuple[float, float], ...] = ()
    preserve_carried_upper_body: bool = False
    terminal_hold_s: float = 0.0

    @classmethod
    def from_dict(cls, value: Any, context: str = "navigation") -> "NavigationAffordance":
        data = _mapping(value, context)
        _strict_keys(
            data,
            required={"required", "root_object_relative"},
            optional={
                "object_argument",
                "terminal_xy_tolerance_m",
                "terminal_yaw_tolerance_deg",
                "allow_goal_inside_target_obstacle",
                "planning_obstacle_exclusions",
                "departure_retreat_m",
                "required_via_points_goal_heading_xy_m",
                "preserve_carried_upper_body",
                "terminal_hold_s",
            },
            context=context,
        )
        root = _mapping(data["root_object_relative"], f"{context}.root_object_relative")
        _strict_keys(
            root,
            required={"xyz"},
            optional={"yaw_mode", "facing_mode", "yaw_offset_deg"},
            context=f"{context}.root_object_relative",
        )
        yaw_mode = _text(
            root.get("yaw_mode", root.get("facing_mode", "face_object")),
            f"{context}.root_object_relative.yaw_mode",
        )
        if yaw_mode not in {"face_object", "object_yaw", "fixed_world"}:
            raise TaskGenerationError(
                FailureCode.SCHEMA_VALIDATION_FAILED,
                f"Unsupported navigation yaw mode {yaw_mode!r}",
                stage="schema",
            )
        tolerance = _finite(
            data.get("terminal_xy_tolerance_m", 0.05), f"{context}.terminal_xy_tolerance_m"
        )
        yaw_tolerance = _finite(
            data.get("terminal_yaw_tolerance_deg", 10.0), f"{context}.terminal_yaw_tolerance_deg"
        )
        if tolerance <= 0.0 or yaw_tolerance <= 0.0:
            raise TaskGenerationError(
                FailureCode.SCHEMA_VALIDATION_FAILED,
                f"{context} tolerances must be positive",
                stage="schema",
            )
        yaw_offset = _finite(
            root.get("yaw_offset_deg", 0.0), f"{context}.root_object_relative.yaw_offset_deg"
        )
        retreat = _finite(data.get("departure_retreat_m", 0.0), f"{context}.departure_retreat_m")
        terminal_hold = _finite(data.get("terminal_hold_s", 0.0), f"{context}.terminal_hold_s")
        if not 0.0 <= terminal_hold <= 5.0:
            raise TaskGenerationError(
                FailureCode.SCHEMA_VALIDATION_FAILED,
                f"{context}.terminal_hold_s must be in [0, 5]",
                stage="schema",
            )
        if not 0.0 <= retreat <= 0.25:
            raise TaskGenerationError(
                FailureCode.SCHEMA_VALIDATION_FAILED,
                f"{context}.departure_retreat_m must be in [0, 0.25]",
                stage="schema",
            )
        raw_exclusions = data.get("planning_obstacle_exclusions", [])
        if not isinstance(raw_exclusions, list):
            raise TaskGenerationError(
                FailureCode.SCHEMA_VALIDATION_FAILED,
                f"{context}.planning_obstacle_exclusions must be a list",
                stage="schema",
            )
        exclusions = tuple(
            _text(item, f"{context}.planning_obstacle_exclusions[]") for item in raw_exclusions
        )
        if len(exclusions) != len(set(exclusions)):
            raise TaskGenerationError(
                FailureCode.SCHEMA_VALIDATION_FAILED,
                f"{context}.planning_obstacle_exclusions must be unique",
                stage="schema",
            )
        raw_via = data.get("required_via_points_goal_heading_xy_m", [])
        if not isinstance(raw_via, list):
            raise TaskGenerationError(
                FailureCode.SCHEMA_VALIDATION_FAILED,
                f"{context}.required_via_points_goal_heading_xy_m must be a list",
                stage="schema",
            )
        via = tuple(
            _vector(point, 2, f"{context}.required_via_points_goal_heading_xy_m[]")
            for point in raw_via
        )
        return cls(
            _boolean(data["required"], f"{context}.required"),
            _text(data.get("object_argument", "object"), f"{context}.object_argument"),
            _vector(root["xyz"], 3, f"{context}.root_object_relative.xyz"),
            yaw_mode,
            yaw_offset,
            tolerance,
            yaw_tolerance,
            _boolean(
                data.get("allow_goal_inside_target_obstacle", False),
                f"{context}.allow_goal_inside_target_obstacle",
            ),
            exclusions,
            retreat,
            via,
            _boolean(
                data.get("preserve_carried_upper_body", False),
                f"{context}.preserve_carried_upper_body",
            ),
            terminal_hold,
        )


@dataclass(frozen=True)
class SonicUpperBodyReference:
    """A segment-local posture consumed only by offline SONIC ref generation."""

    joint_names: tuple[str, ...]
    target_rad: tuple[float, ...]

    @classmethod
    def from_dict(
        cls, value: Any, context: str = "upper_body_reference"
    ) -> "SonicUpperBodyReference":
        data = _mapping(value, context)
        _strict_keys(
            data,
            required={
                "representation",
                "joint_names",
                "target_rad",
                "reference_generation_only",
            },
            optional=set(),
            context=context,
        )
        if (
            _text(data["representation"], f"{context}.representation")
            != "absolute_named_joint_position"
        ):
            raise TaskGenerationError(
                FailureCode.SCHEMA_VALIDATION_FAILED,
                f"{context}.representation is unsupported",
                stage="schema",
            )
        names = tuple(_text(item, f"{context}.joint_names[]") for item in data["joint_names"])
        if not names or len(set(names)) != len(names):
            raise TaskGenerationError(
                FailureCode.SCHEMA_VALIDATION_FAILED,
                f"{context}.joint_names must be non-empty and unique",
                stage="schema",
            )
        target = _vector(data["target_rad"], len(names), f"{context}.target_rad")
        if not _boolean(
            data["reference_generation_only"],
            f"{context}.reference_generation_only",
        ):
            raise TaskGenerationError(
                FailureCode.SCHEMA_VALIDATION_FAILED,
                f"{context} cannot authorize runtime joint control",
                stage="schema",
            )
        return cls(names, target)

    def to_dict(self) -> dict[str, Any]:
        return {
            "representation": "absolute_named_joint_position",
            "joint_names": list(self.joint_names),
            "target_rad": list(self.target_rad),
            "reference_generation_only": True,
        }


@dataclass(frozen=True)
class InteractionSequenceSegment:
    segment_type: str
    name: str
    navigation: NavigationAffordance | None = None
    phases: tuple[PhaseTemplate, ...] = ()
    upper_body_reference: SonicUpperBodyReference | None = None
    handoff_duration_s: float = 1.0

    @classmethod
    def from_dict(cls, value: Any, context: str) -> "InteractionSequenceSegment":
        data = _mapping(value, context)
        _strict_keys(
            data,
            required={"segment_type", "name"},
            optional={
                "navigation",
                "phases",
                "upper_body_reference",
                "handoff_duration_s",
            },
            context=context,
        )
        segment_type = _text(data["segment_type"], f"{context}.segment_type")
        if segment_type not in {"sonic", "ik"}:
            raise TaskGenerationError(
                FailureCode.SCHEMA_VALIDATION_FAILED,
                f"{context}.segment_type must be sonic or ik",
                stage="schema",
            )
        duration = _finite(data.get("handoff_duration_s", 1.0), f"{context}.handoff_duration_s")
        if not 0.8 <= duration <= 1.5:
            raise TaskGenerationError(
                FailureCode.SCHEMA_VALIDATION_FAILED,
                f"{context}.handoff_duration_s must be within 0.8–1.5 seconds",
                stage="schema",
            )
        if segment_type == "sonic":
            if data.get("navigation") is None or data.get("phases") is not None:
                raise TaskGenerationError(
                    FailureCode.SCHEMA_VALIDATION_FAILED,
                    f"{context} SONIC segment needs navigation and cannot own phases",
                    stage="schema",
                )
            return cls(
                segment_type="sonic",
                name=_text(data["name"], f"{context}.name"),
                navigation=NavigationAffordance.from_dict(
                    data["navigation"], f"{context}.navigation"
                ),
                upper_body_reference=(
                    None
                    if data.get("upper_body_reference") is None
                    else SonicUpperBodyReference.from_dict(
                        data["upper_body_reference"],
                        f"{context}.upper_body_reference",
                    )
                ),
                handoff_duration_s=duration,
            )
        if data.get("navigation") is not None or data.get("upper_body_reference") is not None:
            raise TaskGenerationError(
                FailureCode.SCHEMA_VALIDATION_FAILED,
                f"{context} IK segment cannot own SONIC navigation or upper-body overlay",
                stage="schema",
            )
        raw_phases = data.get("phases")
        if not isinstance(raw_phases, list) or not raw_phases:
            raise TaskGenerationError(
                FailureCode.SCHEMA_VALIDATION_FAILED,
                f"{context} IK segment needs at least one phase",
                stage="schema",
            )
        return cls(
            segment_type="ik",
            name=_text(data["name"], f"{context}.name"),
            phases=tuple(
                PhaseTemplate.from_dict(item, f"{context}.phases[{index}]")
                for index, item in enumerate(raw_phases)
            ),
            handoff_duration_s=duration,
        )


@dataclass(frozen=True)
class GeometryRange:
    radius_m: tuple[float, float] | None = None
    height_m: tuple[float, float] | None = None

    @classmethod
    def from_dict(cls, value: Any, context: str) -> "GeometryRange":
        data = _mapping(value, context)
        _strict_keys(data, required=set(), optional={"radius_m", "height_m"}, context=context)
        parsed: dict[str, tuple[float, float] | None] = {"radius_m": None, "height_m": None}
        for key in parsed:
            if key not in data:
                continue
            bounds = _mapping(data[key], f"{context}.{key}")
            _strict_keys(
                bounds, required={"min", "max"}, optional=set(), context=f"{context}.{key}"
            )
            lower = _finite(bounds["min"], f"{context}.{key}.min")
            upper = _finite(bounds["max"], f"{context}.{key}.max")
            if lower <= 0.0 or upper < lower:
                raise TaskGenerationError(
                    FailureCode.SCHEMA_VALIDATION_FAILED,
                    f"{context}.{key} has invalid bounds",
                    stage="schema",
                )
            parsed[key] = (lower, upper)
        return cls(**parsed)


@dataclass(frozen=True)
class InteractionTemplate:
    template_id: str
    object_category: str
    semantic: InteractionSemantic
    status: InteractionTemplateStatus
    parameters: Mapping[str, str]
    preconditions: tuple[Predicate, ...]
    effects: tuple[Predicate, ...]
    navigation: NavigationAffordance | None
    phases: tuple[PhaseTemplate, ...]
    sequence: tuple[InteractionSequenceSegment, ...]
    uses_explicit_sequence: bool
    success: Mapping[str, Any]
    valid_object_geometry: GeometryRange
    profile_id: str | None
    required_authoring: tuple[str, ...]
    argument_categories: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    source_path: str = ""

    @classmethod
    def from_dict(cls, value: Any, *, source_path: str = "") -> "InteractionTemplate":
        data = _mapping(value, "interaction_template")
        _strict_keys(
            data,
            required={
                "schema",
                "id",
                "object_category",
                "semantic",
                "status",
                "parameters",
                "preconditions",
                "effects",
                "success",
            },
            optional={
                "navigation",
                "manipulation",
                "sequence",
                "valid_object_geometry",
                "profile_id",
                "required_authoring",
                "argument_categories",
            },
            context="interaction_template",
        )
        if data["schema"] != INTERACTION_TEMPLATE_SCHEMA:
            raise TaskGenerationError(
                FailureCode.SCHEMA_MISMATCH,
                f"Expected {INTERACTION_TEMPLATE_SCHEMA}, got {data['schema']!r}",
                stage="schema",
            )
        try:
            semantic = InteractionSemantic(_text(data["semantic"], "interaction_template.semantic"))
            status = InteractionTemplateStatus(_text(data["status"], "interaction_template.status"))
        except ValueError as exc:
            raise TaskGenerationError(
                FailureCode.SCHEMA_VALIDATION_FAILED,
                f"Invalid interaction semantic/status in {source_path}",
                stage="schema",
            ) from exc
        parameters = {
            str(key): _text(item, f"interaction_template.parameters.{key}")
            for key, item in _mapping(data["parameters"], "interaction_template.parameters").items()
        }
        preconditions = tuple(
            Predicate.from_dict(item, f"preconditions[{index}]")
            for index, item in enumerate(data["preconditions"] or [])
        )
        effects = tuple(
            Predicate.from_dict(item, f"effects[{index}]")
            for index, item in enumerate(data["effects"] or [])
        )
        if data.get("sequence") is not None and (
            data.get("navigation") is not None or data.get("manipulation") is not None
        ):
            raise TaskGenerationError(
                FailureCode.SCHEMA_VALIDATION_FAILED,
                "interaction_template must use either sequence or navigation/manipulation, not both",
                stage="schema",
            )
        manipulation = _mapping(data.get("manipulation", {}), "interaction_template.manipulation")
        _strict_keys(
            manipulation,
            required=set(),
            optional={"phases"},
            context="interaction_template.manipulation",
        )
        phases = tuple(
            PhaseTemplate.from_dict(item, f"manipulation.phases[{index}]")
            for index, item in enumerate(manipulation.get("phases", []) or [])
        )
        uses_explicit_sequence = data.get("sequence") is not None
        if uses_explicit_sequence:
            raw_sequence = data["sequence"]
            if not isinstance(raw_sequence, list) or not raw_sequence:
                raise TaskGenerationError(
                    FailureCode.SCHEMA_VALIDATION_FAILED,
                    "interaction_template.sequence must be a non-empty list",
                    stage="schema",
                )
            sequence = tuple(
                InteractionSequenceSegment.from_dict(
                    item, f"interaction_template.sequence[{index}]"
                )
                for index, item in enumerate(raw_sequence)
            )
            if sequence[0].segment_type != "sonic":
                raise TaskGenerationError(
                    FailureCode.SCHEMA_VALIDATION_FAILED,
                    "interaction_template.sequence must start with SONIC",
                    stage="schema",
                )
            names = [item.name for item in sequence]
            if len(names) != len(set(names)):
                raise TaskGenerationError(
                    FailureCode.SCHEMA_VALIDATION_FAILED,
                    "interaction_template.sequence segment names must be unique",
                    stage="schema",
                )
            phases = tuple(phase for segment in sequence for phase in segment.phases)
            navigation = next(
                (segment.navigation for segment in sequence if segment.segment_type == "sonic"),
                None,
            )
        else:
            navigation = (
                NavigationAffordance.from_dict(data["navigation"])
                if data.get("navigation") is not None
                else None
            )
            legacy_sequence: list[InteractionSequenceSegment] = []
            if navigation is not None:
                legacy_sequence.append(
                    InteractionSequenceSegment(
                        segment_type="sonic",
                        name="approach_navigation",
                        navigation=navigation,
                    )
                )
            if phases:
                legacy_sequence.append(
                    InteractionSequenceSegment(
                        segment_type="ik",
                        name="manipulation",
                        phases=phases,
                    )
                )
            sequence = tuple(legacy_sequence)
        required_authoring = tuple(
            _text(item, "required_authoring[]")
            for item in (data.get("required_authoring", []) or [])
        )
        raw_argument_categories = _mapping(
            data.get("argument_categories", {}), "interaction_template.argument_categories"
        )
        argument_categories: dict[str, tuple[str, ...]] = {}
        for argument, raw_categories in raw_argument_categories.items():
            if not isinstance(raw_categories, list) or not raw_categories:
                raise TaskGenerationError(
                    FailureCode.SCHEMA_VALIDATION_FAILED,
                    f"interaction_template.argument_categories.{argument} must be a non-empty list",
                    stage="schema",
                )
            argument_categories[_text(argument, "interaction_template.argument_categories key")] = (
                tuple(
                    _text(item, f"interaction_template.argument_categories.{argument}[]")
                    for item in raw_categories
                )
            )
        if status is InteractionTemplateStatus.READY and (not sequence or required_authoring):
            raise TaskGenerationError(
                FailureCode.SCHEMA_VALIDATION_FAILED,
                "A ready interaction template needs a motion sequence and cannot list required_authoring",
                stage="schema",
            )
        success = _mapping(data["success"], "interaction_template.success")
        success_type = _text(success.get("type"), "interaction_template.success.type")
        success_contracts: dict[str, tuple[set[str], set[str]]] = {
            "stable_grasp": (
                {"type", "object_argument", "hand_argument"},
                {"palm_distance_m", "bilateral_contact_count", "lift_height_m", "stable_hold_s"},
            ),
            "full_object_containment": (
                {"type", "object_argument", "container_argument"},
                {"margin_m", "stable_hold_s"},
            ),
            "passive_mechanism_state": ({"type"}, {"joint_name", "threshold", "stable_hold_s"}),
            "articulation_position": (
                {"type"},
                {"object_argument", "desired_state", "joint_name", "threshold", "stable_hold_s"},
            ),
            "robot_region": ({"type"}, {"region_argument", "tolerance_m"}),
            "stable_support": (
                {"type"},
                {"object_argument", "support_argument", "margin_m", "stable_hold_s"},
            ),
        }
        if success_type not in success_contracts:
            raise TaskGenerationError(
                FailureCode.SCHEMA_VALIDATION_FAILED,
                f"Unsupported interaction success type {success_type!r}",
                stage="schema",
            )
        required_success, optional_success = success_contracts[success_type]
        _strict_keys(
            success,
            required=required_success,
            optional=optional_success,
            context="interaction_template.success",
        )
        return cls(
            template_id=_text(data["id"], "interaction_template.id"),
            object_category=_text(data["object_category"], "interaction_template.object_category"),
            semantic=semantic,
            status=status,
            parameters=parameters,
            preconditions=preconditions,
            effects=effects,
            navigation=navigation,
            phases=phases,
            sequence=sequence,
            uses_explicit_sequence=uses_explicit_sequence,
            success=success,
            valid_object_geometry=GeometryRange.from_dict(
                data.get("valid_object_geometry", {}), "interaction_template.valid_object_geometry"
            ),
            profile_id=(
                None
                if data.get("profile_id") in {None, ""}
                else _text(data["profile_id"], "interaction_template.profile_id")
            ),
            required_authoring=required_authoring,
            argument_categories=argument_categories,
            source_path=source_path,
        )

    @classmethod
    def from_path(cls, path: str | Path) -> "InteractionTemplate":
        resolved = Path(path).expanduser().resolve()
        return cls.from_dict(load_yaml_or_json(resolved), source_path=str(resolved))


@dataclass(frozen=True)
class SceneObject:
    name: str
    category: str
    pose: Pose
    body_name: str | None
    movable: bool
    articulated: bool
    graspable: bool
    container: bool
    support_surface: bool
    traversable: bool
    parent: str | None
    interaction_modes: tuple[str, ...]
    size_xyz_m: tuple[float, float, float] | None = None
    radius_m: float | None = None
    height_m: float | None = None
    pose_source: str = "mjcf_body"
    asset: str | None = None
    randomization_level: str = "C"
    support: str | None = None
    initial_state: str | None = None

    @classmethod
    def from_dict(cls, name: str, value: Any, context: str) -> "SceneObject":
        data = _mapping(value, context)
        _strict_keys(
            data,
            required={"category", "pose"},
            optional={
                "body_name",
                "movable",
                "articulated",
                "graspable",
                "container",
                "support_surface",
                "traversable",
                "parent",
                "interaction_modes",
                "size_xyz_m",
                "radius_m",
                "height_m",
                "pose_source",
                "asset",
                "randomization_level",
                "support",
                "initial_state",
            },
            context=context,
        )
        size = (
            None
            if data.get("size_xyz_m") is None
            else _vector(data["size_xyz_m"], 3, f"{context}.size_xyz_m")
        )
        radius = (
            None
            if data.get("radius_m") is None
            else _finite(data["radius_m"], f"{context}.radius_m")
        )
        height = (
            None
            if data.get("height_m") is None
            else _finite(data["height_m"], f"{context}.height_m")
        )
        modes = tuple(
            _text(item, f"{context}.interaction_modes[]")
            for item in (data.get("interaction_modes", []) or [])
        )
        level = _text(
            data.get("randomization_level", "C"), f"{context}.randomization_level"
        ).upper()
        if level not in {"A", "B", "C"}:
            raise TaskGenerationError(
                FailureCode.SCHEMA_VALIDATION_FAILED,
                f"{context}.randomization_level must be A, B, or C",
                stage="schema",
            )
        return cls(
            name=_text(name, f"{context}.name"),
            category=_text(data["category"], f"{context}.category"),
            pose=Pose.from_dict(data["pose"], f"{context}.pose"),
            body_name=(
                None
                if data.get("body_name") in {None, ""}
                else _text(data["body_name"], f"{context}.body_name")
            ),
            movable=_boolean(data.get("movable", False), f"{context}.movable"),
            articulated=_boolean(data.get("articulated", False), f"{context}.articulated"),
            graspable=_boolean(data.get("graspable", False), f"{context}.graspable"),
            container=_boolean(data.get("container", False), f"{context}.container"),
            support_surface=_boolean(
                data.get("support_surface", False), f"{context}.support_surface"
            ),
            traversable=_boolean(data.get("traversable", False), f"{context}.traversable"),
            parent=(
                None
                if data.get("parent") in {None, ""}
                else _text(data["parent"], f"{context}.parent")
            ),
            interaction_modes=modes,
            size_xyz_m=size,
            radius_m=radius,
            height_m=height,
            pose_source=_text(data.get("pose_source", "mjcf_body"), f"{context}.pose_source"),
            asset=(
                None
                if data.get("asset") in {None, ""}
                else _text(data["asset"], f"{context}.asset")
            ),
            randomization_level=level,
            support=(
                None
                if data.get("support") in {None, ""}
                else _text(data["support"], f"{context}.support")
            ),
            initial_state=(
                None
                if data.get("initial_state") in {None, ""}
                else _text(data["initial_state"], f"{context}.initial_state")
            ),
        )

    def to_object_frame(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "object_type": self.category,
            "position": list(self.pose.xyz),
            "quaternion_wxyz": list(self.pose.quaternion_wxyz),
            "pose_source": self.pose_source,
            "mjcf_body_name": self.body_name,
            "pose_editable": bool(self.body_name and self.movable),
        }

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "category": self.category,
            "pose": self.pose.to_dict(),
            "movable": self.movable,
            "articulated": self.articulated,
            "graspable": self.graspable,
            "container": self.container,
            "support_surface": self.support_surface,
            "traversable": self.traversable,
            "interaction_modes": list(self.interaction_modes),
            "pose_source": self.pose_source,
            "randomization_level": self.randomization_level,
        }
        optional = {
            "body_name": self.body_name,
            "parent": self.parent,
            "size_xyz_m": None if self.size_xyz_m is None else list(self.size_xyz_m),
            "radius_m": self.radius_m,
            "height_m": self.height_m,
            "asset": self.asset,
            "support": self.support,
            "initial_state": self.initial_state,
        }
        result.update({key: value for key, value in optional.items() if value is not None})
        return result


@dataclass(frozen=True)
class SceneInstance:
    scene_instance_id: str
    template_id: str
    base_mjcf_path: str
    scene_metadata_path: str
    robot_spawn: Pose
    objects: Mapping[str, SceneObject]
    template_hash: str
    asset_hashes: Mapping[str, str]
    sampler_seed: int
    sampler_attempt: int = 1
    provenance: Mapping[str, Any] = field(default_factory=dict)
    derived_scene_metadata_path: str | None = None
    mechanism_dependencies: Mapping[str, Any] = field(default_factory=dict)
    source_path: str = ""

    @classmethod
    def from_dict(cls, value: Any, *, source_path: str = "") -> "SceneInstance":
        data = _mapping(value, "scene_instance")
        _strict_keys(
            data,
            required={
                "schema",
                "scene_instance_id",
                "template_id",
                "base_scene",
                "robot_spawn",
                "objects",
                "template_hash",
                "asset_hashes",
                "sampler_seed",
            },
            optional={
                "sampler_attempt",
                "provenance",
                "derived_scene_metadata",
                "mechanism_dependencies",
            },
            context="scene_instance",
        )
        if data["schema"] != SCENE_INSTANCE_SCHEMA:
            raise TaskGenerationError(
                FailureCode.SCHEMA_MISMATCH,
                f"Expected {SCENE_INSTANCE_SCHEMA}, got {data['schema']!r}",
                stage="schema",
            )
        base = _mapping(data["base_scene"], "scene_instance.base_scene")
        _strict_keys(
            base,
            required={"mjcf_path", "metadata_path"},
            optional=set(),
            context="scene_instance.base_scene",
        )
        raw_objects = _mapping(data["objects"], "scene_instance.objects")
        objects = {
            str(name): SceneObject.from_dict(str(name), item, f"scene_instance.objects.{name}")
            for name, item in raw_objects.items()
        }
        for obj in objects.values():
            if obj.parent is not None and obj.parent not in objects:
                raise TaskGenerationError(
                    FailureCode.UNKNOWN_OBJECT,
                    f"Object {obj.name!r} has unknown parent {obj.parent!r}",
                    stage="schema",
                )
            if obj.support is not None and obj.support not in objects:
                raise TaskGenerationError(
                    FailureCode.UNKNOWN_OBJECT,
                    f"Object {obj.name!r} has unknown support {obj.support!r}",
                    stage="schema",
                )
        hashes = {
            str(key): _text(item, f"scene_instance.asset_hashes.{key}")
            for key, item in _mapping(data["asset_hashes"], "scene_instance.asset_hashes").items()
        }
        try:
            seed = int(data["sampler_seed"])
            attempt = int(data.get("sampler_attempt", 1))
        except (TypeError, ValueError) as exc:
            raise TaskGenerationError(
                FailureCode.SCHEMA_VALIDATION_FAILED,
                "scene_instance sampler seed/attempt must be integers",
                stage="schema",
            ) from exc
        if attempt < 1:
            raise TaskGenerationError(
                FailureCode.SCHEMA_VALIDATION_FAILED,
                "scene_instance.sampler_attempt must be positive",
                stage="schema",
            )
        provenance = _mapping(data.get("provenance", {}), "scene_instance.provenance")
        mechanism_dependencies = _mapping(
            data.get("mechanism_dependencies", {}), "scene_instance.mechanism_dependencies"
        )
        return cls(
            scene_instance_id=_text(data["scene_instance_id"], "scene_instance.scene_instance_id"),
            template_id=_text(data["template_id"], "scene_instance.template_id"),
            base_mjcf_path=_text(base["mjcf_path"], "scene_instance.base_scene.mjcf_path"),
            scene_metadata_path=_text(
                base["metadata_path"], "scene_instance.base_scene.metadata_path"
            ),
            robot_spawn=Pose.from_dict(data["robot_spawn"], "scene_instance.robot_spawn"),
            objects=objects,
            template_hash=_text(data["template_hash"], "scene_instance.template_hash"),
            asset_hashes=hashes,
            sampler_seed=seed,
            sampler_attempt=attempt,
            provenance=provenance,
            derived_scene_metadata_path=(
                None
                if data.get("derived_scene_metadata") in {None, ""}
                else _text(data["derived_scene_metadata"], "scene_instance.derived_scene_metadata")
            ),
            mechanism_dependencies=mechanism_dependencies,
            source_path=source_path,
        )

    @classmethod
    def from_path(cls, path: str | Path) -> "SceneInstance":
        resolved = Path(path).expanduser().resolve()
        return cls.from_dict(load_yaml_or_json(resolved), source_path=str(resolved))

    def to_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "schema": SCENE_INSTANCE_SCHEMA,
            "scene_instance_id": self.scene_instance_id,
            "template_id": self.template_id,
            "base_scene": {
                "mjcf_path": self.base_mjcf_path,
                "metadata_path": self.scene_metadata_path,
            },
            "robot_spawn": self.robot_spawn.to_dict(),
            "objects": {name: obj.to_dict() for name, obj in self.objects.items()},
            "template_hash": self.template_hash,
            "asset_hashes": dict(self.asset_hashes),
            "sampler_seed": self.sampler_seed,
            "sampler_attempt": self.sampler_attempt,
            "provenance": dict(self.provenance),
        }
        if self.derived_scene_metadata_path is not None:
            result["derived_scene_metadata"] = self.derived_scene_metadata_path
        if self.mechanism_dependencies:
            result["mechanism_dependencies"] = dict(self.mechanism_dependencies)
        return result


def _bounds2(value: Any, context: str) -> tuple[float, float]:
    bounds = _vector(value, 2, context)
    if bounds[1] < bounds[0]:
        raise TaskGenerationError(
            FailureCode.SCHEMA_VALIDATION_FAILED,
            f"{context} maximum is below minimum",
            stage="schema",
        )
    return bounds  # type: ignore[return-value]


@dataclass(frozen=True)
class SceneSpawnRegion:
    region_type: str
    x: tuple[float, float]
    y: tuple[float, float]
    z: float
    yaw_deg: tuple[float, float]

    @classmethod
    def from_dict(cls, value: Any, context: str) -> "SceneSpawnRegion":
        data = _mapping(value, context)
        _strict_keys(
            data, required={"type", "x", "y", "z", "yaw_deg"}, optional=set(), context=context
        )
        region_type = _text(data["type"], f"{context}.type")
        if region_type != "floor_rect":
            raise TaskGenerationError(
                FailureCode.SCHEMA_VALIDATION_FAILED,
                f"{context}.type must be floor_rect in v1",
                stage="schema",
            )
        return cls(
            region_type,
            _bounds2(data["x"], f"{context}.x"),
            _bounds2(data["y"], f"{context}.y"),
            _finite(data["z"], f"{context}.z"),
            _bounds2(data["yaw_deg"], f"{context}.yaw_deg"),
        )


@dataclass(frozen=True)
class SceneObjectSlot:
    object_name: str
    categories: tuple[str, ...]
    randomization_level: str
    x: tuple[float, float]
    y: tuple[float, float]
    z: float
    yaw_deg: tuple[float, float]
    support: str | None

    @classmethod
    def from_dict(cls, value: Any, context: str) -> "SceneObjectSlot":
        data = _mapping(value, context)
        _strict_keys(
            data,
            required={"object", "categories", "randomization_level", "placement"},
            optional={"support"},
            context=context,
        )
        categories_raw = data["categories"]
        if not isinstance(categories_raw, list) or not categories_raw:
            raise TaskGenerationError(
                FailureCode.SCHEMA_VALIDATION_FAILED,
                f"{context}.categories must be a non-empty list",
                stage="schema",
            )
        level = _text(data["randomization_level"], f"{context}.randomization_level").upper()
        if level not in {"A", "B", "C"}:
            raise TaskGenerationError(
                FailureCode.SCHEMA_VALIDATION_FAILED,
                f"{context}.randomization_level must be A, B, or C",
                stage="schema",
            )
        placement = _mapping(data["placement"], f"{context}.placement")
        _strict_keys(
            placement,
            required={"x", "y", "z", "yaw_deg"},
            optional=set(),
            context=f"{context}.placement",
        )
        x = _bounds2(placement["x"], f"{context}.placement.x")
        y = _bounds2(placement["y"], f"{context}.placement.y")
        yaw = _bounds2(placement["yaw_deg"], f"{context}.placement.yaw_deg")
        if level == "C" and (x[0] != x[1] or y[0] != y[1] or yaw[0] != yaw[1]):
            raise TaskGenerationError(
                FailureCode.SCHEMA_VALIDATION_FAILED,
                f"{context} structural Level C object cannot be randomized",
                stage="schema",
            )
        return cls(
            object_name=_text(data["object"], f"{context}.object"),
            categories=tuple(_text(item, f"{context}.categories[]") for item in categories_raw),
            randomization_level=level,
            x=x,
            y=y,
            z=_finite(placement["z"], f"{context}.placement.z"),
            yaw_deg=yaw,
            support=(
                None
                if data.get("support") in {None, ""}
                else _text(data["support"], f"{context}.support")
            ),
        )


@dataclass(frozen=True)
class SceneTemplate:
    template_id: str
    base_mjcf_path: str
    scene_metadata_path: str
    reference_scene_instance: str
    human_confirmed: bool
    robot_start: SceneSpawnRegion
    object_slots: tuple[SceneObjectSlot, ...]
    max_sample_attempts: int
    minimum_navigation_clearance_m: float = 0.0
    maximum_initial_route_turn_deg: float = 180.0
    maximum_target_bearing_deg: float = 180.0
    source_path: str = ""

    @classmethod
    def from_dict(cls, value: Any, *, source_path: str = "") -> "SceneTemplate":
        data = _mapping(value, "scene_template")
        _strict_keys(
            data,
            required={
                "schema",
                "id",
                "human_confirmed",
                "base_mjcf",
                "reference_scene_instance",
                "spawn_regions",
                "object_slots",
            },
            optional={"validation"},
            context="scene_template",
        )
        if data["schema"] != SCENE_TEMPLATE_SCHEMA:
            raise TaskGenerationError(
                FailureCode.SCHEMA_MISMATCH,
                f"Expected {SCENE_TEMPLATE_SCHEMA}, got {data['schema']!r}",
                stage="schema",
            )
        base = _mapping(data["base_mjcf"], "scene_template.base_mjcf")
        _strict_keys(
            base,
            required={"path", "metadata_path"},
            optional=set(),
            context="scene_template.base_mjcf",
        )
        regions = _mapping(data["spawn_regions"], "scene_template.spawn_regions")
        _strict_keys(
            regions,
            required={"robot_start"},
            optional=set(),
            context="scene_template.spawn_regions",
        )
        raw_slots = data["object_slots"]
        if not isinstance(raw_slots, list):
            raise TaskGenerationError(
                FailureCode.SCHEMA_VALIDATION_FAILED,
                "scene_template.object_slots must be a list",
                stage="schema",
            )
        validation = _mapping(data.get("validation", {}), "scene_template.validation")
        _strict_keys(
            validation,
            required=set(),
            optional={
                "max_sample_attempts",
                "minimum_navigation_clearance_m",
                "maximum_initial_route_turn_deg",
                "maximum_target_bearing_deg",
            },
            context="scene_template.validation",
        )
        attempts = int(validation.get("max_sample_attempts", 50))
        if attempts < 1:
            raise TaskGenerationError(
                FailureCode.SCHEMA_VALIDATION_FAILED,
                "scene_template.validation.max_sample_attempts must be positive",
                stage="schema",
            )
        minimum_navigation_clearance_m = _finite(
            validation.get("minimum_navigation_clearance_m", 0.0),
            "scene_template.validation.minimum_navigation_clearance_m",
        )
        if minimum_navigation_clearance_m < 0.0:
            raise TaskGenerationError(
                FailureCode.SCHEMA_VALIDATION_FAILED,
                "scene_template.validation.minimum_navigation_clearance_m must be non-negative",
                stage="schema",
            )
        maximum_initial_route_turn_deg = _finite(
            validation.get("maximum_initial_route_turn_deg", 180.0),
            "scene_template.validation.maximum_initial_route_turn_deg",
        )
        maximum_target_bearing_deg = _finite(
            validation.get("maximum_target_bearing_deg", 180.0),
            "scene_template.validation.maximum_target_bearing_deg",
        )
        for field_name, value_deg in (
            ("maximum_initial_route_turn_deg", maximum_initial_route_turn_deg),
            ("maximum_target_bearing_deg", maximum_target_bearing_deg),
        ):
            if not 0.0 < value_deg <= 180.0:
                raise TaskGenerationError(
                    FailureCode.SCHEMA_VALIDATION_FAILED,
                    f"scene_template.validation.{field_name} must be in (0, 180]",
                    stage="schema",
                )
        confirmed = data["human_confirmed"]
        if not isinstance(confirmed, bool):
            raise TaskGenerationError(
                FailureCode.SCHEMA_VALIDATION_FAILED,
                "scene_template.human_confirmed must be boolean",
                stage="schema",
            )
        return cls(
            template_id=_text(data["id"], "scene_template.id"),
            base_mjcf_path=_text(base["path"], "scene_template.base_mjcf.path"),
            scene_metadata_path=_text(
                base["metadata_path"], "scene_template.base_mjcf.metadata_path"
            ),
            reference_scene_instance=_text(
                data["reference_scene_instance"], "scene_template.reference_scene_instance"
            ),
            human_confirmed=confirmed,
            robot_start=SceneSpawnRegion.from_dict(
                regions["robot_start"], "scene_template.spawn_regions.robot_start"
            ),
            object_slots=tuple(
                SceneObjectSlot.from_dict(item, f"scene_template.object_slots[{index}]")
                for index, item in enumerate(raw_slots)
            ),
            max_sample_attempts=attempts,
            minimum_navigation_clearance_m=minimum_navigation_clearance_m,
            maximum_initial_route_turn_deg=maximum_initial_route_turn_deg,
            maximum_target_bearing_deg=maximum_target_bearing_deg,
            source_path=source_path,
        )

    @classmethod
    def from_path(cls, path: str | Path) -> "SceneTemplate":
        resolved = Path(path).expanduser().resolve()
        return cls.from_dict(load_yaml_or_json(resolved), source_path=str(resolved))


@dataclass(frozen=True)
class TaskGoal:
    scene_instance: str
    goals: tuple[Predicate, ...]
    goal_id: str = "task_goal"
    source_path: str = ""

    @classmethod
    def from_dict(cls, value: Any, *, source_path: str = "") -> "TaskGoal":
        data = _mapping(value, "task_goal")
        _strict_keys(
            data,
            required={"schema", "scene_instance", "goals"},
            optional={"id", "description"},
            context="task_goal",
        )
        if data["schema"] != TASK_GOAL_SCHEMA:
            raise TaskGenerationError(
                FailureCode.SCHEMA_MISMATCH,
                f"Expected {TASK_GOAL_SCHEMA}, got {data['schema']!r}",
                stage="schema",
            )
        raw_goals = data["goals"]
        if not isinstance(raw_goals, list) or not raw_goals:
            raise TaskGenerationError(
                FailureCode.SCHEMA_VALIDATION_FAILED,
                "task_goal.goals must be a non-empty list",
                stage="schema",
            )
        return cls(
            scene_instance=_text(data["scene_instance"], "task_goal.scene_instance"),
            goals=tuple(
                Predicate.from_dict(item, f"task_goal.goals[{index}]")
                for index, item in enumerate(raw_goals)
            ),
            goal_id=_text(data.get("id", "task_goal"), "task_goal.id"),
            source_path=source_path,
        )

    @classmethod
    def from_path(cls, path: str | Path) -> "TaskGoal":
        resolved = Path(path).expanduser().resolve()
        return cls.from_dict(load_yaml_or_json(resolved), source_path=str(resolved))


@dataclass(frozen=True)
class InteractionCall:
    semantic: InteractionSemantic
    arguments: Mapping[str, str]

    @classmethod
    def from_dict(cls, value: Any, context: str) -> "InteractionCall":
        data = _mapping(value, context)
        _strict_keys(
            data,
            required={"op"},
            optional={"object", "target", "hand", "effector", "region", "template"},
            context=context,
        )
        try:
            semantic = InteractionSemantic(_text(data.pop("op"), f"{context}.op"))
        except ValueError as exc:
            raise TaskGenerationError(
                FailureCode.UNKNOWN_INTERACTION,
                f"Unsupported interaction {value.get('op')!r}",
                stage="schema",
            ) from exc
        return cls(
            semantic, {str(key): _text(item, f"{context}.{key}") for key, item in data.items()}
        )


@dataclass(frozen=True)
class SemanticTask:
    scene_instance: str
    steps: tuple[InteractionCall, ...]
    task_id: str = "semantic_task"
    source_path: str = ""
    description: str = ""

    @classmethod
    def from_dict(cls, value: Any, *, source_path: str = "") -> "SemanticTask":
        data = _mapping(value, "semantic_task")
        _strict_keys(
            data,
            required={"schema", "scene_instance", "steps"},
            optional={"id", "description"},
            context="semantic_task",
        )
        if data["schema"] != SEMANTIC_TASK_SCHEMA:
            raise TaskGenerationError(
                FailureCode.SCHEMA_MISMATCH,
                f"Expected {SEMANTIC_TASK_SCHEMA}, got {data['schema']!r}",
                stage="schema",
            )
        if not isinstance(data["steps"], list) or not data["steps"]:
            raise TaskGenerationError(
                FailureCode.SCHEMA_VALIDATION_FAILED,
                "semantic_task.steps must be a non-empty list",
                stage="schema",
            )
        return cls(
            scene_instance=_text(data["scene_instance"], "semantic_task.scene_instance"),
            steps=tuple(
                InteractionCall.from_dict(item, f"semantic_task.steps[{index}]")
                for index, item in enumerate(data["steps"])
            ),
            task_id=_text(data.get("id", "semantic_task"), "semantic_task.id"),
            source_path=source_path,
            description=_text(data["description"], "semantic_task.description")
            if data.get("description")
            else "",
        )

    @classmethod
    def from_path(cls, path: str | Path) -> "SemanticTask":
        resolved = Path(path).expanduser().resolve()
        return cls.from_dict(load_yaml_or_json(resolved), source_path=str(resolved))
