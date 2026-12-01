"""Semantic scene graph built from a validated scene instance."""

from __future__ import annotations

import math
from typing import Iterable

import numpy as np

from .schemas import (
    FailureCode,
    InteractionCall,
    Pose,
    Predicate,
    SceneInstance,
    SceneObject,
    TaskGenerationError,
)


def _quat_multiply(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.asarray(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        dtype=np.float64,
    )


def _quat_rotate(quaternion_wxyz: Iterable[float], vector: Iterable[float]) -> np.ndarray:
    q = np.asarray(tuple(quaternion_wxyz), dtype=np.float64)
    v = np.asarray(tuple(vector), dtype=np.float64)
    w = q[0]
    xyz = q[1:]
    return 2.0 * np.dot(xyz, v) * xyz + (w * w - np.dot(xyz, xyz)) * v + 2.0 * w * np.cross(xyz, v)


def compose_pose(parent: Pose, child: Pose) -> Pose:
    position = np.asarray(parent.xyz, dtype=np.float64) + _quat_rotate(
        parent.quaternion_wxyz, child.xyz
    )
    quaternion = _quat_multiply(
        np.asarray(parent.quaternion_wxyz, dtype=np.float64),
        np.asarray(child.quaternion_wxyz, dtype=np.float64),
    )
    quaternion /= np.linalg.norm(quaternion)
    return Pose(tuple(position.tolist()), tuple(quaternion.tolist()))  # type: ignore[arg-type]


def relative_pose(parent: Pose, child: Pose) -> Pose:
    """Express a world pose in an immutable parent/base coordinate frame."""

    parent_q = np.asarray(parent.quaternion_wxyz, dtype=np.float64)
    parent_inverse = parent_q * np.asarray([1.0, -1.0, -1.0, -1.0])
    position = _quat_rotate(
        parent_inverse,
        np.asarray(child.xyz, dtype=np.float64) - np.asarray(parent.xyz, dtype=np.float64),
    )
    quaternion = _quat_multiply(
        parent_inverse,
        np.asarray(child.quaternion_wxyz, dtype=np.float64),
    )
    quaternion /= np.linalg.norm(quaternion)
    return Pose(tuple(position.tolist()), tuple(quaternion.tolist()))  # type: ignore[arg-type]


class SceneGraph:
    def __init__(self, instance: SceneInstance) -> None:
        self.instance = instance
        self._objects = dict(instance.objects)

    def get_object(self, name: str) -> SceneObject:
        try:
            return self._objects[str(name)]
        except KeyError as exc:
            raise TaskGenerationError(
                FailureCode.UNKNOWN_OBJECT,
                f"Scene has no object named {name!r}",
                stage="scene_graph",
                details={"object": str(name)},
            ) from exc

    def objects_by_category(self, category: str) -> list[SceneObject]:
        return [obj for obj in self._objects.values() if obj.category == str(category)]

    def find_graspable_objects(self) -> list[SceneObject]:
        return [obj for obj in self._objects.values() if obj.graspable]

    def find_containers(self) -> list[SceneObject]:
        return [obj for obj in self._objects.values() if obj.container]

    def find_support_surfaces(self) -> list[SceneObject]:
        return [obj for obj in self._objects.values() if obj.support_surface]

    def find_interactions(self, semantic: str) -> list[SceneObject]:
        return [obj for obj in self._objects.values() if str(semantic) in obj.interaction_modes]

    def world_pose(self, name: str) -> Pose:
        obj = self.get_object(name)
        if obj.parent is None:
            return obj.pose
        return compose_pose(self.world_pose(obj.parent), obj.pose)

    def asset_base_name(self, name: str) -> str:
        """Return the top-level scene object that owns an articulated part."""

        current = self.get_object(name)
        while current.parent is not None:
            current = self.get_object(current.parent)
        return str(current.name)

    def canonical_binding_pose(
        self, object_name: str, object_relative_pose: Pose
    ) -> tuple[str, Pose, Pose]:
        """Convert an interaction-part-relative point to the asset base frame.

        The returned tuple is ``(base_name, base_relative_pose, world_pose)``.
        Runtime compensation must reconstruct the target from the first two;
        the articulated child pose is used only once during compilation.
        """

        world = self.resolve_object_relative_pose(object_name, object_relative_pose)
        base_name = self.asset_base_name(object_name)
        return base_name, relative_pose(self.world_pose(base_name), world), world

    def resolve_object_relative_pose(self, object_name: str, relative_pose: Pose) -> Pose:
        return compose_pose(self.world_pose(object_name), relative_pose)

    def interaction_root_pose(
        self,
        object_name: str,
        relative_xyz: Iterable[float],
        yaw_mode: str,
        *,
        preserve_root_z: float,
        yaw_offset_deg: float = 0.0,
    ) -> Pose:
        obj_pose = self.world_pose(object_name)
        offset = _quat_rotate(obj_pose.quaternion_wxyz, relative_xyz)
        position = np.asarray(obj_pose.xyz, dtype=np.float64) + offset
        position[2] = float(preserve_root_z)
        if yaw_mode == "face_object":
            yaw = math.atan2(obj_pose.xyz[1] - position[1], obj_pose.xyz[0] - position[0])
        elif yaw_mode == "object_yaw":
            yaw = obj_pose.yaw_rad
        elif yaw_mode == "fixed_world":
            yaw = 0.0
        else:
            raise TaskGenerationError(
                FailureCode.SCHEMA_VALIDATION_FAILED,
                f"Unsupported yaw mode {yaw_mode!r}",
                stage="scene_graph",
            )
        yaw += math.radians(float(yaw_offset_deg))
        return Pose(
            (float(position[0]), float(position[1]), float(position[2])),
            (math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)),
        )

    def object_frames(self) -> list[dict]:
        frames = []
        for name, obj in self._objects.items():
            pose = self.world_pose(name)
            frame = obj.to_object_frame()
            frame["position"] = list(pose.xyz)
            frame["quaternion_wxyz"] = list(pose.quaternion_wxyz)
            frame["parent_object_name"] = obj.parent
            frame["binding_base_object_name"] = self.asset_base_name(name)
            frame["binding_frame_kind"] = "asset_base_rigid_frame_v1"
            frames.append(frame)
        return frames

    def mechanism_effects_for_call(self, call: InteractionCall) -> tuple[Predicate, ...]:
        """Return symbolic state transitions declared by scene metadata.

        A mechanism dependency is scene semantics, not controller behavior.  It
        lets a pedal press declare that a passive bin lid becomes open while
        the physical rollout remains responsible for proving that transition.
        """

        effects: list[Predicate] = []
        for affected_object, transitions in self.instance.mechanism_dependencies.items():
            if not isinstance(transitions, dict):
                raise TaskGenerationError(
                    FailureCode.SCHEMA_VALIDATION_FAILED,
                    f"Mechanism dependencies for {affected_object!r} must be a mapping",
                    stage="scene_graph",
                )
            self.get_object(affected_object)
            for desired_state, raw in transitions.items():
                if not isinstance(raw, dict) or set(raw) != {"requires_interaction"}:
                    raise TaskGenerationError(
                        FailureCode.SCHEMA_VALIDATION_FAILED,
                        f"Mechanism transition {affected_object}.{desired_state} must contain only requires_interaction",
                        stage="scene_graph",
                    )
                required = raw["requires_interaction"]
                if not isinstance(required, dict) or "op" not in required:
                    raise TaskGenerationError(
                        FailureCode.SCHEMA_VALIDATION_FAILED,
                        f"Mechanism transition {affected_object}.{desired_state} has an invalid interaction",
                        stage="scene_graph",
                    )
                if str(required["op"]) != call.semantic.value:
                    continue
                expected = {str(key): str(value) for key, value in required.items() if key != "op"}
                if all(call.arguments.get(key) == value for key, value in expected.items()):
                    effects.append(Predicate(str(desired_state), {"object": str(affected_object)}))
        return tuple(effects)
