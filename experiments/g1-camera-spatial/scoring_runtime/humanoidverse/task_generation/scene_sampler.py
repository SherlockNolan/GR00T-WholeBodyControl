"""Reproducible, level-aware sampling for human-confirmed scene templates."""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import random
import tempfile
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping

import yaml

from .schemas import (
    FailureCode,
    Pose,
    SceneInstance,
    SceneObject,
    SceneTemplate,
    TaskGenerationError,
)


def sha256_file(path: str | Path) -> str:
    resolved = Path(path).expanduser().resolve()
    digest = hashlib.sha256()
    with resolved.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_hash(value: Any) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode(
        "utf-8"
    )
    return hashlib.sha256(encoded).hexdigest()


def _resolve(value: str, *, repo_root: Path, source_path: str = "") -> Path:
    path = Path(value).expanduser()
    if path.is_absolute():
        return path.resolve()
    repository_candidate = (repo_root / path).resolve()
    if repository_candidate.exists() or not source_path:
        return repository_candidate
    return (Path(source_path).parent / path).resolve()


def _uniform(rng: random.Random, bounds: tuple[float, float]) -> float:
    return bounds[0] if bounds[0] == bounds[1] else rng.uniform(bounds[0], bounds[1])


def _update_named_poses(node: Any, poses: Mapping[str, Pose]) -> None:
    if isinstance(node, list):
        for item in node:
            _update_named_poses(item, poses)
        return
    if not isinstance(node, dict):
        return
    name = str(node.get("name", ""))
    if name in poses and isinstance(node.get("pose"), dict):
        pose = node["pose"]
        if "position" in pose:
            pose["position"] = list(poses[name].xyz)
        if "xyz" in pose:
            pose["xyz"] = list(poses[name].xyz)
        if "quaternion" in pose:
            pose["quaternion"] = list(poses[name].quaternion_wxyz)
        if "quaternion_wxyz" in pose:
            pose["quaternion_wxyz"] = list(poses[name].quaternion_wxyz)
        if "yaw_rad" in pose:
            pose["yaw_rad"] = poses[name].yaw_rad
    for value in node.values():
        _update_named_poses(value, poses)


def _update_world_containment_bounds(node: Any, poses: Mapping[str, Pose]) -> None:
    """Move legacy world-frame containment AABBs with their named target.

    Some established task metadata stores a placement target pose and its
    containment box directly in world coordinates. Scene sampling already
    moves the target pose with its parent asset; apply that same planar rigid
    transform to the eight containment corners before the pose is overwritten.
    Object-frame containment records are already invariant and are untouched.
    """

    if isinstance(node, list):
        for item in node:
            _update_world_containment_bounds(item, poses)
        return
    if not isinstance(node, dict):
        return
    name = str(node.get("name", ""))
    raw_pose = node.get("pose")
    containment = node.get("containment")
    if (
        name in poses
        and isinstance(raw_pose, dict)
        and isinstance(containment, dict)
        and not str(containment.get("frame", "")).strip()
        and "min" in containment
        and "max" in containment
    ):
        old_xyz = raw_pose.get("position", raw_pose.get("xyz"))
        old_quaternion = raw_pose.get("quaternion", raw_pose.get("quaternion_wxyz"))
        if old_xyz is not None and old_quaternion is not None:
            old_xyz = [float(value) for value in old_xyz]
            old_quaternion = [float(value) for value in old_quaternion]
            old_yaw = math.atan2(
                2.0
                * (old_quaternion[0] * old_quaternion[3] + old_quaternion[1] * old_quaternion[2]),
                1.0
                - 2.0
                * (old_quaternion[2] * old_quaternion[2] + old_quaternion[3] * old_quaternion[3]),
            )
            new_pose = poses[name]
            delta_yaw = new_pose.yaw_rad - old_yaw
            cosine, sine = math.cos(delta_yaw), math.sin(delta_yaw)
            lower = [float(value) for value in containment["min"]]
            upper = [float(value) for value in containment["max"]]
            transformed: list[list[float]] = []
            for x in (lower[0], upper[0]):
                for y in (lower[1], upper[1]):
                    for z in (lower[2], upper[2]):
                        dx, dy = x - old_xyz[0], y - old_xyz[1]
                        transformed.append(
                            [
                                new_pose.xyz[0] + cosine * dx - sine * dy,
                                new_pose.xyz[1] + sine * dx + cosine * dy,
                                new_pose.xyz[2] + (z - old_xyz[2]),
                            ]
                        )
            containment["min"] = [min(point[axis] for point in transformed) for axis in range(3)]
            containment["max"] = [max(point[axis] for point in transformed) for axis in range(3)]
            containment["frame"] = "world"
    for value in node.values():
        _update_world_containment_bounds(value, poses)


def write_derived_scene_metadata(
    source_path: str | Path,
    output_path: str | Path,
    *,
    robot_spawn: Pose,
    objects: Mapping[str, SceneObject],
    scene_instance_id: str,
) -> Path:
    source = Path(source_path).expanduser().resolve()
    destination = Path(output_path).expanduser().resolve()
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise TaskGenerationError(
            FailureCode.EXTERNAL_ARTIFACT_MISSING,
            f"Cannot load source scene metadata {source}: {exc}",
            stage="scene_sampler",
        ) from exc
    payload = copy.deepcopy(payload)
    robot = payload.setdefault("robot_state", {}).setdefault("root", {})
    robot["position"] = list(robot_spawn.xyz)
    robot["quaternion"] = list(robot_spawn.quaternion_wxyz)
    from .scene_graph import compose_pose

    poses: dict[str, Pose] = {}
    resolving: set[str] = set()

    def world_pose(name: str) -> Pose:
        if name in poses:
            return poses[name]
        if name in resolving:
            raise TaskGenerationError(
                FailureCode.SCHEMA_VALIDATION_FAILED,
                f"Object-parent cycle while deriving metadata at {name!r}",
                stage="scene_sampler",
            )
        resolving.add(name)
        obj = objects[name]
        pose = obj.pose if obj.parent is None else compose_pose(world_pose(obj.parent), obj.pose)
        resolving.remove(name)
        poses[name] = pose
        return pose

    for object_name in objects:
        world_pose(object_name)
    _update_world_containment_bounds(payload, poses)
    _update_named_poses(payload, poses)
    payload["task_generation_provenance"] = {
        "schema": "g1_scene_metadata_derivation_v1",
        "scene_instance_id": scene_instance_id,
        "source_metadata": str(source),
        "initialization_only": True,
        "runtime_state_override_allowed": False,
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=str(destination.parent)
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, ensure_ascii=False)
            stream.write("\n")
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination


def sample_scene_instance(
    template: SceneTemplate,
    *,
    seed: int,
    attempt: int,
    repo_root: str | Path,
    output_directory: str | Path | None = None,
) -> SceneInstance:
    if not template.human_confirmed:
        raise TaskGenerationError(
            FailureCode.SCENE_TEMPLATE_UNCONFIRMED,
            f"Scene template {template.template_id!r} is not human-confirmed",
            stage="scene_sampler",
        )
    root = Path(repo_root).expanduser().resolve()
    reference_path = _resolve(
        template.reference_scene_instance, repo_root=root, source_path=template.source_path
    )
    reference = SceneInstance.from_path(reference_path)
    rng = random.Random((int(seed) << 32) ^ int(attempt))
    robot_region = template.robot_start
    robot_yaw = math.radians(_uniform(rng, robot_region.yaw_deg))
    robot_spawn = Pose(
        (_uniform(rng, robot_region.x), _uniform(rng, robot_region.y), robot_region.z),
        (math.cos(robot_yaw / 2.0), 0.0, 0.0, math.sin(robot_yaw / 2.0)),
    )
    objects = dict(reference.objects)
    seen: set[str] = set()
    for slot in template.object_slots:
        if slot.object_name in seen:
            raise TaskGenerationError(
                FailureCode.SCHEMA_VALIDATION_FAILED,
                f"Scene template duplicates object slot {slot.object_name!r}",
                stage="scene_sampler",
            )
        seen.add(slot.object_name)
        if slot.object_name not in objects:
            raise TaskGenerationError(
                FailureCode.UNKNOWN_OBJECT,
                f"Template slot refers to unknown reference object {slot.object_name!r}",
                stage="scene_sampler",
            )
        obj = objects[slot.object_name]
        if obj.category not in slot.categories:
            raise TaskGenerationError(
                FailureCode.SCHEMA_VALIDATION_FAILED,
                f"Object {obj.name!r} category {obj.category!r} is not allowed in its slot",
                stage="scene_sampler",
            )
        if obj.parent is not None:
            raise TaskGenerationError(
                FailureCode.SCHEMA_VALIDATION_FAILED,
                f"v1 sampler cannot randomize child frame {obj.name!r}; randomize its physical root",
                stage="scene_sampler",
            )
        yaw = math.radians(_uniform(rng, slot.yaw_deg))
        objects[obj.name] = replace(
            obj,
            pose=Pose(
                (_uniform(rng, slot.x), _uniform(rng, slot.y), slot.z),
                (math.cos(yaw / 2.0), 0.0, 0.0, math.sin(yaw / 2.0)),
            ),
            randomization_level=slot.randomization_level,
            support=slot.support,
        )
    template_path = Path(template.source_path).resolve()
    template_hash = sha256_file(template_path)
    identity = canonical_hash(
        {
            "template_hash": template_hash,
            "seed": int(seed),
            "attempt": int(attempt),
            "robot_spawn": robot_spawn.to_dict(),
            "objects": {name: obj.to_dict() for name, obj in sorted(objects.items())},
        }
    )
    instance_id = f"{template.template_id}_{identity[:16]}"
    source_mjcf = _resolve(
        template.base_mjcf_path, repo_root=root, source_path=template.source_path
    )
    source_metadata = _resolve(
        template.scene_metadata_path, repo_root=root, source_path=template.source_path
    )
    for label, path in (("base MJCF", source_mjcf), ("scene metadata", source_metadata)):
        if not path.is_file():
            raise TaskGenerationError(
                FailureCode.EXTERNAL_ARTIFACT_MISSING,
                f"Scene template {label} is unavailable: {path}",
                stage="scene_sampler",
            )
    metadata_path = source_metadata
    derived_path: Path | None = None
    if output_directory is not None:
        directory = Path(output_directory).expanduser().resolve()
        derived_path = directory / f"{instance_id}.scene_metadata.json"
        metadata_path = write_derived_scene_metadata(
            source_metadata,
            derived_path,
            robot_spawn=robot_spawn,
            objects=objects,
            scene_instance_id=instance_id,
        )
    hashes = dict(reference.asset_hashes)
    hashes.update(
        {
            "scene_mjcf": sha256_file(source_mjcf),
            "source_scene_metadata": sha256_file(source_metadata),
            "derived_scene_metadata": sha256_file(metadata_path),
        }
    )
    return SceneInstance(
        scene_instance_id=instance_id,
        template_id=template.template_id,
        base_mjcf_path=str(source_mjcf),
        scene_metadata_path=str(metadata_path),
        robot_spawn=robot_spawn,
        objects=objects,
        template_hash=template_hash,
        asset_hashes=hashes,
        sampler_seed=int(seed),
        sampler_attempt=int(attempt),
        provenance={
            "schema": "g1_scene_sampler_provenance_v1",
            "reference_scene_instance": str(reference_path),
            "sample_identity_hash": identity,
        },
        derived_scene_metadata_path=None if derived_path is None else str(derived_path),
        mechanism_dependencies=reference.mechanism_dependencies,
    )


def write_scene_instance(instance: SceneInstance, output_path: str | Path) -> Path:
    destination = Path(output_path).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=str(destination.parent)
    )
    temporary = Path(temporary_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            yaml.safe_dump(instance.to_dict(), stream, sort_keys=False, allow_unicode=True)
        os.replace(temporary, destination)
    finally:
        temporary.unlink(missing_ok=True)
    return destination
