"""Atomic per-episode rolling cache and batched independent causal chains."""

from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np
import torch


KEYS = (
    "g1_spatial_previous_chunk_aligned_action",
    "g1_spatial_previous_chunk_valid_mask",
    "g1_spatial_previous_chunk_available",
)
GROUPS = {
    "future_heading_xy_world_z_key_pos": 18,
    "future_heading_key_rot": 24,
    "extra_control_target": 20,
}


def merge_observations(observations):
    def merge(values):
        first = values[0]
        if isinstance(first, dict):
            if any(set(v) != set(first) for v in values):
                raise ValueError("Batched observation keys disagree")
            return {key: merge([v[key] for v in values]) for key in first}
        if isinstance(first, np.ndarray):
            return np.concatenate(values, axis=0)
        if isinstance(first, (list, tuple)):
            return [item for value in values for item in value]
        raise TypeError(f"Unsupported batched observation leaf: {type(first)}")

    return merge(observations)


def action_batch_arrays(action, count, *, check_finite=True):
    arrays = []
    for key, width in GROUPS.items():
        array = np.asarray(action[key], dtype=np.float32)
        if array.shape != (count, 60, width) or (check_finite and not np.isfinite(array).all()):
            raise ValueError(f"Invalid batched action {key}: {array.shape}")
        arrays.append(array)
    return np.concatenate(arrays, axis=-1)


def upgrade_manifest(manifest):
    result = deepcopy(manifest)
    if result["schema"] == "g1_predicted_previous_v1":
        checkpoint = result["checkpoint"]
        step = int(Path(checkpoint["path"]).name.split("-")[-1])
        for data in result["datasets"].values():
            data["entries"] = {
                str(ep): {"generation": result["generation"], "checkpoint_step": step}
                for ep in data["episodes"]
            }
        result["schema"] = "g1_predicted_previous_v2"
    if result["schema"] != "g1_predicted_previous_v2":
        raise ValueError("Unsupported rolling cache schema")
    for data in result["datasets"].values():
        for entry in data.get("entries", {}).values():
            entry.pop("checkpoint", None)
    return result


def commit_episode(
    root,
    manifest,
    signature,
    generation,
    fingerprint,
    episode,
    previous,
    mask,
    available,
    through_query=None,
    query_anchors=None,
):
    from gr00t.data.query_adaptive import atomic_json

    path = Path(root) / generation / fingerprint / f"episode_{episode:06d}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    from gr00t.data.self_forcing_anchor import TOKEN, enabled

    extra = {}
    if enabled():
        if (
            query_anchors is None
            or query_anchors.shape != (len(previous), 4)
            or not np.isfinite(query_anchors).all()
        ):
            raise ValueError("Self-forcing commit requires complete finite anchor metadata")
        extra = dict(query_anchors=query_anchors, anchor_contract=np.asarray(TOKEN))
    elif query_anchors is not None:
        raise ValueError("Rolling anchors supplied to a legacy cache commit")
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".npz")
    os.close(fd)
    try:
        np.savez_compressed(
            tmp,
            previous=previous,
            mask=mask,
            available=available,
            fingerprint=np.asarray(fingerprint),
            **extra,
        )
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)
    data = manifest["datasets"][fingerprint]
    # The generation names encode the checkpoint signature. Repeating the
    # entire selected-batch signature in every entry made the manifest tens
    # of MiB and rewrote that payload on every episode commit.
    data.setdefault("entries", {})[str(episode)] = {
        "generation": generation,
        "checkpoint_step": signature["step"],
    }
    if through_query is not None:
        data["entries"][str(episode)]["through_query"] = int(through_query)
    data["episodes"] = sorted(map(int, data["entries"]))
    manifest.update(
        schema="g1_predicted_previous_v2",
        generation=generation,
        checkpoint=signature,
        complete=True,
    )
    atomic_json(Path(root) / "manifest.json", manifest)


def run_episode_batch(
    policy,
    configs,
    jobs,
    seed,
    extract,
    to_observation,
    align,
    tag,
    commit,
    query_limits=None,
    on_invalid=None,
):
    """A lane advances only after its own previous prediction is available.

    Completed lanes are excluded from later batches. No model change occurs
    inside a group, so each committed episode is one complete frozen chain.
    """
    from gr00t.data.self_forcing_anchor import (
        enabled,
        measured_bootstrap,
        reanchor_step,
        reference_anchor,
    )

    forcing = enabled()
    if forcing:
        from humanoidverse.deploy_gripper.groot_spatial_vla_receding_v2_control import (
            WorldTimeTrajectoryBuffer,
            decode_query_action_to_world,
        )
    lanes = []
    for fingerprint, episode, tr in jobs:
        length = len(tr)
        if length < 1:
            raise ValueError("Empty cache trajectory")
        steps = np.asarray(tr["g1_spatial_v2_query_control_step"], dtype=np.int64)
        if len(steps) > 1 and not np.all(np.diff(steps) == 20):
            raise ValueError("Cache requires consecutive 20-tick queries")
        limit = (
            min(length, int(query_limits[(fingerprint, episode)]) + 1) if query_limits else length
        )
        if limit < 1:
            raise ValueError("Invalid requested query prefix")
        lanes.append(
            dict(
                fp=fingerprint,
                ep=episode,
                tr=tr,
                length=limit,
                step=0,
                last=None,
                lastmask=None,
                previous=np.zeros((length, 40, 62), np.float32),
                mask=np.zeros((length, 40), np.float32),
                available=np.zeros((length, 1), np.float32),
            )
        )
    if forcing:
        for lane in lanes:
            lane["reference_buffer"] = WorldTimeTrajectoryBuffer()
            lane["query_anchors"] = np.zeros((len(lane["tr"]), 4), np.float32)
    queries = 0
    calls = 0
    started = time.monotonic()
    while lanes:
        observations = []
        roots = []
        for lane in lanes:
            j = lane["step"]
            sd = extract(lane["tr"], j, configs, tag, allow_padding=True)
            root = np.asarray(sd.metadata["g1_spatial_v2_query_root_xyz"], np.float32).reshape(3)
            yaw = float(
                np.asarray(sd.metadata["g1_spatial_v2_query_root_heading_yaw"]).reshape(-1)[0]
            )
            if forcing:
                control_step = int(
                    np.asarray(sd.metadata["g1_spatial_v2_query_control_step"]).reshape(-1)[0]
                )
                if lane["last"] is None:
                    root, yaw = measured_bootstrap(sd)
                else:
                    root, yaw, padded = reference_anchor(lane["reference_buffer"], control_step)
                    if padded:
                        raise ValueError("Self-forcing reference timeline is missing its query row")
                reanchor_step(sd, root, yaw)
                lane["query_anchors"][j] = np.r_[root, yaw]
            if lane["last"] is not None:
                lane["previous"][j], lane["mask"][j] = align(
                    lane["last"], lane["root"], lane["yaw"], root, yaw
                )
                lane["mask"][j] = lane["lastmask"][20:60]
                lane["available"][j] = float(lane["mask"][j].any())
            for key, values in zip(KEYS, (lane["previous"], lane["mask"], lane["available"])):
                sd.metadata[key] = values[j]
            observations.append(to_observation(sd, configs))
            roots.append(
                (
                    root,
                    yaw,
                    np.asarray(sd.metadata["g1_spatial_v2_action_valid_mask"], np.float32).reshape(
                        60
                    ),
                )
            )
        identity = "|".join(f"{lane['fp']}:{lane['ep']}:{lane['step']}" for lane in lanes)
        torch.manual_seed(
            seed
            + int.from_bytes(hashlib.blake2b(identity.encode(), digest_size=4).digest(), "little")
        )
        with torch.inference_mode():
            action, _ = policy.get_action(merge_observations(observations))
        predictions = action_batch_arrays(action, len(lanes), check_finite=not forcing)
        queries += len(lanes)
        calls += 1
        pending = []
        for lane, prediction, (root, yaw, valid) in zip(lanes, predictions, roots):
            if forcing:
                step = int(np.asarray(lane["tr"]["g1_spatial_v2_query_control_step"])[lane["step"]])
                groups = {
                    k: prediction[:, a:b]
                    for k, a, b in [
                        ("future_heading_xy_world_z_key_pos", 0, 18),
                        ("future_heading_key_rot", 18, 42),
                        ("extra_control_target", 42, 62),
                    ]
                }
                rejection = None
                if not np.isfinite(prediction).all():
                    rejection = "non-finite self-forcing prediction"
                else:
                    try:
                        chunk = decode_query_action_to_world(
                            groups,
                            request_id=lane["step"],
                            query_step=step,
                            query_root_xyz=root,
                            query_root_yaw=yaw,
                            valid_mask=valid > 0.5,
                        )
                    except ValueError as error:
                        if str(error) != "v2 key position exceeds the 5 m fail-closed bound":
                            raise
                        rejection = str(error)
                if rejection is not None:
                    if on_invalid is None:
                        raise ValueError(rejection)
                    # Query j's INPUT previous and anchor came from valid j-1.
                    # Retain this error-recovery input, never the invalid output.
                    j = lane["step"]
                    if j >= 1:
                        commit(
                            lane["fp"],
                            lane["ep"],
                            lane["previous"],
                            lane["mask"],
                            lane["available"],
                            query_anchors=lane["query_anchors"],
                            through_query=j,
                        )
                    finite = np.abs(prediction[:, :18])
                    finite = finite[np.isfinite(finite)]
                    on_invalid(
                        dict(
                            dataset=lane["fp"],
                            episode=lane["ep"],
                            failed_query=j,
                            safe_through_query=j if j >= 1 else -1,
                            reason=rejection,
                            max_abs_key_position=float(finite.max()) if finite.size else None,
                            query_anchor=[float(v) for v in [*root, yaw]],
                        )
                    )
                    continue
                lane["reference_buffer"].stitch(chunk, activation_step=step + 20)
            lane.update(
                last=prediction.copy(),
                lastmask=valid.copy(),
                root=root,
                yaw=yaw,
                step=lane["step"] + 1,
            )
            if lane["step"] == lane["length"]:
                if forcing:
                    commit(
                        lane["fp"],
                        lane["ep"],
                        lane["previous"],
                        lane["mask"],
                        lane["available"],
                        query_anchors=lane["query_anchors"],
                    )
                else:
                    commit(
                        lane["fp"], lane["ep"], lane["previous"], lane["mask"], lane["available"]
                    )
            else:
                pending.append(lane)
        lanes = pending
    return dict(queries=queries, inference_calls=calls, seconds=time.monotonic() - started)


def unrejected_jobs(pending, manifest, checkpoint_step):
    rejected = manifest.get("rejected_self_forcing", {})
    return [item for item in pending if f"{checkpoint_step}:{item[0]}:{item[1]}" not in rejected]


def latest_ready_checkpoint(directory, fallback):
    if directory is None:
        return Path(fallback)
    for path in sorted(
        Path(directory).glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]), reverse=True
    ):
        try:
            step = int(path.name.split("-")[-1])
            if json.loads((path / "trainer_state.json").read_text())["global_step"] != step:
                continue
            index = path / "model.safetensors.index.json"
            files = (
                set(json.loads(index.read_text())["weight_map"].values())
                if index.exists()
                else {"model.safetensors"}
            )
            if not all((path / f).stat().st_size > 0 for f in files):
                continue
            if not (path / "config.json").exists() or not (
                (path / "processor_config.json").exists()
                or (path / "processor/processor_config.json").exists()
            ):
                continue
            return path
        except (OSError, ValueError, KeyError, json.JSONDecodeError):
            continue
    return Path(fallback)
