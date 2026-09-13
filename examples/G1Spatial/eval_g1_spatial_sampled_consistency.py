#!/usr/bin/env python3
"""Evaluate adjacent-query overlap after complete Spatial diffusion sampling."""

from __future__ import annotations

from collections import OrderedDict
from copy import deepcopy
from dataclasses import dataclass
import json
from pathlib import Path
import random
from typing import Any

import numpy as np
import torch
import tyro

from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
from gr00t.data.dataset.sharded_single_step_dataset import extract_step_data
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.model.modules.g1_spatial_ref_head import (
    g1_spatial_async_overlap_consistency_losses,
)
from gr00t.policy.gr00t_policy import Gr00tPolicy

from eval_g1_spatial_open_loop import (
    ACTION_GROUPS,
    _quaternion_angle_deg,
    _to_observation,
)


GROUPS = OrderedDict((name, width) for name, width in ACTION_GROUPS.items())


@dataclass
class Args:
    model_path: str
    dataset_path: str
    output_json: str
    traj_ids: list[int]
    pairs_per_traj: int = 1
    pair_region: str = "uniform"
    denoising_steps: int = 4
    seed: int = 42
    reference_step_s: float = 0.1


def _pair_indices(trajectory: Any, count: int, region: str) -> list[int]:
    length = len(trajectory)
    candidates = np.arange(4, max(4, length - 1), dtype=np.int64)
    if candidates.size == 0:
        return []
    if region == "grasp":
        # Anchor the diagnostic at the first actually executed right-hand
        # close target. The final right-hand joint is positive at closure in
        # the configured G1 hand template. The overlapping chunks around this row cover
        # final bottle approach, contact and lift, where rollout jitter matters
        # most.  Using step zero avoids selecting a row merely because its far
        # future horizon happens to contain a close command.
        closed = []
        for index in candidates:
            control = np.asarray(
                trajectory["action.extra_control_target"].iloc[int(index)],
                dtype=np.float32,
            )
            closed.append(bool(control[0, -1] >= 0.5))
        transitions = np.flatnonzero(np.asarray(closed, dtype=bool))
        if transitions.size:
            center = int(candidates[int(transitions[0])])
            candidates = candidates[
                (candidates >= center - 2) & (candidates <= center)
            ]
    elif region == "late":
        late_start = max(4, int(np.floor(0.55 * (length - 1))))
        candidates = candidates[candidates >= late_start]
    elif region != "uniform":
        raise ValueError(
            f"Unknown --pair-region {region!r}; expected uniform, late, or grasp"
        )
    if candidates.size == 0:
        return []
    count = min(max(1, int(count)), candidates.size)
    offsets = np.unique(
        np.linspace(0, candidates.size - 1, count, dtype=np.int64)
    )
    return candidates[offsets].astype(int).tolist()


def _action_array(action: dict[str, Any]) -> np.ndarray:
    groups = []
    for name, width in GROUPS.items():
        value = np.asarray(action[name], dtype=np.float32)
        while value.ndim > 2 and value.shape[0] == 1:
            value = value[0]
        if value.shape != (15, width):
            raise ValueError(f"{name} has shape {value.shape}, expected {(15, width)}")
        groups.append(value)
    return np.concatenate(groups, axis=-1)


def _target_array(trajectory: Any, index: int) -> np.ndarray:
    return np.concatenate(
        [
            np.asarray(trajectory[f"action.{name}"].iloc[index], dtype=np.float32)
            for name in GROUPS
        ],
        axis=-1,
    )


def _teacher_forced_metrics(predicted: np.ndarray, target: np.ndarray) -> dict[str, Any]:
    slices: dict[str, slice] = {}
    start = 0
    for name, width in GROUPS.items():
        slices[name] = slice(start, start + width)
        start += width

    pos_error = (
        predicted[..., slices["future_heading_xy_world_z_key_pos"]]
        - target[..., slices["future_heading_xy_world_z_key_pos"]]
    ).reshape(-1, 3)
    pos_norm = np.linalg.norm(pos_error, axis=-1)
    pred_rot = predicted[..., slices["future_heading_key_rot"]]
    target_rot = target[..., slices["future_heading_key_rot"]]
    rotation_deg = _quaternion_angle_deg(pred_rot, target_rot)
    extra_error = (
        predicted[..., slices["extra_control_target"]]
        - target[..., slices["extra_control_target"]]
    )
    hand_pred = predicted[..., slices["extra_control_target"]][..., 6:]
    hand_target = target[..., slices["extra_control_target"]][..., 6:]
    hand_error = hand_pred - hand_target
    return {
        "num_chunks": int(predicted.shape[0]),
        "position_mean_3d_error_cm": float(pos_norm.mean() * 100.0),
        "position_p95_3d_error_cm": float(np.quantile(pos_norm, 0.95) * 100.0),
        "rotation_mean_geodesic_deg": float(rotation_deg.mean()),
        "rotation_p95_geodesic_deg": float(np.quantile(rotation_deg, 0.95)),
        "wrist_mae_deg": float(np.degrees(np.mean(np.abs(extra_error[..., :6])))),
        "hand_joint_mae_rad": float(np.mean(np.abs(hand_error))),
        "hand_joint_rmse_rad": float(np.sqrt(np.mean(np.square(hand_error)))),
        "hand_joint_pred_min_rad": float(hand_pred.min()),
        "hand_joint_pred_max_rad": float(hand_pred.max()),
    }


def _consistency_metrics(
    actions: np.ndarray,
    anchors: np.ndarray,
    origins: np.ndarray,
    pair_count: int,
    reference_step_s: float,
) -> dict[str, float]:
    tensor = torch.from_numpy(actions)
    mask = torch.ones_like(tensor)
    offset = torch.zeros((actions.shape[0], actions.shape[-1]), dtype=torch.float32)
    scale = torch.ones_like(offset)
    terms = g1_spatial_async_overlap_consistency_losses(
        tensor,
        offset,
        scale,
        GROUPS,
        mask,
        torch.from_numpy(anchors),
        torch.from_numpy(origins),
        pair_count,
        reference_step_s=reference_step_s,
    )
    return {name: float(value.detach().cpu()) for name, value in terms.items()}


def main(args: Args) -> None:
    if args.pairs_per_traj <= 0:
        raise ValueError("--pairs-per-traj must be positive")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    embodiment = EmbodimentTag.NEW_EMBODIMENT
    policy = Gr00tPolicy(
        embodiment_tag=embodiment,
        model_path=args.model_path,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )
    policy.model.action_head.num_inference_timesteps = int(args.denoising_steps)
    policy.model.action_head.config.g1_spatial_project_quat_actions = True
    policy.model.action_head.config.g1_spatial_project_quat_each_denoising_step = True
    modality_configs = policy.modality_configs
    input_configs = deepcopy(modality_configs)
    input_configs.pop("action")
    loader = LeRobotEpisodeLoader(args.dataset_path, modality_configs)

    current_predictions: list[np.ndarray] = []
    following_predictions: list[np.ndarray] = []
    current_targets: list[np.ndarray] = []
    following_targets: list[np.ndarray] = []
    current_anchors: list[np.ndarray] = []
    following_anchors: list[np.ndarray] = []
    current_origins: list[float] = []
    following_origins: list[float] = []
    records: list[dict[str, Any]] = []

    for traj_id in args.traj_ids:
        trajectory = loader[traj_id]
        indices = _pair_indices(trajectory, args.pairs_per_traj, args.pair_region)
        for index in indices:
            pair_predictions = []
            for query_index in (index, index + 1):
                step_data = extract_step_data(
                    trajectory,
                    query_index,
                    input_configs,
                    embodiment,
                    allow_padding=False,
                )
                predicted, _ = policy.get_action(
                    _to_observation(step_data, modality_configs)
                )
                pair_predictions.append(_action_array(predicted))
            current_predictions.append(pair_predictions[0])
            following_predictions.append(pair_predictions[1])
            current_targets.append(_target_array(trajectory, index))
            following_targets.append(_target_array(trajectory, index + 1))
            current_anchors.append(
                np.asarray(
                    trajectory["g1_spatial_query_anchor_xy_yaw"].iloc[index],
                    dtype=np.float32,
                ).reshape(3)
            )
            following_anchors.append(
                np.asarray(
                    trajectory["g1_spatial_query_anchor_xy_yaw"].iloc[index + 1],
                    dtype=np.float32,
                ).reshape(3)
            )
            current_origins.append(
                float(trajectory["g1_spatial_trajectory_origin_time_s"].iloc[index])
            )
            following_origins.append(
                float(trajectory["g1_spatial_trajectory_origin_time_s"].iloc[index + 1])
            )
            records.append({"traj_id": int(traj_id), "current_index": int(index)})

    pair_count = len(current_predictions)
    if pair_count == 0:
        raise RuntimeError("No adjacent query pairs were selected")
    predictions = np.stack(current_predictions + following_predictions).astype(np.float32)
    targets = np.stack(current_targets + following_targets).astype(np.float32)
    anchors = np.stack(current_anchors + following_anchors).astype(np.float32)
    origins = np.asarray(current_origins + following_origins, dtype=np.float32)
    delta_s = origins[pair_count:] - origins[:pair_count]
    if np.any(delta_s <= 0.0):
        raise ValueError(f"Non-positive adjacent origin delta: min={delta_s.min()}")

    result = {
        "model_path": str(Path(args.model_path).resolve()),
        "dataset_path": str(Path(args.dataset_path).resolve()),
        "denoising_steps": int(args.denoising_steps),
        "pair_region": args.pair_region,
        "seed": int(args.seed),
        "pair_count": int(pair_count),
        "trajectory_origin_delta_s": {
            "mean": float(delta_s.mean()),
            "min": float(delta_s.min()),
            "max": float(delta_s.max()),
        },
        "teacher_forced_error": _teacher_forced_metrics(predictions, targets),
        "sampled_overlap_consistency": _consistency_metrics(
            predictions, anchors, origins, pair_count, args.reference_step_s
        ),
        "label_overlap_floor": _consistency_metrics(
            targets, anchors, origins, pair_count, args.reference_step_s
        ),
        "pairs": records,
    }
    output = Path(args.output_json)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key != "pairs"}, indent=2))


if __name__ == "__main__":
    main(tyro.cli(Args))
