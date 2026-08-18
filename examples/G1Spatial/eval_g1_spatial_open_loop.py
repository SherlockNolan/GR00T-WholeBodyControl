#!/usr/bin/env python3
"""Teacher-forced open-loop evaluation for G1 spatial-ref action chunks.

Unlike the generic open-loop evaluator, this script compares each predicted
``[15, 50]`` action chunk with the label stored on the same dataset row.
"""

from __future__ import annotations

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
from gr00t.data.utils import parse_observation_gr00t
from gr00t.policy.gr00t_policy import Gr00tPolicy


ACTION_GROUPS = {
    "future_local_key_pos": 18,
    "future_local_key_rot": 24,
    "extra_control_target": 8,
}


@dataclass
class Args:
    model_path: str
    dataset_path: str
    output_json: str
    traj_ids: list[int]
    samples_per_traj: int = 20
    denoising_steps: int = 4
    seed: int = 42
    project_quat_every_step: bool = True


def _metric(values: np.ndarray) -> dict[str, float]:
    return {
        "mae": float(np.mean(np.abs(values))),
        "rmse": float(np.sqrt(np.mean(np.square(values)))),
    }


def _sample_indices(length: int, count: int) -> list[int]:
    # State history needs four previous rows. Repeating endpoint rows would
    # evaluate a different input contract than normal deployment.
    start = min(4, max(0, length - 1))
    candidates = np.arange(start, length, dtype=np.int64)
    if len(candidates) == 0:
        return []
    count = min(max(1, int(count)), len(candidates))
    offsets = np.unique(
        np.linspace(0, len(candidates) - 1, count, dtype=np.int64)
    ).astype(int)
    return candidates[offsets].astype(int).tolist()


def _to_observation(step_data: Any, modality_configs: dict[str, Any]) -> dict[str, Any]:
    flat: dict[str, Any] = {}
    for key, value in step_data.states.items():
        flat[f"state.{key}"] = np.asarray(value, dtype=np.float32)
    for key, value in step_data.images.items():
        flat[f"video.{key}"] = np.asarray(value, dtype=np.uint8)
    flat["task"] = str(step_data.text)
    return parse_observation_gr00t(flat, modality_configs)


def _quaternion_angle_deg(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    pred = pred.reshape(-1, 4).astype(np.float64)
    target = target.reshape(-1, 4).astype(np.float64)
    pred /= np.maximum(np.linalg.norm(pred, axis=-1, keepdims=True), 1e-8)
    target /= np.maximum(np.linalg.norm(target, axis=-1, keepdims=True), 1e-8)
    dot = np.clip(np.abs(np.sum(pred * target, axis=-1)), 0.0, 1.0)
    return np.degrees(2.0 * np.arccos(dot))


def main(args: Args) -> None:
    if args.samples_per_traj <= 0:
        raise ValueError("--samples-per-traj must be positive")
    if not args.traj_ids:
        raise ValueError("--traj-ids must be non-empty")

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
    policy.model.action_head.config.g1_spatial_project_quat_actions = bool(
        True
    )
    policy.model.action_head.config.g1_spatial_project_quat_each_denoising_step = bool(
        args.project_quat_every_step
    )
    modality_configs = policy.modality_configs
    input_configs = deepcopy(modality_configs)
    input_configs.pop("action")
    loader = LeRobotEpisodeLoader(args.dataset_path, modality_configs)

    errors: dict[str, list[np.ndarray]] = {key: [] for key in ACTION_GROUPS}
    rotation_pred: list[np.ndarray] = []
    rotation_target: list[np.ndarray] = []
    trigger_pred: list[np.ndarray] = []
    trigger_target: list[np.ndarray] = []
    per_trajectory: list[dict[str, Any]] = []

    for traj_id in args.traj_ids:
        if traj_id < 0 or traj_id >= len(loader):
            raise ValueError(f"trajectory {traj_id} is outside [0, {len(loader) - 1}]")
        trajectory = loader[traj_id]
        indices = _sample_indices(len(trajectory), args.samples_per_traj)
        traj_errors: dict[str, list[np.ndarray]] = {key: [] for key in ACTION_GROUPS}

        for step_index in indices:
            step_data = extract_step_data(
                trajectory,
                step_index,
                input_configs,
                embodiment,
                allow_padding=False,
            )
            predicted, _ = policy.get_action(_to_observation(step_data, modality_configs))
            for key, width in ACTION_GROUPS.items():
                pred = np.asarray(predicted[key][0], dtype=np.float32)
                target = np.asarray(trajectory[f"action.{key}"].iloc[step_index], dtype=np.float32)
                expected = (15, width)
                if pred.shape != expected or target.shape != expected:
                    raise ValueError(
                        f"trajectory={traj_id} step={step_index} key={key}: "
                        f"pred={pred.shape}, target={target.shape}, expected={expected}"
                    )
                error = pred - target
                errors[key].append(error)
                traj_errors[key].append(error)
                if key == "future_local_key_rot":
                    rotation_pred.append(pred)
                    rotation_target.append(target)
                elif key == "extra_control_target":
                    trigger_pred.append(pred[..., 6:])
                    trigger_target.append(target[..., 6:])

        record: dict[str, Any] = {
            "traj_id": int(traj_id),
            "num_samples": len(indices),
            "sample_indices": indices,
            "groups": {
                key: _metric(np.concatenate(values, axis=0))
                for key, values in traj_errors.items()
                if values
            },
        }
        per_trajectory.append(record)

    group_metrics: dict[str, Any] = {}
    for key, values in errors.items():
        error = np.concatenate(values, axis=0)
        metrics = _metric(error)
        if key == "future_local_key_pos":
            vector_error_m = np.linalg.norm(error.reshape(-1, 3), axis=-1)
            metrics["mean_3d_error_cm"] = float(vector_error_m.mean() * 100.0)
            metrics["p95_3d_error_cm"] = float(np.quantile(vector_error_m, 0.95) * 100.0)
        group_metrics[key] = metrics

    # Sign-invariant SO(3) metric for the matching prediction/label pairs.
    angles = _quaternion_angle_deg(np.concatenate(rotation_pred), np.concatenate(rotation_target))
    group_metrics["future_local_key_rot"]["mean_geodesic_deg"] = float(angles.mean())
    group_metrics["future_local_key_rot"]["p95_geodesic_deg"] = float(np.quantile(angles, 0.95))

    extra = errors["extra_control_target"]
    if extra:
        extra_error = np.concatenate(extra, axis=0)
        group_metrics["extra_control_target"]["wrist_mae_deg"] = float(
            np.degrees(np.mean(np.abs(extra_error[..., :6])))
        )
        group_metrics["extra_control_target"]["gripper_trigger_mae"] = float(
            np.mean(np.abs(extra_error[..., 6:]))
        )
        trigger_prediction = np.concatenate(trigger_pred, axis=0)
        trigger_label = np.concatenate(trigger_target, axis=0)
        predicted_closed = trigger_prediction >= 0.5
        labelled_closed = trigger_label >= 0.5
        tp = int(np.sum(predicted_closed & labelled_closed))
        fp = int(np.sum(predicted_closed & ~labelled_closed))
        fn = int(np.sum(~predicted_closed & labelled_closed))
        tn = int(np.sum(~predicted_closed & ~labelled_closed))
        group_metrics["extra_control_target"]["gripper_trigger_classification"] = {
            "accuracy": float((tp + tn) / max(tp + fp + fn + tn, 1)),
            "precision": float(tp / max(tp + fp, 1)),
            "recall": float(tp / max(tp + fn, 1)),
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "tn": tn,
            "pred_min": float(trigger_prediction.min()),
            "pred_max": float(trigger_prediction.max()),
            "pred_mean": float(trigger_prediction.mean()),
            "label_closed_fraction": float(labelled_closed.mean()),
            "pred_closed_fraction": float(predicted_closed.mean()),
        }

    result = {
        "model_path": str(Path(args.model_path).resolve()),
        "dataset_path": str(Path(args.dataset_path).resolve()),
        "denoising_steps": int(args.denoising_steps),
        "project_quat_every_step": bool(args.project_quat_every_step),
        "seed": int(args.seed),
        "action_contract": "[15, 50] chunk per dataset row",
        "groups": group_metrics,
        "per_trajectory": per_trajectory,
    }
    output = Path(args.output_json)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result["groups"], ensure_ascii=False, indent=2))
    print(f"Wrote {output}")


if __name__ == "__main__":
    main(tyro.cli(Args))
