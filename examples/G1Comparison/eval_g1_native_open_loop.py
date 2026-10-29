#!/usr/bin/env python3
"""Teacher-forced open-loop evaluation for official GR00T G1 SONIC data.

The public dataset stores one scalar action at 50 Hz.  This evaluator assembles
the same 40 consecutive rows used by the official training loader.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import json
from pathlib import Path
import random
from typing import Any

from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
from gr00t.data.dataset.sharded_single_step_dataset import extract_step_data
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.utils import parse_observation_gr00t
from gr00t.policy.gr00t_policy import Gr00tPolicy
import numpy as np
import torch
import tyro


ACTION_GROUPS = {
    "motion_token": 64,
    "left_hand_joints": 7,
    "right_hand_joints": 7,
}
HORIZON = 40


@dataclass
class Args:
    model_path: str
    dataset_path: str
    output_json: str
    traj_ids: list[int]
    samples_per_traj: int = 20
    denoising_steps: int = 4
    seed: int = 42


def _sample_indices(length: int, count: int) -> list[int]:
    usable = length - HORIZON + 1
    if usable <= 0:
        return []
    count = min(max(1, int(count)), usable)
    return np.unique(np.linspace(0, usable - 1, count, dtype=np.int64)).astype(int).tolist()


def _to_observation(step_data: Any, modality_configs: dict[str, Any]) -> dict[str, Any]:
    flat: dict[str, Any] = {}
    for key, value in step_data.states.items():
        flat[f"state.{key}"] = np.asarray(value, dtype=np.float32)
    for key, value in step_data.images.items():
        flat[f"video.{key}"] = np.asarray(value, dtype=np.uint8)
    for language_key in modality_configs["language"].modality_keys:
        flat[language_key] = str(step_data.text)
    return parse_observation_gr00t(flat, modality_configs)


def _metric(error: np.ndarray) -> dict[str, float]:
    return {
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(np.square(error)))),
    }


def main(args: Args) -> None:
    if args.samples_per_traj <= 0 or not args.traj_ids:
        raise ValueError("samples-per-traj must be positive and traj-ids must be non-empty")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    embodiment = EmbodimentTag.UNITREE_G1_SONIC
    policy = Gr00tPolicy(
        embodiment_tag=embodiment,
        model_path=args.model_path,
        device="cuda" if torch.cuda.is_available() else "cpu",
    )
    policy.model.action_head.num_inference_timesteps = int(args.denoising_steps)
    modality_configs = policy.modality_configs
    input_configs = deepcopy(modality_configs)
    input_configs.pop("action")
    loader = LeRobotEpisodeLoader(args.dataset_path, modality_configs)

    errors: dict[str, list[np.ndarray]] = {key: [] for key in ACTION_GROUPS}
    token_pred: list[np.ndarray] = []
    token_target: list[np.ndarray] = []
    per_trajectory: list[dict[str, Any]] = []

    for traj_id in args.traj_ids:
        if traj_id < 0 or traj_id >= len(loader):
            raise ValueError(f"trajectory {traj_id} is outside [0, {len(loader) - 1}]")
        trajectory = loader[traj_id]
        indices = _sample_indices(len(trajectory), args.samples_per_traj)
        trajectory_errors: dict[str, list[np.ndarray]] = {key: [] for key in ACTION_GROUPS}
        for step_index in indices:
            step_data = extract_step_data(
                trajectory, step_index, input_configs, embodiment, allow_padding=False
            )
            predicted, _ = policy.get_action(_to_observation(step_data, modality_configs))
            for key, width in ACTION_GROUPS.items():
                pred = np.asarray(predicted[key][0], dtype=np.float32)
                target = np.stack(
                    [
                        np.asarray(value, dtype=np.float32)
                        for value in trajectory[f"action.{key}"].iloc[
                            step_index : step_index + HORIZON
                        ]
                    ],
                    axis=0,
                )
                expected = (HORIZON, width)
                if pred.shape != expected or target.shape != expected:
                    raise ValueError(
                        f"trajectory={traj_id} step={step_index} key={key}: "
                        f"pred={pred.shape}, target={target.shape}, expected={expected}"
                    )
                error = pred - target
                errors[key].append(error)
                trajectory_errors[key].append(error)
                if key == "motion_token":
                    token_pred.append(pred)
                    token_target.append(target)
        per_trajectory.append(
            {
                "traj_id": int(traj_id),
                "num_samples": len(indices),
                "sample_indices": indices,
                "groups": {
                    key: _metric(np.concatenate(values, axis=0))
                    for key, values in trajectory_errors.items()
                    if values
                },
            }
        )

    groups: dict[str, Any] = {}
    for key, values in errors.items():
        error = np.concatenate(values, axis=0)
        groups[key] = _metric(error)
        if key.endswith("hand_joints"):
            groups[key]["mae_deg"] = float(np.degrees(np.mean(np.abs(error))))
            groups[key]["rmse_deg"] = float(np.degrees(np.sqrt(np.mean(np.square(error)))))

    pred = np.concatenate(token_pred, axis=0).reshape(-1, ACTION_GROUPS["motion_token"])
    target = np.concatenate(token_target, axis=0).reshape(-1, ACTION_GROUPS["motion_token"])
    denom = np.maximum(np.linalg.norm(pred, axis=-1) * np.linalg.norm(target, axis=-1), 1e-8)
    cosine = np.sum(pred * target, axis=-1) / denom
    groups["motion_token"].update(
        {
            "mean_cosine_similarity": float(np.mean(cosine)),
            "p05_cosine_similarity": float(np.quantile(cosine, 0.05)),
            "mean_l2_error": float(np.mean(np.linalg.norm(pred - target, axis=-1))),
        }
    )

    result = {
        "model_path": str(Path(args.model_path).resolve()),
        "dataset_path": str(Path(args.dataset_path).resolve()),
        "denoising_steps": int(args.denoising_steps),
        "seed": int(args.seed),
        "action_contract": "40 x (64-D SONIC token + 7-D left hand + 7-D right hand)",
        "groups": groups,
        "per_trajectory": per_trajectory,
    }
    output = Path(args.output_json)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(groups, ensure_ascii=False, indent=2))
    print(f"Wrote {output}")


if __name__ == "__main__":
    main(tyro.cli(Args))
