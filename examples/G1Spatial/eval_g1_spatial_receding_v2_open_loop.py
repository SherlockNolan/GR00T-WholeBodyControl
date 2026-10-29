#!/usr/bin/env python3
"""Teacher-forced open-loop evaluation for the G1 Spatial VLA v2 ABI.

The v2 dataset stores query-anchored ``[60, 62]`` chunks and a per-row valid
mask.  Metrics in this evaluator therefore exclude endpoint-padded rows.  A
compact image/trajectory comparison is also written for every evaluated task.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import json
from pathlib import Path
import random
from typing import Any

import matplotlib


matplotlib.use("Agg")
from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
from gr00t.data.dataset.sharded_single_step_dataset import extract_step_data
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.utils import parse_observation_gr00t
from gr00t.policy.gr00t_policy import Gr00tPolicy
import matplotlib.pyplot as plt
import numpy as np
import torch
import tyro


ACTION_GROUPS = {
    "future_heading_xy_world_z_key_pos": 18,
    "future_heading_key_rot": 24,
    "extra_control_target": 20,
}
KEYPOINT_NAMES = ("pelvis", "left hand", "right hand", "head", "left foot", "right foot")


@dataclass
class Args:
    model_path: str
    dataset_path: str
    output_json: str
    output_png: str
    traj_ids: list[int]
    noise_profile_json: str | None = None
    samples_per_traj: int = 4
    sample_mode: str = "uniform"
    denoising_steps: int = 4
    seed: int = 42


def _sample_indices(length: int, count: int) -> list[int]:
    start = min(4, max(0, length - 1))
    candidates = np.arange(start, length, dtype=np.int64)
    if not len(candidates):
        return []
    count = min(max(1, int(count)), len(candidates))
    return candidates[np.unique(np.linspace(0, len(candidates) - 1, count, dtype=int))].tolist()


def _wrist_motion_indices(trajectory: Any, count: int) -> list[int]:
    """Select chunks with the largest valid within-horizon wrist motion."""

    ranked: list[tuple[float, int]] = []
    for step_index in range(min(4, len(trajectory) - 1), len(trajectory)):
        target = np.asarray(
            trajectory["action.extra_control_target"].iloc[step_index], dtype=np.float32
        )
        mask = np.asarray(
            trajectory["g1_spatial_v2_action_valid_mask"].iloc[step_index], dtype=bool
        )
        if target.shape != (60, 20) or mask.shape != (60,) or not np.any(mask):
            continue
        valid_wrist = target[mask, :6]
        max_span = float(np.max(np.ptp(valid_wrist, axis=0)))
        ranked.append((max_span, step_index))
    ranked.sort(key=lambda item: (-item[0], item[1]))
    return [step_index for _span, step_index in ranked[: max(1, int(count))]]


def _to_observation(step_data: Any, modality_configs: dict[str, Any]) -> dict[str, Any]:
    flat: dict[str, Any] = {}
    for key, value in step_data.states.items():
        flat[f"state.{key}"] = np.asarray(value, dtype=np.float32)
    for key, value in step_data.images.items():
        flat[f"video.{key}"] = np.asarray(value, dtype=np.uint8)
    flat["task"] = str(step_data.text)
    observation = parse_observation_gr00t(flat, modality_configs)
    # ``parse_observation_gr00t`` handles the public video/state/language
    # modalities only.  Previous-chunk-conditioned Spatial v2 checkpoints also
    # require the query-aligned tensors carried as VLAStepData metadata.  Keep
    # their leading policy batch dimension explicit, exactly as the online
    # scheduler does.
    if step_data.metadata:
        observation["metadata"] = {}
        for key, value in step_data.metadata.items():
            array = np.asarray(value)
            if array.ndim == 0:
                array = array.reshape(1)
            observation["metadata"][key] = array[None]
    return observation


def _quat_angle_deg(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    pred = pred.reshape(-1, 4).astype(np.float64)
    target = target.reshape(-1, 4).astype(np.float64)
    pred /= np.maximum(np.linalg.norm(pred, axis=-1, keepdims=True), 1e-8)
    target /= np.maximum(np.linalg.norm(target, axis=-1, keepdims=True), 1e-8)
    dot = np.clip(np.abs(np.sum(pred * target, axis=-1)), 0.0, 1.0)
    return np.degrees(2.0 * np.arccos(dot))


def _stats(values: np.ndarray) -> dict[str, float]:
    return {
        "mae": float(np.mean(np.abs(values))),
        "rmse": float(np.sqrt(np.mean(np.square(values)))),
    }


def _error_distribution(values: np.ndarray) -> dict[str, float]:
    """Summarize non-negative physical errors without machine-specific data."""

    values = np.asarray(values, dtype=np.float64).reshape(-1)
    if values.size == 0 or not np.isfinite(values).all() or np.any(values < 0.0):
        raise ValueError("physical error distribution must be finite, non-empty and non-negative")
    return {
        "mean": float(values.mean()),
        "rmse": float(np.sqrt(np.mean(np.square(values)))),
        "p50": float(np.quantile(values, 0.50)),
        "p90": float(np.quantile(values, 0.90)),
        "p95": float(np.quantile(values, 0.95)),
    }


def _first_image(step_data: Any) -> np.ndarray:
    image = np.asarray(next(iter(step_data.images.values())))
    while image.ndim > 3:
        image = image[-1]
    return image


def main(args: Args) -> None:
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
    config = policy.model.config
    required = {
        "use_g1_spatial_receding_v2_head": True,
        "action_horizon": 60,
        "max_action_dim": 62,
        "state_history_length": 5,
        "g1_spatial_condition_dim": 79,
    }
    for key, expected in required.items():
        if getattr(config, key, None) != expected:
            raise ValueError(
                f"checkpoint {key}={getattr(config, key, None)!r}; expected {expected!r}"
            )
    policy.model.action_head.num_inference_timesteps = int(args.denoising_steps)
    policy.model.action_head.config.g1_spatial_project_quat_actions = True
    policy.model.action_head.config.g1_spatial_project_quat_each_denoising_step = True

    modality_configs = policy.modality_configs
    input_configs = deepcopy(modality_configs)
    input_configs.pop("action")
    loader = LeRobotEpisodeLoader(args.dataset_path, modality_configs)
    if args.sample_mode not in {"uniform", "wrist_motion"}:
        raise ValueError("sample_mode must be one of: uniform, wrist_motion")

    all_errors: dict[str, list[np.ndarray]] = {key: [] for key in ACTION_GROUPS}
    previous_overlap_errors: dict[str, list[np.ndarray]] = {key: [] for key in ACTION_GROUPS}
    all_rot_pred: list[np.ndarray] = []
    all_rot_target: list[np.ndarray] = []
    previous_overlap_rot_pred: list[np.ndarray] = []
    previous_overlap_rot_target: list[np.ndarray] = []
    records: list[dict[str, Any]] = []
    visual_rows: list[dict[str, Any]] = []
    wrist_motion_diagnostics: list[dict[str, float | int]] = []

    for traj_id in args.traj_ids:
        if not 0 <= traj_id < len(loader):
            raise ValueError(f"trajectory {traj_id} is outside [0, {len(loader) - 1}]")
        trajectory = loader[traj_id]
        indices = (
            _wrist_motion_indices(trajectory, args.samples_per_traj)
            if args.sample_mode == "wrist_motion"
            else _sample_indices(len(trajectory), args.samples_per_traj)
        )
        traj_errors: dict[str, list[np.ndarray]] = {key: [] for key in ACTION_GROUPS}
        task_text = ""
        valid_rows_total = 0
        for sample_number, step_index in enumerate(indices):
            # Use the full modality config here so action-owned metadata (the
            # aligned previous chunk and masks) is extracted as well.  The
            # action targets themselves remain teacher labels only and are not
            # copied into the policy observation by ``_to_observation``.
            step_data = extract_step_data(
                trajectory, step_index, modality_configs, embodiment, allow_padding=False
            )
            task_text = str(step_data.text)
            predicted, _ = policy.get_action(_to_observation(step_data, modality_configs))
            mask = np.asarray(
                trajectory["g1_spatial_v2_action_valid_mask"].iloc[step_index], dtype=bool
            )
            if mask.shape != (60,):
                raise ValueError(f"trajectory={traj_id} step={step_index}: mask={mask.shape}")
            valid_rows_total += int(mask.sum())
            previous_overlap_mask = mask.copy()
            previous_overlap_mask[:20] = False
            sample_payload: dict[str, np.ndarray] = {}
            for key, width in ACTION_GROUPS.items():
                pred = np.asarray(predicted[key][0], dtype=np.float32)
                target = np.asarray(trajectory[f"action.{key}"].iloc[step_index], dtype=np.float32)
                if pred.shape != (60, width) or target.shape != (60, width):
                    raise ValueError(
                        f"trajectory={traj_id} step={step_index} key={key}: "
                        f"pred={pred.shape}, target={target.shape}, expected={(60, width)}"
                    )
                error = pred[mask] - target[mask]
                all_errors[key].append(error)
                traj_errors[key].append(error)
                if np.any(previous_overlap_mask):
                    previous_overlap_errors[key].append(
                        pred[previous_overlap_mask] - target[previous_overlap_mask]
                    )
                if key == "future_heading_key_rot":
                    all_rot_pred.append(pred[mask])
                    all_rot_target.append(target[mask])
                    if np.any(previous_overlap_mask):
                        previous_overlap_rot_pred.append(pred[previous_overlap_mask])
                        previous_overlap_rot_target.append(target[previous_overlap_mask])
                sample_payload[f"pred_{key}"] = pred
                sample_payload[f"target_{key}"] = target
                if key == "extra_control_target":
                    valid_pred_wrist = pred[mask, :6]
                    valid_target_wrist = target[mask, :6]
                    target_span = np.ptp(valid_target_wrist, axis=0)
                    pred_span = np.ptp(valid_pred_wrist, axis=0)
                    target_max = float(np.degrees(np.max(target_span)))
                    pred_max = float(np.degrees(np.max(pred_span)))
                    wrist_motion_diagnostics.append(
                        {
                            "traj_id": int(traj_id),
                            "step_index": int(step_index),
                            "target_max_span_deg": target_max,
                            "predicted_max_span_deg": pred_max,
                            "max_span_ratio": pred_max / max(target_max, 1e-6),
                        }
                    )
            visual_sample = 0 if args.sample_mode == "wrist_motion" else len(indices) // 2
            if sample_number == visual_sample:
                visual_rows.append(
                    {
                        "traj_id": traj_id,
                        "step_index": step_index,
                        "task": task_text,
                        "image": _first_image(step_data),
                        "mask": mask,
                        **sample_payload,
                    }
                )
        records.append(
            {
                "traj_id": traj_id,
                "task": task_text,
                "num_samples": len(indices),
                "sample_indices": indices,
                "valid_rows": valid_rows_total,
                "groups": {
                    key: _stats(np.concatenate(values)) for key, values in traj_errors.items()
                },
            }
        )

    groups: dict[str, Any] = {}
    for key, values in all_errors.items():
        error = np.concatenate(values)
        groups[key] = _stats(error)
        if key == "future_heading_xy_world_z_key_pos":
            distance = np.linalg.norm(error.reshape(-1, 3), axis=-1)
            distance_stats = _error_distribution(distance)
            groups[key].update(
                mean_3d_error_cm=distance_stats["mean"] * 100.0,
                rmse_3d_error_cm=distance_stats["rmse"] * 100.0,
                p90_3d_error_cm=distance_stats["p90"] * 100.0,
                p95_3d_error_cm=distance_stats["p95"] * 100.0,
            )
        elif key == "extra_control_target":
            wrist_abs = np.abs(error[..., :6]).reshape(-1)
            hand_abs = np.abs(error[..., 6:]).reshape(-1)
            wrist_stats = _error_distribution(wrist_abs)
            hand_stats = _error_distribution(hand_abs)
            groups[key].update(
                wrist_mae_deg=float(np.degrees(wrist_stats["mean"])),
                wrist_rmse_deg=float(np.degrees(wrist_stats["rmse"])),
                wrist_p90_abs_deg=float(np.degrees(wrist_stats["p90"])),
                wrist_p95_abs_deg=float(np.degrees(wrist_stats["p95"])),
                hand_joint_mae_deg=float(np.degrees(hand_stats["mean"])),
                hand_joint_rmse_deg=float(np.degrees(hand_stats["rmse"])),
                hand_joint_p90_abs_deg=float(np.degrees(hand_stats["p90"])),
                hand_joint_p95_abs_deg=float(np.degrees(hand_stats["p95"])),
            )
    if wrist_motion_diagnostics:
        target_spans = np.asarray(
            [item["target_max_span_deg"] for item in wrist_motion_diagnostics]
        )
        predicted_spans = np.asarray(
            [item["predicted_max_span_deg"] for item in wrist_motion_diagnostics]
        )
        moving = target_spans >= 5.0
        groups["extra_control_target"]["wrist_motion_chunks"] = int(moving.sum())
        if np.any(moving):
            ratios = predicted_spans[moving] / np.maximum(target_spans[moving], 1e-6)
            groups["extra_control_target"].update(
                wrist_motion_target_span_mean_deg=float(target_spans[moving].mean()),
                wrist_motion_predicted_span_mean_deg=float(predicted_spans[moving].mean()),
                wrist_motion_span_ratio_median=float(np.median(ratios)),
            )
    angles = _quat_angle_deg(np.concatenate(all_rot_pred), np.concatenate(all_rot_target))
    angle_stats = _error_distribution(angles)
    groups["future_heading_key_rot"].update(
        mean_geodesic_deg=angle_stats["mean"],
        rmse_geodesic_deg=angle_stats["rmse"],
        p90_geodesic_deg=angle_stats["p90"],
        p95_geodesic_deg=angle_stats["p95"],
    )

    for key, values in previous_overlap_errors.items():
        if not values:
            raise ValueError(f"No valid old[20:60] rows are available to calibrate {key} noise")
    position_error = np.concatenate(
        previous_overlap_errors["future_heading_xy_world_z_key_pos"]
    ).reshape(-1, 3)
    position_distance = np.linalg.norm(position_error, axis=-1)
    position_coordinate_abs = np.abs(position_error).reshape(-1)
    extra_error = np.concatenate(previous_overlap_errors["extra_control_target"])
    wrist_abs_rad = np.abs(extra_error[..., :6]).reshape(-1)
    hand_abs_rad = np.abs(extra_error[..., 6:]).reshape(-1)
    previous_overlap_angles = _quat_angle_deg(
        np.concatenate(previous_overlap_rot_pred),
        np.concatenate(previous_overlap_rot_target),
    )
    rotation_rad = np.radians(previous_overlap_angles)
    position_distance_stats = _error_distribution(position_distance)
    position_coordinate_stats = _error_distribution(position_coordinate_abs)
    rotation_rad_stats = _error_distribution(rotation_rad)
    wrist_rad_stats = _error_distribution(wrist_abs_rad)
    hand_rad_stats = _error_distribution(hand_abs_rad)
    noise_profile = {
        "schema": "g1_spatial_previous40_open_loop_noise_profile_v1",
        "action_horizon": 60,
        "previous_horizon": 40,
        "denoising_steps": int(args.denoising_steps),
        "num_trajectories": len(records),
        "num_samples": sum(record["num_samples"] for record in records),
        "measurement_scope": "teacher_forced_open_loop_previous_overlap_old_rows_20_59",
        "position_coordinate_abs_error_m": position_coordinate_stats,
        "position_distance_error_m": position_distance_stats,
        "rotation_geodesic_error_rad": rotation_rad_stats,
        "wrist_abs_error_rad": wrist_rad_stats,
        "hand_joint_abs_error_rad": hand_rad_stats,
        "suggested_checkpoint_config": {
            # The training noise helper normalizes xyz vectors to unit RMS
            # magnitude, so both position scale and clip use 3-D distances.
            "g1_spatial_previous_position_noise_std_m": position_distance_stats["rmse"],
            "g1_spatial_previous_position_noise_clip_m": position_distance_stats["p95"],
            "g1_spatial_previous_rotation_noise_std_rad": rotation_rad_stats["rmse"],
            "g1_spatial_previous_rotation_noise_clip_rad": rotation_rad_stats["p95"],
            "g1_spatial_previous_wrist_noise_std_rad": wrist_rad_stats["rmse"],
            "g1_spatial_previous_wrist_noise_clip_rad": wrist_rad_stats["p95"],
            "g1_spatial_previous_hand_joint_noise_std_rad": hand_rad_stats["rmse"],
            "g1_spatial_previous_hand_joint_noise_clip_rad": hand_rad_stats["p95"],
            "g1_spatial_previous_chunk_noise_probability": 0.70,
            "g1_spatial_previous_chunk_clean_prob": 0.20,
            "g1_spatial_previous_chunk_dropout_prob": 0.10,
        },
    }

    result = {
        "model_path": str(Path(args.model_path).resolve()),
        "dataset_path": str(Path(args.dataset_path).resolve()),
        "evaluation_scope": "teacher_forced_in_sample_representatives",
        "note": "The supplied dataset declares only train=0:1200; these are not held-out metrics.",
        "action_contract": "[60, 62] query-anchored chunk; endpoint-padded rows excluded",
        "denoising_steps": args.denoising_steps,
        "sample_mode": args.sample_mode,
        "num_trajectories": len(records),
        "num_samples": sum(record["num_samples"] for record in records),
        "groups": groups,
        "per_trajectory": records,
        "wrist_motion_diagnostics": wrist_motion_diagnostics,
    }
    output_json = Path(args.output_json)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    noise_profile_path = (
        Path(args.noise_profile_json)
        if args.noise_profile_json is not None
        else output_json.with_suffix(".noise_profile.json")
    )
    noise_profile_path.parent.mkdir(parents=True, exist_ok=True)
    noise_profile_path.write_text(json.dumps(noise_profile, ensure_ascii=False, indent=2) + "\n")

    fig = plt.figure(figsize=(22, max(4, 4 * len(visual_rows))), constrained_layout=True)
    for row_index, row in enumerate(visual_rows):
        image_ax = fig.add_subplot(len(visual_rows), 3, row_index * 3 + 1)
        image_ax.imshow(row["image"])
        image_ax.set_title(
            f"Task {row_index + 1} | episode {row['traj_id']} step {row['step_index']}\n{row['task']}"
        )
        image_ax.axis("off")
        trajectory_ax = fig.add_subplot(len(visual_rows), 3, row_index * 3 + 2, projection="3d")
        mask = row["mask"]
        pred = row["pred_future_heading_xy_world_z_key_pos"][mask].reshape(-1, 6, 3)
        target = row["target_future_heading_xy_world_z_key_pos"][mask].reshape(-1, 6, 3)
        colors = plt.cm.tab10(np.arange(6))
        for keypoint, name in enumerate(KEYPOINT_NAMES):
            trajectory_ax.plot(
                *target[:, keypoint].T, color=colors[keypoint], linewidth=2.2, label=f"GT {name}"
            )
            trajectory_ax.plot(
                *pred[:, keypoint].T,
                color=colors[keypoint],
                linestyle="--",
                linewidth=1.6,
                label=f"Pred {name}",
            )
        trajectory_ax.set_xlabel("query-heading X (m)")
        trajectory_ax.set_ylabel("query-heading Y (m)")
        trajectory_ax.set_zlabel("world Z (m)")
        trajectory_ax.set_title("60-step target trajectory: solid GT / dashed prediction")
        if row_index == 0:
            trajectory_ax.legend(fontsize=7, ncol=2, loc="upper left")
        wrist_ax = fig.add_subplot(len(visual_rows), 3, row_index * 3 + 3)
        pred_wrist = np.degrees(row["pred_extra_control_target"][mask, :6])
        target_wrist = np.degrees(row["target_extra_control_target"][mask, :6])
        for wrist_axis in range(6):
            wrist_ax.plot(target_wrist[:, wrist_axis], linewidth=1.8)
            wrist_ax.plot(pred_wrist[:, wrist_axis], linestyle="--", linewidth=1.2)
        wrist_ax.set_xlabel("50 Hz horizon row")
        wrist_ax.set_ylabel("wrist target (deg)")
        wrist_ax.set_title("Six wrist joints: solid GT / dashed prediction")
        wrist_ax.grid(alpha=0.25)
    output_png = Path(args.output_png)
    output_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_png, dpi=150)
    plt.close(fig)
    print(json.dumps(groups, ensure_ascii=False, indent=2))
    print(f"Wrote {output_json}, {noise_profile_path} and {output_png}")


if __name__ == "__main__":
    main(tyro.cli(Args))
