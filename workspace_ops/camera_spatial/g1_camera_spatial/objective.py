# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Numerically identical active Spatial objective; native adapters supply velocity."""

import torch
import torch.nn.functional as F
from transformers.feature_extraction_utils import BatchFeature

from .so3 import normalize_quat_xyzw, so3_integrate_quat_xyzw, so3_relative_log_xyzw
from .temporal import _spatial_increment, budget_temporal_loss


def consistency_weights(*, device=None):
    """C2 rise0.1->1 at tick15, then fall1->0 at tick30; half-open overlap."""
    t = torch.arange(45, device=device, dtype=torch.float32)

    def smooth(x):
        x = x.clamp(0, 1)
        return x**3 * (10 - 15 * x + 6 * x**2)

    return torch.where(t <= 15, 0.1 + 0.9 * smooth(t / 15), 1 - smooth((t - 15) / 15))


def trajectory_error(pred, target, valid, weights, *, orders):
    """Physical pose/velocity/acceleration Huber; missing stencils never bridge.

    Fixed full-window denominators keep a tiny/late surviving overlap from
    acquiring a large normalized weight. Rotations use SO(3), never q differences.
    """
    groups = (
        ("position", slice(0, 18), (0.01, 0.1, 1.0)),
        ("rotation", slice(18, 42), (0.035, 0.35, 3.5)),
        ("wrist", slice(42, 48), (0.03, 0.3, 3.0)),
        ("finger", slice(48, 62), (0.1, 1.0, 10.0)),
    )
    terms, metrics = [], {}
    for name, sl, tolerances in groups:
        p, r = pred[..., sl], target.detach()[..., sl]
        mask, weight = valid.bool(), weights.float()
        if name == "rotation":
            p = normalize_quat_xyzw(p.reshape(*p.shape[:2], 6, 4))
            r = normalize_quat_xyzw(r.reshape(*r.shape[:2], 6, 4))
        for order in range(3):
            if order:
                if name == "rotation" and order == 1:
                    p, r = _spatial_increment(p) / 0.02, _spatial_increment(r) / 0.02
                else:
                    p, r = p.diff(dim=1) / 0.02, r.diff(dim=1) / 0.02
                mask = mask[:, 1:] & mask[:, :-1]
                weight = torch.minimum(weight[1:], weight[:-1])
            if order not in orders:
                continue
            error = so3_relative_log_xyzw(r, p) if name == "rotation" and order == 0 else p - r
            per_tick = (
                F.smooth_l1_loss(
                    error / tolerances[order], torch.zeros_like(error), reduction="none"
                )
                .flatten(2)
                .mean(-1)
            )
            term = (per_tick * mask * weight[None]).sum() / (len(p) * weight.sum().clamp_min(1))
            metrics[f"{name}_order{order}"] = term.detach()
            terms.append(term)
    return torch.stack(terms).mean(), metrics


class CameraSpatialObjective:
    def _rotation_source(self, inputs):
        # Preserve the original Spatial SO(3) source: actual current six-point
        # rotations plus ONE latent perturbation per point shared over time.
        # Independent per-tick rotation noise would inject artificial jitter.
        state = inputs["state"].float()
        base = normalize_quat_xyzw(state[:, -1, 38:62].reshape(len(state), 1, 6, 4))
        base = base.expand(-1, 45, -1, -1)
        sigma = float(getattr(self.config, "g1_spatial_rotation_base_noise_std_rad", 0.5))
        noise = sigma * torch.randn(len(state), 1, 6, 3, device=state.device)
        return so3_integrate_quat_xyzw(base, noise)

    def forward(self, backbone_output, inputs):
        self.set_frozen_modules_to_eval_mode()
        backbone, context = self._context(backbone_output, inputs)
        gt = inputs["action"].float()
        if gt.shape[1:] != (45, 62) or not torch.isfinite(gt).all():
            raise ValueError("Clean GT must be45x62")
        time = self.sample_time(len(gt), gt.device, gt.dtype)
        noise = torch.randn_like(gt)
        q0 = self._rotation_source(inputs)
        qgt = normalize_quat_xyzw(gt[..., 18:42].reshape(len(gt), 45, 6, 4))
        omega = so3_relative_log_xyzw(q0, qgt)
        qt = so3_integrate_quat_xyzw(q0, time[:, None, None, None] * omega)
        xt = (1 - time[:, None, None]) * noise + time[:, None, None] * gt
        xt[..., 18:42] = qt.flatten(-2)
        pred = self._velocity(
            backbone, context, xt.to(inputs["state"]), time, inputs["embodiment_id"]
        )
        estimate = xt.clone()
        remain = 1 - time[:, None, None]
        estimate[..., :18] += remain * pred["future_heading_xy_world_z_key_pos"].float()
        estimate[..., 42:] += remain * pred["extra_control_target"].float()
        rv = pred["future_heading_key_rot"].float().reshape(len(gt), 45, 6, 3)
        estimate[..., 18:42] = so3_integrate_quat_xyzw(qt, remain[..., None] * rv).flatten(-2)
        offset, scale = (
            inputs["camera_action_offset"].float()[:, None],
            inputs["camera_action_scale"].float()[:, None],
        )
        physical, target = estimate * scale + offset, gt * scale + offset
        valid = inputs["action_mask"].bool().all(-1)

        def mse(v):
            return (v.square().flatten(2).mean(-1) * valid).sum() / valid.sum().clamp_min(1)

        p, r = (
            physical[..., :18].reshape(len(gt), 45, 6, 3),
            target[..., :18].reshape(len(gt), 45, 6, 3),
        )
        pos = mse(p - r)
        pair = torch.triu_indices(6, 6, offset=1, device=gt.device)
        relative = mse(
            (p[:, :, pair[0]] - p[:, :, pair[1]]) - (r[:, :, pair[0]] - r[:, :, pair[1]])
        )
        qp = normalize_quat_xyzw(physical[..., 18:42].reshape(len(gt), 45, 6, 4))
        angle = so3_relative_log_xyzw(qgt, qp)
        primary = (
            8.5 * (pos + 0.25 * relative)
            + mse(rv - omega)
            + 0.3 * mse(angle)
            + 4 * mse(physical[..., 42:48] - target[..., 42:48])
            + mse(physical[..., 48:] - target[..., 48:])
        )
        within, wm = trajectory_error(
            physical, target, valid, torch.ones(45, device=gt.device), orders=(1, 2)
        )
        previous = inputs["camera_previous_reference"].detach().float()
        reference = target.detach().clone()
        reference[:, :30] = previous
        pv = torch.zeros_like(valid)
        pv[:, :30] = inputs["camera_previous_valid"] > 0.5
        cross, cm = trajectory_error(
            physical, reference, valid & pv, consistency_weights(device=gt.device), orders=(0, 1, 2)
        )
        raw = 0.00504118762977 * within + 0.01 * cross
        temporal, factor = budget_temporal_loss(primary, raw, 1, max_total_fraction=0.30)
        loss = primary + temporal
        metrics = {
            "loss/primary": primary.detach(),
            "loss/temporal/within_raw": within.detach(),
            "loss/temporal/cross_raw": cross.detach(),
            "loss/temporal/weighted": temporal.detach(),
            "metric/temporal/fraction": temporal.detach() / loss.detach().clamp_min(1e-12),
            "metric/temporal/budget_factor": factor.detach(),
            "metric/previous/model_fraction": (inputs["camera_previous_source"] == 0)
            .float()
            .mean(),
            "metric/previous/rw_fraction": (inputs["camera_previous_source"] == 2).float().mean(),
        }
        metrics.update(
            {
                "metric/pose_rmse_m": pos.detach().sqrt(),
                "metric/rotation_rmse_rad": (mse(angle).detach() * 3).sqrt(),
                "metric/wrist_rmse_rad": mse(physical[..., 42:48] - target[..., 42:48])
                .detach()
                .sqrt(),
                "metric/finger_rmse_rad": mse(physical[..., 48:] - target[..., 48:])
                .detach()
                .sqrt(),
                "metric/previous/dropout_fraction": (inputs["camera_previous_source"] == 1)
                .float()
                .mean(),
                "metric/previous/gt_fraction": (inputs["camera_previous_source"] == 3)
                .float()
                .mean(),
            }
        )
        if "camera_feedback_requested" in inputs:
            metrics["metric/previous/cache_miss_fraction"] = (
                (
                    (inputs["camera_feedback_requested"] > 0.5)
                    & (inputs["camera_previous_source"] != 0)
                )
                .float()
                .mean()
            )
        metrics.update({"loss/within/" + k: v for k, v in wm.items()})
        metrics.update({"loss/cross/" + k: v for k, v in cm.items()})
        return BatchFeature(data=dict(loss=loss, loss_metrics=metrics))

    @torch.no_grad()
    def get_action(self, backbone_output, inputs, options=None):
        backbone, context = self._context(backbone_output, inputs)
        b = len(context)
        action = torch.randn(b, 45, 62, device=context.device, dtype=torch.float32)
        action[..., 18:42] = self._rotation_source(inputs).flatten(-2)
        for i in range(4):
            t = torch.full((b,), i / 4, device=action.device)
            pred = self._velocity(
                backbone, context, action.to(inputs["state"]), t, inputs["embodiment_id"]
            )
            action[..., :18] += 0.25 * pred["future_heading_xy_world_z_key_pos"].float()
            action[..., 42:] += 0.25 * pred["extra_control_target"].float()
            action[..., 18:42] = so3_integrate_quat_xyzw(
                action[..., 18:42].reshape(b, 45, 6, 4),
                0.25 * pred["future_heading_key_rot"].float().reshape(b, 45, 6, 3),
            ).flatten(-2)
        return BatchFeature(data=dict(action_pred=action))
