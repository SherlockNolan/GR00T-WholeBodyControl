"""Native Spatial decoder with measured-camera anchors and previous30 tokens.

One GT objective and one budgeted temporal objective. Synthetic corruption is
conditioning only; the cross-query reference is saved BEFORE that corruption.
"""

import copy

import torch
from torch import nn
import torch.nn.functional as F
from transformers.feature_extraction_utils import BatchFeature

from gr00t.data.state_action.g1_camera_spatial import CONTRACT
from gr00t.model.gr00t_n1d7.gr00t_n1d7 import Gr00tN1d7ActionHead
from gr00t.model.modules.g1_spatial_ref_head import (
    _quat_conjugate_xyzw,
    _quat_multiply_xyzw,
    normalize_quat_xyzw,
    so3_integrate_quat_xyzw,
    so3_relative_log_xyzw,
)
from gr00t.model.modules.g1_spatial_temporal import _spatial_increment, budget_temporal_loss


def consistency_weights(*, device=None):
    """C2 rise0.1->1 over ticks0..14, then fall to0 at30; GT enters at15."""
    t = torch.arange(45, device=device, dtype=torch.float32)

    def smooth(x):
        x = x.clamp(0, 1)
        return x**3 * (10 - 15 * x + 6 * x**2)

    return torch.where(t <= 14, 0.1 + 0.9 * smooth(t / 14), 1 - smooth((t - 14) / 16))


def gt_supervision_weights(*, device=None):
    """No direct GT before15; complementary C2 rise over the editable overlap."""
    tick = torch.arange(45, device=device)
    return torch.where(tick < 15, 0.0, 1 - consistency_weights(device=device))


def weighted_action_mse(error, valid, weights, sample_weight):
    """Fixed batch normalization, including exact zero-loss rank fillers."""
    return (
        error.square().flatten(2).mean(-1) * valid * weights[None] * sample_weight[:, None]
    ).sum() / (len(error) * weights.sum().clamp_min(1))


def transform_camera_action(action, from_position, from_quaternion, to_position, to_quaternion):
    """Full optical SE3 transport using existing Spatial xyzw primitives."""
    old = normalize_quat_xyzw(from_quaternion.float())
    inverse = _quat_conjugate_xyzw(normalize_quat_xyzw(to_quaternion.float()))
    relative = _quat_multiply_xyzw(inverse, old)[:, None, None]

    def rotate(q, v):
        xyz = q[..., :3].expand(*v.shape)
        twice = 2 * torch.cross(xyz, v, dim=-1)
        return v + q[..., 3:] * twice + torch.cross(xyz, twice, dim=-1)

    result = action.float().clone()
    p = result[..., :18].reshape(*result.shape[:2], 6, 3)
    shift = rotate(inverse, from_position.float() - to_position.float())[:, None, None]
    result[..., :18] = (rotate(relative, p) + shift).flatten(-2)
    q = result[..., 18:42].reshape(*result.shape[:2], 6, 4)
    result[..., 18:42] = normalize_quat_xyzw(_quat_multiply_xyzw(relative, q)).flatten(-2)
    return result


def paired_previous_reference(physical, inputs, reference, valid):
    """Native collator layout [first queries, following queries], shift15.

    Detached first-query predictions supply following-query consistency in the
    following camera frame. Actual cache feedback takes precedence; dropout
    keeps its clean GT reference and disabled previous-valid mask.
    """
    if "g1_spatial_consistency_pair_count" not in inputs:
        return reference, valid
    count = int(inputs["g1_spatial_consistency_pair_count"])
    if len(physical) != 2 * count:
        raise ValueError("Paired camera batch must contain2*pair_count observations")
    transformed = transform_camera_action(
        physical[:count, 15:45].detach(),
        inputs["camera_anchor_position"][:count],
        inputs["camera_anchor_quaternion"][:count],
        inputs["camera_anchor_position"][count:],
        inputs["camera_anchor_quaternion"][count:],
    )
    source = inputs["camera_previous_source"][count:]
    use_pair = (source != 0) & (source != 1)
    reference = reference.clone()
    reference[count:, :30] = torch.where(
        use_pair[:, None, None], transformed, reference[count:, :30]
    )
    valid = valid.clone()
    first_valid = inputs["action_mask"][:count, 15:45].bool().all(-1)
    valid[count:, :30] &= ~use_pair[:, None] | first_valid
    return reference, valid


def trajectory_error(pred, target, valid, weights, *, orders, scales=None, sample_weight=None):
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
    start = 0
    if sample_weight is None:
        sample_weight = pred.new_ones(len(pred))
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
            width = 18 if name == "rotation" else sl.stop - sl.start
            tolerance = tolerances[order]
            if scales is not None:
                tolerance = scales[:, order, start : start + width].reshape(
                    len(pred), 1, *error.shape[2:]
                )
            per_tick = (
                F.smooth_l1_loss(error / tolerance, torch.zeros_like(error), reduction="none")
                .flatten(2)
                .mean(-1)
            )
            term = (per_tick * mask * weight[None] * sample_weight[:, None]).sum() / (
                len(p) * weight.sum().clamp_min(1)
            )
            metrics[f"{name}_order{order}"] = term.detach()
            terms.append(term)
        start += 18 if name == "rotation" else sl.stop - sl.start
    return torch.stack(terms).mean(), metrics


class CameraSpatialActionHead(Gr00tN1d7ActionHead):
    def __init__(self, config):
        if getattr(config, "g1_camera_spatial_contract", None) != CONTRACT.to_dict():
            raise ValueError("New camera/previous30 checkpoint contract required")
        for key, value in (
            ("max_state_dim", 85),
            ("state_history_length", 13),
            ("max_action_dim", 62),
            ("action_horizon", 45),
        ):
            if getattr(config, key) != value:
                raise ValueError(f"Camera Spatial requires {key}={value}")
        native = copy.copy(config)
        native.g1_spatial_previous_chunk_conditioning = False
        native.g1_spatial_absolute_previous40 = False
        native.g1_spatial_residual_previous40 = False
        native.g1_spatial_rtc_enabled = False
        native.use_g1_spatial_ref_head = native.use_g1_spatial_receding_v2_head = True
        native.g1_spatial_condition_dim = 85
        super().__init__(native)
        self.config = config
        # Reuse native DiT, VLM self-attention, state MLP and six-point spatial/
        # temporal decoder. No plain Workhorse action decoder is substituted.
        self.state_encoder.requires_grad_(False)  # unused native fallback
        self.g1_spatial_previous_chunk_segment_embedding = nn.Parameter(
            torch.empty(1, 1, config.input_embedding_dim)
        )
        nn.init.normal_(self.g1_spatial_previous_chunk_segment_embedding, std=0.02)

    def prepare_previous_training_anchors(self, batch):
        # The measured optical camera is selected by data/runtime, not previous.
        return batch

    def _context(self, backbone, inputs):
        backbone = self.process_backbone_output(BatchFeature(data=dict(backbone)))
        backbone["backbone_attention_mask"] = backbone["backbone_attention_mask"].bool()
        if "image_mask" in backbone:
            backbone["image_mask"] = backbone["image_mask"].bool()
        state = inputs["state"]
        valid = inputs["state_valid"].bool()
        if state.shape[1:] != (13, 85) or valid.shape != state.shape[:2] or not valid[:, -1].all():
            raise ValueError("Require13 measured state85 frames and a real current observation")
        if not torch.isfinite(state).all():
            raise ValueError("Non-finite state")
        features = self.g1_spatial_conditioner(torch.where(valid[..., None], state, 0))
        features = features * valid[..., None]
        if self.training and self.state_dropout_prob:
            keep = torch.rand(len(state), 1, 1, device=state.device) >= self.state_dropout_prob
            features = features * keep
        prev = inputs["camera_previous"].detach().float()
        mask = inputs["camera_previous_valid"].float()
        if prev.shape[1:] != (30, 62) or mask.shape != prev.shape[:2]:
            raise ValueError("Previous must be camera-aligned30x62")
        if not torch.isfinite(prev).all() or not torch.isfinite(mask).all():
            raise ValueError("Non-finite previous")
        offset, scale = (
            inputs["camera_action_offset"].float(),
            inputs["camera_action_scale"].float(),
        )
        normalized = (prev - offset[:, None]) / scale[:, None]
        normalized[..., 18:42] = normalize_quat_xyzw(
            prev[..., 18:42].reshape(len(prev), 30, 6, 4)
        ).flatten(-2)
        previous_features = self.action_encoder(
            normalized.to(state),
            torch.full(
                (len(state),), self.num_timestep_buckets - 1, device=state.device, dtype=torch.long
            ),
            inputs["embodiment_id"],
        )
        previous_features = previous_features + self.g1_spatial_previous_chunk_segment_embedding.to(
            state
        )
        previous_features = previous_features + self.position_embedding.weight[:30][None].to(state)
        previous_features = previous_features * mask[..., None]
        return backbone, torch.cat((features, previous_features), 1)

    def _velocity(self, backbone, context, actions, time, embodiment):
        bucket = (time * self.num_timestep_buckets).long()
        af = self.action_encoder(actions, bucket, embodiment)
        af = af + self.position_embedding.weight[:45][None].to(af)
        kwargs = dict(
            hidden_states=torch.cat((context, af), 1),
            encoder_hidden_states=backbone.backbone_features,
            encoder_attention_mask=backbone.backbone_attention_mask,
            timestep=bucket,
            return_all_hidden_states=True,
        )
        if self.config.use_alternate_vl_dit:
            kwargs.update(
                image_mask=backbone.image_mask,
                backbone_attention_mask=backbone.backbone_attention_mask,
            )
        hidden, _ = self.model(**kwargs)
        result = self.action_decoder(hidden, embodiment)
        return result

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
        sample_weight = inputs.get("camera_sample_weight", gt.new_ones(len(gt))).float()
        gt_weights = gt_supervision_weights(device=gt.device)
        temporal_scales = inputs.get("camera_loss_scales")
        rotation_scale = inputs.get("camera_rotation_loss_scale", gt.new_full((len(gt), 18), 0.5))
        rotation_scale = rotation_scale.float().reshape(len(gt), 1, 6, 3)

        def mse(v, *, direct=True):
            weights = gt_weights if direct else torch.ones_like(gt_weights)
            return weighted_action_mse(v, valid, weights, sample_weight)

        p, r = (
            physical[..., :18].reshape(len(gt), 45, 6, 3),
            target[..., :18].reshape(len(gt), 45, 6, 3),
        )
        # Loss floors never rewrite input/output normalization or physical GT.
        position_scale = scale[..., :18].clamp_min(0.005).reshape(len(gt), 1, 6, 3)
        pos = mse((p - r) / position_scale)
        pair = torch.triu_indices(6, 6, offset=1, device=gt.device)
        relative = mse(
            ((p[:, :, pair[0]] - p[:, :, pair[1]]) - (r[:, :, pair[0]] - r[:, :, pair[1]]))
            / (
                position_scale[:, :, pair[0]].square() + position_scale[:, :, pair[1]].square()
            ).sqrt()
        )
        qp = normalize_quat_xyzw(physical[..., 18:42].reshape(len(gt), 45, 6, 4))
        angle = so3_relative_log_xyzw(qgt, qp)
        rotation_flow = mse((rv - omega) / rotation_scale)
        rotation_endpoint = mse(angle / rotation_scale)
        wrist = mse((physical[..., 42:48] - target[..., 42:48]) / scale[..., 42:48].clamp_min(0.01))
        finger = mse((physical[..., 48:] - target[..., 48:]) / scale[..., 48:].clamp_min(0.02))
        primary = (
            8.5 * (pos + 0.25 * relative)
            + rotation_flow
            + 0.3 * rotation_endpoint
            + 4 * wrist
            + finger
        )
        within, wm = trajectory_error(
            physical,
            target,
            valid,
            torch.ones(45, device=gt.device),
            orders=(1, 2),
            scales=temporal_scales,
            sample_weight=sample_weight,
        )
        previous = inputs["camera_previous_reference"].detach().float()
        reference = target.detach().clone()
        reference[:, :30] = previous
        pv = torch.zeros_like(valid)
        pv[:, :30] = inputs["camera_previous_valid"] > 0.5
        reference, pv = paired_previous_reference(physical, inputs, reference, pv)
        cross, cm = trajectory_error(
            physical,
            reference,
            valid & pv,
            consistency_weights(device=gt.device),
            orders=(0, 1, 2),
            scales=temporal_scales,
            sample_weight=sample_weight,
        )
        raw = 0.00504118762977 * within + 0.01 * cross
        temporal, factor = budget_temporal_loss(primary, raw, 1, max_total_fraction=0.15)
        loss = primary + temporal

        def fraction(flag):
            # DDP average of rank means; padding correction keeps the global
            # denominator equal to actual observations, not physical filler rows.
            return (flag.float() * sample_weight).mean()

        metrics = {
            "loss/primary": primary.detach(),
            "loss/normalized/position": pos.detach(),
            "loss/normalized/relative_position": relative.detach(),
            "loss/normalized/rotation_flow": rotation_flow.detach(),
            "loss/normalized/rotation_endpoint": rotation_endpoint.detach(),
            "loss/normalized/wrist": wrist.detach(),
            "loss/normalized/finger": finger.detach(),
            "loss/temporal/within_raw": within.detach(),
            "loss/temporal/cross_raw": cross.detach(),
            "loss/temporal/weighted": temporal.detach(),
            "metric/temporal/fraction": temporal.detach() / loss.detach().clamp_min(1e-12),
            "metric/temporal/budget_factor": factor.detach(),
            "metric/previous/model_fraction": fraction(inputs["camera_previous_source"] == 0),
            "metric/previous/rw_fraction": fraction(inputs["camera_previous_source"] == 2),
        }
        metrics.update(
            {
                "metric/pose_rmse_m": mse(p - r, direct=False).detach().sqrt(),
                "metric/rotation_rmse_rad": (mse(angle, direct=False).detach() * 3).sqrt(),
                "metric/wrist_rmse_rad": mse(physical[..., 42:48] - target[..., 42:48])
                .detach()
                .sqrt(),
                "metric/finger_rmse_rad": mse(physical[..., 48:] - target[..., 48:])
                .detach()
                .sqrt(),
                "metric/previous/dropout_fraction": fraction(inputs["camera_previous_source"] == 1),
                "metric/previous/gt_fraction": fraction(inputs["camera_previous_source"] == 3),
            }
        )
        if "camera_feedback_requested" in inputs:
            metrics["metric/previous/cache_miss_fraction"] = fraction(
                (inputs["camera_feedback_requested"] > 0.5)
                & (inputs["camera_previous_source"] != 0)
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
