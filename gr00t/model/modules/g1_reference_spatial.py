"""Oct23 native RTC head, measured camera-heading state10x62 and AR feedback.

No additional previous tokens, no residual output, no post-hoc output blending.
The restored native RTC math and original physical loss coefficients are reused.
"""

from g1_reference_spatial.geometry import CONTRACT
import torch
from transformers.feature_extraction_utils import BatchFeature

from gr00t.model.modules.g1_rtc_oct23_core import Gr00tN1d7ActionHead


class ReferenceSpatialActionHead(Gr00tN1d7ActionHead):
    def __init__(self, config):
        if config.g1_reference_spatial_contract != CONTRACT.to_dict():
            raise ValueError("Require camera-heading RTC state10x62 checkpoint contract")
        if (config.max_state_dim, config.state_history_length, config.action_horizon) != (
            62,
            10,
            45,
        ):
            raise ValueError("Require state10x62 / action45x62")
        super().__init__(config)
        self._measured_state_valid = None

    def prepare_previous_training_anchors(self, batch):
        # Predictions never move the measured camera-heading query frame.
        return batch

    def _g1_current_heading_key_rotations(self, state):
        # Preserve the successful identity-source SO3 flow; measured rotations
        # are observations, not an extra generative coordinate transform.
        q = state.new_zeros((len(state), 6, 4))
        q[..., 3] = 1
        return q

    def _apply_g1_spatial_conditioning(self, state):
        features = super()._apply_g1_spatial_conditioning(state)
        valid = self._measured_state_valid
        if valid is None or valid.shape != state.shape[:2] or not valid[:, -1].all():
            raise ValueError("Require real newest measurement and explicit history validity")
        return features * valid[..., None].to(features)

    def _inputs(self, inputs, *, training):
        x = BatchFeature(data=dict(inputs))
        state = x["state"]
        if state.shape[1:] != (10, 62):
            raise ValueError("Measured state must be10x62")
        self._measured_state_valid = x["state_valid"].bool()
        p = x["camera_previous"].detach().float()
        m = x["camera_previous_valid"].float()
        if p.shape[1:] != (30, 62) or m.shape != p.shape[:2]:
            raise ValueError("Require aligned previous30")
        offset = x["camera_action_offset"].float()
        scale = x["camera_action_scale"].float()
        previous = (p - offset[:, None]) / scale[:, None]
        previous[..., 18:42] = p[..., 18:42]
        x["g1_spatial_previous_chunk_aligned_action"] = previous
        x["g1_spatial_previous_chunk_valid_mask"] = m
        x["g1_spatial_previous_chunk_available"] = m.any(1).float()[:, None]
        x["g1_spatial_action_offset"] = offset
        x["g1_spatial_action_scale"] = scale
        if training:
            x["g1_rtc_transition_enabled"] = x["camera_previous_source"] == 0
            # Original masked reductions exclude shape-only rank fillers. The
            # rank factor below retains EXACT132 genuine pairs with5ranks.
            w = x.get("camera_sample_weight")
            if w is not None:
                x["action_mask"] = x["action_mask"] * (w > 0)[:, None, None]
            x["g1_spatial_action_target"] = (
                x["action"].detach().float() * scale[:, None] + offset[:, None]
            )
            pos = x["camera_anchor_position"].float()
            q = x["camera_anchor_quaternion"].float()
            yaw = torch.atan2(
                2 * (q[:, 3] * q[:, 2] + q[:, 0] * q[:, 1]),
                1 - 2 * (q[:, 1].square() + q[:, 2].square()),
            )
            # Same original cross-query loss, extended only to translate camera Z.
            x["g1_spatial_query_anchor_xy_yaw"] = torch.cat((pos, yaw[:, None]), -1)
        return x

    def forward(self, backbone, inputs):
        x = self._inputs(inputs, training=True)
        try:
            out = super().forward(BatchFeature(data=dict(backbone)), x)
        finally:
            self._measured_state_valid = None
        w = inputs.get(
            "camera_sample_weight", inputs["state"].new_ones(len(inputs["state"]))
        ).float()
        factor = w.mean()
        out["loss"] = out["loss"] * factor
        metrics = out["loss_metrics"]
        source = inputs["camera_previous_source"]
        for key in list(metrics):
            if key.startswith("loss/"):
                metrics[key] = metrics[key] * factor.detach()
        metrics.update(
            {
                "metric/previous/model_fraction": ((source == 0).float() * w).mean().detach(),
                "metric/previous/gt_fraction": ((source == 3).float() * w).mean().detach(),
                "metric/previous/noisy_fraction": source.new_zeros((), dtype=torch.float32),
                "metric/previous/dropout_fraction": source.new_zeros((), dtype=torch.float32),
            }
        )
        for source_key, metric in [
            ("camera_feedback_age_steps", "cache_age_steps"),
            ("camera_feedback_max_age_steps", "cache_max_age_steps"),
        ]:
            if source_key in inputs:
                metrics["metric/previous/" + metric] = inputs[source_key].float().mean().detach()
        return out

    def get_action(self, backbone, inputs, options=None):
        x = self._inputs(inputs, training=False)
        try:
            return super().get_action(BatchFeature(data=dict(backbone)), x, options)
        finally:
            self._measured_state_valid = None
