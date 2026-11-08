"""Historical H60 RTC helper retained solely for legacy outer-module imports.

The active H45 RTC15 adapter NEVER calls this auxiliary loss.
"""

import torch


def rtc_plan_continuity_terms(
    estimate,
    prepared,
    action_mask,
    action_offset,
    action_scale,
    groups,
    *,
    reference_step_s,
    **tolerances,
):
    """Softly match editable overlap and the frozen-to-editable seam.

    previous40 already occupies THIS query's clock/anchor. We left-pad it by20
    invalid rows, assign origin -20*dt, and reuse the established world/SO3
    overlap implementation. This helper is loss-only: the head separately encodes editable20 condition
    tokens; no extra model call, hard clamp of editable actions, or inference-time
    blending is introduced.
    All source-plan tensors are detached. Gradients reach only editable outputs
    when the caller supplies its RTC-clamped clean-action estimate.
    """
    from gr00t.model.modules.g1_spatial_ref_head import g1_spatial_async_overlap_consistency_losses

    previous = prepared["previous"].detach()
    valid = prepared["valid"].detach()
    if (
        estimate.ndim != 3
        or estimate.shape[1] != 60
        or previous.shape != (estimate.shape[0], 40, estimate.shape[2])
    ):
        raise ValueError("RTC continuity requires matching H60 prediction/previous40")
    if action_mask.shape != estimate.shape or valid.shape != previous.shape[:2]:
        raise ValueError("RTC continuity validity shape mismatch")
    if reference_step_s <= 0:
        raise ValueError("RTC continuity requires a positive control period")
    batch, _, width = estimate.shape
    # No recovery/continuity target exists before a complete committed prefix.
    ready = (valid[:, :20] > 0.5).all(dim=1)
    valid = (valid > 0.5).to(estimate) * ready[:, None]
    reference = torch.cat((estimate.new_zeros(batch, 20, width), previous.to(estimate)), dim=1)
    reference_mask = torch.cat((estimate.new_zeros(batch, 20), valid), dim=1)
    reference_mask = reference_mask[..., None].expand_as(estimate)
    offset = action_offset.detach().reshape(batch, -1)
    scale = action_scale.detach().reshape(batch, -1)
    common = dict(
        normalized_action_estimate=torch.cat((reference, estimate), dim=0),
        action_offset=torch.cat((offset, offset), dim=0),
        action_scale=torch.cat((scale, scale), dim=0),
        groups=groups,
        query_anchor_xy_yaw=estimate.new_zeros(2 * batch, 3),
        trajectory_origin_time_s=torch.cat(
            (estimate.new_full((batch,), -20 * reference_step_s), estimate.new_zeros(batch))
        ),
        pair_count=batch,
        reference_step_s=reference_step_s,
        activation_step=0,
        **tolerances,
    )
    # Decay reliance on the old, increasingly uncertain plan across editable20.
    soft = torch.zeros_like(action_mask)
    soft[:, 20:40] = (
        action_mask[:, 20:40]
        * torch.linspace(1.0, 0.05, 20, device=estimate.device, dtype=estimate.dtype)[None, :, None]
    )
    soft_terms = g1_spatial_async_overlap_consistency_losses(
        action_mask=torch.cat((reference_mask, soft), dim=0), **common
    )
    # Unlike the primary-loss suffix mask, this mask deliberately crosses19->20.
    # Compare the old plan's intended velocity/acceleration, not zero velocity.
    seam = torch.zeros_like(action_mask)
    seam[:, 18:22] = action_mask[:, 18:22]
    seam_terms = g1_spatial_async_overlap_consistency_losses(
        action_mask=torch.cat((reference_mask, seam), dim=0), **common
    )
    return soft_terms, seam_terms
