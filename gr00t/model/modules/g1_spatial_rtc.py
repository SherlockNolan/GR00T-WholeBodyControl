"""Training-time RTC on the public H60 x 62 Spatial-v2 action ABI.

The caller supplies previous40 ALREADY aligned by absolute control time and
reexpressed in the new immutable query anchor. At nominal cadence this is
old[20:60]; prefix20 is therefore old[20:40], NOT old[:20] or old[-20:].
Training normally uses demonstrated previous; the opt-in mixed_predicted mode
late-binds a fresh on-demand prediction into the same prefix before forward.
Inference uses the preceding prediction. This module never calls a model or
adds previous-conditioning tokens or learnable parameters.
"""

import torch


def prepare_rtc_prefix(prepared, *, action_horizon=60, prefix_steps=20):
    if action_horizon != 60 or prefix_steps != 20:
        raise ValueError("Spatial RTC contract requires H60 and prefix20")
    if prepared is None:
        raise ValueError(
            "RTC requires explicit aligned previous metadata, including bootstrap zeros"
        )
    previous = prepared["previous"].detach()
    valid = prepared["valid"].detach()
    if previous.ndim != 3 or previous.shape[1:] != (40, 62):
        raise ValueError("RTC transport must be aligned previous40 x62")
    if valid.shape != previous.shape[:2]:
        raise ValueError("RTC previous validity shape mismatch")
    # A missing/holey/tail prefix is never filled with invented future actions.
    known = torch.cumprod((valid[:, :prefix_steps] > 0.5).to(torch.int64), dim=1).bool()
    prefix = previous.new_zeros((previous.shape[0], action_horizon, 62))
    mask = torch.zeros(prefix.shape[:2], device=previous.device, dtype=torch.bool)
    prefix[:, :prefix_steps] = previous[:, :prefix_steps]
    mask[:, :prefix_steps] = known
    selected = prefix[mask]
    if selected.numel():
        if not bool(torch.isfinite(selected).all()):
            raise FloatingPointError("Non-finite RTC prefix")
        norms = selected[:, 18:42].float().reshape(-1, 6, 4).norm(dim=-1)
        if bool((norms < 1e-6).any()) or not bool(
            torch.allclose(norms, torch.ones_like(norms), atol=0.025, rtol=0)
        ):
            raise ValueError(
                "RTC quaternion prefix must be unit xyzw (identity-normalized action group)"
            )
    return prefix, mask


def clamp_rtc_prefix(actions, prefix, mask):
    """Clamp Euclidean AND quaternion channels without linear quaternion mixing."""
    return torch.where(mask.unsqueeze(-1), prefix.to(actions), actions)


def rtc_token_timesteps(timesteps, mask, clean_bucket, *, state_tokens=0):
    """Set known action tokens to flow time1; suffix keeps its sampled time."""
    if timesteps.shape != (mask.shape[0],):
        raise ValueError("RTC sampled timestep batch mismatch")
    times = timesteps[:, None].expand_as(mask)
    times = torch.where(mask, torch.full_like(times, clean_bucket), times)
    if state_tokens:
        state_times = torch.full(
            (mask.shape[0], state_tokens), clean_bucket, device=times.device, dtype=times.dtype
        )
        times = torch.cat((state_times, times), dim=1)
    return times


def rtc_suffix_loss_mask(action_mask, prefix_mask):
    return action_mask * (~prefix_mask).unsqueeze(-1).to(action_mask)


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
