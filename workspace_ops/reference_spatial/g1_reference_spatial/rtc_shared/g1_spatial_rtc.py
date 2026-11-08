"""Training-time RTC on the public H45 x 62 Spatial-v2 action ABI.

The caller supplies previous30 ALREADY aligned by absolute control time and
reexpressed in the new immutable query anchor. At nominal cadence this is
old[15:45]; prefix15 is therefore old[15:30], NOT old[:20] or old[-20:].
Training uses demonstrated previous, inference uses the preceding prediction.
No cache, extra model call, residual base, or learnable parameters are needed.
"""

import torch

from .g1_rtc_blended_target import build_rtc_blended_supervision as build_rtc_blended_supervision
from .g1_spatial_rtc_legacy_h60 import rtc_plan_continuity_terms as rtc_plan_continuity_terms


def prepare_rtc_prefix(prepared, *, action_horizon=45, prefix_steps=15):
    if action_horizon != 45 or prefix_steps != 15:
        raise ValueError("Spatial RTC contract requires H45 and prefix15")
    if prepared is None:
        raise ValueError(
            "RTC requires explicit aligned previous metadata, including bootstrap zeros"
        )
    previous = prepared["previous"].detach()
    valid = prepared["valid"].detach()
    if previous.ndim != 3 or previous.shape[1:] != (30, 62):
        raise ValueError("RTC transport must be aligned previous30 x62")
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
    suffix = ~prefix_mask.clone()
    # RTC latency prefix is never executed, including cold-start/no-previous.
    suffix[:, :15] = False
    return action_mask * suffix.unsqueeze(-1).to(action_mask)


# Legacy outer GR00T module imports this API; the restored H45 RTC core does not use it.
