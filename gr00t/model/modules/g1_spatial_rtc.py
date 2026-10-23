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
        raise ValueError("RTC requires explicit aligned previous metadata, including bootstrap zeros")
    previous = prepared["previous"].detach()
    valid = prepared["valid"].detach()
    if previous.ndim != 3 or previous.shape[1:] != (40, 62):
        raise ValueError("RTC transport must be aligned previous40 x62")
    if valid.shape != previous.shape[:2]:
        raise ValueError("RTC previous validity shape mismatch")
    # A missing/holey/tail prefix is never filled with invented future actions.
    known = torch.cumprod((valid[:, :prefix_steps] > .5).to(torch.int64), dim=1).bool()
    prefix = previous.new_zeros((previous.shape[0], action_horizon, 62))
    mask = torch.zeros(prefix.shape[:2], device=previous.device, dtype=torch.bool)
    prefix[:, :prefix_steps] = previous[:, :prefix_steps]
    mask[:, :prefix_steps] = known
    selected = prefix[mask]
    if selected.numel():
        if not bool(torch.isfinite(selected).all()):
            raise FloatingPointError("Non-finite RTC prefix")
        norms = selected[:, 18:42].float().reshape(-1, 6, 4).norm(dim=-1)
        if bool((norms < 1e-6).any()) or not bool(torch.allclose(norms, torch.ones_like(norms), atol=.025, rtol=0)):
            raise ValueError("RTC quaternion prefix must be unit xyzw (identity-normalized action group)")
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
        state_times = torch.full((mask.shape[0], state_tokens), clean_bucket,
                                 device=times.device, dtype=times.dtype)
        times = torch.cat((state_times, times), dim=1)
    return times


def rtc_suffix_loss_mask(action_mask, prefix_mask):
    return action_mask * (~prefix_mask).unsqueeze(-1).to(action_mask)
