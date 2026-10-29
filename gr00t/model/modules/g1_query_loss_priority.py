"""Detached per-query physical reconstruction losses; no task/event rules."""

import math

import torch


@torch.no_grad()
def query_loss_priority(estimate, target, offset, scale, mask, noise_time):
    pred = estimate.float() * scale.float().reshape(-1, 1, 62) + offset.float().reshape(-1, 1, 62)
    target, mask = target.float(), mask.float()
    # Endpoint errors scale with remaining diffusion time. Remove that trivial
    # dependency before comparing queries drawn at different training timesteps.
    remaining = (1 - noise_time.float().reshape(-1, 1, 1)).clamp_min(0.05)
    pos = (pred[..., :18] - target[..., :18]).reshape(-1, 60, 6, 3).square().sum(-1) / (0.03**2)
    posmask = mask[..., :18].reshape(-1, 60, 6, 3).amin(-1)
    pq = estimate[..., 18:42].float().reshape(-1, 60, 6, 4)
    tq = target[..., 18:42].reshape(-1, 60, 6, 4)
    pq = torch.nn.functional.normalize(pq, dim=-1)
    tq = torch.nn.functional.normalize(tq, dim=-1)
    angle = 2 * torch.acos((pq * tq).sum(-1).abs().clamp(0, 1))
    rot = angle.square() / math.radians(5) ** 2
    rotmask = mask[..., 18:42].reshape(-1, 60, 6, 4).amin(-1)
    control = (pred[..., 42:] - target[..., 42:]).square()
    control[..., :6] /= 0.05**2
    control[..., 6:] /= 0.10**2
    errors = torch.cat((pos, rot, control), dim=-1) / remaining.square()
    valid = torch.cat((posmask, rotmask, mask[..., 42:]), dim=-1) > 0
    mean = (errors * valid).sum((1, 2)) / valid.sum((1, 2)).clamp_min(1)
    # Tail is selected by loss over every body/control channel and time row.
    # No hand, foot, task, event or trajectory position is manually selected.
    flat_errors = errors.flatten(1).masked_fill(~valid.flatten(1), -torch.inf)
    counts = valid.flatten(1).sum(1)
    tail_counts = torch.ceil(counts.float() * 0.10).long()
    max_tail = max(1, math.ceil(flat_errors.shape[1] * 0.10))
    largest = flat_errors.topk(max_tail, dim=1).values
    tail_mask = torch.arange(max_tail, device=errors.device)[None] < tail_counts[:, None]
    tail_mean = largest.masked_fill(~tail_mask, 0).sum(1) / tail_counts.clamp_min(1)
    scores = 0.5 * mean + 0.5 * tail_mean
    if not torch.isfinite(scores).all():
        raise FloatingPointError("Non-finite query priority loss")
    return scores
