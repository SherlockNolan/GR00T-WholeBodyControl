"""Flow-path RTC reused from the successful native camera-frame deployment.

Network calls keep the training autocast precision. The accepted prior and
integration state retain FP32. The caller supplies a timestamp-aligned prior
and a C2 mask over the committed prefix and remaining valid overlap.
This is our flow-inpainting adapter, not the paper's full-Jacobian guidance.
"""

import torch


@torch.no_grad()
def integrate_flow_inpaint(velocity_fn, noise, *, steps=10, prior=None, weights=None):
    """Condition the noisy flow path, then preserve the committed endpoint.

    Known samples follow the same initial Gaussian realization to the prior,
    so an intermediate noisy action is never replaced by a clean target.
    No derivative of the denoiser is used. A missing previous tail must have
    weight0, and a weight1 sample remains exactly equal to its accepted prior.
    """
    if not isinstance(steps, int) or steps <= 0:
        raise ValueError("RTC needs a positive integer number of flow steps")
    if noise.ndim != 3 or not bool(torch.isfinite(noise).all()):
        raise ValueError("Expected finite [batch,horizon,action] flow noise")
    if (prior is None) != (weights is None):
        raise ValueError("RTC prior and weights must be supplied together")
    actions = noise.detach().float().clone()
    initial = actions.clone()
    if prior is not None:
        if prior.shape != noise.shape or weights.shape != noise.shape[:2]:
            raise ValueError("RTC prior/grid shape mismatch")
        if not bool(torch.isfinite(prior).all()) or not bool(torch.isfinite(weights).all()):
            raise ValueError("Non-finite RTC prior or weights")
        if bool(((weights < 0) | (weights > 1)).any()):
            raise ValueError("RTC weights outside [0,1]")
        prior = prior.detach().to(device=actions.device, dtype=torch.float32)
        weights = weights.detach().to(device=actions.device, dtype=torch.float32)[..., None]
        if not bool(weights.any()):
            prior = None
    for k in range(steps):
        t = k / steps
        if prior is not None:
            known = (1 - t) * initial + t * prior
            actions = (1 - weights) * actions + weights * known
        # Preserve the native velocity division's dtype/rounding. In particular,
        # BF16 model output is divided before promotion into the FP32 state.
        actions = actions + velocity_fn(actions, t) / steps
        if not bool(torch.isfinite(actions).all()):
            raise FloatingPointError(f"Non-finite RTC trajectory at Euler step{k}")
    if prior is not None:
        actions = (1 - weights) * actions + weights * prior
    return actions.detach()
