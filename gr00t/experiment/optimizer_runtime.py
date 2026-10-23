"""Explicit AdamW implementation selection without changing optimizer history."""

import torch


def restore_fused_adamw_runtime(optimizer):
    """Checkpoint groups may restore fused=None; retain moments and enable fusion.

    Accelerate can wrap the torch optimizer. Only the execution flags and the
    device of scalar step counters change; hyperparameters and moments do not.
    """
    base = optimizer
    seen = set()
    while not isinstance(base, torch.optim.AdamW):
        if id(base) in seen or not hasattr(base, "optimizer"):
            raise TypeError("Fused AdamW requires a torch AdamW optimizer")
        seen.add(id(base))
        base = base.optimizer
    for group in base.param_groups:
        if any(parameter.device.type != "cuda" for parameter in group["params"]):
            raise ValueError("Fused AdamW runtime requires CUDA parameters")
        group["fused"] = True
        group["foreach"] = False
        for parameter in group["params"]:
            state = base.state.get(parameter, {})
            step = state.get("step")
            if torch.is_tensor(step) and step.device != parameter.device:
                state["step"] = step.to(parameter.device)
    base.defaults.update(fused=True, foreach=False)
    return {"groups": len(base.param_groups), "states": len(base.state), "fused": True}
