"""Strict full-model AdamW -> action-head-only state subset transition.

Use only with unchanged named-parameter order/architecture, standard HF's
two-group AdamW, and a fully trainable source checkpoint. Never reset moments
or LR silently. Model/RNG/TrainerState loading still uses the original HF path.
"""

import hashlib
import json
from pathlib import Path

import torch


def select_action_head_optimizer_state(source, model, optimizer, decay_names):
    named = list(model.named_parameters())
    by_id = {id(p): n for n, p in named}
    by_name = dict(named)
    decay_names = set(decay_names)
    source_names = [[n for n, _ in named if (n in decay_names) == decay] for decay in (True, False)]
    if len(source["param_groups"]) != 2 or len(optimizer.param_groups) != 2:
        raise ValueError("Full-to-head transition requires standard two-group AdamW")
    name_to_saved_id = {}
    for names, group in zip(source_names, source["param_groups"]):
        if len(names) != len(group["params"]):
            raise ValueError("Source optimizer/named parameter count mismatch")
        if "param_names" in group and group["param_names"] != names:
            raise ValueError("Source optimizer named parameter order mismatch")
        for name, saved_id in zip(names, group["params"]):
            if saved_id in name_to_saved_id.values():
                raise ValueError("Duplicate source optimizer parameter id")
            name_to_saved_id[name] = saved_id
            for key, tensor in source["state"].get(saved_id, {}).items():
                if (
                    key != "step"
                    and torch.is_tensor(tensor)
                    and tensor.shape != by_name[name].shape
                ):
                    raise ValueError(f"Source optimizer shape mismatch for {name}/{key}")
    target = optimizer.state_dict()
    selected, groups, selected_names = {}, [], []
    for actual_group, target_group, source_group in zip(
        optimizer.param_groups, target["param_groups"], source["param_groups"]
    ):
        names = [by_id[id(p)] for p in actual_group["params"]]
        if any(not n.startswith("action_head.") for n in names):
            raise ValueError("Non-action-head parameter selected by target optimizer")
        if float(actual_group["weight_decay"]) != float(source_group["weight_decay"]):
            raise ValueError("Optimizer weight decay changed during scope transition")
        group = {k: v for k, v in source_group.items() if k not in ("params", "param_names")}
        group.update(params=list(target_group["params"]), param_names=names)
        groups.append(group)
        for name, target_id in zip(names, target_group["params"]):
            source_id = name_to_saved_id[name]
            if source_id in source["state"]:
                selected[target_id] = source["state"][source_id]
        selected_names.extend(names)
    if not selected_names or any(
        p.requires_grad for n, p in named if not n.startswith("action_head.")
    ):
        raise ValueError("Backbone must be frozen and action head nonempty")
    manifest = dict(
        source_parameter_tensors=len(named),
        target_parameter_tensors=len(selected_names),
        source_state_tensors=len(source["state"]),
        target_state_tensors=len(selected),
        target_names=selected_names,
        moments_preserved=True,
        lr_preserved=True,
        dropped_only_frozen_backbone=True,
    )
    return dict(state=selected, param_groups=groups), manifest


def prepare_action_head_optimizer_view(checkpoint, destination, model, optimizer, decay_names):
    checkpoint, destination = Path(checkpoint), Path(destination)
    cfg = json.loads((checkpoint / "config.json").read_text())
    if not all(
        cfg.get(k, False)
        for k in ("tune_llm", "tune_visual", "tune_projector", "tune_diffusion_model", "tune_vlln")
    ):
        raise ValueError(
            "Expected fully trainable source checkpoint; ordinary head resume needs no conversion"
        )
    if destination.exists():
        raise FileExistsError("Do not reuse an unverified optimizer transition view")
    source = torch.load(
        checkpoint / "optimizer.pt", map_location="cpu", mmap=True, weights_only=True
    )
    subset, manifest = select_action_head_optimizer_state(source, model, optimizer, decay_names)
    manifest.update(
        source_checkpoint=str(checkpoint.resolve()),
        source_step=json.loads((checkpoint / "trainer_state.json").read_text())["global_step"],
    )
    destination.mkdir(parents=True)
    pending = destination / "optimizer.pending.pt"
    torch.save(subset, pending)
    pending.replace(destination / "optimizer.pt")
    # Copy this small file: the view remains valid if old run paths are archived.
    scheduler = (checkpoint / "scheduler.pt").read_bytes()
    (destination / "scheduler.pt").write_bytes(scheduler)
    manifest["scheduler_sha256"] = hashlib.sha256(scheduler).hexdigest()
    (destination / "conversion.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest
