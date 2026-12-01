"""Bind causal world feedback in the immutable measured camera-heading frame."""

import numpy as np
import torch


def bind_previous(batch, dataset, feedback, *, training_step=None):
    from . import quota

    if quota.enabled():
        return quota.bind_available_pairs(batch, dataset, feedback, training_step=training_step)
    if feedback is None or not getattr(feedback, "exact_demand", False):
        return
    requested = batch.get("camera_feedback_requested")
    if requested is None:
        return
    rows = torch.nonzero(requested > 0.5).flatten().tolist()
    if not rows:
        return
    device = batch["state"].device
    ids = torch.tensor(rows, device=device)
    # Always restore the original worker observation first. A repeated binding
    # after cache expiration must not retain an old model anchor or target.
    for target, base in [
        ("state", "camera_base_state"),
        ("action", "camera_base_action"),
        ("camera_anchor_position", "camera_base_anchor_position"),
        ("camera_anchor_quaternion", "camera_base_anchor_quaternion"),
    ]:
        batch[target][ids] = batch[base][ids]
    batch["camera_previous"][ids] = batch["camera_gt_previous"][ids]
    batch["camera_previous_reference"][ids] = batch["camera_gt_previous"][ids]
    batch["camera_previous_valid"][ids] = batch["camera_feedback_gt_valid"][ids]
    batch["camera_previous_source"][ids] = 3
    old_p = batch["camera_base_anchor_position"].detach().float().cpu().numpy()
    old_q = batch["camera_base_anchor_quaternion"].detach().float().cpu().numpy()
    indices = batch["camera_feedback_query_index"].detach().cpu().tolist()
    found, predictions, masks = [], [], []
    for row in rows:
        episode, t0 = dataset.index[int(indices[row])]
        value = feedback.get(
            episode,
            t0,
            dict(anchor_position=old_p[row], anchor_quaternion=old_q[row]),
            training_step=training_step,
        )
        if value is None or not value[1][0]:
            continue
        previous, valid = value
        found.append(row)
        predictions.append(previous)
        masks.append(valid)
    if not found:
        return
    ids = torch.tensor(found, device=device)

    def tensor(value):
        return torch.as_tensor(np.asarray(value), device=device, dtype=torch.float32)

    # feedback.get has ALREADY packed causal world predictions into the
    # immutable measured query frame. State, GT and anchor need no transport.
    previous = tensor(predictions)
    valid = tensor(masks)
    previous = torch.where(valid[..., None] > 0.5, previous, 0)
    batch["camera_previous"][ids] = previous
    batch["camera_previous_reference"][ids] = previous
    batch["camera_previous_valid"][ids] = valid
    batch["camera_previous_source"][ids] = 0
