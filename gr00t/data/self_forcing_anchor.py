"""Opt-in reference self-forcing with one common anchor for inputs and labels.

Recorded physical observations remain recorded. Only the reference history and
its coordinate frame free-run; this is not a simulated on-policy state rollout.
"""

import os

import numpy as np


CONTRACT = {
    "version": 1,
    "anchor": "committed_model_reference_at_query_time",
    "bootstrap": "measured_pelvis",
    "state": "recorded_physical_state_reexpressed",
    "z": "world_absolute",
    "teacher_reference_reset": False,
}
TOKEN = "committed-model-reference-v1"


def enabled():
    return os.environ.get("G1_SPATIAL_SELF_FORCING_ANCHOR", "0") == "1"


def check_manifest(manifest):
    actual = manifest.get("self_forcing_anchor")
    if enabled() and actual != CONTRACT:
        raise ValueError("Self-forcing requires a fresh rolling-reference-anchor cache")
    if not enabled() and actual is not None:
        raise ValueError("Rolling-reference-anchor cache requires the matching consumer mode")


def validate_episode(data, length):
    if enabled():
        if data.get("anchor_contract", np.asarray("")).item() != TOKEN:
            raise ValueError("Self-forcing episode has no matching anchor contract")
        anchors = data.get("query_anchors")
        if anchors is None or anchors.shape != (length, 4) or not np.isfinite(anchors).all():
            raise ValueError("Invalid cached self-forcing query anchors")
    elif "query_anchors" in data:
        raise ValueError("Cannot consume rolling anchors as dataset-anchor previous")


def reference_anchor(buffer, step):
    """Use the deployed buffer's committed/blended row at the query clock."""
    window = buffer.sample(np.asarray([step], np.int64))
    root = window.world_key_pos[0, 0].copy()
    x, y, z, w = window.world_key_rot_xyzw[0, 0]
    yaw = float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
    if not np.isfinite(root).all() or not np.isfinite(yaw):
        raise ValueError("Non-finite committed reference anchor")
    return root, yaw, bool(window.padded[0])


def reexpress_action(action, old_root, old_yaw, root, yaw):
    from gr00t.data.predicted_previous import reexpress_pelvis_history_in_query_anchor

    result = np.asarray(action, np.float32).copy()
    shape = result.shape[:-1] + (6,)
    p = result[..., :18].reshape(*shape, 3)
    q = result[..., 18:42].reshape(*shape, 4)
    p, q = reexpress_pelvis_history_in_query_anchor(
        p, q, np.broadcast_to(old_root, p.shape), np.full(shape, old_yaw), root, yaw
    )
    result[..., :18] = p.reshape(*result.shape[:-1], 18)
    result[..., 18:42] = q.reshape(*result.shape[:-1], 24)
    return result


def measured_bootstrap(step):
    """Recover measured world pelvis from recorded current-state27/69."""
    from gr00t.data.predicted_previous import reexpress_pelvis_history_in_query_anchor

    root = np.asarray(step.metadata["g1_spatial_v2_query_root_xyz"], np.float32).reshape(3)
    yaw = float(np.asarray(step.metadata["g1_spatial_v2_query_root_heading_yaw"]).reshape(-1)[0])
    if "pelvis_heading_xy_world_z_pos" in step.states:
        p = np.asarray(step.states["pelvis_heading_xy_world_z_pos"], np.float32)[-1:]
        q = np.asarray(step.states["pelvis_heading_rot"], np.float32)[-1:]
    else:
        p = np.asarray(step.states["measured_key_pos"], np.float32)[-1:, :3]
        q = np.asarray(step.states["measured_key_rot"], np.float32)[-1:, :4]
    world_p, world_q = reexpress_pelvis_history_in_query_anchor(
        p, q, root[None], np.asarray([yaw]), np.zeros(3), 0.0
    )
    x, y, z, w = world_q[0]
    measured_yaw = np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return world_p[0], float(measured_yaw)


def reanchor_step(step, root, yaw):
    """Transform one extracted physical sample, preserving world ground truth."""
    from gr00t.data.predicted_previous import reexpress_pelvis_history_in_query_anchor
    from gr00t.data.state_action.g1_measured_sixpoint import reanchor_sixpoint

    old_root = np.asarray(step.metadata["g1_spatial_v2_query_root_xyz"], np.float32).reshape(3)
    old_yaw = float(
        np.asarray(step.metadata["g1_spatial_v2_query_root_heading_yaw"]).reshape(-1)[0]
    )
    positions = np.asarray(
        step.states.get("pelvis_heading_xy_world_z_pos", step.states.get("measured_key_pos"))
    )
    count = len(positions)
    if "pelvis_heading_xy_world_z_pos" in step.states:
        step.states["pelvis_heading_xy_world_z_pos"], step.states["pelvis_heading_rot"] = (
            reexpress_pelvis_history_in_query_anchor(
                positions,
                np.asarray(step.states["pelvis_heading_rot"]),
                np.broadcast_to(old_root, positions.shape),
                np.full(count, old_yaw),
                root,
                yaw,
            )
        )
    if "measured_key_pos" in step.states:
        step.states["measured_key_pos"], step.states["measured_key_rot"] = reanchor_sixpoint(
            step.states["measured_key_pos"],
            step.states["measured_key_rot"],
            np.broadcast_to(old_root, (count, 3)),
            np.full(count, old_yaw),
            root,
            yaw,
        )
    # Cache policy inputs omit actions, but keep extracted labels coherent for
    # audit/reuse. The actual trainer reexpresses its clean labels late below.
    if step.actions:
        names = (
            "future_heading_xy_world_z_key_pos",
            "future_heading_key_rot",
            "extra_control_target",
        )
        values = np.concatenate([step.actions[k] for k in names], axis=-1)
        values = reexpress_action(values, old_root, old_yaw, root, yaw)
        for key, a, b in zip(names, (0, 18, 42), (18, 42, 62)):
            step.actions[key] = values[:, a:b].copy()
    for key, value in (
        ("g1_spatial_v2_query_root_xyz", root),
        ("g1_spatial_v2_query_root_heading_yaw", [yaw]),
        ("g1_spatial_query_anchor_xy_yaw", [root[0], root[1], yaw]),
    ):
        if key in step.metadata:
            shape = np.asarray(step.metadata[key]).shape
            step.metadata[key] = np.asarray(value, np.float32).reshape(shape)
    return step


def reanchor_batch(batch, rows, anchors, *, previous=None):
    """Vectorized late binding: change state/clean GT frame, never world labels.

    Previous values have already been copied from the cache in the destination
    frame. Affine metadata is emitted by the same active training processor.
    """
    import torch

    if not rows:
        return
    required = [
        "g1_spatial_state_offset",
        "g1_spatial_state_scale",
        "g1_spatial_action_target",
        "g1_spatial_action_offset",
        "g1_spatial_action_scale",
        "g1_spatial_v2_query_root_xyz",
        "g1_spatial_v2_query_root_heading_yaw",
    ]
    if any(k not in batch for k in required):
        raise ValueError("Self-forcing late binding lacks physical state/action/anchor metadata")
    device = batch["state"].device
    ix = torch.as_tensor(rows, device=device, dtype=torch.long)
    new = torch.as_tensor(
        anchors if torch.is_tensor(anchors) else np.asarray(anchors),
        device=device,
        dtype=torch.float32,
    )
    old = batch["g1_spatial_v2_query_root_xyz"][ix].float().reshape(-1, 3)
    old_yaw = batch["g1_spatial_v2_query_root_heading_yaw"][ix].float().reshape(-1)
    new_yaw = new[:, 3]
    if new.shape != (len(rows), 4) or not bool(torch.isfinite(new).all()):
        raise ValueError("Invalid self-forcing late anchor")

    def points(value):
        value = value.float()
        c, s = old_yaw.cos()[:, None, None], old_yaw.sin()[:, None, None]
        wx = old[:, 0, None, None] + c * value[..., 0] - s * value[..., 1]
        wy = old[:, 1, None, None] + s * value[..., 0] + c * value[..., 1]
        dx, dy = wx - new[:, 0, None, None], wy - new[:, 1, None, None]
        c, s = new_yaw.cos()[:, None, None], new_yaw.sin()[:, None, None]
        return torch.stack((c * dx + s * dy, -s * dx + c * dy, value[..., 2]), -1)

    def quats(value):
        x, y, z, w = value.float().unbind(-1)
        angle = (old_yaw - new_yaw) / 2
        c, s = angle.cos()[:, None, None], angle.sin()[:, None, None]
        value = torch.stack((c * x - s * y, c * y + s * x, c * z + s * w, c * w - s * z), -1)
        return torch.where(value[..., 3:4] < 0, -value, value)

    action_offset = batch["g1_spatial_action_offset"][ix].float()[:, None, :]
    action_scale = batch["g1_spatial_action_scale"][ix].float()[:, None, :]
    target = batch["g1_spatial_action_target"][ix].float().clone()
    target[..., :18] = points(target[..., :18].reshape(len(rows), -1, 6, 3)).flatten(-2)
    target[..., 18:42] = quats(target[..., 18:42].reshape(len(rows), -1, 6, 4)).flatten(-2)
    batch["g1_spatial_action_target"][ix] = target.to(batch["g1_spatial_action_target"].dtype)
    encoded_action = batch["action"][ix].clone()
    encoded_action[..., :42] = (
        (target[..., :42] - action_offset[..., :42]) / action_scale[..., :42]
    ).to(encoded_action.dtype)
    batch["action"][ix] = encoded_action
    offset = batch["g1_spatial_state_offset"][ix].float()[:, None, :]
    scale = batch["g1_spatial_state_scale"][ix].float()[:, None, :]
    state = batch["state"][ix].float() * scale + offset
    widths = batch.get("g1_spatial_state_width")
    if widths is None:
        width = state.shape[-1]
    else:
        widths = widths[ix].reshape(-1)
        if not bool((widths == widths[0]).all()):
            raise ValueError("Mixed self-forcing state schemas in a batch")
        width = int(widths[0].item())
    if width == 85:
        state[..., 20:38] = points(state[..., 20:38].reshape(len(rows), -1, 6, 3)).flatten(-2)
        state[..., 38:62] = quats(state[..., 38:62].reshape(len(rows), -1, 6, 4)).flatten(-2)
    elif width in (27, 69):
        state[..., 20:23] = points(state[..., 20:23].unsqueeze(-2)).squeeze(-2)
        state[..., 23:27] = quats(state[..., 23:27].unsqueeze(-2)).squeeze(-2)
    else:
        raise ValueError("Self-forcing requires measured state27/69/85")
    if width == 69:
        state[..., 27:45] = points(state[..., 27:45].reshape(len(rows), -1, 6, 3)).flatten(-2)
        state[..., 45:69] = quats(state[..., 45:69].reshape(len(rows), -1, 6, 4)).flatten(-2)
    encoded_state = batch["state"][ix].clone()
    pose_end = 62 if width == 85 else width
    encoded_state[..., 20:pose_end] = (
        (state[..., 20:pose_end] - offset[..., 20:pose_end]) / scale[..., 20:pose_end]
    ).to(encoded_state.dtype)
    batch["state"][ix] = encoded_state
    for key, value in (
        ("g1_spatial_v2_query_root_xyz", new[:, :3]),
        ("g1_spatial_v2_query_root_heading_yaw", new[:, 3]),
        ("g1_spatial_query_anchor_xy_yaw", new[:, [0, 1, 3]]),
    ):
        if key in batch:
            batch[key][ix] = value.reshape_as(batch[key][ix]).to(batch[key].dtype)
    flag = torch.zeros(batch["state"].shape[0], device=device)
    flag[ix] = 1
    batch["g1_spatial_self_forcing_anchor_used"] = flag
    if previous is not None:
        # Same geometry as state/clean GT, but previous is a noisy INPUT only.
        previous_out = previous.clone()
        physical = previous[ix].float() * action_scale + action_offset
        physical[..., :18] = points(physical[..., :18].reshape(len(rows), -1, 6, 3)).flatten(-2)
        physical[..., 18:42] = quats(physical[..., 18:42].reshape(len(rows), -1, 6, 4)).flatten(-2)
        encoded_previous = previous[ix].clone()
        encoded_previous[..., :42] = (
            (physical[..., :42] - action_offset[..., :42]) / action_scale[..., :42]
        ).to(previous_out.dtype)
        previous_out[ix] = encoded_previous
        return previous_out


def prepare_noisy_previous_anchor(batch, prepared):
    """Noisy GT anchors follow noisy previous[0]'s pelvis XY/yaw at query time.

    Model rows are already in their cache-owned anchors. Clean/dropout teacher
    rows keep the dataset GT anchor. Clone only writable geometry/labels: caller
    data, clean world targets, camera pixels and body joint angles stay intact.
    Source codes:0 GT,1 noisy teacher ref,2 model ref. Bootstrap invalid previous
    uses GT. A noisy previous is never substituted for a clean supervision target.
    """
    import torch

    if prepared is None:
        raise ValueError("Noisy reference anchor requires previous40")
    result = dict(batch)
    device = batch["state"].device
    noisy = prepared["noisy_samples"].bool()
    dropped = prepared["dropped_samples"].bool()
    predicted = (
        batch.get("g1_spatial_predicted_previous", torch.zeros_like(noisy)).bool().reshape(-1)
    )
    if bool((predicted & (noisy | dropped)).any()) or bool((noisy & dropped).any()):
        raise ValueError("Model/noisy/dropout previous branches must be disjoint")
    rows = (
        torch.nonzero(
            noisy & (prepared["valid"][:, 0] > 0.5) & (prepared["available"].reshape(-1) > 0.5),
            as_tuple=False,
        )
        .flatten()
        .tolist()
    )
    source = torch.zeros(len(noisy), dtype=torch.long, device=device)
    source[predicted] = 2
    previous = prepared["previous"]
    if rows:
        required = [
            "g1_spatial_v2_query_root_xyz",
            "g1_spatial_v2_query_root_heading_yaw",
            "g1_spatial_query_anchor_xy_yaw",
            "g1_spatial_action_target",
            "action",
            "g1_spatial_action_offset",
            "g1_spatial_action_scale",
            "g1_spatial_state_offset",
            "g1_spatial_state_scale",
        ]
        if any(k not in batch for k in required):
            raise ValueError(
                "Noisy reference anchoring requires original physical affine/GT metadata"
            )
        ix = torch.as_tensor(rows, device=device, dtype=torch.long)
        offset = batch["g1_spatial_action_offset"][ix].float().reshape(-1, 1, 62)
        scale = batch["g1_spatial_action_scale"][ix].float().reshape(-1, 1, 62)
        physical = previous[ix].float() * scale + offset
        first_pos = physical[:, 0, :3]
        first_q = physical[:, 0, 18:22]
        norm = first_q.norm(dim=-1)
        if not bool(torch.isfinite(physical).all()) or not bool(
            torch.allclose(norm, torch.ones_like(norm), atol=0.025, rtol=0)
        ):
            raise ValueError("Noisy reference pelvis must have finite unit-quaternion pose")
        first_q = first_q / norm[:, None]
        root = batch["g1_spatial_v2_query_root_xyz"][ix].float().reshape(-1, 3)
        yaw = batch["g1_spatial_v2_query_root_heading_yaw"][ix].float().reshape(-1)
        x, y, z, w = first_q.unbind(-1)
        noisy_yaw = yaw + torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        anchors = torch.stack(
            (
                root[:, 0] + yaw.cos() * first_pos[:, 0] - yaw.sin() * first_pos[:, 1],
                root[:, 1] + yaw.sin() * first_pos[:, 0] + yaw.cos() * first_pos[:, 1],
                torch.zeros_like(yaw),
                torch.atan2(noisy_yaw.sin(), noisy_yaw.cos()),
            ),
            -1,
        )
        for key in [
            "state",
            "action",
            "g1_spatial_action_target",
            "g1_spatial_v2_query_root_xyz",
            "g1_spatial_v2_query_root_heading_yaw",
            "g1_spatial_query_anchor_xy_yaw",
        ]:
            result[key] = batch[key].clone()
        old_model_flag = batch.get("g1_spatial_self_forcing_anchor_used")
        previous = reanchor_batch(result, rows, anchors, previous=previous)
        # Keep the established model-feedback metric separate from noisy anchors.
        if old_model_flag is not None:
            result["g1_spatial_self_forcing_anchor_used"] = old_model_flag
        else:
            result["g1_spatial_self_forcing_anchor_used"] = predicted.to(torch.float32)
        source[ix] = 1
    result.update(
        g1_spatial_previous_chunk_aligned_action=previous,
        g1_spatial_previous_chunk_valid_mask=prepared["valid"],
        g1_spatial_previous_chunk_available=prepared["available"],
        g1_spatial_previous_augmentation_applied=torch.tensor(True, device=device),
        g1_spatial_previous_noisy_samples=noisy,
        g1_spatial_previous_dropped_samples=dropped,
        g1_spatial_previous_anchor_source=source,
    )
    if bool((dropped & (source != 0)).any()):
        raise ValueError("Dropout must retain the GT query anchor")
    return result
