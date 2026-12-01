"""Strict current-profile runtime ABI; no augmentation or coordinate changes here."""

from __future__ import annotations

import pickle
import struct

import numpy as np

GROUPS = {
    "wrist_pos": 6,
    "hand_joint_pos": 14,
    "measured_key_pos": 18,
    "measured_key_rot": 24,
    "body_joint_pos": 23,
}
EYES = ("ego_left", "ego_right")
PREVIOUS = "g1_spatial_previous_chunk_aligned_action"
MASK = "g1_spatial_previous_chunk_valid_mask"
AVAILABLE = "g1_spatial_previous_chunk_available"


def wire_pack(value):
    if isinstance(value, np.ndarray):
        return {
            "__ndarray__": value.tobytes(order="C"),
            "dtype": value.dtype.str,
            "shape": value.shape,
        }
    if isinstance(value, dict):
        return {k: wire_pack(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [wire_pack(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def wire_unpack(value):
    if isinstance(value, dict):
        if set(value) == {"__ndarray__", "dtype", "shape"}:
            return (
                np.frombuffer(value["__ndarray__"], dtype=value["dtype"])
                .reshape(value["shape"])
                .copy()
            )
        return {k: wire_unpack(v) for k, v in value.items()}
    if isinstance(value, list):
        return [wire_unpack(v) for v in value]
    return value


def recv_exact(peer, count):
    chunks = []
    while count:
        block = peer.recv(min(count, 1 << 20))
        if not block:
            raise ConnectionError("worker connection closed mid-frame")
        chunks.append(block)
        count -= len(block)
    return b"".join(chunks)


def receive(peer):
    size = struct.unpack("!Q", recv_exact(peer, 8))[0]
    if not 0 < size <= 128 * 1024 * 1024:
        raise ValueError("invalid local worker frame size")
    return wire_unpack(pickle.loads(recv_exact(peer, size)))


def send(peer, value):
    payload = pickle.dumps(wire_pack(value), protocol=pickle.HIGHEST_PROTOCOL)
    peer.sendall(struct.pack("!Q", len(payload)) + payload)


def decode(wire):
    """Runtime owns history/anchor/crop. Preserve eye-major, time-minor ordering."""
    if set(wire["video"]) != set(EYES) or set(wire["state"]) != set(GROUPS):
        raise ValueError("current profile requires two real eyes and exact state85 groups")
    images = []
    for eye in EYES:
        x = np.asarray(wire["video"][eye])
        if x.shape != (1, 3, 320, 320, 3) or x.dtype != np.uint8:
            raise ValueError(f"{eye}: expected uint8 [1,3,320,320,3], got {x.shape}/{x.dtype}")
        images.extend(x[0])
    states = []
    for key, width in GROUPS.items():
        x = np.asarray(wire["state"][key])
        if x.shape != (1, 3, width) or not np.isfinite(x).all():
            raise ValueError(f"{key}: invalid state shape or nonfinite data")
        states.append(x[0])
    states = np.concatenate(states, -1).astype(np.float32)
    q = states[:, 38:62].reshape(3, 6, 4)
    if not np.allclose(np.linalg.norm(q, axis=-1), 1, atol=2e-3):
        raise ValueError("state six-point xyzw rotations are not unit quaternions")
    meta = wire.get("metadata") or {}
    present = {PREVIOUS, MASK, AVAILABLE}.intersection(meta)
    if present and len(present) != 3:
        raise ValueError("partial previous transport")
    previous = np.zeros((40, 62), np.float32)
    mask = np.zeros(40, bool)
    available = False
    if present:
        p, m, a = (np.asarray(meta[k]) for k in (PREVIOUS, MASK, AVAILABLE))
        if p.shape != (1, 40, 62) or m.shape != (1, 40) or a.shape not in ((1,), (1, 1)):
            raise ValueError("expected previous [1,40,62], mask [1,40], availability [1,1]")
        if not np.isfinite(p).all() or not np.isin(m, [False, True]).all():
            raise ValueError("invalid previous values/mask")
        previous, mask, available = (
            p[0].astype(np.float32),
            m[0].astype(bool),
            bool(a.reshape(-1)[0]),
        )
        if not np.array_equal(mask, np.arange(40) < mask.sum()) or (mask.any() and not available):
            raise ValueError("previous validity must be an available contiguous prefix")
        if available != bool(mask.any()):
            raise ValueError("previous availability differs from its mask")
        if mask.any() and not np.allclose(
            np.linalg.norm(previous[mask, 18:42].reshape(-1, 6, 4), axis=-1), 1, atol=2e-3
        ):
            raise ValueError("previous rotations are not unit xyzw quaternions")
    instruction = wire["language"]["task"]
    while isinstance(instruction, (list, tuple, np.ndarray)):
        if len(instruction) != 1:
            raise ValueError("only batch1 language is supported")
        instruction = instruction[0]
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("missing language instruction")
    return dict(
        states=states,
        images=images,
        instruction=instruction,
        previous=previous,
        previous_mask=mask,
        available=available,
    )


def action_response(value):
    x = np.asarray(value, np.float32)
    if x.shape != (60, 62) or not np.isfinite(x).all():
        raise ValueError("native output must be finite [60,62]")
    if not np.allclose(np.linalg.norm(x[:, 18:42].reshape(60, 6, 4), axis=-1), 1, atol=2e-3):
        raise ValueError("native output rotations are not unit xyzw quaternions")
    return (
        {
            "future_heading_xy_world_z_key_pos": x[:, :18],
            "future_heading_key_rot": x[:, 18:42],
            "extra_control_target": x[:, 42:],
        },
        {"action_valid_mask": np.ones(60, bool)},
    )
