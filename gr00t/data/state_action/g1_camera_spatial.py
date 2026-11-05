"""Camera-frame Spatial ABI: measured state85, quaternion action62, previous30.

The optical camera at the newest LEFT exposure is immutable. This is a new
checkpoint/data contract; legacy ground-frame and Workhorse74 data are rejected.
"""

from dataclasses import asdict, dataclass

from gr00t.data.state_action.g1_workhorse import interpolate_stream
import numpy as np
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class CameraSpatialContract:
    version: str = "g1-camera-spatial85-prev30-rw-v1"
    state_frames: int = 13
    state_period: float = 0.1
    image_frames: int = 4
    image_period: float = 0.3
    horizon: int = 45
    action_period: float = 0.02
    replan_period: float = 0.3
    inference_steps: int = 4
    state_dim: int = 85
    action_dim: int = 62
    previous_steps: int = 30
    query_shift: int = 15

    def to_dict(self):
        return asdict(self)


CONTRACT = CameraSpatialContract()


def pack_camera_action(p, q, controls, anchor_p, anchor_q):
    p, q = np.asarray(p), np.asarray(q)
    r = Rotation.from_quat(anchor_q)
    local_p = r.inv().apply((p - anchor_p).reshape(-1, 3)).reshape(p.shape)
    local_q = (r.inv() * Rotation.from_quat(q.reshape(-1, 4))).as_quat().reshape(q.shape)
    return np.concatenate(
        (local_p.reshape(*p.shape[:-2], 18), local_q.reshape(*p.shape[:-2], 24), controls), -1
    ).astype(np.float32)


def unpack_camera_action(action, anchor_p, anchor_q):
    a = np.asarray(action)
    if a.shape[-1] != 62 or not np.isfinite(a).all():
        raise ValueError("Require finite physical camera action62")
    q = a[..., 18:42].reshape(*a.shape[:-1], 6, 4)
    if (np.linalg.norm(q, axis=-1) < 1e-6).any():
        raise ValueError("Zero quaternion in camera reference")
    r = Rotation.from_quat(anchor_q)
    p = r.apply(a[..., :18].reshape(-1, 3)).reshape(*a.shape[:-1], 6, 3) + anchor_p
    q = (r * Rotation.from_quat(q.reshape(-1, 4))).as_quat().reshape(q.shape)
    return p, q, a[..., 42:]


def pack_camera_state(p, q, controls, body, anchor_p, anchor_q):
    a = pack_camera_action(p, q, controls, anchor_p, anchor_q)
    return np.concatenate((a[..., 42:], a[..., :42], body), -1).astype(np.float32)


def observe_history(episode, t0):
    times = np.asarray(episode["measured_times"])
    body = np.asarray(episode["measured_body_joints"])
    if body.shape != (len(times), 23) or not np.isfinite(body).all():
        raise ValueError("Genuine measured23 body joints required; no padding/GT substitute")
    if np.max(np.diff(times)) > CONTRACT.state_period + 1e-6:
        raise ValueError("Dense measured history has gaps")
    wanted = t0 + np.arange(1 - CONTRACT.state_frames, 1) * CONTRACT.state_period
    p, q, u, valid = interpolate_stream(
        *(episode["measured_" + k] for k in ("times", "positions", "quaternions", "controls")),
        wanted,
        history=True,
    )
    ct = np.asarray(episode["camera_times"])
    if np.max(np.diff(ct)) > CONTRACT.state_period + 1e-6:
        raise ValueError("Dense measured calibrated-camera history has gaps")
    cp, cq, _, cv = interpolate_stream(
        ct,
        np.repeat(episode["camera_positions"][:, None], 6, 1),
        np.repeat(episode["camera_quaternions"][:, None], 6, 1),
        np.zeros((len(ct), 20)),
        wanted,
        history=True,
    )
    cp, cq = cp[:, 0], cq[:, 0]
    b = np.stack([np.interp(wanted, times, v) for v in body.T], -1)
    return dict(
        state=pack_camera_state(p, q, u, b, cp[-1], cq[-1]),
        state_valid=valid & cv,
        state_times=wanted,
        camera_positions=cp,
        camera_quaternions=cq,
        anchor_position=cp[-1].copy(),
        anchor_quaternion=cq[-1].copy(),
        observation_time=float(t0),
    )


def build_sample(episode, t0):
    sample = observe_history(episode, t0)
    streams = tuple(
        episode["command_" + k] for k in ("times", "positions", "quaternions", "controls")
    )
    if np.max(np.diff(streams[0])) > 0.032:
        raise ValueError("Genuine50Hz reference labels required")
    times = t0 + np.arange(CONTRACT.horizon) * CONTRACT.action_period
    p, q, u, _ = interpolate_stream(*streams, times)
    sample["action"] = pack_camera_action(
        p, q, u, sample["anchor_position"], sample["anchor_quaternion"]
    )
    sample["action_times"] = times
    old_times = times - CONTRACT.replan_period
    p, q, u, valid = interpolate_stream(*streams, old_times, history=True)
    sample["previous_full"] = pack_camera_action(
        p, q, u, sample["anchor_position"], sample["anchor_quaternion"]
    )
    # Before one full replan there was no previous query. Padding is not a plan.
    sample["previous_valid"] = valid[CONTRACT.query_shift :] & (
        old_times[0] >= streams[0][0] - 1e-7
    )
    return sample


def random_walk(rng, count, width, sigma, *, dt, backward=False, correlation_s=0.08):
    """Colored-increment walk, calibrated by analytical END variance.

    No per-trajectory RMS normalization; weak draws remain weak. Sampling at
    another rate does not silently multiply the total error by sqrt(N).
    """
    if count < 2 or dt <= 0:
        raise ValueError("Random walk requires at least2 positive-time samples")
    rho = float(np.exp(-dt / correlation_s)) if correlation_s > 0 else 0.0
    n = count - 1
    variance = n + 2 * sum((n - k) * rho**k for k in range(1, n))
    increments = np.empty((n, width), np.float64)
    x = rng.normal(size=width)
    for i in range(n):
        if i:
            x = rho * x + np.sqrt(1 - rho**2) * rng.normal(size=width)
        increments[i] = x
    result = np.concatenate((np.zeros((1, width)), np.cumsum(increments, axis=0)))
    result *= np.asarray(sigma) / np.sqrt(variance)
    # Smooth bound, rather than hard clipping every tick into a kink.
    limit = 3 * np.asarray(sigma)
    result = limit * np.tanh(np.divide(result, limit, out=np.zeros_like(result), where=limit > 0))
    return (result[::-1] if backward else result).astype(np.float32)


def previous_random_walk(previous_full, rng):
    """Perturb full old45, then extract old15:45. First overlap is NOT reset."""
    a = np.array(previous_full, copy=True)
    if a.shape != (45, 62):
        raise ValueError("Previous walk must start from a full old45 chunk")
    trans = random_walk(rng, 45, 3, 0.02 / np.sqrt(3), dt=0.02)
    rot = random_walk(rng, 45, 3, 0.05 / np.sqrt(3), dt=0.02)
    delta = Rotation.from_rotvec(rot)
    points = a[:, :18].reshape(45, 6, 3)
    center = points[:, :1].copy()
    a[:, :18] = (
        np.einsum("tij,tkj->tki", delta.as_matrix(), points - center) + center + trans[:, None]
    ).reshape(45, 18)
    q = a[:, 18:42].reshape(45, 6, 4)
    a[:, 18:42] = (
        (Rotation.from_rotvec(np.repeat(rot, 6, axis=0)) * Rotation.from_quat(q.reshape(-1, 4)))
        .as_quat()
        .reshape(45, 24)
    )
    a[:, 42:] += random_walk(rng, 45, 20, np.repeat([0.02, 0.03], [6, 14]), dt=0.02)
    return a[15:45]
