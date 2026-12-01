"""Calibrated-camera Workhorse-style geometry for the existing G1 tracker.

This is a paper-inspired extension, not the authors' implementation. The head
and twenty wrist/finger controls are retained for our tracker. All timestamps
describe measurements, not message arrival; quaternions are xyzw.
"""

from dataclasses import asdict, dataclass

import numpy as np
from scipy.spatial.transform import Rotation


@dataclass(frozen=True)
class WorkhorseContract:
    version: str = "g1-workhorse-camera-sixpoint-v4"
    state_frames: int = 13
    state_period: float = 0.1
    image_frames: int = 4
    image_period: float = 0.3
    horizon: int = 45
    action_period: float = 0.02
    inference_steps: int = 10
    links: int = 6
    extra_controls: int = 20
    replan_period: float = 0.3

    @property
    def state_dim(self):
        return self.links * 9 + 4 + self.extra_controls

    @property
    def action_dim(self):
        return self.links * 9 + self.extra_controls

    def to_dict(self):
        return asdict(self)


CONTRACT = WorkhorseContract()

# Initial engineering tolerances in physical radians, not measured hardware
# accuracy. These are shared by the new joint-sensing augmentation and state
# normalization; never infer sensing accuracy from a nearly stationary demo.
WRIST_STATE_NOISE_STD_RAD = 0.01
FINGER_STATE_NOISE_STD_RAD = 0.02


def rotation_to_6d(matrix):
    matrix = np.asarray(matrix)
    return np.concatenate((matrix[..., :, 0], matrix[..., :, 1]), axis=-1)


def rotation_from_6d(value):
    value = np.asarray(value, np.float64)
    if value.shape[-1] != 6 or not np.isfinite(value).all():
        raise ValueError("Expected finite rotation6d")
    a, b = value[..., :3], value[..., 3:]
    # Defined projection even for a degenerate network prediction. Valid source
    # labels must already be orthonormal; no independent quaternion noise.
    norm = np.linalg.norm(a, axis=-1, keepdims=True)
    x = np.where(norm > 1e-8, a / np.maximum(norm, 1e-8), [1.0, 0.0, 0.0])
    y = b - np.sum(x * b, axis=-1, keepdims=True) * x
    norm_y = np.linalg.norm(y, axis=-1, keepdims=True)
    axis = np.eye(3)[np.argmin(np.abs(x), axis=-1)]
    fallback = axis - np.sum(axis * x, axis=-1, keepdims=True) * x
    y = np.where(norm_y > 1e-8, y, fallback)
    y /= np.maximum(np.linalg.norm(y, axis=-1, keepdims=True), 1e-8)
    return np.stack((x, y, np.cross(x, y)), axis=-1)


def validate_stream(times, positions, quaternions, controls):
    times = np.asarray(times, np.float64)
    n = len(times)
    if times.shape != (n,) or n < 2 or not (np.diff(times) > 0).all():
        raise ValueError("Dense stream needs strictly increasing measurement timestamps")
    for value, shape in ((positions, (n, 6, 3)), (quaternions, (n, 6, 4)), (controls, (n, 20))):
        if np.shape(value) != shape or not np.isfinite(value).all():
            raise ValueError(f"Invalid dense stream, expected {shape}")
    if not np.isfinite(times).all() or (np.linalg.norm(quaternions, axis=-1) < 1e-6).any():
        raise ValueError("Invalid times or zero quaternion")


def interpolate_stream(times, positions, quaternions, controls, query_times, *, history=False):
    validate_stream(times, positions, quaternions, controls)
    times = np.asarray(times, np.float64)
    query = np.asarray(query_times, np.float64)
    if not np.isfinite(query).all() or (query > times[-1] + 1e-7).any():
        raise ValueError("Cannot extrapolate future physical state/commands")
    if not history and (query < times[0] - 1e-7).any():
        raise ValueError("Command timestamps precede source recording")
    valid = query >= times[0] - 1e-7
    query = np.clip(query, times[0], times[-1])
    p = np.asarray(positions)
    q = np.asarray(quaternions)
    u = np.asarray(controls)
    right = np.clip(np.searchsorted(times, query, side="right"), 1, len(times) - 1)
    left = right - 1
    alpha = (query - times[left]) / (times[right] - times[left])
    out_p = (1 - alpha[:, None, None]) * p[left] + alpha[:, None, None] * p[right]
    out_u = (1 - alpha[:, None]) * u[left] + alpha[:, None] * u[right]
    q0, q1 = np.asarray(q[left], np.float64), np.asarray(q[right], np.float64)
    q0 /= np.linalg.norm(q0, axis=-1, keepdims=True)
    q1 /= np.linalg.norm(q1, axis=-1, keepdims=True)
    dot = np.sum(q0 * q1, axis=-1, keepdims=True)
    q1 = np.where(dot < 0, -q1, q1)
    theta = np.arccos(np.clip(np.abs(dot), 0, 1))
    sine, fraction = np.sin(theta), alpha[:, None, None]
    a = np.where(sine > 1e-7, np.sin((1 - fraction) * theta) / np.maximum(sine, 1e-7), 1 - fraction)
    b = np.where(sine > 1e-7, np.sin(fraction * theta) / np.maximum(sine, 1e-7), fraction)
    out_q = a * q0 + b * q1
    out_q /= np.linalg.norm(out_q, axis=-1, keepdims=True)
    return out_p, out_q, out_u, valid


def pack_poses(positions, quaternions, controls, anchor_position, anchor_quaternion):
    """World six-link poses -> common FULL measured optical-camera frame at t0."""
    p = np.asarray(positions, np.float64)
    q = np.asarray(quaternions, np.float64)
    root = np.asarray(anchor_position, np.float64)
    anchor = Rotation.from_quat(anchor_quaternion).as_matrix()
    relative_p = np.einsum("ij,...kj->...ki", anchor.T, p - root)
    relative_r = np.einsum(
        "ij,...kjl->...kil",
        anchor.T,
        Rotation.from_quat(q.reshape(-1, 4)).as_matrix().reshape(*q.shape[:-1], 3, 3),
    )
    return np.concatenate(
        (
            relative_p.reshape(*p.shape[:-2], 18),
            rotation_to_6d(relative_r).reshape(*p.shape[:-2], 36),
            controls,
        ),
        axis=-1,
    ).astype(np.float32)


def unpack_poses(action, anchor_position, anchor_quaternion):
    """Physical action74 -> world poses/controls for the existing tracker ABI."""
    action = np.asarray(action)
    if action.shape[-1] != 74 or not np.isfinite(action).all():
        raise ValueError("Expected physical, unnormalized Workhorse action74")
    shape = action.shape[:-1]
    anchor = Rotation.from_quat(anchor_quaternion).as_matrix()
    p = np.einsum("ij,...kj->...ki", anchor, action[..., :18].reshape(*shape, 6, 3))
    p += np.asarray(anchor_position)
    r = np.einsum(
        "ij,...kjl->...kil", anchor, rotation_from_6d(action[..., 18:54].reshape(*shape, 6, 6))
    )
    q = Rotation.from_matrix(r.reshape(-1, 3, 3)).as_quat().reshape(*shape, 6, 4)
    return p, q, action[..., 54:]


def pack_history(
    positions,
    quaternions,
    controls,
    anchor_position,
    anchor_quaternion,
    camera_positions,
    camera_quaternions,
):
    poses = pack_poses(positions, quaternions, controls, anchor_position, anchor_quaternion)
    camera_rotation = Rotation.from_quat(camera_quaternions)
    gravity = camera_rotation.inv().apply(np.tile([0.0, 0.0, -1.0], (len(poses), 1)))
    height = np.asarray(camera_positions)[:, 2:3]
    # Pose54, gravity in each sample's optical camera3, world camera height1,
    # measured wrist/finger controls20. All six poses share the newest camera.
    return np.concatenate((poses[:, :54], gravity, height, poses[:, 54:]), -1).astype(np.float32)


def image_indices(image_times, t0, *, maximum_age=0.08, frames=None, period=None):
    """Find the latest image at or before each history time for one or more queries."""
    times = np.asarray(image_times, np.float64)
    if len(times) == 0 or not np.isfinite(times).all() or not (np.diff(times) > 0).all():
        raise ValueError("Invalid image measurement timestamps")
    offsets = np.arange(1 - (frames or CONTRACT.image_frames), 1) * (
        period or CONTRACT.image_period
    )
    wanted = np.asarray(t0, np.float64)[..., None] + offsets
    ids = np.searchsorted(times, wanted + 1e-9, side="right") - 1
    valid = ids >= 0
    ids = np.maximum(ids, 0)
    valid &= (wanted - times[ids] >= -1e-7) & (wanted - times[ids] <= maximum_age)
    if not valid[..., -1].all():
        raise ValueError("Newest RGB does not match observation t0")
    return ids, valid


def build_sample(episode, t0):
    """Build state13/action45 from dense MEASURED observations and clean commands.

    Required NPZ fields: measured_times/positions/quaternions/controls and
    command_times/positions/quaternions/controls. Positions are WORLD poses.
    Commands are intended references, never substituted for measured state.
    Also requires camera_times/positions/quaternions: the actual calibrated LEFT
    optical camera pose, recomputed from measured mount FK, never from reference
    pelvis or an assumed constant pelvis-to-camera transform.
    All streams must use the same calibrated clock and six-link ordering:
    pelvis, left wrist, right wrist, head, left foot, right foot.
    """
    m = tuple(
        episode[f"measured_{key}"] for key in ("times", "positions", "quaternions", "controls")
    )
    c = tuple(
        episode[f"command_{key}"] for key in ("times", "positions", "quaternions", "controls")
    )
    # A sparse 2.5Hz query dataset cannot stand in for dense measured history.
    if np.max(np.diff(m[0])) > CONTRACT.state_period + 1e-6:
        raise ValueError(
            "Dense measured history missing; recover raw recording instead of interpolating query rows"
        )
    if np.max(np.diff(c[0])) > CONTRACT.action_period * 1.6:
        raise ValueError("Dense command stream missing")
    state_times = t0 + np.arange(1 - CONTRACT.state_frames, 1) * CONTRACT.state_period
    p, q, u, valid = interpolate_stream(*m, state_times, history=True)
    ct = np.asarray(episode["camera_times"])
    cp = np.asarray(episode["camera_positions"])
    cq = np.asarray(episode["camera_quaternions"])
    if np.max(np.diff(ct)) > CONTRACT.state_period + 1e-6:
        raise ValueError("Dense measured camera/FK history missing")
    camera_p, camera_q, _, camera_valid = interpolate_stream(
        ct,
        np.repeat(cp[:, None], 6, axis=1),
        np.repeat(cq[:, None], 6, axis=1),
        np.zeros((len(ct), 20)),
        state_times,
        history=True,
    )
    camera_p, camera_q = camera_p[:, 0], camera_q[:, 0]
    anchor_p, anchor_q = camera_p[-1].copy(), camera_q[-1].copy()
    state = pack_history(p, q, u, anchor_p, anchor_q, camera_p, camera_q)
    action_times = t0 + np.arange(CONTRACT.horizon) * CONTRACT.action_period
    ap, aq, au, _ = interpolate_stream(*c, action_times)
    return dict(
        state=state,
        state_valid=valid & camera_valid,
        action=pack_poses(ap, aq, au, anchor_p, anchor_q),
        state_times=state_times,
        action_times=action_times,
        camera_positions=camera_p,
        camera_quaternions=camera_q,
        anchor_position=anchor_p,
        anchor_quaternion=anchor_q,
        observation_time=float(t0),
    )


def backward_history_drift(
    positions,
    quaternions,
    controls,
    camera_positions,
    camera_quaternions,
    *,
    rng,
    translation_step_m,
    rotation_step_rad,
    limb_step_m=0.0,
):
    """World rigid random walk, identity at newest t0. Returns camera transforms.

    Coupled physical drift must move images consistently. The owner-authorized
    state-only sensing-error profile explicitly keeps recorded RGB unchanged;
    it must not be described as a synthesized physical camera viewpoint.
    Gravity/height are recomputed by pack_history after augmentation.
    """
    p, q, u = (np.array(v, copy=True) for v in (positions, quaternions, controls))
    n = len(p)
    transforms = np.broadcast_to(np.eye(4), (n, 4, 4)).copy()
    drift = np.eye(4)
    limb = np.zeros((6, 3))
    for i in range(n - 2, -1, -1):
        step = np.eye(4)
        step[:3, :3] = Rotation.from_rotvec(rng.normal(0, rotation_step_rad, 3)).as_matrix()
        step[:3, 3] = rng.normal(0, translation_step_m, 3)
        drift = step @ drift
        camera = np.eye(4)
        camera[:3, :3] = Rotation.from_quat(camera_quaternions[i]).as_matrix()
        camera[:3, 3] = camera_positions[i]
        world_delta = camera @ drift @ np.linalg.inv(camera)
        transforms[i] = world_delta
        limb[[1, 2, 4, 5]] += rng.normal(0, limb_step_m, (4, 3))
        p[i] = (world_delta[:3, :3] @ p[i].T).T + world_delta[:3, 3] + limb
        q[i] = (Rotation.from_matrix(world_delta[:3, :3]) * Rotation.from_quat(q[i])).as_quat()
    return p, q, u, transforms
