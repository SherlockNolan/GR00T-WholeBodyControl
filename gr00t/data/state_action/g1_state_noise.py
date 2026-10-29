"""Physical observation noise for current-only hands/pelvis ground state27.

Use before normalization, never on labels or the immutable query anchor. Rotation
noise is a left SO(3) perturbation expressed in the QUERY ANCHOR frame (xyzw).
"""

import numpy as np
from scipy.spatial.transform import Rotation


KEYS = ("wrist_pos", "hand_joint_pos", "pelvis_heading_xy_world_z_pos", "pelvis_heading_rot")
DEFAULTS = dict(
    probability=0.8,
    position_std_m=0.01,
    rotation_std_rad=0.02,
    wrist_std_rad=0.01,
    finger_std_rad=0.02,
    clip_std=3.0,
)


def validate_state_noise(config):
    if not config:
        return {}
    if set(config) - (set(DEFAULTS) | {"relative_std"}):
        raise ValueError(
            f"Unknown state noise fields: {set(config) - (set(DEFAULTS) | {'relative_std'})}"
        )
    values = {**DEFAULTS, **config}
    if not all(np.isfinite(v) and v >= 0 for v in values.values()):
        raise ValueError("State noise parameters must be finite and nonnegative")
    if values["probability"] > 1 or values["clip_std"] <= 0:
        raise ValueError("Invalid state noise probability/clip")
    return values


def augment_ground_state27(state, config, *, training, rng=None, normalization_std=None):
    """Return fresh arrays; eval is an exact identity and consumes no RNG.

    Twenty percent of training observations remain clean by default. Joint and
    translation draws are componentwise bounded at3sigma; rotation-vector NORM
    is bounded at3sigma. scipy composes delta * actual, not actual * delta.
    """
    if not training or not config:
        return state
    cfg = validate_state_noise(config)
    relative_std = cfg.get("relative_std", 0.0)
    if relative_std > 0 and normalization_std is None:
        raise ValueError("Relative state noise requires the active state normalization statistics")
    extended = tuple(state) == KEYS + ("measured_key_pos", "measured_key_rot")
    if tuple(state) != KEYS and not extended:
        raise ValueError("State noise requires the exact current state27 profile")
    result = {key: np.array(value, copy=True) for key, value in state.items()}
    shape = result[KEYS[0]].shape[:-1]
    for key, width in zip(KEYS, (6, 14, 3, 4)):
        if result[key].shape != (*shape, width) or not np.isfinite(result[key]).all():
            raise ValueError(f"Invalid state27 noise input: {key}")
    if shape != (1,):
        raise ValueError("State27 observation noise is current-only, not history")
    rng = np.random if rng is None else rng
    if rng.random() >= cfg["probability"]:
        return result
    for key, std in (
        (KEYS[0], cfg["wrist_std_rad"]),
        (KEYS[1], cfg["finger_std_rad"]),
        (KEYS[2], cfg["position_std_m"]),
    ):
        draw = rng.normal(0, std, result[key].shape)
        draw = np.clip(draw, -cfg["clip_std"] * std, cfg["clip_std"] * std)
        if relative_std > 0:
            scale = np.asarray(normalization_std[key], dtype=np.float64)
            if (
                scale.shape != (result[key].shape[-1],)
                or not np.isfinite(scale).all()
                or np.any(scale < 0)
            ):
                raise ValueError(f"Invalid normalization standard deviation for {key}")
            factor = (
                np.minimum(1.0, relative_std * scale / std) if std > 0 else np.zeros_like(scale)
            )
            draw *= factor
        result[key] += draw.astype(result[key].dtype)
    quat = result[KEYS[3]]
    norm = np.linalg.norm(quat, axis=-1, keepdims=True)
    if np.any(norm < 1e-8):
        raise ValueError("Cannot add rotation noise to a zero quaternion")
    rv = rng.normal(0, cfg["rotation_std_rad"], (*shape, 3))
    angle = np.linalg.norm(rv, axis=-1, keepdims=True)
    bound = cfg["clip_std"] * cfg["rotation_std_rad"]
    rv *= np.minimum(1.0, bound / np.maximum(angle, 1e-12))
    noisy = (
        Rotation.from_rotvec(rv.reshape(-1, 3)) * Rotation.from_quat((quat / norm).reshape(-1, 4))
    ).as_quat(canonical=True)
    result[KEYS[3]] = noisy.reshape(quat.shape).astype(quat.dtype)
    if extended:
        points = np.asarray(state["measured_key_pos"]).reshape(1, 6, 3)
        quats = np.asarray(state["measured_key_rot"]).reshape(1, 6, 4)
        if not np.isfinite(points).all() or not np.isfinite(quats).all():
            raise ValueError("Non-finite actual six-point poses")
        delta = Rotation.from_rotvec(rv.reshape(-1, 3))
        center = np.asarray(state[KEYS[2]]).reshape(1, 1, 3)
        translated = result[KEYS[2]].reshape(1, 1, 3)
        points = delta.apply((points - center).reshape(6, 3)).reshape(1, 6, 3) + translated
        rotations = (
            Rotation.from_rotvec(np.repeat(rv, 6, axis=0)) * Rotation.from_quat(quats.reshape(6, 4))
        ).as_quat(canonical=True)
        result["measured_key_pos"] = points.reshape(1, 18).astype(state["measured_key_pos"].dtype)
        result["measured_key_rot"] = rotations.reshape(1, 24).astype(
            state["measured_key_rot"].dtype
        )
    return result
