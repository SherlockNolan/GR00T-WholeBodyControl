"""20ms six-pose backward walk before one measured camera heading.

The walk support spans the oldest image(-0.6s) as well as all10 states(-0.18s).
The active profile explicitly selects state-only sensing drift. Recorded RGB
geometry is preserved; optional coupled image mode retains atomic rollback.
"""

import numpy as np

from .geometry import pack_camera_state
from .history_geometry import interpolate_stream, pack_history, unpack_poses


class ReferenceHistoryAugmenter:
    def __init__(self, base):
        self.base, self.config = base, base.config
        self.sensing_probability = 0.8

    def plan(self, rng):
        return self.base.plan(rng)

    def apply(self, sample, images, **kwargs):
        p, q, u = (
            sample[k].copy()
            for k in ("history_world_positions", "history_world_quaternions", "history_controls")
        )
        # Reuse the native RGBD reprojection and motion-dependent random walk.
        # Dummy older poses only generate drift support; they are NEVER network
        # history. For the last10 support ticks all measured poses are exact.
        t0 = float(sample["observation_time"])
        support = t0 + np.arange(-30, 1) * 0.02
        sp, sq, su, _ = interpolate_stream(sample["state_times"], p, q, u, support, history=True)
        ep = kwargs["episode"]
        ct = np.asarray(ep["camera_times"])
        cp, cq, _, _ = interpolate_stream(
            ct,
            np.repeat(ep["camera_positions"][:, None], 6, 1),
            np.repeat(ep["camera_quaternions"][:, None], 6, 1),
            np.zeros((len(ct), 20)),
            support,
            history=True,
        )
        cp, cq = cp[:, 0], cq[:, 0]
        identity = np.array([0.0, 0.0, 0.0, 1.0])
        temp = dict(
            sample,
            state_times=support,
            camera_positions=cp,
            camera_quaternions=cq,
            state_valid=np.ones(len(support), bool),
            anchor_position=np.zeros(3),
            anchor_quaternion=identity,
            state=pack_history(sp, sq, su, np.zeros(3), identity, cp, cq),
        )
        moved, rgb, metadata = self.base.apply(temp, images, **kwargs)
        if kwargs["plan"].active and metadata["drift_applied"]:
            physical = np.concatenate((moved["state"][:, :54], moved["state"][:, 58:]), -1)
            wp, wq, _ = unpack_poses(physical, np.zeros(3), identity)
            p, q = wp[-10:].copy(), wq[-10:].copy()
        rng = kwargs["rng"]
        sensing = bool(kwargs["plan"].active and rng.random() < self.sensing_probability)
        if sensing:
            # Ordinary correlated measurement noise in PHYSICAL radians, with
            # the same floors as normalization even for near-constant channels.
            z = np.sqrt(0.8) * rng.normal(size=(1, 20)) + np.sqrt(0.2) * rng.normal(size=u.shape)
            u += np.clip(z, -3, 3) * np.r_[np.full(6, 0.01), np.full(14, 0.02)]
        valid = sample["state_valid"].copy()
        state = pack_camera_state(p, q, u, sample["anchor_position"], sample["anchor_quaternion"])
        state[~valid] = 0
        result = dict(
            sample,
            state=state,
            state_valid=valid,
            history_world_positions=p,
            history_world_quaternions=q,
            history_controls=u,
        )
        metadata.update(
            walk_before_anchor=True,
            walk_sixpoint_positions_and_rotations=True,
            matched_rgbd_walk=bool(self.config.image_random_walk),
            image_warp=(
                "exact_rotation_plus_metric_depth_translation; unknown_depth_RGB_rotation_only"
                if self.config.image_random_walk
                else "disabled; recorded_RGB_geometry_unchanged"
            ),
            state_only_random_walk=not self.config.image_random_walk,
            walk_support_period_s=0.02,
            walk_support_span_s=0.6,
            wrist_finger_gaussian_noise=sensing,
            previous_noise=False,
        )
        return result, rgb, metadata
