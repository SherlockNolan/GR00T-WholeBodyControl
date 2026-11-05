"""Training-only physical scales; unit quaternions are never standardized."""

import numpy as np
from scipy.spatial.transform import Rotation


LOSS_RECIPE = "camera-pairs-normalized-executed15-temporal15-v2"
GROUPS = (("position", 18), ("rotation", 18), ("wrist", 6), ("finger", 14))
FLOORS = np.array(
    [
        [0.01] * 18 + [0.035] * 18 + [0.03] * 6 + [0.1] * 14,
        [0.1] * 18 + [0.35] * 18 + [0.3] * 6 + [1.0] * 14,
        [1.0] * 18 + [3.5] * 18 + [3.0] * 6 + [10.0] * 14,
    ],
    dtype=np.float64,
)


class CameraSpatialLossScales:
    def __init__(self, statistics):
        if statistics["recipe"] != LOSS_RECIPE:
            raise ValueError("Foreign camera loss normalization recipe")
        self.statistics = statistics
        self.temporal = np.asarray(statistics["temporal_scale"], np.float32)
        self.rotation = np.asarray(statistics["rotation_flow_scale"], np.float32)
        if self.temporal.shape != (3, 56) or self.rotation.shape != (18,):
            raise ValueError("Invalid loss scale dimensions")
        if not all(np.isfinite(v).all() and (v > 0).all() for v in (self.temporal, self.rotation)):
            raise ValueError("Loss scales must be finite positive physical values")
        if (self.temporal + 1e-6 < FLOORS).any() or (
            self.rotation + 1e-6 < float(statistics["source_sigma_rad"])
        ).any():
            raise ValueError("Loss normalization violates the saved physical scale floors")

    @classmethod
    def fit(cls, samples, *, rotation_source_sigma=0.5):
        if rotation_source_sigma <= 0:
            raise ValueError("Rotation source sigma must be positive")
        moments = [[0, np.zeros(56), np.zeros(56)] for _ in range(3)]
        rotation_moments = [0, np.zeros(18), np.zeros(18)]

        def update(old, value):
            n, mean, m2 = old
            count = len(value)
            delta = value.mean(0) - mean
            return [
                n + count,
                mean + delta * count / (n + count),
                m2 + ((value - value.mean(0)) ** 2).sum(0) + delta**2 * n * count / (n + count),
            ]

        for sample in samples:
            a = np.asarray(sample["action"], np.float64)
            if a.shape != (45, 62) or not np.isfinite(a).all():
                raise ValueError("Fit loss scales from genuine clean45x62 geometry")
            q = Rotation.from_quat(a[:, 18:42].reshape(-1, 4))
            rv = q.as_rotvec().reshape(45, 18)
            source = Rotation.from_quat(np.asarray(sample["state"])[-1, 38:62].reshape(6, 4))
            source_all = Rotation.from_quat(np.tile(source.as_quat(), (45, 1)))
            error = (source_all.inv() * q).as_rotvec().reshape(45, 18)
            rotation_moments = update(rotation_moments, error)
            values = np.concatenate((a[:, :18], rv, a[:, 42:]), axis=-1)
            for order in range(3):
                if order:
                    if order == 1:
                        qr = q.as_quat().reshape(45, 6, 4)
                        inc = (
                            Rotation.from_quat(qr[1:].reshape(-1, 4))
                            * Rotation.from_quat(qr[:-1].reshape(-1, 4)).inv()
                        )
                        angular = inc.as_rotvec().reshape(44, 18) / 0.02
                        values = np.diff(values, axis=0) / 0.02
                        values[:, 18:36] = angular
                    else:
                        values = np.diff(values, axis=0) / 0.02
                moments[order] = update(moments[order], values)
        if min(x[0] for x in moments) < 2:
            raise ValueError("Insufficient clean geometry for loss normalization")
        temporal = np.stack([np.sqrt(m2 / n) for n, _, m2 in moments])
        n, _, m2 = rotation_moments
        # Include the actual0.5rad/axis SO3 source noise in velocity-target scale;
        # otherwise nearly constant orientation channels acquire huge weights.
        rotation = np.sqrt(m2 / n + rotation_source_sigma**2)
        return cls(
            dict(
                recipe=LOSS_RECIPE,
                temporal_scale=np.maximum(temporal, FLOORS).tolist(),
                rotation_flow_scale=rotation.tolist(),
                floors=FLOORS.tolist(),
                sample_count=moments[0][0] // 45,
                source_sigma_rad=rotation_source_sigma,
                note="Empirical per-axis std with physical floors; SO3 noise variance included",
            )
        )


def loss_geometry_samples(dataset, *, per_episode=8):
    """Bounded, deterministic coverage of every episode; never decode RGB."""
    by_episode = [[] for _ in dataset.rows]
    for i, (ep, _) in enumerate(dataset.index):
        by_episode[ep].append(i)
    for ids in by_episode:
        if len(ids):
            for i in np.unique(np.linspace(0, len(ids) - 1, per_episode).astype(int)):
                yield dataset.geometry(int(ids[i]))
