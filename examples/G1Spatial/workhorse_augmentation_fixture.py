"""Deterministic CPU test/timing fixture; never a training dataset exporter."""

from pathlib import Path

from gr00t.data.state_action.g1_workhorse import build_sample
import numpy as np
from scipy.spatial.transform import Rotation


def fixture(*, dense_path=None, rgbd_root=None):
    if dense_path is not None:
        with np.load(dense_path, allow_pickle=False) as data:
            episode = {key: data[key] for key in data.files}
    else:
        times = np.arange(201) * 0.02
        p = np.zeros((len(times), 6, 3))
        p[..., 0] = times[:, None] * 0.1 + np.arange(6)[None] * 0.1
        p[..., 2] = 0.8 + np.arange(6)[None] * 0.05
        q = np.broadcast_to([0.0, 0.0, 0.0, 1.0], (len(times), 6, 4)).copy()
        u = np.sin(times[:, None] + np.arange(20)[None]) * 0.03
        episode = {}
        for kind in ("measured", "command"):
            episode.update(
                {
                    f"{kind}_times": times,
                    f"{kind}_positions": p.copy(),
                    f"{kind}_quaternions": q.copy(),
                    f"{kind}_controls": u.copy(),
                }
            )
        episode.update(
            camera_times=times,
            camera_positions=p[:, 0] + [0.1, 0.03, 0.45],
            camera_quaternions=Rotation.from_rotvec(
                np.stack([times * 0.01, times * 0.03, times * 0.02], -1)
            ).as_quat(),
        )
    t0 = 0.9
    sample = build_sample(episode, t0)
    image_times = np.broadcast_to((t0 + np.arange(-3, 1) * 0.3)[:, None], (4, 2)).copy()
    if rgbd_root is not None:
        root = Path(rgbd_root)
        images = np.stack(
            [np.load(root / f"{eye}_fixture_rgb.npy") for eye in ("left", "right")], axis=1
        )
        depth = np.stack([np.load(root / f"{eye}_depth.npy") for eye in ("left", "right")], axis=1)
        labels = np.stack([np.load(root / f"{eye}_parts.npy") for eye in ("left", "right")], axis=1)
    else:
        v, u = np.mgrid[:320, :320]
        pattern = np.stack((u % 256, v % 256, (u + v) % 256), -1).astype(np.uint8)
        images = np.broadcast_to(pattern, (4, 2, 320, 320, 3)).copy()
        depth = np.full((4, 2, 320, 320), 2.0, np.float32)
        labels = np.zeros((4, 2, 320, 320), np.uint8)
        for part in range(1, 6):
            labels[:, :, 100:150, part * 40 : part * 40 + 25] = part
    return episode, sample, images, depth, labels, image_times
