"""Causal batching, version retention and completed-checkpoint admission."""

import importlib.util  # noqa: F401
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from gr00t.data.query_adaptive import PredictedPreviousCache, atomic_json  # noqa: E402, F401
from gr00t.data.rolling_previous import (  # noqa: E402
    commit_episode,
    latest_ready_checkpoint,
    run_episode_batch,
    upgrade_manifest,
)


class Trajectory(dict):
    def __len__(self):
        return len(self["g1_spatial_v2_query_control_step"])


def extract(tr, j, configs, tag, allow_padding):
    return SimpleNamespace(
        identity=tr["identity"],
        metadata={
            "g1_spatial_v2_query_root_xyz": np.zeros(3),
            "g1_spatial_v2_query_root_heading_yaw": np.asarray(0),
            "g1_spatial_v2_action_valid_mask": np.ones(60),
        },
    )


def observe(sd, configs):
    return {
        "state": {"id": np.asarray([[[sd.identity]]], np.float32)},
        "language": {"task": [["task"]]},
        "metadata": {k: np.asarray(v)[None, ...] for k, v in sd.metadata.items()},
    }


def align(last, *args):
    return last[20:60].copy(), np.ones(40)


class Policy:
    def __init__(self):
        self.batch_sizes = []

    def get_action(self, obs):
        b = len(obs["state"]["id"])
        self.batch_sizes.append(b)
        previous = obs["metadata"]["g1_spatial_previous_chunk_aligned_action"][:, 0, 0]
        available = obs["metadata"]["g1_spatial_previous_chunk_available"].reshape(b)
        ids = obs["state"]["id"].reshape(b)
        value = np.where(available > 0, previous + 1, ids + 1)
        pos = np.zeros((b, 60, 18), np.float32)
        pos[:, :, 0] = value[:, None]
        return {
            "future_heading_xy_world_z_key_pos": pos,
            "future_heading_key_rot": np.zeros((b, 60, 24), np.float32),
            "extra_control_target": np.zeros((b, 60, 20), np.float32),
        }, {}


class RollingTests(unittest.TestCase):
    def test_batched_chains_equal_serial_and_never_cross_episodes(self):
        jobs = [
            (
                "fp",
                i,
                Trajectory(identity=i * 100, g1_spatial_v2_query_control_step=np.arange(n) * 20),
            )
            for i, n in enumerate([2, 5, 3])
        ]
        actual = {}
        p = Policy()
        run_episode_batch(
            p,
            {},
            jobs,
            42,
            extract,
            observe,
            align,
            None,
            lambda fp, ep, prev, mask, avail: actual.setdefault(
                ep, (prev.copy(), mask.copy(), avail.copy())
            ),
        )
        expected = {}
        for job in jobs:
            run_episode_batch(
                Policy(),
                {},
                [job],
                42,
                extract,
                observe,
                align,
                None,
                lambda fp, ep, prev, mask, avail: expected.setdefault(ep, (prev, mask, avail)),
            )
        for ep in expected:
            for a, b in zip(actual[ep], expected[ep]):
                np.testing.assert_array_equal(a, b)
        self.assertEqual(p.batch_sizes, [3, 3, 2, 1, 1])
        for ep, (prev, mask, avail) in actual.items():
            self.assertFalse(avail[0].any())
            self.assertFalse(mask[0].any())
            self.assertEqual(prev[1, 0, 0], ep * 100 + 1)

    def test_requested_prefix_skips_tail_without_changing_storage_identity(self):
        jobs = [
            ("fp", 0, Trajectory(identity=0, g1_spatial_v2_query_control_step=np.arange(10) * 20))
        ]
        actual = {}
        policy = Policy()
        metrics = run_episode_batch(
            policy,
            {},
            jobs,
            42,
            extract,
            observe,
            align,
            None,
            lambda fp, ep, prev, mask, avail: actual.update(previous=prev, available=avail),
            query_limits={("fp", 0): 3},
        )
        self.assertEqual(metrics["queries"], 4)
        self.assertEqual(actual["previous"].shape, (10, 40, 62))
        self.assertTrue(actual["available"][1:4].all())
        self.assertFalse(actual["available"][4:].any())
        self.assertEqual(actual["previous"][3, 0, 0], 3)

    def test_rolling_commit_preserves_other_episode_versions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = {
                "schema": "g1_predicted_previous_v2",
                "datasets": {"fp": {"episodes": [], "entries": {}, "total_episodes": 2}},
                "denoising_steps": 4,
            }
            a = np.zeros((2, 40, 62), np.float32)
            mask = np.ones((2, 40))
            avail = np.ones((2, 1))
            commit_episode(
                root,
                manifest,
                {"step": 40000, "path": "checkpoint-40000"},
                "old",
                "fp",
                0,
                a,
                mask,
                avail,
            )
            self.assertNotIn("checkpoint", manifest["datasets"]["fp"]["entries"]["0"])
            cache = PredictedPreviousCache(root, "fp")
            a[:, :, 0] = 2
            commit_episode(
                root,
                manifest,
                {"step": 43000, "path": "checkpoint-43000"},
                "new",
                "fp",
                1,
                a,
                mask,
                avail,
            )
            cache.refresh()
            self.assertEqual(cache.available_episodes, {0, 1})
            self.assertEqual(cache.episode(0, 2)["previous"][0, 0, 0], 0)
            self.assertEqual(cache.episode(1, 2)["previous"][0, 0, 0], 2)
            a[:, :, 0] = 3
            commit_episode(
                root,
                manifest,
                {"step": 46000, "path": "checkpoint-46000"},
                "latest",
                "fp",
                0,
                a,
                mask,
                avail,
            )
            cache.refresh()
            self.assertEqual(cache.episode(0, 2)["previous"][0, 0, 0], 3)
            self.assertTrue((root / "old/fp/episode_000000.npz").exists())
            self.assertEqual(cache.episode(1, 2)["previous"][0, 0, 0], 2)

    def test_upgrade_does_not_reset_coverage(self):
        old = {
            "schema": "g1_predicted_previous_v1",
            "generation": "old",
            "checkpoint": {"path": "checkpoint-40000"},
            "datasets": {"fp": {"episodes": [0, 2], "total_episodes": 3}},
        }
        new = upgrade_manifest(old)
        self.assertEqual(new["datasets"]["fp"]["episodes"], [0, 2])
        self.assertEqual(new["datasets"]["fp"]["entries"]["2"]["checkpoint_step"], 40000)
        self.assertNotIn("checkpoint", new["datasets"]["fp"]["entries"]["2"])
        self.assertEqual(old["schema"], "g1_predicted_previous_v1")

    def test_incomplete_checkpoint_never_admitted(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fallback = root / "checkpoint-40000"
            for step in [43000, 46000]:
                p = root / f"checkpoint-{step}"
                p.mkdir()
                for name, data in [
                    ("trainer_state.json", {"global_step": step}),
                    ("config.json", {}),
                    ("processor_config.json", {}),
                    ("model.safetensors.index.json", {"weight_map": {"a": "weights.safetensors"}}),
                ]:
                    (p / name).write_text(json.dumps(data))
            (root / "checkpoint-43000/weights.safetensors").write_bytes(b"complete")
            self.assertEqual(latest_ready_checkpoint(root, fallback), root / "checkpoint-43000")


if __name__ == "__main__":
    unittest.main()
