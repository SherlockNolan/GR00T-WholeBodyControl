"""Upcoming-only admission, paired late binding and checkpoint freshness."""

import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from gr00t.data.demand_previous import (  # noqa: E402
    LateFeedback,
    feedback_target_fraction,
    planned_indices,
    publish_demand,
    requested_jobs,
)
from gr00t.data.query_adaptive import atomic_json, query_id  # noqa: E402
from gr00t.data.rolling_previous import commit_episode  # noqa: E402


class Tests(unittest.TestCase):
    def test_fresh_two_lane_bootstrap_binds_real_cache_after_startup(self):
        import torch

        with tempfile.TemporaryDirectory() as tmp:
            roots = [Path(tmp) / "lane0", Path(tmp) / "lane1"]
            with patch.dict(
                os.environ,
                {
                    "G1_SPATIAL_PREDICTED_PREVIOUS_CACHE": os.pathsep.join(map(str, roots)),
                    "G1_SPATIAL_FEEDBACK_FRACTION": "1",
                    "G1_SPATIAL_PREDICTED_PREVIOUS_RAMP_START_STEP": "5000",
                    "G1_SPATIAL_PREDICTED_PREVIOUS_RAMP_STEPS": "5000",
                    "G1_SPATIAL_FEEDBACK_MAX_AGE": "6500",
                },
            ):
                fps = ["first", "second"]
                sources = [
                    SimpleNamespace(
                        query_fingerprint=fp, episode_loader=SimpleNamespace(episode_lengths=[3])
                    )
                    for fp in fps
                ]
                feedback = LateFeedback(SimpleNamespace(datasets=sources))
                ids = [query_id(fp, -1, -1) for fp in fps]

                def batch():
                    return {
                        "g1_spatial_consistency_pair_count": torch.tensor(2),
                        "g1_spatial_feedback_dataset_id": torch.tensor(ids + ids),
                        "g1_spatial_feedback_episode_index": torch.zeros(4, dtype=torch.int64),
                        "g1_spatial_feedback_query_index": torch.tensor([1, 1, 2, 2]),
                        "g1_spatial_previous_chunk_aligned_action": torch.ones(4, 40, 128) * 3,
                        "g1_spatial_previous_chunk_valid_mask": torch.ones(4, 40),
                        "g1_spatial_previous_chunk_available": torch.ones(4, 1),
                        "g1_spatial_action_offset": torch.zeros(4, 128),
                        "g1_spatial_action_scale": torch.ones(4, 128),
                        "g1_spatial_predicted_previous": torch.zeros(4),
                    }

                early = batch()
                feedback.apply(early, 0)
                self.assertEqual(early["g1_spatial_predicted_previous"].sum(), 0)
                self.assertTrue(torch.all(early["g1_spatial_previous_chunk_aligned_action"] == 3))
                for lane, fp in enumerate(fps):
                    manifest = {
                        "schema": "g1_predicted_previous_v2",
                        "datasets": {fp: {"episodes": [], "entries": {}, "total_episodes": 1}},
                        "feedback_policy": {"latest_checkpoint_step": 5000},
                    }
                    commit_episode(
                        roots[lane],
                        manifest,
                        {"step": 5000},
                        f"real{lane}",
                        fp,
                        0,
                        np.ones((3, 40, 62), np.float32) * (7 + lane),
                        np.ones((3, 40), np.float32),
                        np.ones((3, 1), np.float32),
                    )
                    mature = batch()
                    feedback.apply(mature, 10000 + lane * 25)
                    expected = [1, 0, 1, 0] if lane == 0 else [1, 1, 1, 1]
                    self.assertEqual(mature["g1_spatial_predicted_previous"].tolist(), expected)
                self.assertEqual(len(feedback.readers), 2)
                torch.testing.assert_close(
                    mature["g1_spatial_previous_chunk_aligned_action"][1, :, :62],
                    torch.ones(40, 62) * 8,
                )
                stale = batch()
                feedback.apply(stale, 11501)
                self.assertEqual(stale["g1_spatial_predicted_previous"].sum(), 0)

    def test_continuation_still_requires_initial_cache_manifest(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(
                os.environ,
                {
                    "G1_SPATIAL_PREDICTED_PREVIOUS_CACHE": tmp,
                    "G1_SPATIAL_PREDICTED_PREVIOUS_RAMP_START_STEP": "0",
                },
            ),
        ):
            source = SimpleNamespace(
                query_fingerprint="fp", episode_loader=SimpleNamespace(episode_lengths=[3])
            )
            with self.assertRaises(FileNotFoundError):
                LateFeedback(SimpleNamespace(datasets=[source]))

    def test_requested_prefix_refreshes_before_consumer_expiry(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(
                os.environ,
                {
                    "G1_SPATIAL_FEEDBACK_MAX_AGE": "6500",
                    "G1_SPATIAL_FEEDBACK_PRODUCER_MAX_AGE": "6500",
                    "G1_SPATIAL_FEEDBACK_REFRESH_AHEAD_STEPS": "1000",
                },
            ),
        ):
            slot = dict(
                expires_at=1900,
                optimizer_step=55501,
                requests=[
                    dict(dataset="fp", episode=0, mass=1, queries=2, through_query=2, deadline=1200)
                ],
            )
            atomic_json(Path(tmp) / "rank0_worker0.json", slot)
            manifest = {
                "datasets": {
                    "fp": {"entries": {"0": {"checkpoint_step": 50000, "through_query": 2}}}
                }
            }
            jobs = {"fp": (None, 1)}
            # Still consumer-valid, but proactively refresh only this request.
            self.assertEqual(requested_jobs(tmp, jobs, manifest, 55000, 1000), [("fp", 0)])
            slot["optimizer_step"] = 55500
            atomic_json(Path(tmp) / "rank0_worker0.json", slot)
            self.assertEqual(requested_jobs(tmp, jobs, manifest, 55000, 1000), [])

    def test_feedback_uses_uniform_permutation_without_importance(self):
        source = SimpleNamespace(get_shard_length=lambda _: 20)
        mixture = SimpleNamespace(
            seed=42,
            epoch=0,
            rank=0,
            worker_id=0,
            adaptive_importance_sampling=False,
            datasets=[source],
            worker_shard_sampling_schedule=[(0, 0)],
        )
        indices = planned_indices(mixture, 0)
        self.assertEqual(sorted(indices.tolist()), list(range(20)))
        np.testing.assert_array_equal(indices, planned_indices(mixture, 0))

    def test_feedback_step_is_independent_of_importance_state(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(
                os.environ,
                {
                    "G1_SPATIAL_FEEDBACK_REQUESTS": tmp,
                    "G1_SPATIAL_FEEDBACK_STEP_PATH": str(Path(tmp) / "step.json"),
                    "G1_SPATIAL_FEEDBACK_FRACTION": ".18",
                    "G1_SPATIAL_PREDICTED_PREVIOUS_RAMP_STEPS": "5000",
                    "G1_SPATIAL_FEEDBACK_PREFETCH_MARGIN": "0",
                    "G1_SPATIAL_IMPORTANCE_STATE_PATH": "",
                },
            ),
        ):
            source = SimpleNamespace(
                get_shard_length=lambda _: 100,
                query_fingerprint="fp",
                sharded_episodes=[[(i, list(range(10))) for i in range(10)]],
            )
            mixture = SimpleNamespace(
                seed=42,
                epoch=0,
                rank=0,
                worker_id=0,
                curr_shard_index=0,
                adaptive_importance_sampling=False,
                datasets=[source],
                worker_shard_sampling_schedule=[(0, 0)],
            )
            atomic_json(Path(tmp) / "step.json", {"global_step": 5000})
            publish_demand(mixture)
            slot = json.loads((Path(tmp) / "rank0_worker0.json").read_text())
            self.assertEqual(slot["optimizer_step"], 5000)
            self.assertAlmostEqual(slot["target_fraction"], 0.18)

    def test_requests_only_upcoming_and_expired_slots_ignored(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(
                os.environ,
                {
                    "G1_SPATIAL_FEEDBACK_REQUESTS": tmp,
                    "G1_SPATIAL_FEEDBACK_FRACTION": ".10",
                    "G1_SPATIAL_PREDICTED_PREVIOUS_RAMP_STEPS": "0",
                    "G1_SPATIAL_FEEDBACK_PREFETCH_MARGIN": "0",
                },
            ),
        ):
            source = SimpleNamespace(
                get_shard_length=lambda i: [100, 10, 10][i],
                query_fingerprint="fp",
                sharded_episodes=[
                    [(i, list(range(10))) for i in range(10)],
                    [(10, list(range(10)))],
                    [(11, list(range(10)))],
                ],
            )
            mix = SimpleNamespace(
                seed=42,
                epoch=0,
                rank=0,
                worker_id=0,
                curr_shard_index=-1,
                importance_uniform_fraction=0.3,
                datasets=[source],
                worker_shard_sampling_schedule=[(0, 0), (0, 1), (0, 2)],
            )
            publish_demand(mix)
            path = next(Path(tmp).glob("*.json"))
            slot = json.loads(path.read_text())
            episodes = [r["episode"] for r in slot["requests"]]
            self.assertEqual(len(episodes), 2)
            self.assertIn(10, episodes)
            self.assertNotIn(11, episodes)
            manifest = {"datasets": {"fp": {"entries": {}}}}
            jobs = {"fp": (None, 12)}
            pending = requested_jobs(tmp, jobs, manifest, 48000, slot["created_at"])
            self.assertEqual(set(pending), {("fp", e) for e in episodes})
            self.assertEqual(requested_jobs(tmp, jobs, manifest, 48000, slot["expires_at"] + 1), [])
            manifest["datasets"]["fp"]["entries"][str(episodes[0])] = {"checkpoint_step": 48000}
            slot["optimizer_step"] = 48000
            atomic_json(path, slot)
            self.assertEqual(len(requested_jobs(tmp, jobs, manifest, 48000, slot["created_at"])), 1)
            # A newer producer checkpoint is not a reason to recompute still
            # fresh feedback from an earlier checkpoint.
            self.assertEqual(len(requested_jobs(tmp, jobs, manifest, 50000, slot["created_at"])), 1)
            slot["optimizer_step"] = 54501
            atomic_json(path, slot)
            self.assertEqual(len(requested_jobs(tmp, jobs, manifest, 55000, slot["created_at"])), 2)
            slot["requests"].append(
                dict(
                    dataset="foreign",
                    episode=0,
                    mass=1,
                    queries=1,
                    through_query=2,
                    deadline=slot["created_at"] + 120,
                )
            )
            atomic_json(path, slot)
            self.assertEqual(
                len(
                    requested_jobs(
                        tmp, jobs, manifest, 55000, slot["created_at"], ignore_other_datasets=True
                    )
                ),
                2,
            )
            with self.assertRaises(ValueError):
                requested_jobs(tmp, jobs, manifest, 55000, slot["created_at"])
            slot["requests"].pop()
            atomic_json(path, slot)
            # Prefetching the next shard must retain the current shard's
            # selected episodes, with stable selection in the overlapping window.
            mix.curr_shard_index = 0
            publish_demand(mix)
            advanced = json.loads(next(Path(tmp).glob("*.json")).read_text())
            self.assertEqual(set(r["episode"] for r in advanced["requests"]), set(episodes) | {11})

    def test_stale_cache_age_above_hard_cap_is_rejected(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(
                os.environ,
                {
                    "G1_SPATIAL_FEEDBACK_MAX_AGE": "85000",
                    "G1_SPATIAL_FEEDBACK_PRODUCER_MAX_AGE": "6500",
                },
            ),
        ):
            now = 1000
            atomic_json(
                Path(tmp) / "rank0_worker0.json",
                {
                    "expires_at": now + 900,
                    "optimizer_step": 50000,
                    "requests": [
                        dict(
                            dataset="fp",
                            episode=0,
                            mass=1,
                            queries=1,
                            through_query=2,
                            deadline=now + 120,
                        )
                    ],
                },
            )
            jobs = {"fp": (None, 1)}
            manifest = {
                "datasets": {
                    "fp": {
                        "entries": {
                            "0": {"checkpoint_step": 40000, "through_query": 2},
                        }
                    }
                }
            }
            with self.assertRaises(ValueError):
                requested_jobs(tmp, jobs, manifest, 50000, now)

    def test_demand_tracks_training_ramp_with_bounded_prefetch(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(
                os.environ,
                {
                    "G1_SPATIAL_FEEDBACK_REQUESTS": tmp,
                    "G1_SPATIAL_IMPORTANCE_STATE_PATH": str(Path(tmp) / "importance.json"),
                    "G1_SPATIAL_FEEDBACK_FRACTION": ".18",
                    "G1_SPATIAL_PREDICTED_PREVIOUS_RAMP_STEPS": "5000",
                    "G1_SPATIAL_FEEDBACK_LOOKAHEAD_STEPS": "500",
                    "G1_SPATIAL_FEEDBACK_PREFETCH_MARGIN": ".10",
                },
            ),
        ):
            source = SimpleNamespace(
                get_shard_length=lambda _: 100,
                query_fingerprint="fp",
                sharded_episodes=[[(i, list(range(10))) for i in range(10)]],
            )
            mix = SimpleNamespace(
                seed=42,
                epoch=0,
                rank=0,
                worker_id=0,
                curr_shard_index=-1,
                importance_uniform_fraction=0.3,
                datasets=[source],
                worker_shard_sampling_schedule=[(0, 0)],
            )
            publish_demand(mix)
            path = next(Path(tmp).glob("rank*.json"))
            early = json.loads(path.read_text())
            self.assertAlmostEqual(early["target_fraction"], 0)
            self.assertAlmostEqual(early["prefetch_fraction"], 0.118)
            self.assertLess(len(early["requests"]), 10)
            atomic_json(Path(tmp) / "importance.json", {"global_step": 5000})
            publish_demand(mix)
            mature = json.loads(path.read_text())
            self.assertAlmostEqual(mature["target_fraction"], 0.18)
            self.assertAlmostEqual(mature["prefetch_fraction"], 0.28)
            self.assertGreater(len(mature["requests"]), len(early["requests"]))
            self.assertAlmostEqual(feedback_target_fraction(2500), 0.09)

    def test_large_catalog_only_requests_the_upcoming_window(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(
                os.environ,
                {
                    "G1_SPATIAL_FEEDBACK_REQUESTS": tmp,
                    "G1_SPATIAL_FEEDBACK_FRACTION": ".18",
                    "G1_SPATIAL_PREDICTED_PREVIOUS_RAMP_STEPS": "0",
                },
            ),
        ):
            source = SimpleNamespace(
                query_fingerprint="fp",
                sharded_episodes=[
                    [(i * 10 + j, list(range(10))) for j in range(10)] for i in range(3000)
                ],
                get_shard_length=lambda _: 100,
            )
            mix = SimpleNamespace(
                seed=42,
                epoch=0,
                rank=0,
                worker_id=0,
                curr_shard_index=-1,
                importance_uniform_fraction=0.3,
                datasets=[source],
                worker_shard_sampling_schedule=[(0, i) for i in range(3000)],
            )
            publish_demand(mix)
            requests = json.loads(next(Path(tmp).glob("rank*.json")).read_text())["requests"]
            self.assertLess(len(requests), 20)
            self.assertTrue(all(item["episode"] < 20 for item in requests))
            self.assertEqual(len(mix._feedback_query_plans), 2)

    def test_late_commits_pairs_normalization_and_age_fallback(self):
        import torch

        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(
                os.environ,
                G1_SPATIAL_PREDICTED_PREVIOUS_CACHE=tmp,
                G1_SPATIAL_FEEDBACK_FRACTION="1",
                G1_SPATIAL_FEEDBACK_MAX_AGE="3000",
            ),
        ):
            fp = "fp"
            identity = query_id(fp, -1, -1)
            source = SimpleNamespace(
                query_fingerprint=fp, episode_loader=SimpleNamespace(episode_lengths=[3])
            )
            manifest = {
                "schema": "g1_predicted_previous_v2",
                "datasets": {fp: {"episodes": [], "entries": {}, "total_episodes": 1}},
                "denoising_steps": 4,
                "feedback_policy": {"latest_checkpoint_step": 48000},
            }
            raw = np.ones((3, 40, 62), np.float32) * 7
            mask = np.ones((3, 40), np.float32)
            available = np.ones((3, 1), np.float32)
            commit_episode(tmp, manifest, {"step": 48000}, "new", fp, 0, raw, mask, available)
            feedback = LateFeedback(SimpleNamespace(datasets=[source]))

            def batch():
                return {
                    "g1_spatial_consistency_pair_count": torch.tensor(1),
                    "g1_spatial_feedback_dataset_id": torch.tensor([identity, identity]),
                    "g1_spatial_feedback_episode_index": torch.tensor([0, 0]),
                    "g1_spatial_feedback_query_index": torch.tensor([1, 2]),
                    "g1_spatial_previous_chunk_aligned_action": torch.zeros(2, 40, 128),
                    "g1_spatial_previous_chunk_valid_mask": torch.zeros(2, 40),
                    "g1_spatial_previous_chunk_available": torch.zeros(2, 1),
                    "g1_spatial_action_offset": torch.ones(2, 128) * 3,
                    "g1_spatial_action_scale": torch.ones(2, 128) * 2,
                    "g1_spatial_predicted_previous": torch.zeros(2),
                    "g1_spatial_predicted_previous_eligible": torch.zeros(2),
                }

            b = batch()
            feedback.apply(b, 49000)
            self.assertEqual(b["g1_spatial_predicted_previous"].tolist(), [1, 1])
            torch.testing.assert_close(
                b["g1_spatial_previous_chunk_aligned_action"][:, :, :62], torch.ones(2, 40, 62) * 2
            )
            self.assertEqual(
                b["g1_spatial_previous_chunk_aligned_action"][:, :, 62:].count_nonzero(), 0
            )
            self.assertEqual(b["g1_spatial_feedback_age_steps"].tolist(), [1000, 1000])
            b = batch()
            feedback.apply(b, 51001)
            self.assertEqual(b["g1_spatial_predicted_previous"].sum(), 0)
            manifest["feedback_policy"]["latest_checkpoint_step"] = 51000
            atomic_json(Path(tmp) / "manifest.json", manifest)
            b = batch()
            feedback.apply(b, 51026)
            self.assertEqual(b["g1_spatial_predicted_previous"].sum(), 0)
            # One checkpoint of grace avoids dropping the whole branch while
            # requested prefixes from the new checkpoint are being generated.
            with patch.dict(os.environ, G1_SPATIAL_FEEDBACK_MAX_AGE="6500"):
                graceful = LateFeedback(SimpleNamespace(datasets=[source]))
                b = batch()
                graceful.apply(b, 51026)
                self.assertEqual(b["g1_spatial_predicted_previous"].sum(), 2)
                b = batch()
                graceful.apply(b, 55026)
                self.assertEqual(b["g1_spatial_predicted_previous"].sum(), 0)
            # A newly committed version becomes visible after shard preprocessing.
            raw[:] = 9
            commit_episode(tmp, manifest, {"step": 51000}, "latest", fp, 0, raw, mask, available)
            b = batch()
            feedback.apply(b, 51051)
            self.assertEqual(b["g1_spatial_predicted_previous"].sum(), 2)
            self.assertEqual(b["g1_spatial_previous_chunk_aligned_action"][0, 0, 0], 3)
            available[1] = 0
            mask[1] = 0
            commit_episode(
                tmp, manifest, {"step": 51000}, "unavailable", fp, 0, raw, mask, available
            )
            b = batch()
            feedback.apply(b, 51076)
            self.assertEqual(b["g1_spatial_predicted_previous"].sum(), 0)
            with patch.dict(os.environ, G1_SPATIAL_FEEDBACK_FRACTION=".5"):
                feedback.rng = SimpleNamespace(
                    random=lambda: 0, permutation=lambda _: np.asarray([0, 1])
                )
                b = batch()
                for key in (
                    "g1_spatial_feedback_dataset_id",
                    "g1_spatial_feedback_episode_index",
                    "g1_spatial_feedback_query_index",
                    "g1_spatial_previous_chunk_aligned_action",
                    "g1_spatial_previous_chunk_valid_mask",
                    "g1_spatial_previous_chunk_available",
                    "g1_spatial_action_offset",
                    "g1_spatial_action_scale",
                    "g1_spatial_predicted_previous",
                    "g1_spatial_predicted_previous_eligible",
                ):
                    b[key] = torch.cat((b[key], b[key]), dim=0)
                b["g1_spatial_consistency_pair_count"] = torch.tensor(2)
                b["g1_spatial_feedback_query_index"] = torch.tensor([1, 2, 2, 2])
                feedback.apply(b, 51101)
                self.assertEqual(b["g1_spatial_predicted_previous"].tolist(), [0, 1, 0, 1])
                self.assertEqual(b["g1_spatial_feedback_unavailable_fraction"].item(), 0.5)

    def test_disjoint_cache_roots_cover_all_training_datasets(self):
        with tempfile.TemporaryDirectory() as tmp:
            roots = [Path(tmp) / "lane0", Path(tmp) / "lane1"]
            sources = []
            for index, root in enumerate(roots):
                fp = f"fp{index}"
                root.mkdir()
                manifest = {
                    "schema": "g1_predicted_previous_v2",
                    "datasets": {fp: {"episodes": [], "entries": {}, "total_episodes": 1}},
                    "denoising_steps": 4,
                    "feedback_policy": {"latest_checkpoint_step": 0},
                }
                commit_episode(
                    root,
                    manifest,
                    {"step": 0},
                    "initial",
                    fp,
                    0,
                    np.zeros((3, 40, 62), np.float32),
                    np.zeros((3, 40), np.float32),
                    np.zeros((3, 1), np.float32),
                )
                sources.append(
                    SimpleNamespace(
                        query_fingerprint=fp, episode_loader=SimpleNamespace(episode_lengths=[3])
                    )
                )
            with patch.dict(
                os.environ, G1_SPATIAL_PREDICTED_PREVIOUS_CACHE=os.pathsep.join(map(str, roots))
            ):
                feedback = LateFeedback(SimpleNamespace(datasets=sources))
                self.assertEqual(len(feedback.readers), 2)
                self.assertEqual(feedback.readers[query_id("fp0", -1, -1)].root, roots[0])
                self.assertEqual(feedback.readers[query_id("fp1", -1, -1)].root, roots[1])


if __name__ == "__main__":
    unittest.main()
