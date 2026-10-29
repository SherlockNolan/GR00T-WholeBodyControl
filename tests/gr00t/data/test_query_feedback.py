"""CPU regressions for loss priorities, distributed schedules and feedback ABI."""

import ast
from concurrent.futures import ThreadPoolExecutor
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[3]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, ROOT / path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


Q = load("query_adaptive", "gr00t/data/query_adaptive.py")
L = load("query_loss_priority", "gr00t/model/modules/g1_query_loss_priority.py")


class QueryFeedbackTests(unittest.TestCase):
    def test_query_identity_stays_int64_through_collation(self):
        ids = [Q.query_id("view-a", 3, i) for i in range(1000)]
        self.assertEqual(len(set(ids)), 1000)
        self.assertNotEqual(ids[0], Q.query_id("view-b", 3, 0))
        x = torch.from_numpy(np.stack([np.asarray(i, dtype=np.int64) for i in ids]))
        self.assertEqual(x.tolist(), ids)

    def test_schedule_snapshot_is_atomic_and_shared_across_workers(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state.json"
            Q.atomic_json(path, {"granularity": "query", "weights": {"1": 2}})
            with ThreadPoolExecutor(8) as pool:
                results = list(
                    pool.map(lambda _: Q.schedule_weights(path, 42, 0, "view"), range(16))
                )
            self.assertTrue(all(r == {1: 2} for r in results))
            Q.atomic_json(path, {"granularity": "query", "weights": {"1": 4}})
            self.assertEqual(Q.schedule_weights(path, 42, 0, "view"), {1: 2})
            self.assertEqual(Q.schedule_weights(path, 42, 1, "view"), {1: 4})

    def test_priorities_ignore_mask_and_noise_time_and_retain_local_error(self):
        tgt = torch.zeros(2, 60, 62)
        tgt[..., 21:42:4] = 1
        est = tgt.clone()
        est[0, :, 6] = 0.03
        est[1, :, 6] = 0.015
        args = (tgt, torch.zeros(2, 62), torch.ones(2, 62), torch.ones_like(tgt))
        result = L.query_loss_priority(est, *args, torch.tensor([0.0, 0.5]))
        torch.testing.assert_close(result[0], result[1])
        localized = tgt.clone()
        localized[:, 25, 54] = 0.2
        score = L.query_loss_priority(localized, *args, torch.zeros(2))
        self.assertTrue(torch.all(score > 0))
        mask = torch.ones_like(tgt)
        mask[:, 25, 54] = 0
        torch.testing.assert_close(
            L.query_loss_priority(localized, tgt, args[1], args[2], mask, torch.zeros(2)),
            torch.zeros(2),
        )

    def test_global_schedule_moves_exposure_to_high_loss_dataset(self):
        # Exercise the actual sampler method without importing the VLM stack.
        path = ROOT / "gr00t/data/dataset/sharded_mixture_dataset.py"
        tree = ast.parse(path.read_text())
        cls = next(
            n
            for n in tree.body
            if isinstance(n, ast.ClassDef) and n.name == "ShardedMixtureDataset"
        )
        method = next(
            n
            for n in cls.body
            if isinstance(n, ast.FunctionDef) and n.name == "generate_shard_sampling_schedule"
        )
        ns = {"np": np, "hashlib": hashlib, "schedule_weights": Q.schedule_weights}
        exec(compile(ast.Module(body=[method], type_ignores=[]), "sampler", "exec"), ns)

        class DS:
            def __init__(self, fingerprint, ids):
                self.query_fingerprint = fingerprint
                self.ids = ids

            def get_query_shard_ids(self):
                return self.ids

        class Sampler:
            pass

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state.json"
            Q.atomic_json(
                path, {"granularity": "query", "weights": {str(i): 4 for i in range(100)}}
            )
            obj = Sampler()
            obj.training = True
            obj.seed = 42
            obj.epoch = 0
            obj.adaptive_importance_sampling = True
            obj.importance_granularity = "query"
            obj.importance_state_path = str(path)
            obj.importance_uniform_fraction = 0.3
            obj.weights = [0.5, 0.5]
            obj.num_shards_per_epoch = 10000
            obj.datasets = [DS("a", [list(range(100))]), DS("b", [list(range(100, 200))])]
            schedule = ns["generate_shard_sampling_schedule"](obj)
            fraction = sum(ds == 0 for ds, _ in schedule) / len(schedule)
            self.assertAlmostEqual(fraction, 0.71, delta=0.02)

    def test_final_feedback_flush_preserves_unsaved_exposure(self):
        from types import MethodType, SimpleNamespace

        tree = ast.parse((ROOT / "gr00t/experiment/trainer.py").read_text())
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Gr00tTrainer")
        methods = [
            n
            for n in cls.body
            if isinstance(n, ast.FunctionDef)
            and n.name in {"_record_importance_feedback", "_flush_importance_feedback"}
        ]
        import math
        import os

        ns = {"torch": torch, "math": math, "os": os, "json": json, "Path": Path, "Any": object}
        exec(compile(ast.Module(body=methods, type_ignores=[]), "feedback", "exec"), ns)
        with tempfile.TemporaryDirectory() as tmp:
            obj = SimpleNamespace(
                _importance_enabled=True,
                _importance_granularity="query",
                _importance_state_path=str(Path(tmp) / "state.json"),
                _importance_update_steps=10,
                _importance_ema=0.9,
                _importance_eta=0.7,
                _importance_min_weight=0.5,
                _importance_max_weight=4.0,
                _importance_interval_stats={},
                _importance_ema_scores={},
                _importance_exposure_counts={},
                _importance_last_update_step=-1,
                state=SimpleNamespace(global_step=1),
                args=SimpleNamespace(process_index=0),
                log=lambda _: None,
            )
            obj._record_importance_feedback = MethodType(ns["_record_importance_feedback"], obj)
            obj._record_importance_feedback(
                {
                    "importance_group_ids": torch.tensor([17]),
                    "importance_quality_scores": torch.tensor([2.0]),
                },
                torch.tensor(0.0),
            )
            self.assertFalse(Path(obj._importance_state_path).exists())
            obj.state.global_step = 2
            ns["_flush_importance_feedback"](obj)
            saved = json.loads(Path(obj._importance_state_path).read_text())
            self.assertEqual(saved["exposure_counts"], {"17": 1})
            self.assertEqual(saved["global_step"], 2)

    def test_transient_missing_manifest_preserves_validated_snapshot(self):
        from unittest.mock import patch

        cache = Q.PredictedPreviousCache.__new__(Q.PredictedPreviousCache)
        cache.root = Path("/unused")
        cache.generation = Path("/valid-generation")
        cache.available_episodes = {3}
        cache.episodes = {3: "cached"}
        with (
            patch.object(Path, "read_text", side_effect=FileNotFoundError),
            patch.object(Q.time, "sleep"),
            self.assertWarns(UserWarning),
        ):
            cache.refresh()
        self.assertEqual(cache.available_episodes, {3})
        self.assertEqual(cache.episodes, {3: "cached"})
        cache.generation = None
        with (
            patch.object(Path, "read_text", side_effect=FileNotFoundError),
            patch.object(Q.time, "sleep"),
            self.assertRaises(FileNotFoundError),
        ):
            cache.refresh()

    def test_feedback_cache_uses_physical_arrays_and_rejects_identity_mismatch(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "generation" / "dataset"
            path.mkdir(parents=True)
            previous = np.zeros((2, 40, 62), np.float32)
            previous[1, :, 0] = 0.123
            np.savez(
                path / "episode_000000.npz",
                previous=previous,
                mask=np.ones((2, 40)),
                available=np.ones((2, 1)),
                fingerprint=np.asarray("dataset"),
            )
            Q.atomic_json(
                root / "manifest.json",
                {
                    "schema": "g1_predicted_previous_v1",
                    "complete": True,
                    "checkpoint": {"step": 1},
                    "generation": "generation",
                    "datasets": {"dataset": {"episodes": [0]}},
                },
            )
            cache = Q.PredictedPreviousCache(root, "dataset")

            class Step:
                pass

            sd = Step()
            sd.metadata = {
                "g1_spatial_previous_chunk_aligned_action": np.zeros((40, 62)),
                "g1_spatial_previous_chunk_valid_mask": np.zeros(40),
                "g1_spatial_previous_chunk_available": np.asarray(0.0),
            }
            cache.apply(sd, 0, 1, 2)
            self.assertAlmostEqual(
                float(sd.metadata["g1_spatial_previous_chunk_aligned_action"][0, 0]),
                0.123,
                places=6,
            )
            self.assertEqual(sd.metadata["g1_spatial_previous_chunk_available"].shape, ())
            # Cached and teacher metadata must collate in the same batch.
            mixed = np.stack([sd.metadata["g1_spatial_previous_chunk_available"], np.asarray(0.0)])
            self.assertEqual(mixed.shape, (2,))
            with self.assertRaises(ValueError):
                Q.PredictedPreviousCache(root, "another-dataset")


if __name__ == "__main__":
    unittest.main()
