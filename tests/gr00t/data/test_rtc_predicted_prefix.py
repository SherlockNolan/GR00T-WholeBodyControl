"""Real cache -> late binding -> RTC clamping, pair rate and geometry contract."""

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from gr00t.data.demand_previous import RTC_PREFIX_CACHE_CONTRACT, LateFeedback  # noqa: E402
from gr00t.data.predicted_previous import _align_previous_prediction  # noqa: E402
from gr00t.data.query_adaptive import query_id  # noqa: E402
from gr00t.data.rolling_previous import commit_episode  # noqa: E402


spec = importlib.util.spec_from_file_location(
    "rtc_prefix_helpers", ROOT / "gr00t/model/modules/g1_spatial_rtc.py"
)
rtc = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rtc)
prepare_rtc_prefix, clamp_rtc_prefix, rtc_suffix_loss_mask = (
    rtc.prepare_rtc_prefix,
    rtc.clamp_rtc_prefix,
    rtc.rtc_suffix_loss_mask,
)


class RTCPrefixTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.requests = self.root / "requests"
        self.env = patch.dict(
            os.environ,
            {
                "G1_SPATIAL_PREDICTED_PREVIOUS_CACHE": str(self.root),
                "G1_SPATIAL_FEEDBACK_REQUESTS": str(self.requests),
                "G1_SPATIAL_FEEDBACK_FRACTION": ".12",
                "G1_SPATIAL_PREDICTED_PREVIOUS_RAMP_STEPS": "0",
                "G1_SPATIAL_PREDICTED_PREVIOUS_RAMP_START_STEP": "0",
                "G1_SPATIAL_FEEDBACK_MAX_AGE": "6500",
            },
        )
        self.env.start()
        self.addCleanup(self.env.stop)
        self.fp = "test_rtc_dataset"
        self.identity = query_id(self.fp, -1, -1)
        source = SimpleNamespace(
            query_fingerprint=self.fp, episode_loader=SimpleNamespace(episode_lengths=[3])
        )
        self.dataset = SimpleNamespace(datasets=[source])
        predicted = np.zeros((60, 62), np.float32)
        predicted[:, :18] = np.arange(60, dtype=np.float32)[:, None] * 0.001
        predicted[:, 2:18:3] = 0.8  # World Z is absolute and must survive alignment.
        predicted[:, 21:42:4] = 1
        predicted[:, 42:] = 0.1
        self.old_root = np.array([3.0, -2.0, 0.0])
        self.old_yaw = np.pi / 2
        self.new_root = np.array([-1.0, 1.0, 0.0])
        self.new_yaw = -0.7
        aligned, _ = _align_previous_prediction(
            predicted, self.old_root, self.old_yaw, self.new_root, self.new_yaw
        )
        self.predicted = predicted
        self.raw = np.repeat(aligned[None], 3, axis=0)
        self.mask = np.ones((3, 40), np.float32)
        self.mask[0] = 0
        self.available = np.ones((3, 1), np.float32)
        self.available[0] = 0
        self.manifest = {
            "schema": "g1_predicted_previous_v2",
            "datasets": {self.fp: {"episodes": [], "entries": {}, "total_episodes": 1}},
            "rtc_prefix_conditioning": dict(RTC_PREFIX_CACHE_CONTRACT),
            "feedback_requests_path": str(self.requests.resolve()),
            "denoising_steps": 4,
        }
        self.commit()

    def commit(self, step=50000):
        commit_episode(
            self.root,
            self.manifest,
            {"step": step},
            f"gen{step}",
            self.fp,
            0,
            self.raw,
            self.mask,
            self.available,
            through_query=2,
        )

    def batch(self, n=33):
        offset = torch.zeros(2 * n, 128)
        offset[:, :18] = 2
        scale = torch.ones(2 * n, 128)
        scale[:, :18] = 0.5
        previous = torch.zeros(2 * n, 40, 128)
        previous[:, :, 21:42:4] = 1
        return {
            "g1_spatial_consistency_pair_count": torch.tensor(n),
            "g1_spatial_feedback_dataset_id": torch.full((2 * n,), self.identity),
            "g1_spatial_feedback_episode_index": torch.zeros(2 * n, dtype=torch.int64),
            "g1_spatial_feedback_query_index": torch.tensor([1] * n + [2] * n),
            "g1_spatial_previous_chunk_aligned_action": previous,
            "g1_spatial_previous_chunk_valid_mask": torch.ones(2 * n, 40),
            "g1_spatial_previous_chunk_available": torch.ones(2 * n, 1),
            "g1_spatial_action_offset": offset,
            "g1_spatial_action_scale": scale,
            "g1_spatial_predicted_previous": torch.zeros(2 * n),
            "action": torch.randn(2 * n, 60, 128),
            "g1_spatial_action_target": torch.randn(2 * n, 60, 128),
            "state": torch.randn(2 * n, 1, 27),
            "g1_spatial_v2_query_root_xyz": torch.tensor(self.new_root).repeat(2 * n, 1),
        }

    def test_only20_rows_are_injected_and_targets_stay_exact(self):
        with patch.dict(os.environ, G1_SPATIAL_FEEDBACK_FRACTION="1"):
            b = self.batch(1)
            before = {k: v.clone() for k, v in b.items()}
            LateFeedback(self.dataset, rtc_prefix_only=True).apply(b, 50000)
        self.assertEqual(b["g1_spatial_predicted_previous"].tolist(), [1, 1])
        for key in ["action", "g1_spatial_action_target", "state", "g1_spatial_v2_query_root_xyz"]:
            torch.testing.assert_close(b[key], before[key], rtol=0, atol=0)
        torch.testing.assert_close(
            b["g1_spatial_previous_chunk_aligned_action"][:, 20:],
            before["g1_spatial_previous_chunk_aligned_action"][:, 20:],
            rtol=0,
            atol=0,
        )
        expected = (torch.tensor(self.raw[1, :20]) - b["g1_spatial_action_offset"][0, :62]) / b[
            "g1_spatial_action_scale"
        ][0, :62]
        torch.testing.assert_close(
            b["g1_spatial_previous_chunk_aligned_action"][0, :20, :62], expected
        )
        prefix, mask = prepare_rtc_prefix(
            dict(
                previous=b["g1_spatial_previous_chunk_aligned_action"][..., :62],
                valid=b["g1_spatial_previous_chunk_valid_mask"],
            )
        )
        self.assertEqual(mask.sum().item(), 40)
        generated = torch.randn(2, 60, 62)
        result = clamp_rtc_prefix(generated, prefix, mask)
        torch.testing.assert_close(result[:, :20], prefix[:, :20])
        torch.testing.assert_close(result[:, 20:], generated[:, 20:])
        loss_mask = rtc_suffix_loss_mask(torch.ones(2, 60, 62), mask)
        self.assertEqual(loss_mask[:, :20].count_nonzero(), 0)
        self.assertTrue(bool(loss_mask[:, 20:].all()))
        # Decode injected tick0 into world. It must be OLD tick20, not tick0/40.
        point = self.raw[1, 0, 3:6]
        c, s = np.cos(self.new_yaw), np.sin(self.new_yaw)
        world = np.array(
            [
                self.new_root[0] + c * point[0] - s * point[1],
                self.new_root[1] + s * point[0] + c * point[1],
                point[2],
            ]
        )
        local = self.predicted[20, 3:6]
        np.testing.assert_allclose(world, [3 - local[1], -2 + local[0], local[2]], atol=1e-6)
        np.testing.assert_array_equal(self.raw[1, :, 42:], self.predicted[20:, 42:])

    def test_pair_rate_reaches12_percent(self):
        feedback = LateFeedback(self.dataset, rtc_prefix_only=True)
        used = 0
        total = 0
        for i in range(250):
            b = self.batch()
            feedback.apply(b, 50000 + i)
            flag = b["g1_spatial_predicted_previous"]
            torch.testing.assert_close(flag[:33], flag[33:])
            used += float(flag.sum())
            total += len(flag)
        self.assertAlmostEqual(used / total, 0.12, delta=0.002)

    def test_old_or_wrong_run_cache_is_rejected(self):
        p = self.root / "manifest.json"
        d = json.loads(p.read_text())
        d.pop("rtc_prefix_conditioning")
        p.write_text(json.dumps(d))
        with self.assertRaisesRegex(ValueError, "RTC20"):
            LateFeedback(self.dataset, rtc_prefix_only=True)
        d["rtc_prefix_conditioning"] = dict(RTC_PREFIX_CACHE_CONTRACT)
        d["feedback_requests_path"] = str(self.root / "another_run")
        p.write_text(json.dumps(d))
        with self.assertRaisesRegex(ValueError, "namespace"):
            LateFeedback(self.dataset, rtc_prefix_only=True)

    def test_stale_future_and_incomplete_prefix_fall_back(self):
        for version, step, hole in [
            (50000, 56501, False),
            (50001, 50000, False),
            (50000, 50000, True),
        ]:
            with self.subTest(version=version, step=step, hole=hole):
                self.mask[:] = 1
                self.mask[0] = 0
                if hole:
                    self.mask[1, 7] = 0
                self.commit(version)
                with patch.dict(os.environ, G1_SPATIAL_FEEDBACK_FRACTION="1"):
                    b = self.batch(1)
                    before = b["g1_spatial_previous_chunk_aligned_action"].clone()
                    LateFeedback(self.dataset, rtc_prefix_only=True).apply(b, step)
                self.assertEqual(b["g1_spatial_predicted_previous"].sum(), 0)
                torch.testing.assert_close(
                    b["g1_spatial_previous_chunk_aligned_action"], before, rtol=0, atol=0
                )

    def test_actual_profile_enables12_percent_rtc_without_eager_injection(self):
        profile = ROOT / "workspace_ops/realdeploy_rtc20_20261021/h200_profiles/training_env600.sh"
        keys = [
            "G1_SPATIAL_RTC_ENABLED",
            "G1_SPATIAL_RTC_PREDICTED_PREFIX",
            "G1_SPATIAL_FEEDBACK_FRACTION",
            "G1_SPATIAL_FEEDBACK_REQUESTS",
            "G1_SPATIAL_PREDICTED_PREVIOUS_PROBABILITY",
            "GLOBAL_BATCH_SIZE",
            "G1_SPATIAL_PREVIOUS_CHUNK_NOISE_PROBABILITY",
        ]
        env = dict(
            os.environ,
            W=str(self.root),
            ROOT=str(self.root / "profile"),
            RUN="unit",
            REPO=str(ROOT),
            selected_gpus="0,1",
            TRAIN_GPU_COUNT="2",
            TRAIN_RTC_ENABLED="1",
            TRAIN_RTC_PREDICTED_PREFIX="1",
            TRAIN_PREVIOUS_INJECTION="0",
            TRAIN_FULL_MODEL_FINETUNE="0",
            TRAIN_PELVIS_ANCHOR_POSE="1",
        )
        probe = (
            "import os,json;print(json.dumps({k:os.environ.get(k) for k in " + repr(keys) + "}))"
        )
        import shlex

        code = (
            "set -e\nsource "
            + shlex.quote(str(profile))
            + "\n"
            + shlex.quote(sys.executable)
            + " -c "
            + shlex.quote(probe)
        )
        values = json.loads(subprocess.check_output(["bash", "-c", code], env=env, text=True))
        self.assertEqual(values["G1_SPATIAL_RTC_PREDICTED_PREFIX"], "1")
        self.assertEqual(float(values["G1_SPATIAL_FEEDBACK_FRACTION"]), 0.12)
        self.assertEqual(values["G1_SPATIAL_PREDICTED_PREVIOUS_PROBABILITY"], "0")
        self.assertEqual(values["GLOBAL_BATCH_SIZE"], "132")
        self.assertEqual(values["G1_SPATIAL_PREVIOUS_CHUNK_NOISE_PROBABILITY"], "0")
        self.assertTrue(values["G1_SPATIAL_FEEDBACK_REQUESTS"].endswith("/feedback_requests"))


if __name__ == "__main__":
    unittest.main()
