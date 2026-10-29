"""Cache identity and pixels are training-input contracts, not speed assertions."""

import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np


MODULE = Path(__file__).resolve().parents[3] / "gr00t/utils/decoded_video_cache.py"
SPEC = importlib.util.spec_from_file_location("decoded_cache_test", MODULE)
cache = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(cache)


class DecodedCacheTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.video = self.root / "source.mp4"
        self.video.write_bytes(b"source fixture")
        self.frames = np.arange(5 * 4 * 3 * 3, dtype=np.uint8).reshape(5, 4, 3, 3)
        self.env = patch.dict(
            os.environ,
            {
                "GROOT_DECODED_VIDEO_CACHE_ROOT": str(self.root / "cache"),
                "GROOT_DECODED_VIDEO_CACHE_STRICT": "1",
            },
        )
        self.env.start()
        self.addCleanup(self.env.stop)
        cache._open_array.cache_clear()
        self.addCleanup(cache._open_array.cache_clear)
        cache.write_cache(self.video, self.root / "cache", self.frames, decoder_version="fixture")

    def read(self, indices, **kwargs):
        return cache.read_cached_frames(self.video, indices, decoder_version="fixture", **kwargs)

    def test_history_indices_and_copy_isolation(self):
        out = self.read([0, 0, 3, 1, 4])
        np.testing.assert_array_equal(out, self.frames[[0, 0, 3, 1, 4]])
        out[:] = 0
        np.testing.assert_array_equal(self.read([0, 3]), self.frames[[0, 3]])

    def test_source_change_rejects_stale_cache(self):
        self.video.write_bytes(b"changed fixture")
        with self.assertRaises(FileNotFoundError):
            self.read([0])

    def test_cache_disabled_has_no_side_effect(self):
        os.environ.pop("GROOT_DECODED_VIDEO_CACHE_ROOT")
        self.assertIsNone(self.read([0]))

    def test_non_cpu_decoder_not_silently_replaced(self):
        with self.assertRaises(ValueError):
            self.read([0], decoder_kwargs={"device": "cuda"})

    def test_identity_corruption_fails(self):
        _, meta, _ = cache.cache_paths(self.video, self.root / "cache", decoder_version="fixture")
        d = json.loads(meta.read_text())
        d["source"]["size"] += 1
        meta.write_text(json.dumps(d))
        with self.assertRaises(ValueError):
            self.read([0])

    def test_truncated_cache_fails(self):
        array, _, _ = cache.cache_paths(self.video, self.root / "cache", decoder_version="fixture")
        array.chmod(0o644)
        array.write_bytes(b"broken")
        with self.assertRaises(ValueError):
            self.read([0])

    def test_out_of_range_index_fails(self):
        with self.assertRaises(IndexError):
            self.read([5])


if __name__ == "__main__":
    unittest.main()
