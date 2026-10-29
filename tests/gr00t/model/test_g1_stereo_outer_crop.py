"""Outer-square source camera FOV must survive training and checkpoint reload."""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

from gr00t.model.gr00t_n1d7.g1_stereo_crop import PROFILE, crop_source
import numpy as np
from PIL import Image
import pytest
import torch


@pytest.mark.parametrize("key,x", [("ego_left", 0), ("ego_right", 560)])
def test_named_eye_pixel_ranges_and_temporal_batch(key, x):
    image = np.arange(720 * 1280 * 3, dtype=np.int32).reshape(720, 1280, 3)
    np.testing.assert_array_equal(crop_source(image, key, PROFILE), image[:, x : x + 720])
    batch = np.repeat(image[None, None], 3, axis=1)
    np.testing.assert_array_equal(crop_source(batch, key, PROFILE), batch[..., x : x + 720, :])
    final = np.zeros((1, 3, 320, 320, 3), np.uint8)
    assert crop_source(final, key, PROFILE) is final


def test_legacy_identity_and_bad_geometry_fails_closed():
    image = np.zeros((180, 320, 3), np.uint8)
    assert crop_source(image, "legacy", None) is image
    with pytest.raises(ValueError):
        crop_source(image, "ego_left", PROFILE)
    with pytest.raises(ValueError):
        crop_source(np.zeros((720, 1280, 3)), "unknown", PROFILE)


def test_real_processor_crops_each_eye_before_common_transform():
    from gr00t.model.gr00t_n1d7.processing_gr00t_n1d7 import Gr00tN1d7Processor

    p = object.__new__(Gr00tN1d7Processor)
    p.g1_spatial_video_source_crop_profile = PROFILE
    p.temporal_image_dropout_probs = []
    p.training = False
    p.use_albumentations = False
    seen = {}
    p._apply_vlm_processing = lambda images, language: seen.update(images=images) or {"ok": True}
    raw = np.zeros((720, 1280, 3), np.uint8)
    raw[:, :, 0] = np.arange(1280, dtype=np.uint16) % 251
    images = {key: [Image.fromarray(raw)] for key in ("ego_left", "ego_right")}
    p._get_vlm_inputs(
        list(images),
        images,
        None,
        lambda image: torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1),
        "test",
    )
    out = seen["images"]
    assert tuple(out.shape) == (2, 3, 720, 720)
    np.testing.assert_array_equal(out[0].permute(1, 2, 0).numpy(), raw[:, :720])
    np.testing.assert_array_equal(out[1].permute(1, 2, 0).numpy(), raw[:, 560:])


def test_checkpoint_reload_keeps_profile_without_environment(tmp_path, monkeypatch):
    from gr00t.model.gr00t_n1d7.processing_gr00t_n1d7 import Gr00tN1d7Processor

    monkeypatch.delenv("G1_SPATIAL_VIDEO_SOURCE_CROP_PROFILE", raising=False)
    fixture = Path(__file__).parents[2] / "fixtures/processor_config"
    with patch(
        "gr00t.model.gr00t_n1d7.processing_gr00t_n1d7.build_processor", return_value=MagicMock()
    ):
        p = Gr00tN1d7Processor.from_pretrained(
            fixture,
            g1_spatial_video_source_crop_profile=PROFILE,
            shortest_image_edge=320,
            crop_fraction=1.0,
        )
        p.save_pretrained(tmp_path)
        saved = json.loads((tmp_path / "processor_config.json").read_text())["processor_kwargs"]
        assert saved["g1_spatial_video_source_crop_profile"] == PROFILE
        reloaded = Gr00tN1d7Processor.from_pretrained(tmp_path)
        assert reloaded.g1_spatial_video_source_crop_profile == PROFILE
        assert reloaded.shortest_image_edge == 320 and reloaded.crop_fraction == 1.0
