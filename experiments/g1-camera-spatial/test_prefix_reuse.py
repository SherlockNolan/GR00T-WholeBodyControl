import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from g1_camera_spatial.feedback import CameraPreviousStore, save_json
from g1_camera_spatial.geometry import build_sample
from g1_camera_spatial.producer import CausalRollinCache

A = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("producer", A / "produce_previous.py")
producer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(producer)


@__import__("pytest").mark.parametrize("restart_from_disk", [False, True])
def test_new_demand_reuses_existing_full_causal_prefix(tmp_path, restart_from_disk):
    fixture_path = A / "test_contract.py"
    spec = importlib.util.spec_from_file_location("fixture", fixture_path)
    fixture = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fixture)
    samples = [build_sample(fixture.episode(), round(i * 0.1, 7)) for i in range(20)]

    class Data:
        index = [(0, round(i * 0.1, 7)) for i in range(20)]
        normalizer = SimpleNamespace(denormalize=lambda key, x: x)

        def geometry(self, i):
            return samples[i]

        def __getitem__(self, i):
            return dict(query=np.int64(i))

    class Model:
        device = torch.device("cpu")
        calls = []

        def collator(self, features):
            return dict(inputs=features)

        def get_action(self, features):
            self.calls.extend(int(v["query"]) for v in features)
            a = np.stack([samples[int(v["query"])]["action"].copy() for v in features])
            a[:, :, :18] += 0.007
            return SimpleNamespace(action_pred=torch.tensor(a))

    store = CameraPreviousStore(tmp_path, namespace="same-model")
    save_json(tmp_path / "training_step.json", dict(step=12030))
    cache = CausalRollinCache()
    model = Model()
    data = Data()

    def run(times):
        return producer.produce(
            model,
            data,
            store,
            [dict(episode=0, t0=t) for t in times],
            checkpoint_step=12000,
            batch_size=4,
            rollin_cache=cache,
        )

    assert run([0.6, 0.7]) == 2
    assert run([0.9, 1.0]) == 2
    model.calls.clear()
    if restart_from_disk:
        from g1_camera_spatial.policy import aligned_previous
        from g1_camera_spatial.producer import EntryIndex

        store._entry_index = EntryIndex(store)
        seed = store._entry_index.seed(0, 0, before=12, after=0, checkpoint=12000)
        actual = aligned_previous(seed[1], samples[seed[0]])
        expected = store.get(0, seed[0] * 0.1, samples[seed[0]])
        np.testing.assert_array_equal(actual[0], expected[0])
        np.testing.assert_array_equal(actual[1], expected[1])
        cache = CausalRollinCache()
    assert run([0.3, 0.9, 1.2]) == 3
    assert model.calls == ([0, 9] if restart_from_disk else [9]), model.calls
    for t in [0.3, 0.9, 1.2]:
        value = store.get(0, t, samples[int(round(t * 10))])
        assert value is not None
        assert not np.allclose(
            value[0][:, :18], samples[int(round(t * 10))]["previous_full"][15:45, :18]
        )
    # A new checkpoint must NOT reuse old cached predictions.
    save_json(tmp_path / "training_step.json", dict(step=15030))
    model.calls.clear()
    assert (
        producer.produce(
            model,
            data,
            store,
            [dict(episode=0, t0=0.9)],
            checkpoint_step=15000,
            batch_size=4,
            rollin_cache=cache,
        )
        == 1
    )
    assert model.calls == [0, 3, 6]


def test_observation_prefetch_is_bounded_and_consumed_only_once():
    from concurrent.futures import ThreadPoolExecutor

    from g1_camera_spatial.producer import ObservationPrefetch

    calls = []

    class Data:
        _producer_executor = ThreadPoolExecutor(max_workers=2)

        def __getitem__(self, index):
            calls.append(index)
            return {"query": index, "teacher_previous": "must be replaced at consume"}

    data = Data()
    prefetch = ObservationPrefetch(data, limit=2)
    prefetch.schedule(3)
    prefetch.schedule(6)
    assert len(prefetch.pending) == 2
    result = prefetch.take_many([3, 6])
    assert [r["query"] for r in result] == [3, 6]
    assert not prefetch.pending
    result[0]["teacher_previous"] = "model prefix"
    assert prefetch.take_many([3])[0]["teacher_previous"] == "must be replaced at consume"
    prefetch.close()
    data._producer_executor.shutdown()
    assert calls.count(3) == 2


def test_trim_uses_checkpoint_index_without_stating_every_cached_file(tmp_path, monkeypatch):
    from g1_camera_spatial.producer import EntryIndex

    class Store:
        root = tmp_path
        namespace = "t"
        max_age = 6500

        def key(self, ep, t):
            return str(ep)

        def commit(self, *args, **kwargs):
            pass

    store = Store()
    index = EntryIndex(store)
    for ep in range(5):
        index._record(str(ep), 100 + ep, ep, 3)

    def forbidden(*a, **k):
        raise AssertionError("Pruning must not stat all files")

    monkeypatch.setattr(Path, "stat", forbidden)
    assert index.trim({"0", "4"}, 3) == 2
    assert set(index.steps) == {"0", "3", "4"}


def test_missing_saved_tail_cannot_spin_the_continuation_scheduler(tmp_path):
    from g1_camera_spatial.producer import EntryIndex

    store = CameraPreviousStore(tmp_path, namespace="test")
    save_json(tmp_path / "training_step.json", dict(step=12030))
    index = EntryIndex(store)
    key = store.key(0, 0.6)
    index._record(key, 12000, 0, 6)
    assert index.seed_candidate(0, 0, before=12, after=0, checkpoint=12000) == 6
    assert index.seed(0, 0, before=12, after=0, checkpoint=12000) is None
    assert index.seed_candidate(0, 0, before=12, after=0, checkpoint=12000) is None


def test_vision_memo_reuses_only_immutable_images_with_original_order():
    from g1_camera_spatial.vision_memo import VisionMemo

    class Encoder:
        calls = []

        def get_image_features(self, pixel_values, image_grid_thw=None):
            self.calls.append(len(image_grid_thw))
            rows = torch.split(pixel_values, [int(v.prod()) for v in image_grid_thw])
            embeds = tuple(x.sum(0, keepdim=True) for x in rows)
            return embeds, [torch.cat(embeds) * 2, torch.cat(embeds) * 3]

    encoder = Encoder()
    memo = VisionMemo(encoder, max_bytes=1000)
    keys = [("left", 0), ("right", 0), ("left", 0), ("right", 0), ("left", 1), ("right", 1)]
    grid = torch.tensor([[1, 2, 2]] * 6)
    pixels = torch.cat([torch.full((4, 3), float(i)) for i in [1, 2, 1, 2, 3, 4]])
    ref = encoder.get_image_features(pixels, grid)
    memo.keys = keys
    one = encoder.get_image_features(pixels, grid)
    two = encoder.get_image_features(pixels, grid)
    assert encoder.calls == [6, 4], encoder.calls
    for got in [one, two]:
        for x, y in zip(got[0], ref[0]):
            torch.testing.assert_close(x, y, rtol=0, atol=0)
        for x, y in zip(got[1], ref[1]):
            torch.testing.assert_close(x, y, rtol=0, atol=0)
    assert memo.report()["misses"] == 4


def test_sparse_recorder_retains_native_unnormalized_decoder_output(tmp_path, monkeypatch):
    from transformers.feature_extraction_utils import BatchFeature

    from g1_camera_spatial.last_hidden_only import LastHiddenOnly

    class Native(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([torch.nn.Identity()])
            self.config = SimpleNamespace(image_token_id=1)

        def forward(self, input_ids, attention_mask, **kwargs):
            before_norm = self.layers[0](input_ids.float()[..., None] * 3 + 7)
            return SimpleNamespace(
                last_hidden_state=before_norm / 100, hidden_states=(before_norm,)
            )

    class Backbone(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.model = Native()

        def _language_model(self):
            return self.model

        def set_frozen_modules_to_eval_mode(self):
            pass

        def forward(self, x):
            out = self.model(**x, output_hidden_states=True)
            return BatchFeature(
                data=dict(
                    backbone_features=out.hidden_states[-1],
                    backbone_attention_mask=x["attention_mask"] == 1,
                    image_mask=x["input_ids"] == 1,
                )
            )

    for method in ["synchronize", "reset_peak_memory_stats"]:
        monkeypatch.setattr(torch.cuda, method, lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)
    b = Backbone()
    x = dict(
        input_ids=torch.tensor([[1, 2]]),
        attention_mask=torch.ones(1, 2),
        pixel_values=torch.zeros(1),
        image_grid_thw=torch.ones(1, 3),
    )
    ref = b(x)
    fast = LastHiddenOnly(b, tmp_path / "proof.json")
    got = b(x)
    torch.testing.assert_close(got["backbone_features"], ref["backbone_features"], rtol=0, atol=0)
    assert fast.verified and not torch.equal(
        got["backbone_features"], b.model(**x).last_hidden_state
    )
    fast.close()
    torch.testing.assert_close(b(x)["backbone_features"], ref["backbone_features"], rtol=0, atol=0)


def test_rope_metadata_memo_keeps_actual_padding_and_grid_in_key(tmp_path):
    from g1_camera_spatial.rope_index_cpu import RopeIndexCPU

    class Native:
        calls = []

        def get_rope_index(
            self, input_ids=None, image_grid_thw=None, video_grid_thw=None, attention_mask=None
        ):
            self.calls.append(len(input_ids))
            p = (
                (
                    input_ids * attention_mask
                    + image_grid_thw.reshape(len(input_ids), -1).sum(-1, keepdim=True)
                )
                .unsqueeze(0)
                .repeat(3, 1, 1)
            )
            return p, p.max(-1).values[0].reshape(-1, 1)

    module = Native()
    ids = torch.tensor([[0, 1, 2], [0, 1, 2]])
    mask = (ids != 0).long()
    grid = torch.ones(12, 3, dtype=torch.long)
    module.get_rope_index(ids, grid, None, mask)
    memo = RopeIndexCPU(module, tmp_path / "proof.json")
    one = module.get_rope_index(ids, grid, None, mask)
    two = module.get_rope_index(ids, grid, None, mask)
    # Per-row metadata sum is6 image grids; fake native must reflect native row independence.
    assert memo.verified
    for x, y in zip(one, two):
        torch.testing.assert_close(x, y, rtol=0, atol=0)
    before = memo.misses
    new = grid.clone()
    new[0, 1] = 2
    module.get_rope_index(ids, new, None, mask)
    assert memo.misses == before + 1
    newmask = mask.clone()
    newmask[0, 0] = 1
    module.get_rope_index(ids, grid, None, newmask)
    assert memo.misses == before + 2
    memo.close()
