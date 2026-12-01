"""Uniformity, resume suffix, rank parity and exact finite-shard demand regressions."""

import json
from collections import Counter
from types import SimpleNamespace

import pytest
import torch

from g1_camera_spatial.demand import ExactDemandForecast
from g1_camera_spatial.feedback import CameraPreviousStore, save_json
from g1_camera_spatial.pairs import CameraPairDemandSampler, CameraSpatialQueryPairs
from g1_camera_spatial.sharded_pair_order import forecast_through, sampling_contract


def data(episodes=20, ticks=73):
    return SimpleNamespace(
        index=[(ep, round(t * 0.1, 7)) for ep in range(episodes) for t in range(ticks + ep % 5)]
    )


def samplers(ds, *, origin=0, episodes=3):
    pairs = CameraSpatialQueryPairs(ds)
    kwargs = dict(global_pairs=17, world_size=5, feedback=None, seed=42)
    return (
        CameraPairDemandSampler(pairs, **kwargs),
        CameraPairDemandSampler(pairs, **kwargs, sampling=sampling_contract(episodes, origin)),
    )


def test_every_pair_uniform_and_source_draws_batch_rng_unchanged():
    ds = data()
    old, new = samplers(ds)
    initial = torch.random.get_rng_state().clone()
    for epoch in range(3):
        old.set_epoch(epoch)
        new.set_epoch(epoch)
        a = old.plan()
        b = new.plan()
        assert len(a) == len(b) and Counter(v[0] for v in a if v[3]) == Counter(
            v[0] for v in b if v[3]
        )
        assert [v[1:] for v in a] == [v[1:] for v in b]
        real = [v[0] for v in b if v[3]]
        assert len(set(real[: len(new.dataset)])) == len(new.dataset)
        assert real[len(new.dataset) :] == [v[0] for v in a if v[3]][len(new.dataset) :]
        for start, end in new.shard_segments[:-1]:
            ep = {ds.index[new.dataset.pairs[i][0]][0] for i in real[start:end]}
            assert len(ep) <= 3
        for offset in range(0, len(b), 20):
            assert sum(x[3] > 0 for x in b[offset : offset + 20]) == 17
    assert torch.equal(initial, torch.random.get_rng_state())


def test_full_state_mid_epoch_switch_preserves_already_consumed_plan():
    ds = data()
    old, _ = samplers(ds)
    origin = old.steps_per_epoch + 19
    old, new = samplers(ds, origin=origin)
    for epoch in [0, 1, 2]:
        old.set_epoch(epoch)
        new.set_epoch(epoch)
        a = old.plan()
        b = new.plan()
        if epoch == 0:
            assert a == b
        if epoch == 1:
            cursor = 19 * new.padded_pairs
            assert a[:cursor] == b[:cursor]
            assert Counter(v[0] for v in a[cursor:] if v[3]) == Counter(
                v[0] for v in b[cursor:] if v[3]
            )
        if epoch == 2:
            assert a != b


def test_all_rank_plans_and_exact_future_shards_agree_across_epoch_boundary(tmp_path):
    ds = data(episodes=40)
    contract = sampling_contract(3, 0)
    forecast = ExactDemandForecast(
        ds, global_pairs=17, world_size=5, namespace="shards", seed=42, sampling=contract
    )
    store = CameraPreviousStore(tmp_path, namespace="shards")
    store.start_step = 0
    first = forecast.steps_per_epoch - 10
    save_json(tmp_path / "training_step.json", dict(step=first))
    plans = []
    for rank in range(5):
        sampler = CameraPairDemandSampler(
            forecast.pairs,
            global_pairs=17,
            world_size=5,
            rank=rank,
            feedback=store,
            seed=42,
            sampling=contract,
        )
        plans.append(sampler.plan())
        sampler.publish(plans[-1], first * sampler.padded_pairs)
    assert all(p == plans[0] for p in plans)
    assert len(forecast.validate_slots(tmp_path)) == 5
    last = forecast_through(forecast.sampler, first, first + 4096, shard_count=4)
    assert first < last < first + 4096
    rows = forecast.requests(first, last)
    expected = {}
    for epoch in range(
        first // forecast.steps_per_epoch, (last - 1) // forecast.steps_per_epoch + 1
    ):
        for pos, (pair, a, b, weight) in enumerate(forecast.plan(epoch)):
            step = epoch * forecast.steps_per_epoch + pos // forecast.sampler.padded_pairs
            if not weight or not first <= step < last:
                continue
            for idx, draw in zip(forecast.pairs.pairs[pair], (a, b)):
                ep, t = ds.index[idx]
                if draw < 0.1 and t >= 0.3 - 1e-7:
                    expected.setdefault((ep, t), step)
    assert {(r["episode"], round(r["t0"], 7)): r["needed_step"] for r in rows} == expected
    p = tmp_path / "demand_slots/rank2.json"
    slot = json.loads(p.read_text())
    slot["query_sampling"] = sampling_contract()
    p.write_text(json.dumps(slot))
    with pytest.raises(ValueError, match="sampling contract"):
        forecast.validate_slots(tmp_path)


def test_service_cohort_is_stable_until_completed_and_clears_on_checkpoint():
    from g1_camera_spatial.cohort_order import prioritize_cohort

    cache = SimpleNamespace(checkpoint=21000)

    def lane(ep, t=0):
        return dict(ep=ep, tick=t)

    assert [v["ep"] for v in prioritize_cohort(cache, [lane(1), lane(2), lane(3)], 2)] == [1, 2, 3]
    assert [v["ep"] for v in prioritize_cohort(cache, [lane(3), lane(2), lane(1)], 2)] == [1, 2, 3]
    assert [v["ep"] for v in prioritize_cohort(cache, [lane(3), lane(2)], 2)] == [2, 3]
    cache.checkpoint = 24000
    assert [v["ep"] for v in prioritize_cohort(cache, [lane(1), lane(3), lane(2)], 2)] == [1, 3, 2]
