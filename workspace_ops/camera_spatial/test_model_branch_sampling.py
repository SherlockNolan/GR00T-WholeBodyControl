from types import SimpleNamespace

import numpy as np
from g1_camera_spatial.model_branch_sampling import coherent_model_mask
from g1_camera_spatial.pairs import CameraPairDemandSampler
from g1_camera_spatial.sharded_pair_order import sampling_contract


def fixture():
    index = [(ep, t * 0.1) for ep in range(32) for t in range(90)]
    data = SimpleNamespace(index=index)

    class Pairs:
        def __init__(self):
            self.dataset = data
            self.pairs = [(i, i + 3) for i, (ep, t) in enumerate(index) if i % 90 < 87]

        def __len__(self):
            return len(self.pairs)

    return Pairs()


def profile(origin=0):
    return dict(
        version="episode-phase-contiguous-model-branch-v1",
        origin_step=origin,
        model_probability=0.1,
        query_order_unchanged=True,
        no_cache_readiness_resampling=True,
    )


def test_coverage_probability_and_causal_replay_cost():
    data = fixture()
    order = np.random.default_rng(91).permutation(len(data))
    legacy = np.random.default_rng(12).random(len(order)) < 0.1
    seen = np.zeros(len(order))
    cost = []
    for seed in range(128):
        mask, changed = coherent_model_mask(
            data,
            order,
            [(0, len(order))],
            seed=seed,
            epoch=0,
            global_pairs=132,
            steps_per_epoch=22,
            profile=profile(),
            legacy=legacy,
        )
        assert abs(mask.mean() - 0.1) < 1 / len(mask)
        seen += mask
        lanes = set()
        for position in np.flatnonzero(mask):
            ep, t = data.dataset.index[data.pairs[order[position]][0]]
            lanes.add((ep, round(t * 10) % 3))
        cost.append(len(lanes))
    assert np.max(abs(seen / 128 - 0.1)) < 0.13
    assert np.mean(cost) < 13  # Dense model demand in~10lanes instead of~90.


def test_consumed_prefix_keeps_legacy_sources():
    data = fixture()
    order = list(range(len(data)))
    legacy = np.arange(len(order)) % 7 == 0
    mask, changed = coherent_model_mask(
        data,
        order,
        [(0, len(order))],
        seed=42,
        epoch=0,
        global_pairs=132,
        steps_per_epoch=22,
        profile=profile(3),
        legacy=legacy,
    )
    np.testing.assert_array_equal(mask[:396], legacy[:396])
    assert not changed[:396].any() and changed[396:].all()


def test_plan_queries_and_nonmodel_conditional_draws_unchanged():
    data = fixture()
    kwargs = dict(
        global_pairs=132, feedback=None, world_size=7, seed=42, sampling=sampling_contract(32)
    )
    sampler = CameraPairDemandSampler(data, **kwargs)
    sampler.model_branch_sampling = None
    old = sampler.plan()
    sampler = CameraPairDemandSampler(data, **kwargs)
    sampler.model_branch_sampling = profile()
    new = sampler.plan()
    assert [r[0] for r in old] == [r[0] for r in new]
    assert [r[3] for r in old] == [r[3] for r in new]
    for a, b in zip(old, new):
        if a[1] >= 0.1 and b[1] >= 0.1:
            assert a[1:3] == b[1:3]
    selected = [r for r in new if r[3] and r[1] < 0.1]
    assert 0.09 < len(selected) / len(data) < 0.11
