"""Align model-branch locality with native episode shards, never resample queries.

An independent uniform circular interval over grouped causal lanes gives EVERY
query pair the same10% marginal probability. Adjacent pairs in selected lanes
share that category; original query ordering and the conditional drop/walk/GT
draws remain native. No readiness, model error or scene success is consulted.
"""

import json
import os
from collections import defaultdict
from pathlib import Path

import numpy as np


def configured_model_branch_sampling():
    path = os.environ.get("CAMERA_MODEL_BRANCH_PROFILE")
    if not path:
        return None
    value = json.loads(Path(path).read_text())
    expected = dict(
        version="episode-phase-contiguous-model-branch-v1",
        origin_step=int(value["origin_step"]),
        model_probability=0.1,
        query_order_unchanged=True,
        no_cache_readiness_resampling=True,
    )
    if value != expected or value["origin_step"] < 0:
        raise ValueError("Foreign model-branch sampling profile")
    return value


def coherent_model_mask(
    dataset, order, segments, *, seed, epoch, global_pairs, steps_per_epoch, profile, legacy
):
    result = np.array(legacy, copy=True)
    changed = np.zeros(len(order), bool)
    protected = max(
        0, min(len(order), (profile["origin_step"] - epoch * steps_per_epoch) * global_pairs)
    )
    for begin, end in segments:
        begin = max(begin, protected)
        if begin >= end:
            continue
        lanes = defaultdict(list)
        for position in range(begin, end):
            first, _ = dataset.pairs[order[position]]
            episode, t0 = dataset.dataset.index[first]
            lanes[int(episode), int(round(float(t0) * 10)) % 3].append(position)
        keys = sorted(lanes)
        rng = np.random.default_rng([seed, epoch, begin, 75391])
        grouped = np.concatenate(
            [np.asarray(lanes[keys[i]], dtype=np.int64) for i in rng.permutation(len(keys))]
        )
        target = 0.1 * len(grouped)
        count = int(target) + (rng.random() < target - int(target))
        start = int(rng.integers(len(grouped)))
        selected = grouped[(start + np.arange(count)) % len(grouped)]
        result[begin:end] = False
        result[selected] = True
        changed[begin:end] = True
    return result, changed
