"""Episode-local uniform query permutations, reusing native random-shard semantics.

No importance weights, ready-cache draws, replacement within the unpadded epoch,
or changes to pair/source-draw/batch contracts. A mid-epoch switch preserves the
already consumed legacy prefix, regrouping only its unconsumed suffix.
"""

import json
import math
import os
from collections import defaultdict
from pathlib import Path

import torch


def sampling_contract(shard_episodes=0, origin_step=0):
    if (
        isinstance(shard_episodes, bool)
        or shard_episodes < 0
        or int(shard_episodes) != shard_episodes
    ):
        raise ValueError("Nonnegative integer shard episode count required")
    if isinstance(origin_step, bool) or origin_step < 0 or int(origin_step) != origin_step:
        raise ValueError("Nonnegative integer sampler origin required")
    return dict(
        version="episode-local-uniform-pairs-v1" if shard_episodes else "global-uniform-pairs-v1",
        shard_episodes=int(shard_episodes),
        origin_step=int(origin_step),
        replacement=False,
        importance_sampling=False,
        epoch_coverage="each genuine pair once before original batch-tail padding",
        source_draws="unchanged native pair-level RNG",
        resume_prefix="preserve consumed legacy prefix",
    )


def configured_sampling():
    path = os.environ.get("CAMERA_QUERY_SAMPLING_PROFILE")
    if not path:
        return sampling_contract()
    value = json.loads(Path(path).read_text())
    expected = sampling_contract(value.get("shard_episodes", 0), value.get("origin_step", 0))
    if value != expected:
        raise ValueError("Unknown or inconsistent query sampling contract")
    return expected


def pair_order(dataset, *, seed, epoch, global_pairs, steps_per_epoch, contract):
    generator = torch.Generator().manual_seed(seed + epoch)
    order = torch.randperm(len(dataset), generator=generator).tolist()
    count = steps_per_epoch * global_pairs
    # Native padding is retained byte-for-byte, including duplicate tail IDs.
    order = (order * math.ceil(count / len(order)))[:count]
    width = contract["shard_episodes"]
    origin = contract["origin_step"]
    if not width or (epoch + 1) * steps_per_epoch <= origin:
        return order, [(0, count)]
    cursor = max(0, min(count, (origin - epoch * steps_per_epoch) * global_pairs))
    prefix = order[:cursor]
    remaining = order[cursor : len(dataset)]
    tail = order[max(cursor, len(dataset)) :]
    by_episode = defaultdict(list)
    for pair in remaining:
        first, _ = dataset.pairs[pair]
        episode = dataset.dataset.index[first][0]
        by_episode[int(episode)].append(pair)
    # Independent PRNG: changing locality does not consume the source-draw RNG.
    local = torch.Generator().manual_seed((seed + epoch + 1) * 1000003 + 82417)
    episodes = sorted(by_episode)
    episodes = [episodes[i] for i in torch.randperm(len(episodes), generator=local).tolist()]
    result = list(prefix)
    segments = [(0, cursor)] if cursor else []
    for begin in range(0, len(episodes), width):
        members = [i for ep in episodes[begin : begin + width] for i in by_episode[ep]]
        members = [members[i] for i in torch.randperm(len(members), generator=local).tolist()]
        start = len(result)
        result.extend(members)
        segments.append((start, len(result)))
    result.extend(tail)
    if segments:
        segments[-1] = (segments[-1][0], len(result))
    if len(result) != count:
        raise ValueError("Shard permutation changed pair count")
    return result, segments


def forecast_through(sampler, first, hard_last, shard_count=11):
    """Exact next eleven shard boundaries, bounded independently of dataset size."""
    if shard_count < 1:
        raise ValueError("Positive future shard count required")
    if not sampler.sampling["shard_episodes"]:
        return hard_last
    epoch = first // sampler.steps_per_epoch
    remaining = shard_count
    while epoch * sampler.steps_per_epoch < hard_last:
        if not hasattr(sampler, "_forecast_segments"):
            sampler._forecast_segments = {}
        if epoch not in sampler._forecast_segments:
            _, sampler._forecast_segments[epoch] = pair_order(
                sampler.dataset,
                seed=sampler.seed,
                epoch=epoch,
                global_pairs=sampler.global_pairs,
                steps_per_epoch=sampler.steps_per_epoch,
                contract=sampler.sampling,
            )
        segments = sampler._forecast_segments[epoch]
        for past in list(sampler._forecast_segments):
            if past < first // sampler.steps_per_epoch - 1:
                sampler._forecast_segments.pop(past)
        for _, end in segments:
            through = epoch * sampler.steps_per_epoch + math.ceil(end / sampler.global_pairs)
            if through <= first:
                continue
            remaining -= 1
            if remaining == 0:
                return min(through, hard_last)
        epoch += 1
    return hard_last
