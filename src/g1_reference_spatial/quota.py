"""Historical finite episode-mass prefetch and available-pair quota, current ABI.

Reuse Oct30 publish_demand/apply selection semantics. Never change query order,
GT observations, checkpoint/anchor validity, or synthesize model predecessors.
"""

import bisect
import json
import math
import os
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

from .profile import MODEL_PREVIOUS_FRACTION


@lru_cache(maxsize=1)
def contract():
    path = os.environ.get("CAMERA_PREVIOUS_QUOTA_PROFILE")
    if not path:
        return None
    value = json.loads(Path(path).read_text())
    expected = dict(
        version="available-pair-quota-v1",
        target=MODEL_PREVIOUS_FRACTION,
        prefetch_margin=0.10,
        selection_seed=9142,
    )
    unlimited = dict(
        version="all-available-pairs-v2", target=1.0, prefetch_margin=0.0, selection_seed=9142
    )
    capped = dict(
        version="all-supply-cap-v3",
        target=1.0,
        prefetch_margin=0.0,
        selection_seed=9142,
        consumer_cap=0.5,
    )
    if value not in (expected, unlimited, capped):
        raise ValueError("Unknown previous quota contract")
    return value


def model_limit():
    cfg = contract()
    return cfg.get("consumer_cap", cfg["target"]) if cfg is not None else MODEL_PREVIOUS_FRACTION


def consumer_limit():
    cfg = contract()
    upper = cfg.get("consumer_cap", cfg["target"])
    if cfg["version"] != "all-supply-cap-v3":
        return upper
    path = os.environ.get("CAMERA_PREVIOUS_CONSUMER_CAP_FILE")
    if not path:
        return upper
    try:
        value = json.loads(Path(path).read_text())
        limit = value["max_fraction"]
        if (
            value.get("version") != "previous-consumer-cap-v1"
            or isinstance(limit, bool)
            or not isinstance(limit, (int, float))
            or not math.isfinite(limit)
            or not 0 <= limit <= 1
        ):
            return 0.0
        return min(upper, limit)
    except (OSError, ValueError, KeyError, TypeError):
        return 0.0  # GT fallback on a broken optional hot control; never exceed cap.


def enabled():
    return contract() is not None


def candidate_mask(sampler, plan, epoch):
    """Choose whole episodes by actual draw mass in fixed native shards.

    The finite future window is filtered AFTER stable per-shard selection.
    Sliding a service cursor cannot randomly redraw the episode cohort.
    """
    cfg = contract()
    if cfg is None:
        raise ValueError("Quota selection not enabled")
    if cfg["version"] in ("all-available-pairs-v2", "all-supply-cap-v3"):
        return np.fromiter((row[3] > 0 for row in plan), dtype=bool, count=len(plan))
    cache = getattr(sampler, "_quota_candidate_masks", {})
    if epoch in cache:
        return cache[epoch]
    segments = getattr(sampler, "_quota_shard_segments", {}).get(epoch, sampler.shard_segments)
    ends = [end for _, end in segments]
    counts = defaultdict(Counter)
    membership = np.full(len(plan), -1, np.int32)
    episodes = np.full(len(plan), -1, np.int32)
    for pos, (pair, _, _, weight) in enumerate(plan):
        if not weight:
            continue
        natural = (pos // sampler.padded_pairs) * sampler.global_pairs + pos % sampler.padded_pairs
        shard = bisect.bisect_right(ends, natural)
        first, _ = sampler.dataset.pairs[pair]
        ep = int(sampler.dataset.dataset.index[first][0])
        membership[pos], episodes[pos] = shard, ep
        counts[shard][ep] += 1
    chosen = {}
    fraction = min(1.0, cfg["target"] + cfg["prefetch_margin"])
    for shard, mass in counts.items():
        keys = sorted(mass)
        weights = np.asarray([mass[k] for k in keys], np.float64)
        rng = np.random.default_rng([sampler.seed, epoch, shard, cfg["selection_seed"]])
        order = rng.choice(len(keys), len(keys), replace=False, p=weights / weights.sum())
        selected, covered = set(), 0
        for i in order:
            selected.add(keys[i])
            covered += weights[i]
            if covered >= fraction * weights.sum():
                break
        chosen[shard] = selected
    result = np.asarray(
        [ep in chosen.get(int(shard), ()) for ep, shard in zip(episodes, membership)], bool
    )
    cache[epoch] = result
    sampler._quota_candidate_masks = cache
    for previous in list(cache):
        if previous < epoch - 1:
            cache.pop(previous)
    return result


def requests(sampler, plan, epoch, first_step, last_step):
    """Only genuine queries in the finite sampled window, from selected cohorts."""
    mask = candidate_mask(sampler, plan, epoch)
    base = epoch * sampler.steps_per_epoch
    begin = max(0, first_step - base) * sampler.padded_pairs
    end = min(sampler.steps_per_epoch, last_step - base) * sampler.padded_pairs
    result = {}
    for pos in range(begin, max(begin, end)):
        if not mask[pos]:
            continue
        pair = plan[pos][0]
        step = base + pos // sampler.padded_pairs
        for idx in sampler.dataset.pairs[pair]:
            episode, t0 = sampler.dataset.dataset.index[idx]
            if t0 < 0.3 - 1e-7:
                continue
            key = (int(episode), round(float(t0), 7))
            if key not in result:
                result[key] = dict(episode=key[0], t0=float(t0), needed_step=step)
    return list(result.values())


def bind_available_pairs(batch, dataset, feedback, *, training_step):
    """Oct30 quota: try another genuine cached pair when a candidate misses.

    Current measured camera-heading is immutable; native get performs every
    namespace/age/identity/shape check and world-to-current-anchor conversion.
    Both views of an effective pair must be usable. Zero-weight fillers cannot
    count toward either the quota or injection.
    """
    import torch

    if feedback is None or not getattr(feedback, "exact_demand", False):
        return
    step = feedback.training_step() if training_step is None else int(training_step)
    if len(batch["state"]) % 2:
        raise ValueError("Quota requires paired observations")
    n = len(batch["state"]) // 2
    device = batch["state"].device
    weights = batch["camera_sample_weight"].reshape(-1).detach().float().cpu().numpy()
    if len(weights) != 2 * n or not np.array_equal(weights[:n], weights[n:]):
        raise ValueError("Unequal query-pair sample weights")
    # Rebinding can never retain an expired model previous or transported state.
    for key, base in [
        ("state", "camera_base_state"),
        ("action", "camera_base_action"),
        ("camera_anchor_position", "camera_base_anchor_position"),
        ("camera_anchor_quaternion", "camera_base_anchor_quaternion"),
    ]:
        batch[key].copy_(batch[base])
    batch["camera_previous"].copy_(batch["camera_gt_previous"])
    batch["camera_previous_reference"].copy_(batch["camera_gt_previous"])
    batch["camera_previous_valid"].copy_(batch["camera_feedback_gt_valid"])
    batch["camera_previous_source"].fill_(3)
    batch["camera_feedback_requested"].zero_()
    if not feedback.injection_enabled(step):
        return
    candidates = np.flatnonzero(weights[:n] > 0)
    cfg = contract()
    rng = np.random.default_rng([cfg["selection_seed"], int(os.environ.get("RANK", "0")), step])
    if cfg["version"] == "all-supply-cap-v3":
        # Strict ceiling per effective DDP rank: no stochastic rounding UP.
        count = math.floor(len(candidates) * consumer_limit())
    else:
        desired = len(candidates) * cfg["target"]
        count = math.floor(desired) + int(rng.random() < desired % 1)
    if not count:
        return
    positions = batch["camera_base_anchor_position"].detach().float().cpu().numpy()
    rotations = batch["camera_base_anchor_quaternion"].detach().float().cpu().numpy()
    indices = batch["camera_feedback_query_index"].detach().cpu().tolist()
    selected, predictions, validities = [], [], []
    completed = 0
    for first in rng.permutation(candidates):
        rows = (int(first), int(first) + n)
        (ep, t0), (ep1, t1) = [dataset.index[int(indices[row])] for row in rows]
        if ep != ep1 or abs(t1 - t0 - 0.3) > 1e-6:
            raise ValueError("Quota query pair identity/cadence differs")
        values = []
        for row in rows:
            episode, time = dataset.index[int(indices[row])]
            value = feedback.get(
                episode,
                time,
                dict(anchor_position=positions[row], anchor_quaternion=rotations[row]),
                training_step=step,
            )
            if value is None or not np.asarray(value[1], bool).all():
                break
            values.append(value)
        if len(values) != 2:
            continue
        selected.extend(rows)
        predictions.extend(value[0] for value in values)
        validities.extend(value[1] for value in values)
        completed += 1
        if completed >= count:
            break
    if selected:
        ids = torch.tensor(selected, device=device)
        previous = torch.as_tensor(np.asarray(predictions), device=device, dtype=torch.float32)
        valid = torch.as_tensor(
            np.asarray(validities), device=device, dtype=batch["camera_previous_valid"].dtype
        )
        batch["camera_previous"][ids] = previous
        batch["camera_previous_reference"][ids] = previous
        batch["camera_previous_valid"][ids] = valid
        batch["camera_previous_source"][ids] = 0
        batch["camera_feedback_requested"][ids] = 1
