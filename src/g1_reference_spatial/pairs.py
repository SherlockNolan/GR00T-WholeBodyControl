"""Native query-pair adapter and exact bounded future-demand publication.

Reuses GR00T's g1_spatial_consistency_pair collator layout. Like the established
Spatial demand publisher, freeze actual sampler draws before requesting only
their model-feedback branch. No ready-pool substitution or dataset-wide sweep.
"""

import math

import numpy as np
from torch.utils.data import Dataset, Sampler

from . import quota
from .feedback import FeedbackClockUnavailable, save_json
from .profile import MODEL_PREVIOUS_FRACTION
from .sharded_pair_order import configured_sampling, pair_order, sampling_contract


class CameraSpatialQueryPairs(Dataset):
    def __init__(self, dataset):
        self.dataset = dataset
        lookup = {(ep, round(float(t), 7)): i for i, (ep, t) in enumerate(dataset.index)}
        self.pairs = []
        for i, (ep, t) in enumerate(dataset.index):
            following = lookup.get((ep, round(float(t) + 0.3, 7)))
            if following is not None:
                self.pairs.append((i, following))
        if not self.pairs:
            raise ValueError("No genuine same-episode query pairs separated by0.3s")

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, plan):
        if isinstance(plan, tuple):
            index, first_draw, next_draw, weight = plan
        else:
            index = plan
            rng = (
                self.dataset._rng()
                if getattr(self.dataset, "augmenter", None) is not None
                else np.random.default_rng(42)
            )
            first_draw, next_draw = rng.random(2)
            weight = 1.0
        features = []
        for i, draw in zip(self.pairs[index], (first_draw, next_draw)):
            self.dataset._planned_source_draw = float(draw)
            try:
                value = self.dataset[i]
                value["camera_sample_weight"] = np.float32(weight)
                features.append(value)
            finally:
                self.dataset._planned_source_draw = None
        return {"g1_spatial_consistency_pair": features}


class CameraPairDemandSampler(Sampler):
    """Same shuffled pairs on every rank; Accelerate performs native sharding.

    The yielded tuple contains the EXACT source draws used by the consumer.
    Only model-branch draws publish demand. The finite window scales with batch and
    lookahead, not dataset size. Each rank has one replaceable request slot.
    """

    def __init__(
        self,
        dataset,
        *,
        global_pairs,
        feedback,
        seed=42,
        rank=0,
        world_size=1,
        lookahead_steps=128,
        publish_every_steps=8,
        sampling=None,
    ):
        if global_pairs <= 0 or lookahead_steps < 1 or publish_every_steps < 1:
            raise ValueError("Positive pair batch and bounded demand window required")
        if feedback is not None and feedback.query_pool:
            raise ValueError("Query pairs require exact demand, not ready-pool resampling")
        self.sampling = (
            configured_sampling()
            if sampling is None
            else sampling_contract(
                **{k: v for k, v in sampling.items() if k in ("shard_episodes", "origin_step")}
            )
        )
        if sampling is not None and sampling != self.sampling:
            raise ValueError("Foreign query sampling contract")
        self.dataset, self.global_pairs, self.feedback = dataset, global_pairs, feedback
        self.padded_pairs = math.ceil(global_pairs / world_size) * world_size
        self.seed, self.rank, self.epoch = seed, rank, 0
        self.lookahead_steps, self.publish_every_steps = lookahead_steps, publish_every_steps
        self.steps_per_epoch = math.ceil(len(dataset) / global_pairs)
        if feedback is not None:
            feedback.exact_demand = True

    def __len__(self):
        return self.steps_per_epoch * self.padded_pairs

    def set_epoch(self, epoch):
        self.epoch = int(epoch)

    def plan(self):
        order, self.shard_segments = pair_order(
            self.dataset,
            seed=self.seed,
            epoch=self.epoch,
            global_pairs=self.global_pairs,
            steps_per_epoch=self.steps_per_epoch,
            contract=self.sampling,
        )
        count = self.steps_per_epoch * self.global_pairs
        rng = np.random.default_rng([self.seed, self.epoch, 9271])
        random = rng.random((len(order), 3))
        # Model branches share a pair's causal lane, without changing either
        # view's marginal20%model/80%GT probability.
        draws = MODEL_PREVIOUS_FRACTION + (1 - MODEL_PREVIOUS_FRACTION) * random[:, 1:]
        model_pair = random[:, 0] < MODEL_PREVIOUS_FRACTION
        draws[model_pair] = random[model_pair, :1]
        plan = []
        correction = self.padded_pairs / self.global_pairs
        for start in range(0, count, self.global_pairs):
            rows = [
                (i, float(a), float(b), correction)
                for i, (a, b) in zip(
                    order[start : start + self.global_pairs],
                    draws[start : start + self.global_pairs],
                )
            ]
            # Zero-loss fillers only balance rank tensor shapes; they do not
            # increase effective batch or request model feedback.
            rows += [(rows[0][0], 0.99, 0.99, 0.0)] * (self.padded_pairs - self.global_pairs)
            plan.extend(rows)
        if not hasattr(self, "_quota_shard_segments"):
            self._quota_shard_segments = {}
        self._quota_shard_segments[self.epoch] = self.shard_segments
        for old in list(self._quota_shard_segments):
            if old < self.epoch - 1:
                self._quota_shard_segments.pop(old)
        if quota.enabled():
            quota.candidate_mask(self, plan, self.epoch)
        return plan

    def publish(self, plan, cursor):
        store = self.feedback
        if store is None:
            return
        try:
            current = store.training_step()
        except FeedbackClockUnavailable:
            return  # No fabricated ages or step0 fallback.
        end = min(len(plan), cursor + self.padded_pairs * self.lookahead_steps)
        requests = {}
        if quota.enabled():
            rows = quota.requests(
                self,
                plan,
                self.epoch,
                max(
                    current,
                    store.start_step,
                    self.epoch * self.steps_per_epoch + cursor // self.padded_pairs,
                ),
                self.epoch * self.steps_per_epoch + end // self.padded_pairs,
            )
            requests = {store.key(row["episode"], row["t0"]): row for row in rows}
        else:
            for pos in range(cursor, end):
                needed_step = self.epoch * self.steps_per_epoch + pos // self.padded_pairs
                if needed_step < max(current, store.start_step):
                    continue
                pair, first_draw, next_draw, weight = plan[pos]
                if weight == 0:
                    continue
                for i, draw in zip(self.dataset.pairs[pair], (first_draw, next_draw)):
                    if draw >= MODEL_PREVIOUS_FRACTION:
                        continue
                    ep, t = self.dataset.dataset.index[i]
                    if t < 0.3 - 1e-7:
                        continue  # Honest bootstrap: there was no previous query.
                    key = store.key(ep, t)
                    if key not in requests:
                        requests[key] = dict(episode=int(ep), t0=float(t), needed_step=needed_step)
        save_json(
            store.root / "demand_slots" / f"rank{self.rank}.json",
            dict(
                namespace=store.namespace,
                epoch=self.epoch,
                published_step=current,
                through_step=self.epoch * self.steps_per_epoch + end // self.padded_pairs,
                lookahead_steps=self.lookahead_steps,
                model_fraction=quota.model_limit(),
                query_sampling=self.sampling,
                requests=list(requests.values()),
            ),
        )

    def __iter__(self):
        plan = self.plan()
        stride = self.padded_pairs * self.publish_every_steps
        for cursor, item in enumerate(plan):
            if cursor % stride == 0:
                self.publish(plan, cursor)
            yield item


def bind_demand_previous(batch, dataset, feedback, *, training_step=None):
    from .anchor_binding import bind_previous

    return bind_previous(batch, dataset, feedback, training_step=training_step)


def camera_checkpoint_step_end(feedback, *, step, start_step, world_process_zero, control):
    """Rank0 owns the clock; ALL ranks enter off-schedule checkpoint collectives."""
    if feedback is not None:
        if world_process_zero:
            feedback.write_training_step(step)
        if step == start_step:
            control.should_save = True
    return control
