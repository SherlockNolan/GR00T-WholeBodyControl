"""Native query-pair adapter and exact bounded future-demand publication.

Reuses GR00T's g1_spatial_consistency_pair collator layout. Like the established
Spatial demand publisher, freeze actual sampler draws before requesting only
their model-feedback branch. No ready-pool substitution or dataset-wide sweep.
"""

import math

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from .feedback import FeedbackClockUnavailable, save_json
from .model_branch_sampling import coherent_model_mask, configured_model_branch_sampling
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
    Only <10% draws publish demand. The finite window scales with batch and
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
        self.model_branch_sampling = configured_model_branch_sampling()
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
        # view's marginal10%model/10%dropout/50%walk/30%GT probability.
        draws = 0.1 + 0.9 * random[:, 1:]
        model_pair = random[:, 0] < 0.1
        changed = np.zeros(len(order), bool)
        if self.model_branch_sampling:
            model_pair, changed = coherent_model_mask(
                self.dataset,
                order,
                self.shard_segments,
                seed=self.seed,
                epoch=self.epoch,
                global_pairs=self.global_pairs,
                steps_per_epoch=self.steps_per_epoch,
                profile=self.model_branch_sampling,
                legacy=model_pair,
            )
        draws[model_pair] = random[model_pair, :1]
        # New correlated selection is independent of the native uniform draws.
        # Map selected source draws toU[0,.1), retaining10/10/50/30 marginals.
        new_model = model_pair & changed
        draws[new_model] = 0.1 * random[new_model, :1]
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
        for pos in range(cursor, end):
            needed_step = self.epoch * self.steps_per_epoch + pos // self.padded_pairs
            if needed_step < max(current, store.start_step):
                continue
            pair, first_draw, next_draw, weight = plan[pos]
            if weight == 0:
                continue
            for i, draw in zip(self.dataset.pairs[pair], (first_draw, next_draw)):
                if draw >= 0.1:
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
                model_fraction=0.1,
                query_sampling=self.sampling,
                model_branch_sampling=self.model_branch_sampling,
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
    """Late bind genuine model previous immediately before the learner forward.

    A worker's prefetch never decides a cache hit. Integer query IDs preserve
    exact times; expired/missing feedback restores GT even on a repeated call.
    The private optimizer clock and immutable camera anchor remain authoritative.
    """
    if feedback is None or not getattr(feedback, "exact_demand", False):
        return
    if "camera_feedback_requested" not in batch:
        return
    rows = torch.nonzero(batch["camera_feedback_requested"] > 0.5).flatten().tolist()
    if not rows:
        return
    indices = batch["camera_feedback_query_index"].detach().cpu().tolist()
    positions = batch["camera_anchor_position"].detach().float().cpu().numpy()
    quaternions = batch["camera_anchor_quaternion"].detach().float().cpu().numpy()
    for row in rows:
        ep, t0 = dataset.index[int(indices[row])]
        value = feedback.get(
            ep,
            t0,
            dict(anchor_position=positions[row], anchor_quaternion=quaternions[row]),
            training_step=training_step,
        )
        if value is None:
            valid = batch["camera_feedback_gt_valid"][row] > 0.5
            gt = (
                batch["action"][row, :30].float() * batch["camera_action_scale"][row].float()
                + batch["camera_action_offset"][row].float()
            )
            previous = torch.where(valid[:, None], gt, 0)
            batch["camera_previous_source"][row] = 3
        else:
            previous, valid = value
            destination = batch["camera_previous"][row]
            previous = torch.as_tensor(previous, device=destination.device, dtype=destination.dtype)
            valid = torch.as_tensor(valid, device=destination.device, dtype=torch.bool)
            previous = torch.where(valid[:, None], previous, 0)
            batch["camera_previous_source"][row] = 0
        batch["camera_previous"][row].copy_(previous)
        batch["camera_previous_reference"][row].copy_(previous)
        batch["camera_previous_valid"][row].copy_(valid)


def camera_checkpoint_step_end(feedback, *, step, start_step, world_process_zero, control):
    """Rank0 owns the clock; ALL ranks enter off-schedule checkpoint collectives."""
    if feedback is not None:
        if world_process_zero:
            feedback.write_training_step(step)
        if step == start_step:
            control.should_save = True
    return control
