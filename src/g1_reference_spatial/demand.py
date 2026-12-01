"""CPU-only lookahead using the learner's exact native pair sampler.

No observation replacement, ready pool or whole-dataset previous generation.
Every native rank slot must match before any extended forecast is published.
"""

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

from . import quota
from .dataset import CameraSpatialDataset
from .feedback import FeedbackClockUnavailable, read_json_retry, save_json
from .pairs import CameraPairDemandSampler, CameraSpatialQueryPairs
from .profile import MODEL_PREVIOUS_FRACTION
from .sharded_pair_order import forecast_through, sampling_contract


def service_lead_shards():
    """Hot producer-only scheduling knob; exact sampled requests never change."""
    path = os.environ.get("CAMERA_PRODUCER_RESOURCE_FILE")
    value = read_json_retry(path).get("service_lead_shards", 2) if path else 2
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 11:
        raise ValueError("Producer service lead must be an integer in[0,11]")
    return value


class ExactDemandForecast:
    def __init__(self, data, *, global_pairs, world_size, namespace, seed=42, sampling=None):
        self.data = data
        self.pairs = CameraSpatialQueryPairs(data)
        self.sampler = CameraPairDemandSampler(
            self.pairs,
            global_pairs=global_pairs,
            world_size=world_size,
            feedback=None,
            seed=seed,
            sampling=sampling,
        )
        self.world_size = world_size
        self.namespace = namespace
        self.plans = {}
        self.signatures = {}
        self.steps_per_epoch = self.sampler.steps_per_epoch

    def plan(self, epoch):
        if epoch not in self.plans:
            self.sampler.set_epoch(epoch)
            self.plans[epoch] = self.sampler.plan()
        return self.plans[epoch]

    def validate_slots(self, root):
        paths = sorted((Path(root) / "demand_slots").glob("rank[0-9]*.json"))
        if {p.name for p in paths} != {f"rank{i}.json" for i in range(self.world_size)}:
            raise FeedbackClockUnavailable("Waiting for all original sampler ranks")
        checked = []
        for path in paths:
            slot = read_json_retry(path)
            if slot["namespace"] != self.namespace:
                raise ValueError("Foreign sampler namespace")
            if slot.get("query_sampling", sampling_contract()) != self.sampler.sampling:
                raise ValueError("Forecast query sampling contract differs from learner")
            epoch = slot["epoch"]
            if epoch not in self.signatures:
                signatures = {}
                base = epoch * self.steps_per_epoch
                plan = self.plan(epoch)
                quota_mask = (
                    quota.candidate_mask(self.sampler, plan, epoch) if quota.enabled() else None
                )
                for pos, (pair, a, b, weight) in enumerate(plan):
                    if not weight:
                        continue
                    step = base + pos // self.sampler.padded_pairs
                    signatures.setdefault(step, set()).update(
                        (self.data.index[idx][0], round(float(self.data.index[idx][1]), 7))
                        for idx, draw in zip(self.pairs.pairs[pair], (a, b))
                        if (quota_mask[pos] if quota.enabled() else draw < MODEL_PREVIOUS_FRACTION)
                    )
                self.signatures[epoch] = signatures
            for request in slot["requests"]:
                key = (request["episode"], round(request["t0"], 7))
                if key not in self.signatures[epoch].get(request["needed_step"], set()):
                    raise ValueError("Forecast sampler differs from actual running learner")
            checked.append(
                dict(rank=path.name, epoch=epoch, requests_verified=len(slot["requests"]))
            )
        return checked

    def requests(self, first, last):
        if first < 0 or last < first or last - first > 8192:
            raise ValueError("Finite future window<=8192 required")
        result = {}
        for epoch in range(first // self.steps_per_epoch, (last - 1) // self.steps_per_epoch + 1):
            plan = self.plan(epoch)
            base = epoch * self.steps_per_epoch
            if quota.enabled():
                for row in quota.requests(self.sampler, plan, epoch, first, last):
                    key = (row["episode"], round(row["t0"], 7))
                    if key not in result:
                        result[key] = row
                continue
            for step in range(max(first, base), min(last, base + self.steps_per_epoch)):
                begin = (step - base) * self.sampler.padded_pairs
                for pair, a, b, weight in plan[begin : begin + self.sampler.padded_pairs]:
                    if not weight:
                        continue
                    for idx, draw in zip(self.pairs.pairs[pair], (a, b)):
                        if draw >= MODEL_PREVIOUS_FRACTION:
                            continue
                        episode, t0 = self.data.index[idx]
                        if t0 < 0.3 - 1e-7:
                            continue
                        key = (int(episode), round(float(t0), 7))
                        if key not in result:
                            result[key] = dict(episode=int(episode), t0=float(t0), needed_step=step)
        return list(result.values())

    def prune_plans(self, current):
        for epoch in list(self.plans):
            if epoch < current // self.steps_per_epoch - 1:
                self.plans.pop(epoch, None)
                self.signatures.pop(epoch, None)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--world-size", type=int)
    p.add_argument("--lookahead-steps", type=int, default=4096)
    p.add_argument("--parent-pid", type=int)
    args = p.parse_args()
    if not 1 <= args.lookahead_steps <= 8192:
        p.error("lookahead-steps must be in[1,8192]")
    profile = json.loads((args.run / "feedback_profile.json").read_text())
    if not profile.get("exact_future_demand") or profile.get("query_pool_size"):
        raise ValueError("Require exact native pair demand")
    if hashlib.sha256(args.manifest.read_bytes()).hexdigest() != profile["manifest_sha256"]:
        raise ValueError("Forecast manifest differs from learner")
    world = args.world_size or profile.get("world_size")
    if not world or (profile.get("world_size") is not None and profile["world_size"] != world):
        raise ValueError("Exact learner world size required")
    data = CameraSpatialDataset(args.manifest, calibration_sha256=profile["calibration_sha256"])
    forecast = ExactDemandForecast(
        data,
        global_pairs=profile["global_query_pairs"],
        world_size=world,
        namespace=profile["namespace"],
        seed=profile.get("sampler_seed", 42),
        sampling=profile.get("query_sampling"),
    )
    clock = Path(profile.get("control_root", profile["root"])) / "training_step.json"
    total = profile.get("training_max_steps", 50000)
    while args.parent_pid is None or Path(f"/proc/{args.parent_pid}").exists():
        try:
            current = int(read_json_retry(clock)["step"])
            slots = forecast.validate_slots(profile["root"])
        except FeedbackClockUnavailable:
            time.sleep(1)
            continue
        first = max(current, profile.get("injection_start_step", 5000))
        last = min(current + args.lookahead_steps, total)
        if first < last and profile.get("query_sampling", {}).get("shard_episodes", 0):
            last = forecast_through(forecast.sampler, first, last, shard_count=11)
        rows = forecast.requests(first, last) if first < last else []
        service_from = first
        lead = service_lead_shards()
        if lead and first < last and profile.get("query_sampling", {}).get("shard_episodes", 0):
            service_from = forecast_through(forecast.sampler, first, last, shard_count=lead)
        value = dict(
            service_from_step=service_from,
            service_lead_shards=lead,
            at=time.time(),
            namespace=profile["namespace"],
            published_step=current,
            through_step=min(current + args.lookahead_steps, total),
            lookahead_steps=args.lookahead_steps,
            model_fraction=quota.model_limit(),
            query_sampling=profile.get("query_sampling", sampling_contract()),
            through_shards=11,
            requests=rows,
        )
        save_json(args.output, value)
        save_json(
            args.output.with_name(args.output.stem + "_verified.json"),
            dict(
                passed=True,
                at=value["at"],
                step=current,
                slots=slots,
                future_requests=len(rows),
                native_sampler=True,
                query_resampling=False,
                query_sampling=profile.get("query_sampling", sampling_contract()),
            ),
        )
        forecast.prune_plans(current)
        if current >= total:
            break
        time.sleep(5)


if __name__ == "__main__":
    main()
