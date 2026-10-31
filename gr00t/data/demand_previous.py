"""Bounded lookahead requests and fresh, late-bound predicted history."""

import os
from pathlib import Path
import time

import numpy as np

from .query_adaptive import PredictedPreviousCache, atomic_json, query_id


HARD_MAX_FEEDBACK_CACHE_AGE_STEPS = 6500
RTC_PREFIX_CACHE_CONTRACT = {
    "mode": "rtc20_predicted_prefix_v1",
    "query_anchor_source": "reference_pelvis",
    "coordinates": "dataset_query_ground_xy_yaw_v1",
    "aligned_horizon": 40,
    "prefix_steps": 20,
}


def rtc_cache_contract():
    from gr00t.data.self_forcing_anchor import enabled

    contract = dict(RTC_PREFIX_CACHE_CONTRACT)
    if enabled():
        contract["coordinates"] = "model_reference_query_ground_xy_yaw_v1"
    return contract


def previous40_cache_contract():
    contract = rtc_cache_contract()
    contract.update(mode="previous40_condition_tokens_v1")
    contract.pop("prefix_steps")
    return contract


def _feedback_max_age(environment_name):
    """Return the freshness bound; stale previous must never cross this cap."""
    value = int(os.environ.get(environment_name, str(HARD_MAX_FEEDBACK_CACHE_AGE_STEPS)))
    if not 0 <= value <= HARD_MAX_FEEDBACK_CACHE_AGE_STEPS:
        raise ValueError(
            f"{environment_name} must be between 0 and {HARD_MAX_FEEDBACK_CACHE_AGE_STEPS} steps"
        )
    return value


def feedback_target_fraction(step):
    """The late-bound branch uses the same optimizer-step ramp as full-cache mode."""
    maximum = float(os.environ.get("G1_SPATIAL_FEEDBACK_FRACTION", ".18"))
    ramp = int(os.environ.get("G1_SPATIAL_PREDICTED_PREVIOUS_RAMP_STEPS", "5000"))
    start = int(os.environ.get("G1_SPATIAL_PREDICTED_PREVIOUS_RAMP_START_STEP", "0"))
    if not 0 <= maximum <= 1 or ramp < 0:
        raise ValueError("Invalid predicted-previous target fraction or ramp")
    progress = max(0, int(step) - start)
    return maximum * (min(1.0, progress / ramp) if ramp else 1.0)


def planned_indices(mixture, position):
    """Freeze the actual next query draws, keeping the existing probability law."""
    dataset_index, shard_index = mixture.worker_shard_sampling_schedule[position]
    key = (mixture.epoch, position, dataset_index, shard_index)
    plans = getattr(mixture, "_feedback_query_plans", {})
    if key not in plans:
        dataset = mixture.datasets[dataset_index]
        rng = np.random.default_rng(
            [mixture.seed, mixture.epoch, mixture.rank, mixture.worker_id, position, 271]
        )
        if not getattr(mixture, "adaptive_importance_sampling", False):
            plans[key] = rng.permutation(dataset.get_shard_length(shard_index))
            mixture._feedback_query_plans = plans
            return plans[key]
        identities = [
            query_id(dataset.query_fingerprint, ep, q)
            for ep, queries in dataset.sharded_episodes[shard_index]
            for q in queries
        ]
        weights = getattr(mixture, "_query_schedule_weights", {})
        raw = np.asarray([weights.get(i, 1.0) for i in identities])
        uniform = mixture.importance_uniform_fraction
        effective = uniform + (1 - uniform) * raw / getattr(mixture, "_query_weight_mean", 1.0)
        plans[key] = rng.choice(
            len(identities), size=len(identities), replace=True, p=effective / effective.sum()
        )
        while len(plans) > 16:
            plans.pop(next(iter(plans)))
        mixture._feedback_query_plans = plans
    return plans[key]


def publish_demand(mixture):
    directory = os.environ.get("G1_SPATIAL_FEEDBACK_REQUESTS")
    if not directory:
        return
    state_path = os.environ.get("G1_SPATIAL_FEEDBACK_STEP_PATH") or os.environ.get(
        "G1_SPATIAL_IMPORTANCE_STATE_PATH"
    )
    try:
        import json

        step = int(json.loads(Path(state_path).read_text())["global_step"]) if state_path else 0
    except FileNotFoundError:
        step = 0
    # Reserve some additional query mass for per-batch sampling variance and
    # the time needed to generate a causal prefix before its deadline.  This
    # is still bounded by the actual upcoming shard draws, never by the size
    # of the complete training dataset.
    lookahead = int(os.environ.get("G1_SPATIAL_FEEDBACK_LOOKAHEAD_STEPS", "500"))
    margin = float(os.environ.get("G1_SPATIAL_FEEDBACK_PREFETCH_MARGIN", ".10"))
    if lookahead < 0 or not 0 <= margin <= 1:
        raise ValueError("Invalid feedback lookahead or prefetch margin")
    fraction = min(1.0, feedback_target_fraction(step + lookahead) + margin)
    now = time.time()
    # Request selection is separate from the frozen query draw.
    requests = []
    begin = max(0, mixture.curr_shard_index)
    for position in range(
        begin, min(len(mixture.worker_shard_sampling_schedule), mixture.curr_shard_index + 3)
    ):
        if fraction == 0:
            break
        dataset_index, shard_index = mixture.worker_shard_sampling_schedule[position]
        ahead = position - mixture.curr_shard_index - 1
        rng = np.random.default_rng(
            [mixture.seed, mixture.epoch, mixture.rank, mixture.worker_id, position]
        )
        dataset = mixture.datasets[dataset_index]
        candidates = []
        counts = np.bincount(
            planned_indices(mixture, position), minlength=dataset.get_shard_length(shard_index)
        )
        cursor = 0
        for episode, queries in dataset.sharded_episodes[shard_index]:
            sampled = counts[cursor : cursor + len(queries)]
            cursor += len(queries)
            mass = int(sampled.sum())
            if mass:
                needed = np.asarray(queries)[sampled > 0]
                through = int(needed.max()) + int(getattr(dataset, "paired_step_offset", 1) or 0)
                candidates.append((int(episode), mass, len(needed), through))
        if not candidates:
            continue
        mass = np.asarray([c[1] for c in candidates], dtype=float)
        # Select by actual future draw counts, with no manual task/phase rules.
        order = rng.choice(len(candidates), len(candidates), replace=False, p=mass / mass.sum())
        covered = 0.0
        for index in order:
            episode, value, count, through = candidates[index]
            requests.append(
                dict(
                    dataset=dataset.query_fingerprint,
                    episode=episode,
                    mass=value,
                    queries=count,
                    through_query=through,
                    deadline=now + max(120, 240 * (ahead + 1)),
                )
            )
            covered += value
            if covered >= fraction * mass.sum():
                break
    atomic_json(
        Path(directory) / f"rank{mixture.rank}_worker{mixture.worker_id}.json",
        dict(
            created_at=now,
            expires_at=now + 900,
            optimizer_step=step,
            target_fraction=feedback_target_fraction(step),
            prefetch_fraction=fraction,
            requests=requests,
        ),
    )


def requested_jobs(
    directory, jobs, manifest, checkpoint_step, now=None, details=False, ignore_other_datasets=False
):
    """Merge live worker slots; no full-dataset pending queue."""
    import json

    now = time.time() if now is None else now
    merged = {}
    # The trainer may consume an older usable prefix while the producer
    # refreshes it.  Keep the refresh threshold independent of the consumer's
    # grace period so a slow producer cannot starve uniform sampling.
    consumer_max_age = _feedback_max_age("G1_SPATIAL_FEEDBACK_MAX_AGE")
    producer_max_age = (
        _feedback_max_age("G1_SPATIAL_FEEDBACK_PRODUCER_MAX_AGE")
        if "G1_SPATIAL_FEEDBACK_PRODUCER_MAX_AGE" in os.environ
        else consumer_max_age
    )
    max_age = producer_max_age
    refresh_ahead = int(os.environ.get("G1_SPATIAL_FEEDBACK_REFRESH_AHEAD_STEPS", "0"))
    if not 0 <= refresh_ahead < max_age:
        raise ValueError("Feedback refresh lead must be nonnegative and below max age")
    slots = {}
    for path in Path(directory).glob("rank*_worker*.json"):
        try:
            slot = json.loads(path.read_text())
        except FileNotFoundError:
            continue
        if slot["expires_at"] <= now:
            continue
        slots[path.name] = slot
    # A verified native-sampler companion can publish farther ahead without
    # restarting loaded DataLoader workers. Its short lease falls back to the
    # original worker slots automatically. It never modifies their query draw.
    replaced = set()
    for name, slot in slots.items():
        source = slot.get("replaces_slot")
        if (
            slot.get("demand_contract") == "native_future_window_v1"
            and source in slots
            and name == source.removesuffix(".json") + "_ahead.json"
            and slot["created_at"] <= now < slot["expires_at"]
            and 0 <= now - slot["created_at"] <= 60
            and slot.get("lead_shards", 0) >= 3
            and slot.get("horizon_shards", 99) <= 24
        ):
            replaced.add(source)
    for name, slot in slots.items():
        if name in replaced:
            continue
        for item in slot["requests"]:
            fp, episode = item["dataset"], int(item["episode"])
            if fp not in jobs and ignore_other_datasets:
                continue
            if fp not in jobs or not 0 <= episode < jobs[fp][1]:
                raise ValueError("Request dataset/episode identity mismatch")
            entry = manifest["datasets"][fp]["entries"].get(str(episode))
            # The consumer accepts feedback until max_age optimizer steps.
            # A new producer checkpoint alone must not enqueue an expensive
            # rebuild of an already usable causal prefix.
            entry_step = int(entry["checkpoint_step"]) if entry else -1
            training_step = int(slot.get("optimizer_step", checkpoint_step))
            # Regeneration cannot make the SAME weights any younger. When
            # that checkpoint itself is expired, wait for a newer saved model
            # instead of repeatedly producing entries the consumer rejects.
            if not 0 <= training_step - checkpoint_step <= max_age:
                continue
            if (
                entry
                and entry_step <= training_step
                and training_step <= entry_step + max_age
                and (
                    checkpoint_step <= entry_step
                    or training_step + refresh_ahead <= entry_step + max_age
                )
                and entry.get("through_query", 10**12) >= item.get("through_query", 0)
            ):
                continue
            key = (fp, episode)
            if key not in merged:
                merged[key] = dict(item)
            else:
                merged[key]["deadline"] = min(merged[key]["deadline"], item["deadline"])
                merged[key]["through_query"] = max(
                    merged[key].get("through_query", 0), item.get("through_query", 0)
                )
    ordered = sorted(
        merged,
        key=lambda k: (merged[k]["deadline"], -merged[k]["mass"] / max(1, merged[k]["queries"])),
    )
    return {key: merged[key] for key in ordered} if details else ordered


class LateFeedback:
    """Inject paired history immediately before forward, not at shard preload."""

    def __init__(self, dataset, *, rtc_prefix_only=False):
        self.rtc_prefix_only = bool(rtc_prefix_only)
        self.rtc_soft_overlap = (
            self.rtc_prefix_only and os.environ.get("G1_SPATIAL_RTC_SOFT_OVERLAP", "0") == "1"
        )
        self.readers = {}
        self.lengths = {}
        values = os.environ["G1_SPATIAL_PREDICTED_PREVIOUS_CACHE"].split(os.pathsep)
        if any(not value for value in values):
            raise ValueError("Empty predicted-previous cache root")
        self.roots = [Path(value) for value in values]
        self.sources = list(dataset.datasets)
        self.allow_empty_bootstrap = (
            int(os.environ.get("G1_SPATIAL_PREDICTED_PREVIOUS_RAMP_START_STEP", "0")) > 0
        )
        for source in self.sources:
            self.lengths[query_id(source.query_fingerprint, -1, -1)] = (
                source.episode_loader.episode_lengths
            )
        self._bind_readers()
        feedback_target_fraction(0)
        self.max_age = _feedback_max_age("G1_SPATIAL_FEEDBACK_MAX_AGE")
        self.last_refresh = -100
        self.rng = np.random.default_rng(9142 + int(os.environ.get("RANK", "0")))

    def _bind_readers(self):
        """Attach fresh-run lanes when their first real checkpoint is committed."""
        import json

        root_by_fingerprint = {}
        missing_manifest = False
        for root in self.roots:
            try:
                manifest = json.loads((root / "manifest.json").read_text())
            except FileNotFoundError:
                if not self.allow_empty_bootstrap:
                    raise
                missing_manifest = True
                continue
            if (
                self.rtc_prefix_only
                and manifest.get("rtc_prefix_conditioning") != rtc_cache_contract()
            ):
                raise ValueError("RTC prefix feedback requires a fresh RTC20 demand-cache contract")
            from gr00t.data.self_forcing_anchor import enabled as self_forcing_enabled

            if not self.rtc_prefix_only and self_forcing_enabled():
                if manifest.get("previous_conditioning") != previous40_cache_contract():
                    raise ValueError(
                        "Previous40 feedback requires a matching condition-token cache"
                    )
            if self.rtc_prefix_only or self_forcing_enabled():
                requested = os.environ.get("G1_SPATIAL_FEEDBACK_REQUESTS")
                namespace = manifest.get("feedback_requests_path")
                if (
                    not requested
                    or not namespace
                    or Path(requested).resolve() != Path(namespace).resolve()
                ):
                    raise ValueError(
                        "RTC prefix cache belongs to another training request namespace"
                    )
            for fp in manifest["datasets"]:
                if fp in root_by_fingerprint:
                    raise ValueError("Duplicate dataset in predicted-previous cache roots")
                root_by_fingerprint[fp] = root
        for source in self.sources:
            fp = source.query_fingerprint
            identity = query_id(fp, -1, -1)
            if fp not in root_by_fingerprint:
                if missing_manifest:
                    continue
                raise ValueError("Missing dataset in predicted-previous cache roots")
            root = root_by_fingerprint[fp]
            if identity in self.readers:
                if self.readers[identity].root != root:
                    raise ValueError("Feedback dataset changed cache lane")
                continue
            self.readers[identity] = PredictedPreviousCache(root, fp)

    def apply(self, batch, step):
        import torch

        if step - self.last_refresh >= 25:
            if self.rtc_prefix_only or len(self.readers) < len(self.sources):
                self._bind_readers()
            for reader in self.readers.values():
                reader.refresh(preserve=True)
            self.last_refresh = step
        n = int(batch["g1_spatial_consistency_pair_count"].item())
        ids = batch["g1_spatial_feedback_dataset_id"].detach().cpu().numpy().reshape(-1)
        episodes = batch["g1_spatial_feedback_episode_index"].detach().cpu().numpy().reshape(-1)
        queries = batch["g1_spatial_feedback_query_index"].detach().cpu().numpy().reshape(-1)
        eligible = np.zeros(2 * n, dtype=np.float32)
        candidates = []
        for i in range(n):
            if ids[i] != ids[i + n] or episodes[i] != episodes[i + n]:
                raise ValueError("Feedback pair identity mismatch")
            reader = self.readers.get(int(ids[i]))
            if reader is None:
                continue
            ep = int(episodes[i])
            version = reader.episode_steps.get(ep, -1)
            if (
                ep in reader.available_episodes
                and version <= reader.latest_step
                and 0 <= step - version <= self.max_age
                and all(
                    1 <= int(queries[j]) <= reader.episode_limits.get(ep, 10**12)
                    for j in (i, i + n)
                )
            ):
                eligible[i] = eligible[i + n] = 1
                candidates.append(i)
        flag = torch.zeros_like(batch["g1_spatial_predicted_previous"])
        ages = torch.zeros_like(flag)
        batch["g1_spatial_predicted_previous_eligible"] = torch.as_tensor(
            eligible, device=flag.device
        ).reshape_as(flag)
        desired = n * feedback_target_fraction(step)
        count = min(len(candidates), int(desired) + int(self.rng.random() < desired - int(desired)))
        # An entry can advertise a prefix while an individual query still has
        # no valid prior action (e.g. an incomplete tail mask). Try another
        # eligible pair instead of silently undershooting the requested rate.
        selected = self.rng.permutation(candidates) if count else []
        committed = 0
        unavailable = 0
        anchor_rows, anchors = [], []
        from gr00t.data.self_forcing_anchor import enabled, reanchor_batch

        forcing = enabled()
        for i in selected:
            if committed >= count:
                break
            reader = self.readers[int(ids[i])]
            ep = int(episodes[i])
            data = reader.episode(ep, int(self.lengths[int(ids[i])][ep]))
            ready = all(data["available"][int(queries[j])].item() for j in (i, i + n))
            if self.rtc_prefix_only:
                ready = ready and all(
                    np.all(data["mask"][int(queries[j]), :20] > 0.5) for j in (i, i + n)
                )
            if not ready:
                unavailable += 1
                eligible[i] = eligible[i + n] = 0
                continue
            for row in (i, i + n):
                q = int(queries[row])
                target = batch["g1_spatial_previous_chunk_aligned_action"][row]
                raw = torch.as_tensor(data["previous"][q], device=target.device, dtype=target.dtype)
                offset = batch["g1_spatial_action_offset"][row].reshape(-1)[:62]
                scale = batch["g1_spatial_action_scale"][row].reshape(-1)[:62]
                if self.rtc_prefix_only:
                    prefix = raw[:20]
                    norms = prefix[:, 18:42].float().reshape(20, 6, 4).norm(dim=-1)
                    if not bool(torch.isfinite(prefix).all()) or not bool(
                        torch.allclose(norms, torch.ones_like(norms), atol=0.025, rtol=0)
                    ):
                        raise ValueError("Invalid physical RTC prediction prefix")
                    # Cache values are already time/anchor aligned, in physical
                    # units. Leave the demonstrated tail and every target/state
                    # unchanged: they use this SAME dataset query anchor.
                    rows = 40 if self.rtc_soft_overlap else 20
                    if self.rtc_soft_overlap:
                        selected_values = raw[
                            torch.as_tensor(data["mask"][q] > 0.5, device=raw.device)
                        ]
                        selected_norms = (
                            selected_values[:, 18:42].float().reshape(-1, 6, 4).norm(dim=-1)
                        )
                        if not bool(torch.isfinite(selected_values).all()) or not bool(
                            torch.allclose(
                                selected_norms, torch.ones_like(selected_norms), atol=0.025, rtol=0
                            )
                        ):
                            raise ValueError("Invalid predicted editable-overlap plan")
                    target[:rows, :62] = (raw[:rows] - offset) / scale
                    if target.shape[-1] > 62:
                        target[:rows, 62:] = 0
                else:
                    target.zero_()
                    target[..., :62] = (raw - offset) / scale
                for key, array in (
                    ("g1_spatial_previous_chunk_valid_mask", "mask"),
                    ("g1_spatial_previous_chunk_available", "available"),
                ):
                    destination = batch[key][row]
                    value = torch.as_tensor(
                        data[array][q], device=destination.device, dtype=destination.dtype
                    ).reshape_as(destination)
                    if self.rtc_prefix_only and not self.rtc_soft_overlap and array == "mask":
                        destination[:20].copy_(value[:20])
                    else:
                        destination.copy_(value)
                if forcing:
                    anchor_rows.append(row)
                    anchors.append(data["query_anchors"][q])
                flag[row] = 1
                ages[row] = step - reader.episode_steps[ep]
            committed += 1
            # Keep each reader's decoded episode memory bounded.
            while len(reader.episodes) > 64:
                reader.episodes.pop(next(iter(reader.episodes)))
        if forcing:
            reanchor_batch(batch, anchor_rows, anchors)
        batch["g1_spatial_predicted_previous"] = flag
        batch["g1_spatial_predicted_previous_eligible"] = torch.as_tensor(
            eligible, device=flag.device
        ).reshape_as(flag)
        batch["g1_spatial_feedback_unavailable_fraction"] = torch.as_tensor(
            unavailable / max(n, 1), device=flag.device
        )
        batch["g1_spatial_feedback_age_steps"] = ages
        batch["g1_spatial_feedback_target_fraction"] = torch.as_tensor(
            feedback_target_fraction(step), device=flag.device, dtype=torch.float32
        )
