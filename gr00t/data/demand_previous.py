"""Bounded lookahead requests and fresh, late-bound predicted history."""
import os
import time
from pathlib import Path
import numpy as np
from .query_adaptive import atomic_json, query_id, PredictedPreviousCache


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
    key=(mixture.epoch,position,dataset_index,shard_index)
    plans=getattr(mixture, "_feedback_query_plans", {})
    if key not in plans:
        dataset=mixture.datasets[dataset_index]
        identities=[query_id(dataset.query_fingerprint,ep,q)
                    for ep,queries in dataset.sharded_episodes[shard_index] for q in queries]
        weights=getattr(mixture,"_query_schedule_weights",{})
        raw=np.asarray([weights.get(i,1.) for i in identities])
        uniform=mixture.importance_uniform_fraction
        effective=uniform+(1-uniform)*raw/getattr(mixture,"_query_weight_mean",1.)
        rng=np.random.default_rng([mixture.seed,mixture.epoch,mixture.rank,mixture.worker_id,position,271])
        plans[key]=rng.choice(len(identities),size=len(identities),replace=True,p=effective/effective.sum())
        while len(plans)>16:
            plans.pop(next(iter(plans)))
        mixture._feedback_query_plans=plans
    return plans[key]


def publish_demand(mixture):
    directory = os.environ.get("G1_SPATIAL_FEEDBACK_REQUESTS")
    if not directory:
        return
    state_path = os.environ.get("G1_SPATIAL_IMPORTANCE_STATE_PATH")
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
    for position in range(begin, min(len(mixture.worker_shard_sampling_schedule), mixture.curr_shard_index+3)):
        if fraction == 0:
            break
        dataset_index, shard_index = mixture.worker_shard_sampling_schedule[position]
        ahead = position-mixture.curr_shard_index-1
        rng = np.random.default_rng([mixture.seed, mixture.epoch, mixture.rank,
                                     mixture.worker_id, position])
        dataset = mixture.datasets[dataset_index]
        candidates = []
        counts=np.bincount(planned_indices(mixture,position),minlength=dataset.get_shard_length(shard_index))
        cursor=0
        for episode, queries in dataset.sharded_episodes[shard_index]:
            sampled=counts[cursor:cursor+len(queries)];cursor+=len(queries)
            mass=int(sampled.sum())
            if mass:
                needed=np.asarray(queries)[sampled>0]
                through=int(needed.max())+int(getattr(dataset,"paired_step_offset",1) or 0)
                candidates.append((int(episode), mass, len(needed), through))
        if not candidates:
            continue
        mass = np.asarray([c[1] for c in candidates], dtype=float)
        # Select by actual future draw counts, with no manual task/phase rules.
        order = rng.choice(len(candidates), len(candidates), replace=False, p=mass/mass.sum())
        covered = 0.
        for index in order:
            episode, value, count, through = candidates[index]
            requests.append(dict(dataset=dataset.query_fingerprint, episode=episode,
                                 mass=value, queries=count, through_query=through, deadline=now+max(120,240*(ahead+1))))
            covered += value
            if covered >= fraction*mass.sum():
                break
    atomic_json(Path(directory)/f"rank{mixture.rank}_worker{mixture.worker_id}.json",
                dict(created_at=now, expires_at=now+900, optimizer_step=step,
                     target_fraction=feedback_target_fraction(step),
                     prefetch_fraction=fraction, requests=requests))


def requested_jobs(directory, jobs, manifest, checkpoint_step, now=None, details=False):
    """Merge live worker slots; no full-dataset pending queue."""
    import json
    now = time.time() if now is None else now
    merged = {}
    for path in Path(directory).glob("rank*_worker*.json"):
        try:
            slot = json.loads(path.read_text())
        except FileNotFoundError:
            continue
        if slot["expires_at"] <= now:
            continue
        for item in slot["requests"]:
            fp, episode = item["dataset"], int(item["episode"])
            if fp not in jobs or not 0 <= episode < jobs[fp][1]:
                raise ValueError("Request dataset/episode identity mismatch")
            entry = manifest["datasets"][fp]["entries"].get(str(episode))
            if entry and entry["checkpoint_step"] == checkpoint_step and entry.get("through_query",10**12) >= item.get("through_query",0):
                continue
            key = (fp, episode)
            if key not in merged:
                merged[key] = dict(item)
            else:
                merged[key]["deadline"]=min(merged[key]["deadline"],item["deadline"])
                merged[key]["through_query"]=max(merged[key].get("through_query",0),item.get("through_query",0))
    ordered = sorted(merged, key=lambda k: (merged[k]["deadline"], -merged[k]["mass"]/max(1, merged[k]["queries"])))
    return {key:merged[key] for key in ordered} if details else ordered


class LateFeedback:
    """Inject paired history immediately before forward, not at shard preload."""
    def __init__(self, dataset):
        self.readers = {}
        self.lengths = {}
        for source in dataset.datasets:
            fp = source.query_fingerprint
            identity = query_id(fp, -1, -1)
            self.readers[identity] = PredictedPreviousCache(
                os.environ["G1_SPATIAL_PREDICTED_PREVIOUS_CACHE"], fp)
            self.lengths[identity] = source.episode_loader.episode_lengths
        feedback_target_fraction(0)
        self.max_age = int(os.environ.get("G1_SPATIAL_FEEDBACK_MAX_AGE", "6500"))
        if self.max_age < 0:
            raise ValueError("Invalid feedback maximum age")
        self.last_refresh = -100
        self.rng = np.random.default_rng(9142+int(os.environ.get("RANK", "0")))

    def apply(self, batch, step):
        import torch
        if step-self.last_refresh >= 25:
            for reader in self.readers.values():
                reader.refresh(preserve=True)
            self.last_refresh = step
        n = int(batch["g1_spatial_consistency_pair_count"].item())
        ids = batch["g1_spatial_feedback_dataset_id"].detach().cpu().numpy().reshape(-1)
        episodes = batch["g1_spatial_feedback_episode_index"].detach().cpu().numpy().reshape(-1)
        queries = batch["g1_spatial_feedback_query_index"].detach().cpu().numpy().reshape(-1)
        eligible = np.zeros(2*n, dtype=np.float32)
        candidates = []
        for i in range(n):
            if ids[i] != ids[i+n] or episodes[i] != episodes[i+n]:
                raise ValueError("Feedback pair identity mismatch")
            reader = self.readers[int(ids[i])]
            ep = int(episodes[i])
            version = reader.episode_steps.get(ep, -1)
            if (ep in reader.available_episodes and version <= reader.latest_step and 0 <= step-version <= self.max_age
                    and all(1 <= int(queries[j]) <= reader.episode_limits.get(ep,10**12) for j in (i,i+n))):
                eligible[i] = eligible[i+n] = 1
                candidates.append(i)
        flag = torch.zeros_like(batch["g1_spatial_predicted_previous"])
        ages = torch.zeros_like(flag)
        batch["g1_spatial_predicted_previous_eligible"] = torch.as_tensor(eligible, device=flag.device).reshape_as(flag)
        desired = n*feedback_target_fraction(step)
        count = min(len(candidates), int(desired)+int(self.rng.random() < desired-int(desired)))
        selected = self.rng.choice(candidates, count, replace=False) if count else []
        for i in selected:
            reader = self.readers[int(ids[i])]
            ep = int(episodes[i])
            data = reader.episode(ep, int(self.lengths[int(ids[i])][ep]))
            if not all(data["available"][int(queries[j])].item() for j in (i, i+n)):
                continue
            for row in (i, i+n):
                q = int(queries[row])
                target = batch["g1_spatial_previous_chunk_aligned_action"][row]
                raw = torch.as_tensor(data["previous"][q], device=target.device, dtype=target.dtype)
                offset = batch["g1_spatial_action_offset"][row].reshape(-1)[:62]
                scale = batch["g1_spatial_action_scale"][row].reshape(-1)[:62]
                target.zero_()
                target[..., :62] = (raw-offset)/scale
                for key, array in (("g1_spatial_previous_chunk_valid_mask", "mask"),
                                   ("g1_spatial_previous_chunk_available", "available")):
                    destination = batch[key][row]
                    destination.copy_(torch.as_tensor(data[array][q], device=destination.device,
                                                      dtype=destination.dtype).reshape_as(destination))
                flag[row] = 1
                ages[row] = step-reader.episode_steps[ep]
            # Keep each reader's decoded episode memory bounded.
            while len(reader.episodes) > 64:
                reader.episodes.pop(next(iter(reader.episodes)))
        batch["g1_spatial_predicted_previous"] = flag
        batch["g1_spatial_feedback_age_steps"] = ages
