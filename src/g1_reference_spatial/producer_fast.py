"""Bounded exact-demand producer helpers. No learner resampling or GT warm-start."""

import json
import os
import time
import types
from collections import OrderedDict, defaultdict
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

from g1_reference_spatial.policy import SpatialWorldChunk


def build_world_chunks_batch(actions, samples, previous, valid, *, chunk_type=SpatialWorldChunk):
    """Native RTC output guards; no extra post-hoc C2 blend.

    Only producer postprocessing is batched. No sampling, model prediction or
    anchor changes; errors remain isolated to their original causal lanes.
    """
    chunks, errors, blend_ids = [None] * len(actions), [None] * len(actions), []
    for i, (action, sample) in enumerate(zip(actions, samples)):
        try:
            chunks[i] = chunk_type.from_action(
                action,
                observation_time=sample["observation_time"],
                camera_position=sample["anchor_position"],
                camera_quaternion=sample["anchor_quaternion"],
            )
            if np.asarray(valid[i]).shape != (30,) or np.asarray(previous[i]).shape != (30, 62):
                raise ValueError("Inference transition requires aligned previous30")
            if not np.isfinite(previous[i]).all() or not np.isfinite(valid[i]).all():
                raise ValueError("Non-finite inference previous or validity")
            if (np.asarray(valid[i]) > 0.5).any():
                blend_ids.append(i)
        except ValueError as error:
            chunks[i], errors[i] = None, error
    return chunks, errors


class CausalRollinCache:
    def __init__(self, max_states=327680, stride=1):
        self.max_states = max_states
        self.stride = stride
        self.checkpoint = None
        self.states = OrderedDict()
        self.by_lane = defaultdict(set)
        self.latest = {}

    def begin(self, checkpoint):
        if checkpoint != self.checkpoint:
            self.states.clear()
            self.by_lane.clear()
            self.latest.clear()
            self.checkpoint = checkpoint

    def _remove(self, key):
        self.states.pop(key, None)
        self.by_lane[key[:2]].discard(key[2])
        if self.latest.get(key[:2]) == key[2]:
            self.latest.pop(key[:2], None)

    def get(self, episode, tick):
        key = (episode, tick % 3, tick)
        value = self.states.get(key)
        if value is not None:
            self.states.move_to_end(key)
        return value

    def predecessor(self, episode, phase, before):
        ids = [x for x in self.by_lane[(episode, phase)] if x < before]
        if not ids:
            return phase, None
        tick = max(ids)
        key = (episode, phase, tick)
        self.states.move_to_end(key)
        return tick + 3, self.states[key]

    def put(self, episode, tick, chunk):
        lane = (episode, tick % 3)
        previous = self.latest.get(lane)
        coarse = (tick // 3) % self.stride == 0
        if previous is not None and tick < previous and not coarse:
            return
        if previous is None or tick >= previous:
            if previous is not None and previous != tick and (previous // 3) % self.stride:
                self._remove((*lane, previous))
            self.latest[lane] = tick
        key = (*lane, tick)
        self.states[key] = chunk
        self.states.move_to_end(key)
        self.by_lane[lane].add(tick)
        while len(self.states) > self.max_states:
            self._remove(next(iter(self.states)))


def future_requests(store, current_step, native):
    path = os.environ.get("CAMERA_FUTURE_DEMAND_FILE")
    if not path:
        return native
    try:
        slot = json.loads(Path(path).read_text())
    except (OSError, json.JSONDecodeError):
        return native
    if slot["namespace"] != store.namespace:
        raise ValueError("Foreign future forecast namespace")
    # A stale CPU follower never displaces native128-step requests.
    if time.time() - slot["at"] > 45 or not 0 <= current_step - slot["published_step"] <= 64:
        return native
    merged = {}
    for row in native + slot["requests"]:
        if row["needed_step"] < current_step - 4:
            continue
        key = store.key(row["episode"], row["t0"])
        if key not in merged or row["needed_step"] < merged[key]["needed_step"]:
            merged[key] = dict(row, namespace=store.namespace)
    floor = slot.get("service_from_step", current_step)
    return sorted(merged.values(), key=lambda x: (x["needed_step"] < floor, x["needed_step"]))


class SavedPreviousTail(SpatialWorldChunk):
    def sample(self, times):
        times = np.asarray(times, np.float64)
        if times.shape == self.times.shape and np.allclose(times, self.times, rtol=0, atol=1e-7):
            return self.positions, self.quaternions, self.controls, np.ones(len(times), bool)
        return super().sample(times)


class EntryIndex:
    """One metadata scan; exact same-checkpoint continuation, bounded native storage."""

    def __init__(self, store):
        self.steps = {}
        self.metadata = {}
        self.by_lane = defaultdict(set)
        self.store = store
        paths = list((store.root / "entries").glob("*.npz"))

        def read(p):
            try:
                with np.load(p, allow_pickle=False) as z:
                    if str(z["namespace"].item()) != store.namespace:
                        raise ValueError("Foreign cached entry")
                    return (
                        p.stem,
                        int(z["checkpoint_step"]),
                        int(z["episode"]),
                        int(round(float(z["t0"]) * 10)),
                    )
            except FileNotFoundError:
                return None

        with ThreadPoolExecutor(max_workers=4) as pool:
            for record in pool.map(read, paths):
                if record:
                    self._record(*record)
        native = store.commit

        def commit(episode, t0, chunk, *, checkpoint_step):
            result = native(episode, t0, chunk, checkpoint_step=checkpoint_step)
            self._record(store.key(episode, t0), checkpoint_step, episode, int(round(t0 * 10)))
            return result

        store.commit = commit

    def _record(self, key, step, episode, tick):
        if key in self.metadata:
            old_step, old_ep, old_tick = self.metadata[key]
            self.by_lane[old_step, old_ep, old_tick % 3].discard(old_tick)
        self.steps[key] = step
        self.metadata[key] = (step, episode, tick)
        self.by_lane[step, episode, tick % 3].add(tick)

    def _remove(self, key):
        self.steps.pop(key, None)
        if key in self.metadata:
            step, ep, tick = self.metadata.pop(key)
            self.by_lane[step, ep, tick % 3].discard(tick)

    def reconcile(self):
        live = {p.stem for p in (self.store.root / "entries").glob("*.npz")}
        for key in set(self.steps) - live:
            self._remove(key)

    def trim(self, keep_keys, max_entries):
        excess = len(self.steps) - max_entries
        if excess <= 0:
            return 0
        candidates = sorted((step, key) for key, step in self.steps.items() if key not in keep_keys)
        for _, key in candidates[:excess]:
            (self.store.root / "entries" / (key + ".npz")).unlink(missing_ok=True)
            self._remove(key)
        return min(excess, len(candidates))

    def needed(self, request, current, checkpoint):
        key = self.store.key(request["episode"], request["t0"])
        saved = self.steps.get(key)
        if request["needed_step"] - checkpoint > self.store.max_age:
            return False
        if saved is None:
            return True
        return (
            request["needed_step"] - saved > self.store.max_age - 512
            or current - saved >= self.store.max_age - 3000
        ) and saved < checkpoint

    def seed_candidate(self, episode, phase, *, before, after, checkpoint):
        choices = [
            t for t in self.by_lane.get((checkpoint, episode, phase), ()) if after < t <= before
        ]
        return max(choices) if choices else None

    def seed(self, episode, phase, *, before, after, checkpoint):
        # Saved previous30 are genuine WORLD-space tails of this SAME model's
        # preceding query. They resume the causal chain without GT warm-start.
        tick = self.seed_candidate(
            episode, phase, before=before, after=after, checkpoint=checkpoint
        )
        if tick is None:
            return None
        t0 = tick * 0.1
        path = self.store.root / "entries" / (self.store.key(episode, t0) + ".npz")
        from g1_reference_spatial.feedback import FeedbackClockUnavailable

        try:
            current = self.store.training_step()
            if not 0 <= current - checkpoint <= self.store.max_age:
                return None
            with np.load(path, allow_pickle=False) as z:
                if str(z["namespace"].item()) != self.store.namespace:
                    raise ValueError("Foreign causal continuation")
                if int(z["checkpoint_step"]) != checkpoint:
                    return None
                if int(z["episode"]) != episode or abs(float(z["t0"]) - t0) > 1e-7:
                    raise ValueError("Continuation identity differs")
                p, q, u, valid = (z[k] for k in ["positions", "quaternions", "controls", "valid"])
                if (
                    p.shape != (30, 6, 3)
                    or q.shape != (30, 6, 4)
                    or u.shape != (30, 20)
                    or valid.shape != (30,)
                    or not valid.all()
                ):
                    raise ValueError("Incomplete causal continuation")
                if not all(np.isfinite(v).all() for v in [p, q, u]):
                    raise ValueError("Non-finite causal continuation")
                source_time = (
                    float(z["source_observation_time"])
                    if "source_observation_time" in z
                    else t0 - 0.3
                )
                if abs(source_time - (t0 - 0.3)) > 1e-6:
                    raise ValueError("Continuation cadence differs from native0.3s")
                chunk = SavedPreviousTail(source_time, t0 + np.arange(30) * 0.02, p, q, u)
                return tick, chunk
        except FileNotFoundError:
            self._remove(self.store.key(episode, t0))
            return None
        except FeedbackClockUnavailable:
            return None


def configure_data(data, workers=8):
    # Current camera producer is augmentation-free; helpers return immutable CPU observations.
    assert data.augmenter is None
    native = data.prepared_geometry.__func__.__wrapped__
    data.prepared_geometry = types.MethodType(lru_cache(maxsize=256)(native), data)
    data._producer_rgb = lru_cache(maxsize=512)(
        lambda path: np.load(path, mmap_mode="r", allow_pickle=False)
    )
    data._producer_executor = ThreadPoolExecutor(max_workers=workers)
    data._prefetch = ObservationPrefetch(
        data, limit=int(os.environ.get("CAMERA_PRODUCER_PREFETCH", "512"))
    )


def release_data(data):
    if data is None:
        return
    if hasattr(data, "_prefetch"):
        data._prefetch.close()
    if hasattr(data, "_producer_executor"):
        data._producer_executor.shutdown(wait=True)
    if hasattr(data, "_producer_rgb"):
        data._producer_rgb.cache_clear()
    data.prepared_geometry.cache_clear()


class GPUImageProcessor:
    """Official HF fast-image device override; tokens, pixels and geometry unchanged."""

    def __init__(self, processor):
        self.processor = processor

    def __getattr__(self, name):
        return getattr(self.processor, name)

    def __call__(self, *args, **kwargs):
        image_kwargs = dict(kwargs.pop("images_kwargs", {}))
        image_kwargs["device"] = "cuda"
        return self.processor(*args, **kwargs, images_kwargs=image_kwargs)


class ObservationPrefetch:
    """Bounded CPU observation read-ahead; model previous is bound only after consumption."""

    def __init__(self, data, limit=512):
        self.data = data
        self.limit = limit
        self.pending = OrderedDict()
        self.reused = 0
        self.requested = 0

    def schedule(self, index):
        if index in self.pending:
            return
        while len(self.pending) >= self.limit:
            _, future = self.pending.popitem(last=False)
            future.cancel()
        self.pending[index] = self.data._producer_executor.submit(self.data.__getitem__, index)
        self.requested += 1

    def take_many(self, indices):
        futures = []
        for index in indices:
            future = self.pending.pop(index, None)
            if future is None:
                future = self.data._producer_executor.submit(self.data.__getitem__, index)
            futures.append(future)
        self.reused += sum(f.done() for f in futures)
        return [f.result() for f in futures]

    def close(self):
        for future in self.pending.values():
            future.cancel()
        self.pending.clear()
