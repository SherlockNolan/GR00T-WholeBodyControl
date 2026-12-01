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


class EntryIndex:
    """One startup scan, then track successful writes; avoid90k NAS exists/read calls per slice."""

    def __init__(self, store):
        self.steps = {}
        self.store = store
        paths = list((store.root / "entries").glob("*.npz"))

        def read(p):
            try:
                with np.load(p, allow_pickle=False) as z:
                    if str(z["namespace"].item()) != store.namespace:
                        raise ValueError("Foreign cached entry")
                    return p.stem, int(z["checkpoint_step"])
            except FileNotFoundError:
                return None

        with ThreadPoolExecutor(max_workers=4) as pool:
            for record in pool.map(read, paths):
                if record:
                    self.steps[record[0]] = record[1]
        native = store.commit

        def commit(episode, t0, chunk, *, checkpoint_step):
            result = native(episode, t0, chunk, checkpoint_step=checkpoint_step)
            self.steps[store.key(episode, t0)] = checkpoint_step
            return result

        store.commit = commit

    def reconcile(self):
        live = {p.stem for p in (self.store.root / "entries").glob("*.npz")}
        self.steps = {k: v for k, v in self.steps.items() if k in live}

    def needed(self, request, current, checkpoint):
        key = self.store.key(request["episode"], request["t0"])
        saved = self.steps.get(key)
        # Causal prefix for a future observation must still satisfy its real deadline age.
        if request["needed_step"] - checkpoint > self.store.max_age:
            return False
        if saved is None:
            return True
        return (
            request["needed_step"] - saved > self.store.max_age - 512
            or current - saved >= self.store.max_age - 3000
        ) and saved < checkpoint


def configure_data(data, workers=4):
    # Current camera producer is augmentation-free; helpers return immutable CPU observations.
    assert data.augmenter is None
    import resource

    soft, _ = resource.getrlimit(resource.RLIMIT_NOFILE)
    cache_size = 128 if soft == resource.RLIM_INFINITY else max(8, min(128, (soft - 256) // 16))
    native = data.prepared_geometry.__func__.__wrapped__
    data.prepared_geometry = types.MethodType(lru_cache(maxsize=cache_size)(native), data)
    data._producer_rgb = lru_cache(maxsize=cache_size)(
        lambda path: np.load(path, mmap_mode="r", allow_pickle=False)
    )
    data._producer_executor = ThreadPoolExecutor(max_workers=workers)


def release_data(data):
    if data is None:
        return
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


def configure_process_resources():
    import resource

    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    target = 8192 if hard == resource.RLIM_INFINITY else min(hard, 8192)
    resource.setrlimit(resource.RLIMIT_NOFILE, (max(soft, target), hard))


def configure_model_images(model, processor):
    # Only Qwen's official fast image processor supports this verified device path.
    owner = model.collator if hasattr(model.collator, "processor") else processor
    p = getattr(owner, "processor", None)
    if (
        p is not None
        and type(getattr(p, "image_processor", None)).__name__ == "Qwen2VLImageProcessorFast"
    ):
        owner.processor = GPUImageProcessor(p)


def resource_batch_size(default):
    path = os.environ.get("CAMERA_PRODUCER_RESOURCE_FILE")
    value = json.loads(Path(path).read_text())["batch_size"] if path else default
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError("Positive integer producer batch required")
    return value


def start_forecaster(args, profile):
    import atexit
    import subprocess
    import sys

    import g1_reference_spatial.demand as demand_module

    if (
        not profile.get("exact_future_demand")
        or os.environ.get("CAMERA_FUTURE_DEMAND_FILE")
        or args.demand_lookahead_steps == 0
    ):
        return
    world = args.world_size or profile.get("world_size")
    if world is None:
        raise ValueError("Legacy feedback profile requires producer --world-size")
    future = Path(profile["root"]) / "future_demand.json"
    env = dict(
        os.environ,
        CUDA_VISIBLE_DEVICES="",
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
    )
    module_root = Path(demand_module.__file__).parents[len(demand_module.__name__.split(".")) - 1]
    env["PYTHONPATH"] = str(module_root) + os.pathsep + env.get("PYTHONPATH", "")
    cmd = [
        sys.executable,
        "-m",
        demand_module.__name__,
        "--run",
        str(args.run),
        "--manifest",
        str(args.manifest),
        "--output",
        str(future),
        "--lookahead-steps",
        str(args.demand_lookahead_steps),
        "--world-size",
        str(world),
        "--parent-pid",
        str(os.getpid()),
    ]
    with (Path(profile["root"]) / "future_demand.log").open("ab", buffering=0) as log:
        child = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)

    def stop():
        if child.poll() is None:
            child.terminate()
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()

    atexit.register(stop)
    os.environ["CAMERA_FUTURE_DEMAND_FILE"] = str(future)
    return child
