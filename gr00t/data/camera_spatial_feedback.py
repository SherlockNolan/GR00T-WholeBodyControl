"""Demand-only, checkpoint-bound camera previous30 in WORLD coordinates.

Never reinterpret old previous40/RTC entries as this ABI, or hide cache misses
as model injection. The dataset reports fallback as GT, not as model feedback.
"""

import errno
import hashlib
import json
import os
from pathlib import Path
import time
import uuid

import numpy as np

from gr00t.data.state_action.g1_camera_spatial import CONTRACT, pack_camera_action


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".{os.getpid()}.{uuid.uuid4().hex}.pending")
    temp.write_text(json.dumps(value))
    temp.replace(path)


class FeedbackClockUnavailable(RuntimeError):
    """No trustworthy progress snapshot: decline feedback, never guess its age."""


def read_json_retry(path):
    for attempt in range(6):
        try:
            return json.loads(Path(path).read_text())
        except (OSError, json.JSONDecodeError) as error:
            if isinstance(error, OSError) and error.errno not in (
                errno.ENOENT,
                errno.ESTALE,
                errno.EAGAIN,
            ):
                raise
            if attempt == 5:
                raise FeedbackClockUnavailable(str(path)) from error
            time.sleep(0.005 * (attempt + 1))


def exact_future_requests(store, current_step):
    """Union live sampler slots; deadlines belong to real optimizer steps."""
    requests = {}
    for path in (store.root / "demand_slots").glob("rank*.json"):
        try:
            slot = read_json_retry(path)
        except FeedbackClockUnavailable:
            continue
        if slot["namespace"] != store.namespace:
            raise ValueError("Foreign exact-demand namespace")
        if current_step > int(slot["through_step"]) + 4:
            continue
        for request in slot["requests"]:
            if request["needed_step"] < current_step - 4:
                continue
            key = store.key(request["episode"], request["t0"])
            if key not in requests or request["needed_step"] < requests[key]["needed_step"]:
                requests[key] = dict(request, namespace=store.namespace)
    return sorted(requests.values(), key=lambda x: x["needed_step"])


def prune_bounded_entries(store, *, keep_keys, max_entries):
    """Bound disk too, preserving demanded entries and recently written overlaps."""
    entries = []
    for path in (store.root / "entries").glob("*.npz"):
        try:
            entries.append((path.stat().st_mtime, path))
        except FileNotFoundError:
            pass
    excess = len(entries) - max_entries
    deleted = 0
    for _, path in sorted(entries):
        if deleted >= excess:
            break
        if path.stem not in keep_keys:
            path.unlink(missing_ok=True)
            deleted += 1
    return deleted


class CameraPreviousStore:
    def __init__(
        self,
        root,
        *,
        namespace,
        max_age=6500,
        control_root=None,
        start_step=0,
        readiness_gate=None,
        query_pool=False,
    ):
        self.root, self.namespace, self.max_age = Path(root), namespace, max_age
        self.control_root = Path(control_root) if control_root else self.root
        self.control_root.mkdir(parents=True, exist_ok=True)
        self.start_step = int(start_step)
        self.readiness_gate = Path(readiness_gate) if readiness_gate else None
        self.query_pool = bool(query_pool)
        self.exact_demand = False
        self._pool_checked_at = 0.0
        self._pool = None
        self.root.mkdir(parents=True, exist_ok=True)
        path = self.root / "CONTRACT.json"
        contract = dict(schema=CONTRACT.version, namespace=namespace)
        if path.exists() and json.loads(path.read_text()) != contract:
            raise ValueError("Foreign feedback namespace/contract")
        if not path.exists():
            save_json(path, contract)
        import fcntl

        with (self.control_root / "clock_init.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not self.step_path.exists():
                save_json(self.step_path, dict(step=0))

    @property
    def step_path(self):
        return self.control_root / "training_step.json"

    def write_training_step(self, step):
        save_json(self.step_path, dict(step=int(step)))
        if self.control_root != self.root and int(step) % 100 == 0:
            save_json(self.root / "training_step.json", dict(step=int(step)))

    def key(self, episode, t0):
        return hashlib.sha256(f"{self.namespace}:{episode}:{t0:.7f}".encode()).hexdigest()

    def training_step(self):
        return int(read_json_retry(self.step_path)["step"])

    def request(self, episode, t0, *, step=None):
        if self.query_pool or self.exact_demand:
            return  # The producer's bounded future-query plan is the demand.
        path = self.root / "requests" / (self.key(episode, t0) + ".json")
        try:
            needed = time.time() - path.stat().st_mtime > 30
        except FileNotFoundError:
            needed = True
        if needed:
            save_json(
                path,
                dict(
                    namespace=self.namespace,
                    episode=episode,
                    t0=t0,
                    training_step=self.training_step() if step is None else step,
                ),
            )

    def injection_enabled(self, step):
        if step < self.start_step:
            return False
        if self.readiness_gate is None:
            return True
        gate = read_json_retry(self.readiness_gate)
        return bool(gate.get("passed") and gate.get("namespace") == self.namespace)

    def planned_query(self, rng, query_count):
        """Only the model branch samples the producer's bounded ready query plan.

        The remaining90% keeps the original dataset sampler. A whole query is
        selected before reading RGB/state/GT, never an unrelated previous token.
        """
        if not self.query_pool:
            return None
        try:
            step = self.training_step()
            if not self.injection_enabled(step):
                return None
            now = time.monotonic()
            if now - self._pool_checked_at >= 5 or self._pool is None:
                self._pool = read_json_retry(self.root / "READY_QUERY_POOL.json")
                self._pool_checked_at = now
            pool = self._pool
            if (
                pool["namespace"] != self.namespace
                or not 0 <= step - int(pool["checkpoint_step"]) <= self.max_age
            ):
                return None
            indices = pool["indices"]
            if not indices:
                return None
            index = int(indices[int(rng.integers(len(indices)))])
            if not 0 <= index < query_count:
                raise ValueError("Foreign query index in feedback pool")
            return index
        except FeedbackClockUnavailable:
            return None

    def get(self, episode, t0, observation, *, training_step=None):
        try:
            step = self.training_step() if training_step is None else int(training_step)
            self.request(episode, t0, step=step)
            if not self.injection_enabled(step):
                return None
        except FeedbackClockUnavailable:
            return None
        except OSError as error:
            if error.errno in (errno.ENOENT, errno.ESTALE, errno.EAGAIN):
                return None
            raise
        path = self.root / "entries" / (self.key(episode, t0) + ".npz")
        try:
            z = np.load(path, allow_pickle=False)
        except OSError as error:
            if error.errno in (errno.ENOENT, errno.ESTALE, errno.EAGAIN):
                return None
            raise
        with z:
            age = step - int(z["checkpoint_step"])
            if str(z["namespace"].item()) != self.namespace or not 0 <= age <= self.max_age:
                return None
            if abs(float(z["t0"]) - t0) > 1e-7 or int(z["episode"]) != episode:
                raise ValueError("Feedback query identity mismatch")
            p, q, u, valid = (z[k] for k in ("positions", "quaternions", "controls", "valid"))
            if (
                p.shape != (30, 6, 3)
                or q.shape != (30, 6, 4)
                or u.shape != (30, 20)
                or valid.shape != (30,)
            ):
                raise ValueError("Corrupt feedback shape")
            a = pack_camera_action(
                p, q, u, observation["anchor_position"], observation["anchor_quaternion"]
            )
            if not np.isfinite(a).all():
                raise ValueError("Non-finite feedback")
            return a, valid.astype(bool)

    def commit(self, episode, t0, chunk, *, checkpoint_step):
        if chunk.observation_time >= t0 - 1e-7:
            raise ValueError("Feedback is not causal")
        p, q, u, valid = chunk.sample(t0 + np.arange(30) * 0.02)
        if not valid.all() or not all(np.isfinite(x).all() for x in (p, q, u)):
            raise ValueError("Cannot publish incomplete/non-finite predicted overlap")
        path = self.root / "entries" / (self.key(episode, t0) + ".npz")
        path.parent.mkdir(parents=True, exist_ok=True)
        import os

        temp = path.with_name(path.stem + f".{os.getpid()}.pending.npz")
        np.savez_compressed(
            temp,
            namespace=np.asarray(self.namespace),
            episode=episode,
            t0=t0,
            checkpoint_step=checkpoint_step,
            positions=p,
            quaternions=q,
            controls=u,
            valid=valid,
        )
        temp.replace(path)
