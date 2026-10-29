"""Query identities, immutable distributed schedule snapshots and feedback caches."""

import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
import warnings

import numpy as np


def dataset_fingerprint(path):
    path = Path(path)
    digest = hashlib.sha256()
    for name in ("episodes.jsonl", "info.json", "modality.json"):
        digest.update((path / "meta" / name).read_bytes())
    return digest.hexdigest()


def query_id(fingerprint, episode, step):
    return int.from_bytes(
        hashlib.blake2b(
            f"{fingerprint}:{int(episode)}:{int(step)}".encode(), digest_size=8
        ).digest(),
        "big",
    ) & ((1 << 63) - 1)


def atomic_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".tmp.")
    try:
        with os.fdopen(fd, "w") as stream:
            json.dump(payload, stream)
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def schedule_weights(state_path, seed, epoch, catalog_digest):
    """First worker atomically publishes a revision; all ranks reuse that revision.

    No collectives run inside dataloader workers. Include the dataset catalog in
    the path so a changed training view cannot silently inherit an old schedule.
    """
    state_path = Path(state_path)
    path = state_path.parent / (state_path.name + f".schedule-{catalog_digest}-{seed}-{epoch}.json")
    if not path.exists():
        payload = json.loads(state_path.read_text()) if state_path.exists() else {"weights": {}}
        if payload.get("weights") and payload.get("granularity") != "query":
            raise ValueError(
                "Query sampling cannot load legacy progress-group weights; use a new importance state path"
            )
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".tmp.")
        try:
            with os.fdopen(fd, "w") as stream:
                json.dump(payload, stream)
            try:
                os.link(temporary, path)
            except FileExistsError:
                pass
        finally:
            os.unlink(temporary)
    payload = json.loads(path.read_text())
    weights = {int(k): float(v) for k, v in payload["weights"].items()}
    if any(not np.isfinite(v) or v <= 0 for v in weights.values()):
        raise ValueError("Invalid query importance weights")
    return weights


class PredictedPreviousCache:
    """Select one committed cache generation per shard; never mix pair branches."""

    def __init__(self, root, fingerprint):
        self.root, self.fingerprint = Path(root), fingerprint
        self.generation = None
        self.available_episodes = set()
        self.episodes = {}
        self.episode_generations = {}
        self.refresh()

    def refresh(self, preserve=False):
        # NAS clients can transiently miss an atomically replaced manifest.
        # Keep the last validated snapshot; never treat malformed data as absent.
        for attempt in range(6):
            try:
                manifest = json.loads((self.root / "manifest.json").read_text())
                break
            except FileNotFoundError:
                if attempt == 5:
                    if self.generation is None:
                        raise
                    warnings.warn(
                        "Cache manifest temporarily unavailable; retaining validated snapshot"
                    )
                    return
                time.sleep(min(0.25 * 2**attempt, 2.0))
        if (
            manifest["schema"] not in ("g1_predicted_previous_v1", "g1_predicted_previous_v2")
            or self.fingerprint not in manifest["datasets"]
        ):
            raise ValueError("Feedback cache schema/dataset mismatch")
        if not manifest.get("complete") or not manifest.get("checkpoint"):
            raise ValueError("Feedback cache generation is incomplete")
        from gr00t.data.self_forcing_anchor import check_manifest

        check_manifest(manifest)
        old_generations = dict(self.episode_generations)
        self.available_episodes = set(manifest["datasets"][self.fingerprint]["episodes"])
        entries = manifest["datasets"][self.fingerprint].get("entries", {})
        if manifest["schema"] == "g1_predicted_previous_v2":
            if set(map(int, entries)) != self.available_episodes:
                raise ValueError("Rolling cache entries disagree with committed episode list")
            self.episode_generations = {int(k): v["generation"] for k, v in entries.items()}
            for value in self.episode_generations.values():
                if (
                    not isinstance(value, str)
                    or not value
                    or Path(value).name != value
                    or value in (".", "..")
                ):
                    raise ValueError("Invalid rolling cache generation")
        else:
            self.episode_generations = {}
        generation = self.root / manifest["generation"]
        if generation != self.generation:
            self.generation = generation
        self.latest_step = int(
            manifest.get("feedback_policy", {}).get(
                "latest_checkpoint_step", manifest["checkpoint"].get("step", 0)
            )
        )
        self.episode_steps = {int(k): int(v["checkpoint_step"]) for k, v in entries.items()}
        self.episode_limits = {
            int(k): int(v.get("through_query", 10**12)) for k, v in entries.items()
        }
        if preserve:
            self.episodes = {
                ep: data
                for ep, data in self.episodes.items()
                if old_generations.get(ep) == self.episode_generations.get(ep)
                and ep in self.available_episodes
            }
        else:
            self.episodes.clear()

    def episode(self, episode, length):
        if episode not in self.episodes:
            generation = (
                self.root / self.episode_generations[episode]
                if episode in self.episode_generations
                else self.generation
            )
            path = generation / self.fingerprint / f"episode_{episode:06d}.npz"
            for attempt in range(6):
                try:
                    with np.load(path, allow_pickle=False) as z:
                        data = {k: z[k].copy() for k in z.files}
                    break
                except FileNotFoundError:
                    if attempt == 5:
                        raise
                    time.sleep(min(0.25 * 2**attempt, 2.0))
            if (
                data["fingerprint"].item() != self.fingerprint
                or data["previous"].shape != (length, 40, 62)
                or data["mask"].shape != (length, 40)
                or data["available"].shape != (length, 1)
            ):
                raise ValueError(f"Invalid predicted previous shape/identity: {path}")
            if any(not np.isfinite(data[k]).all() for k in ("previous", "mask", "available")):
                raise ValueError(f"Non-finite predicted previous: {path}")
            if (
                not np.isin(data["mask"], [0, 1]).all()
                or not np.isin(data["available"], [0, 1]).all()
            ):
                raise ValueError(f"Invalid predicted previous mask: {path}")
            if np.any(data["mask"] * (1 - data["available"])):
                raise ValueError(f"Unavailable predicted previous has valid rows: {path}")
            from gr00t.data.self_forcing_anchor import validate_episode

            validate_episode(data, length)
            self.episodes[episode] = data
        return self.episodes[episode]

    def apply(self, step_data, episode, step, length):
        data = self.episode(episode, length)
        for key, value in [
            ("g1_spatial_previous_chunk_aligned_action", "previous"),
            ("g1_spatial_previous_chunk_valid_mask", "mask"),
            ("g1_spatial_previous_chunk_available", "available"),
        ]:
            if key not in step_data.metadata:
                raise ValueError("Feedback requires absolute previous40 metadata")
            # Preserve the raw metadata ABI, especially scalar availability.
            # Cache storage uses [N,1], while teacher episodes may use [N].
            original = np.asarray(step_data.metadata[key])
            prediction = data[value][step]
            if original.size != prediction.size:
                raise ValueError(f"Predicted previous metadata size mismatch: {key}")
            step_data.metadata[key] = prediction.reshape(original.shape).copy()
        step_data.metadata["g1_spatial_predicted_previous"] = np.asarray(1, dtype=np.int64)
