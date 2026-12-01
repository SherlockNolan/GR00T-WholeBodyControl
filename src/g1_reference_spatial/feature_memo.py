"""Lossless frozen-GR00T feature memo for genuinely requested causal observations.

Backbone/processor signatures must match. Model-generated trajectories remain
checkpoint-bound; this cache contains NO actions or previous/anchor predictions.
"""

import hashlib
import json
import os
import struct
import time
import zlib
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch
from transformers.feature_extraction_utils import BatchFeature

from g1_reference_spatial import fast_codec


def pack_feature(record):
    array = record["backbone_features"].detach().cpu().contiguous().numpy()
    if array.dtype != np.float32:
        raise ValueError("Verified frozen features must remain FP32")
    # Byte shuffle is a reversible permutation, not a float cast or quantizer.
    raw = array.view(np.uint8).reshape(-1, 4).T.copy().tobytes()
    header = dict(
        codec="zstd1",
        shape=list(array.shape),
        length=int(record["backbone_attention_mask"].sum()),
        attention=np.packbits(record["backbone_attention_mask"].cpu().numpy()).tolist(),
        image=np.packbits(record["image_mask"].cpu().numpy()).tolist(),
        sha256=hashlib.sha256(raw).hexdigest(),
    )
    metadata = json.dumps(header, separators=(",", ":")).encode()
    return struct.pack("<I", len(metadata)) + metadata + fast_codec.compress(raw), header


def unpack_feature(value):
    size = struct.unpack("<I", value[:4])[0]
    header = json.loads(value[4 : 4 + size])
    raw = (
        fast_codec.decompress(value[4 + size :], int(np.prod(header["shape"])) * 4)
        if header.get("codec") == "zstd1"
        else zlib.decompress(value[4 + size :])
    )
    if hashlib.sha256(raw).hexdigest() != header["sha256"]:
        raise ValueError("Frozen feature checksum differs")
    array = (
        np.frombuffer(raw, np.uint8)
        .reshape(4, -1)
        .T.copy()
        .view(np.float32)
        .reshape(header["shape"])
    )
    t = array.shape[0]
    return dict(
        backbone_features=torch.from_numpy(array),
        backbone_attention_mask=torch.from_numpy(
            np.unpackbits(np.array(header["attention"], np.uint8))[:t].astype(bool)
        ),
        image_mask=torch.from_numpy(
            np.unpackbits(np.array(header["image"], np.uint8))[:t].astype(bool)
        ),
    )


def frozen_signature(model, processor, namespace):
    digest = hashlib.sha256(namespace.encode())
    # Include every real frozen parameter/buffer; the changing action head is excluded.
    for name, value in model.backbone.state_dict().items():
        tensor = value.detach().cpu().contiguous()
        digest.update(f"{name}:{tensor.dtype}:{tuple(tensor.shape)}".encode())
        digest.update(memoryview(tensor.view(torch.uint8).numpy()).cast("B"))
    digest.update(
        json.dumps(model.backbone.model.config.to_dict(), sort_keys=True, default=str).encode()
    )
    actual = processor
    while hasattr(actual, "processor"):
        actual = actual.processor
    tokenizer = actual.tokenizer
    digest.update(tokenizer.backend_tokenizer.to_str().encode())
    digest.update(
        json.dumps(actual.image_processor.to_dict(), sort_keys=True, default=str).encode()
    )
    digest.update(str(getattr(actual, "chat_template", "")).encode())
    return digest.hexdigest()


class FrozenFeatureMemo:
    def __init__(self, root, namespace, *, disk_gib=1024, ram_gib=16, workers=4):
        self.root = Path(root)
        self.namespace = namespace
        self.disk_limit = int(disk_gib * 2**30)
        self.ram_limit = int(ram_gib * 2**30)
        self.root.mkdir(parents=True, exist_ok=True)
        self.signature = None
        self.records = {}
        self.lengths = {}
        self.ram = OrderedDict()
        self.disk_bytes = 0
        self.ram_bytes = 0
        self.pool = ThreadPoolExecutor(max_workers=workers)
        self.hits = 0
        self.misses = 0
        self.read_seconds = 0.0
        self.write_seconds = 0.0

    def begin(self, model, processor):
        signature = frozen_signature(model, processor, self.namespace)
        if signature == self.signature:
            return
        if hasattr(self, "journal"):
            self.journal.close()
        self.signature = signature
        self.path = self.root / signature
        self.path.mkdir(exist_ok=True)
        self.records.clear()
        self.lengths.clear()
        self.ram.clear()
        self.disk_bytes = self.ram_bytes = 0
        journal = self.path / "index.jsonl"
        if journal.exists():
            for line in journal.read_text().splitlines():
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                key = (r["index"], r["t"])
                self.records[key] = r
                self.lengths[r["index"]] = r["length"]
            self.disk_bytes = sum(r["bytes"] for r in self.records.values())
        self.journal = journal.open("a", buffering=65536)

    def candidate_t(self, indices):
        # Unknown queries are collated normally; known lengths bound the final padding.
        lengths = [self.lengths[i] for i in indices if i in self.lengths]
        return max(lengths, default=0)

    def contains(self, index, t):
        return (index, t) in self.records

    def _hot(self, key, value):
        if key in self.ram:
            self.ram.move_to_end(key)
            return
        if len(value) > self.ram_limit:
            return
        while self.ram and self.ram_bytes + len(value) > self.ram_limit:
            _, old = self.ram.popitem(last=False)
            self.ram_bytes -= len(old)
        self.ram[key] = value
        self.ram_bytes += len(value)

    def _read(self, key):
        if key in self.ram:
            value = self.ram[key]
            self.ram.move_to_end(key)
        else:
            value = (self.path / self.records[key]["file"]).read_bytes()
            self._hot(key, value)
        return unpack_feature(value)

    def get_many(self, keys):
        # RAM LRU is accessed only in this caller thread; decompression runs in a bounded pool.
        start = time.monotonic()
        values = [None] * len(keys)
        cold = []
        for position, key in enumerate(keys):
            if key in self.ram:
                values[position] = self.ram[key]
                self.ram.move_to_end(key)
            else:
                cold.append((position, key))

        def read(job):
            position, key = job
            with (self.path / self.records[key]["file"]).open("rb") as source:
                value = source.read()
                if hasattr(os, "posix_fadvise"):
                    os.posix_fadvise(source.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
            return position, key, value

        for position, key, value in self.pool.map(read, cold):
            values[position] = value
            self._hot(key, value)
        result = list(self.pool.map(unpack_feature, values))
        self.read_seconds += time.monotonic() - start
        self.hits += len(keys)
        return result

    def put_many(self, indices, backbone):
        start = time.monotonic()
        cpu = {k: v.detach().cpu() for k, v in backbone.items()}
        t = cpu["backbone_features"].shape[1]
        jobs = []
        for row, index in enumerate(indices):
            self.lengths[index] = int(cpu["backbone_attention_mask"][row].sum())
            if (index, t) not in self.records:
                jobs.append((index, {k: v[row] for k, v in cpu.items()}))
        stat = os.statvfs(self.path)
        if stat.f_bavail * stat.f_frsize < 100 * 2**30:
            return
        worst = t * cpu["backbone_features"].shape[2] * 4 + 65536
        jobs = jobs[: max(0, (self.disk_limit - self.disk_bytes) // worst)]

        def write(job):
            index, record = job
            value, header = pack_feature(record)
            name = f"{index:09d}_{t:04d}.frozen"
            dest = self.path / name
            temp = dest.with_suffix(".pending")
            temp.write_bytes(value)
            temp.replace(dest)
            return index, value, header, name

        for index, value, header, name in self.pool.map(write, jobs):
            r = dict(index=index, t=t, length=header["length"], bytes=len(value), file=name)
            self.records[index, t] = r
            self.disk_bytes += len(value)
            self.journal.write(json.dumps(r, separators=(",", ":")) + "\n")
            self._hot((index, t), value)
        self.journal.flush()
        self.misses += len(indices)
        self.write_seconds += time.monotonic() - start

    def report(self):
        return dict(
            feature_hits=self.hits,
            feature_misses=self.misses,
            feature_entries=len(self.records),
            feature_disk_gib=self.disk_bytes / 2**30,
            feature_ram_gib=self.ram_bytes / 2**30,
            feature_read_s=self.read_seconds,
            feature_write_s=self.write_seconds,
        )


def geometry_features(data, index):
    assert data.augmenter is None
    ep, _ = data.index[index]
    sample = data.geometry(index)
    item = dict(
        state=data.normalize_sample_state(sample),
        state_valid=sample["state_valid"],
        action=data.normalizer.normalize("action", sample["action"]),
        action_mask=np.ones((data.contract.horizon, data.contract.action_dim), np.float32),
        embodiment_id=np.int64(data.rows[ep].get("embodiment_id", 31)),
    )
    return data.condition_features(item, sample, index)


def prepare_features(data, indices, memo):
    expected = memo.candidate_t(indices)
    hits = [memo.contains(i, expected) for i in indices]

    def build(job):
        index, hit = job
        return geometry_features(data, index) if hit else data[index]

    if hasattr(data, "_prefetch"):
        # Reuse the proven observation-prefetch queue for visual misses. A hit
        # needs geometry only and must not decode the same images in parallel.
        missing = [i for i, hit in zip(indices, hits) if not hit]
        pixels = iter(data._prefetch.take_many(missing))
        geometry = iter(
            data._producer_executor.map(
                lambda i: geometry_features(data, i), [i for i, hit in zip(indices, hits) if hit]
            )
        )
        items = [next(geometry) if hit else next(pixels) for hit in hits]
    else:
        items = list(data._producer_executor.map(build, zip(indices, hits)))
    return items, hits


def predict(model, data, indices, features, hits, memo):
    inputs = model.collator(features)["inputs"]
    miss = [n for n, hit in enumerate(hits) if not hit]
    t = max(
        [memo.lengths[i] for i, hit in zip(indices, hits) if hit]
        + ([int(inputs["attention_mask"].sum(-1).max())] if miss else [])
    )
    # A newly seen prompt may increase the native batch width. Re-read those rows;
    # never re-pad a cached hidden state (the native head attends its padding).
    invalid = [n for n, hit in enumerate(hits) if hit and not memo.contains(indices[n], t)]
    if invalid:
        for n, item in zip(
            invalid, data._producer_executor.map(data.__getitem__, [indices[n] for n in invalid])
        ):
            for k in [
                "action",
                "action_mask",
                "camera_previous_reference",
                "camera_previous_source",
                "camera_feedback_requested",
                "camera_feedback_query_index",
                "camera_feedback_gt_valid",
            ]:
                item.pop(k, None)
            # Reload only visual/token fields. This reference profile has
            # already transported the observed state into a MODEL XY/yaw
            # anchor; a padding miss must not restore the GT-anchored state.
            for key in (
                "state",
                "state_valid",
                "camera_anchor_position",
                "camera_anchor_quaternion",
                "camera_previous",
                "camera_previous_valid",
            ):
                if key in features[n]:
                    item[key] = features[n][key]
            features[n] = item
            hits[n] = False
        inputs = model.collator(features)["inputs"]
        miss = [n for n, hit in enumerate(hits) if not hit]
    if miss:
        width = inputs["input_ids"].shape[1]
        if width < t:
            pad = model.collator.processor.tokenizer.pad_token_id
            inputs["input_ids"] = torch.nn.functional.pad(
                inputs["input_ids"], (t - width, 0), value=pad
            )
            inputs["attention_mask"] = torch.nn.functional.pad(
                inputs["attention_mask"], (t - width, 0), value=0
            )
        elif width > t:
            raise ValueError("Unverified processor padding convention")
    backbone_inputs, action_inputs = model.prepare_input(inputs)
    cached_rows = memo.get_many([(indices[n], t) for n, hit in enumerate(hits) if hit])
    vision = getattr(model, "_vision_memo", None)
    if miss and vision is not None:
        # Cached rows have no pixels in this mixed collator batch. Preserve the
        # proven per-image reuse for exactly the remaining native VLM rows.
        with vision.observations(data, [indices[n] for n in miss]):
            fresh = model.backbone(backbone_inputs)
    else:
        fresh = model.backbone(backbone_inputs) if miss else None
    if fresh is not None and os.environ.get("CAMERA_FROZEN_FEATURE_READ_ONLY", "0") != "1":
        memo.put_many([indices[n] for n in miss], fresh)
    if not cached_rows:
        return model.action_head.get_action(fresh, action_inputs).action_pred
    cached_iter = iter(cached_rows)
    fresh_index = 0
    rows = []
    for hit in hits:
        if hit:
            rows.append({k: v.to(model.device) for k, v in next(cached_iter).items()})
        else:
            rows.append({k: v[fresh_index] for k, v in fresh.items()})
            fresh_index += 1
    backbone = BatchFeature(data={k: torch.stack([r[k] for r in rows]) for k in rows[0]})
    return model.action_head.get_action(backbone, action_inputs).action_pred
