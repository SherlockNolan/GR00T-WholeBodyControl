"""Bounded same-model reuse of immutable, per-image native Qwen vision outputs.

Only the frozen image encoder is memoized. Full native language+action inference
still runs for every causal query, with its current model-generated previous.
No temporal embedding, anchor, state, text feature or action is reused.
"""

from collections import OrderedDict
from contextlib import contextmanager

import numpy as np
import torch


class VisionMemo:
    def __init__(self, module, *, max_bytes=3 * 2**30):
        self.module = module
        self.original = module.get_image_features
        self.cache = OrderedDict()
        self.max_bytes = max_bytes
        self.bytes = 0
        self.keys = None
        self.hits = self.misses = 0
        module.get_image_features = self.forward

    @contextmanager
    def observations(self, data, indices):
        from gr00t.data.state_action.g1_workhorse import image_indices

        assert data.augmenter is None, "Augmented images cannot use source-frame memo"
        keys = []
        for index in indices:
            ep, t0 = data.index[index]
            row = data.rows[ep]
            selected = []
            for eye in ("left", "right"):
                spec = row["images"][eye]
                ids, _ = image_indices(
                    np.asarray(spec["timestamps"], np.float64),
                    t0,
                    frames=data.contract.image_frames,
                    period=data.contract.image_period,
                )
                selected.append([(str(data.root / spec["path"]), int(i)) for i in ids])
            # Same temporal-first, physical L/R order as format_vlm_history.
            keys.extend(k for pair in zip(*selected) for k in pair)
        assert self.keys is None
        self.keys = keys
        try:
            yield
        finally:
            self.keys = None

    def forward(self, pixel_values, image_grid_thw=None):
        if self.keys is None:
            return self.original(pixel_values, image_grid_thw=image_grid_thw)
        grid = image_grid_thw.detach().cpu().tolist()
        assert len(grid) == len(self.keys)
        sizes = [int(np.prod(g)) for g in grid]
        assert sum(sizes) == len(pixel_values)
        keys = [
            (source, frame, tuple(g), str(pixel_values.dtype))
            for (source, frame), g in zip(self.keys, grid)
        ]
        missing = []
        seen = set()
        for i, key in enumerate(keys):
            if key not in self.cache and key not in seen:
                missing.append(i)
                seen.add(key)
        fresh = {}
        if missing:
            chunks = torch.split(pixel_values, sizes)
            select = torch.tensor(missing, device=image_grid_thw.device)
            embeds, deep = self.original(
                torch.cat([chunks[i] for i in missing]),
                image_grid_thw=image_grid_thw.index_select(0, select),
            )
            counts = [len(v) for v in embeds]
            split_deep = [torch.split(v, counts) for v in deep]
            for j, i in enumerate(missing):
                record = (embeds[j].clone(), tuple(v[j].clone() for v in split_deep))
                fresh[keys[i]] = record
            self.misses += len(missing)
        # Keep local references until this native call finishes even if LRU evicts.
        rows = []
        for key in keys:
            if key in fresh:
                record = fresh[key]
            else:
                record = self.cache[key]
                self.cache.move_to_end(key)
                self.hits += 1
            rows.append(record)
        for key, record in fresh.items():
            size = sum(v.numel() * v.element_size() for v in (record[0], *record[1]))
            while self.cache and self.bytes + size > self.max_bytes:
                _, old = self.cache.popitem(last=False)
                self.bytes -= sum(v.numel() * v.element_size() for v in (old[0], *old[1]))
            if size <= self.max_bytes:
                self.cache[key] = record
                self.bytes += size
        return tuple(row[0] for row in rows), [
            torch.cat([row[1][i] for row in rows]) for i in range(len(rows[0][1]))
        ]

    def close(self):
        del self.module.get_image_features
        self.cache.clear()
        self.bytes = 0

    def report(self):
        return dict(hits=self.hits, misses=self.misses, bytes=self.bytes, entries=len(self.cache))
