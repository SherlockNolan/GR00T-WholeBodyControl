"""Run native integer multimodal RoPE metadata on CPU, avoiding per-image CUDA sync.

Only exact token/mask/grid metadata is memoized. Values remain native integer
positions; image pixels, temporal embeddings, state and actions are untouched.
"""

from collections import OrderedDict
import hashlib
import json
from pathlib import Path
import time

import torch


class RopeIndexCPU:
    def __init__(self, module, proof_path, max_entries=256):
        self.module = module
        self.original = module.get_rope_index
        self.cache = OrderedDict()
        self.max_entries = max_entries
        self.verified = False
        self.proof_path = Path(proof_path)
        self.hits = self.misses = 0
        module.get_rope_index = self.forward

    def forward(
        self, input_ids=None, image_grid_thw=None, video_grid_thw=None, attention_mask=None
    ):
        if input_ids is None:
            return self.original(input_ids, image_grid_thw, video_grid_thw, attention_mask)
        ids = input_ids.detach().cpu()
        mask = attention_mask.detach().cpu() if attention_mask is not None else None
        grid = image_grid_thw.detach().cpu() if image_grid_thw is not None else None
        video = video_grid_thw.detach().cpu() if video_grid_thw is not None else None
        if grid is None or video is not None or len(grid) != len(ids) * 6:
            result = self.original(ids, grid, video, mask)
        else:
            positions = []
            deltas = []
            for i in range(len(ids)):
                row = ids[i : i + 1]
                rg = grid[i * 6 : i * 6 + 6]
                rm = mask[i : i + 1] if mask is not None else None
                digest = hashlib.sha256(
                    row.numpy().tobytes()
                    + rg.numpy().tobytes()
                    + (rm.numpy().tobytes() if rm is not None else b"")
                ).digest()
                key = (tuple(row.shape), str(row.dtype), digest)
                if key in self.cache:
                    p, d = self.cache[key]
                    self.cache.move_to_end(key)
                    self.hits += 1
                else:
                    p, d = self.original(row, rg, None, rm)
                    self.cache[key] = (p, d)
                    self.misses += 1
                    while len(self.cache) > self.max_entries:
                        self.cache.popitem(last=False)
                positions.append(p)
                deltas.append(d)
            result = torch.cat(positions, dim=1), torch.cat(deltas, dim=0)
        result = tuple(v.to(input_ids.device) for v in result)
        if not self.verified:
            reference = self.original(input_ids, image_grid_thw, video_grid_thw, attention_mask)
            equal = [torch.equal(a, b) for a, b in zip(result, reference)]
            report = dict(
                at=time.time(),
                passed=all(equal),
                bitwise_equal=equal,
                batch=len(ids),
                native_integer_rope=True,
            )
            self.proof_path.write_text(json.dumps(report, indent=2))
            if not all(equal):
                raise ValueError("CPU multimodal RoPE metadata differs from native")
            self.verified = True
        return result

    def report(self):
        return dict(
            hits=self.hits,
            misses=self.misses,
            entries=len(self.cache),
            native_bitwise_verified=self.verified,
        )

    def close(self):
        del self.module.get_rope_index
        self.cache.clear()
