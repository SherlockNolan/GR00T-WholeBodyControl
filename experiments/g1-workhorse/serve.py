"""Native Workhorse policy over the existing GR00T msgpack transport."""

import argparse
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import numpy as np
import torch

torch.set_num_threads(2)
torch.set_num_interop_threads(2)

from determinism import seed_everything
from g1_workhorse.dataset import WorkhorseNormalizer
from g1_workhorse.policy import G1WorkhorsePolicy
from g1_workhorse.runtime import CameraHistory, WorldChunk
from g1_workhorse.transport import PolicyServer


def load_native(checkpoint):
    config = json.loads((checkpoint / "config.json").read_text())
    expected_kind = json.loads((Path(__file__).parent / "backbone.json").read_text())["backbone"]
    checkpoint_kind = config.get("backbone_kind", "gr00t")
    if checkpoint_kind != expected_kind:
        raise ValueError(
            f"Use the {checkpoint_kind} repository/environment to serve this checkpoint"
        )
    if config.get("model_type") == "g1_workhorse_native_v1":
        from g1_workhorse.native import load_checkpoint

        return load_checkpoint(checkpoint)
    if not config.get("use_g1_workhorse_head") or config.get("model_type") != "Gr00tN1d7":
        raise ValueError("Expected a Workhorse checkpoint, not a legacy previous40/RTC model")
    from gr00t.model.gr00t_n1d7.gr00t_n1d7 import Gr00tN1d7
    from gr00t.model.gr00t_n1d7.processing_gr00t_n1d7 import Gr00tN1d7Processor

    model = Gr00tN1d7.from_pretrained(
        str(checkpoint), local_files_only=True, torch_dtype=torch.float32
    )
    processor = Gr00tN1d7Processor.from_pretrained(str(checkpoint), local_files_only=True)
    model.backbone.to(dtype=torch.bfloat16)
    return model, processor


class Policy:
    def __init__(self, checkpoint):
        checkpoint = Path(os.environ.get("G1_WORKHORSE_STAGED_CHECKPOINT", checkpoint))
        normalizer = WorkhorseNormalizer(
            json.loads((checkpoint / "workhorse_normalization.json").read_text())
        )
        model, processor = load_native(checkpoint)
        model.action_head.float()
        model.to(os.environ.get("G1_WORKHORSE_DEVICE", "cuda")).requires_grad_(False).eval()
        self.policy = G1WorkhorsePolicy(
            model, processor, normalizer, checkpoint / "camera_parameters.json"
        )
        self.reset()

    def reset(self, options=None):
        seed = int((options or {}).get("evaluation_seed", getattr(self, "seed", 2026110400)))
        self.seed = seed
        seed_everything(seed, warn_only=False)
        self.count = 0
        self.policy.committed_chunk = None
        return dict(evaluation_seed=seed, workhorse=True)

    def get_action(self, observation, options=None):
        o = observation
        t0 = float(o["t0"])
        history = CameraHistory()
        for i, t in enumerate(o["times"]):
            history.append(
                t,
                o["positions"][i],
                o["quaternions"][i],
                o["controls"][i],
                o["camera_positions"][i],
                o["camera_quaternions"][i],
            )
        self.policy.history = history
        old = o.get("committed_chunk")
        self.policy.committed_chunk = WorldChunk(**old) if old is not None else None
        begin = time.perf_counter()
        chunk = self.policy.predict(
            t0=t0,
            stereo_images=o["images"],
            image_times=o["image_times"],
            language=o["language"],
            committed_until=float(o["committed_until"]),
        )
        result = {
            k: getattr(chunk, k)
            for k in ["observation_time", "times", "positions", "quaternions", "controls"]
        }
        assert chunk.positions.shape == (45, 6, 3) and chunk.controls.shape == (45, 20)
        assert all(np.isfinite(np.asarray(v)).all() for v in result.values())
        self.count += 1
        print(
            "WORKHORSE_QUERY "
            + json.dumps(
                dict(
                    index=self.count,
                    t0=t0,
                    wall_s=time.perf_counter() - begin,
                    previous_committed=old is not None,
                    state_rows=len(o["times"]),
                    image_shape=list(o["images"].shape),
                )
            ),
            flush=True,
        )
        return result, dict(
            workhorse=True, action_horizon=45, action_dim=74, wall_s=time.perf_counter() - begin
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model-path", required=True)
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--embodiment-tag")
    p.add_argument("--device")
    p.add_argument("--strict", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(2)
    server = PolicyServer(Policy(a.model_path), host=a.host, port=a.port)
    try:
        server.run()
    finally:
        server.close()
