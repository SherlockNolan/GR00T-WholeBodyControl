#!/usr/bin/env python3
"""Camera Spatial over the existing GR00T msgpack transport; native world output."""

import argparse
import os

os.environ.setdefault("GROOT_VLM_FEATURES_ONLY", "1")
import json
import time
from pathlib import Path

import numpy as np
import torch

from g1_camera_spatial.dataset import CameraSpatialNormalizer
from g1_camera_spatial.determinism import seed_everything
from g1_camera_spatial.geometry import CONTRACT
from g1_camera_spatial.policy import (
    G1CameraSpatialPolicy,
    SpatialCameraHistory,
    SpatialWorldChunk,
)
from g1_camera_spatial.transport import PolicyServer


class Policy:
    def __init__(self, checkpoint):
        checkpoint = Path(checkpoint)
        normalizer = CameraSpatialNormalizer(
            json.loads((checkpoint / "camera_spatial_normalization.json").read_text())
        )
        from g1_camera_spatial.native import load_model

        model, processor = load_model(checkpoint)
        model.action_head.float()
        model.cuda().requires_grad_(False).eval()
        self.policy = G1CameraSpatialPolicy(
            model, processor, normalizer, checkpoint / "camera_parameters.json"
        )
        self.reset()

    def reset(self, options=None):
        seed = int(
            (options or {}).get("evaluation_seed", getattr(self, "evaluation_seed", 2026110500))
        )
        self.evaluation_seed = seed
        seed_everything(seed)
        self.policy.history = SpatialCameraHistory()
        self.policy.committed_chunk = None
        return dict(evaluation_seed=seed, planner_contract=CONTRACT.version)

    def get_action(self, observation, options=None):
        o = observation
        history = SpatialCameraHistory()
        if np.shape(o.get("body_joints")) != (len(o["times"]), 23):
            raise ValueError(
                "Require genuinely measured BODY_JOINT_NAMES23 at every history timestamp"
            )
        for i, t in enumerate(o["times"]):
            history.append(
                t,
                o["positions"][i],
                o["quaternions"][i],
                o["controls"][i],
                o["camera_positions"][i],
                o["camera_quaternions"][i],
                o["body_joints"][i],
            )
        self.policy.history = history
        previous = o.get("committed_chunk")
        self.policy.committed_chunk = (
            SpatialWorldChunk(**previous) if previous is not None else None
        )
        start = time.perf_counter()
        chunk = self.policy.predict(
            t0=float(o["t0"]),
            stereo_images=o["images"],
            image_times=o["image_times"],
            language=o["language"],
        )
        result = {
            k: getattr(chunk, k)
            for k in ["observation_time", "times", "positions", "quaternions", "controls"]
        }
        if not all(np.isfinite(np.asarray(v)).all() for v in result.values()):
            raise ValueError("Non-finite world reference")
        info = dict(
            planner_contract=CONTRACT.version,
            action_shape=[45, 62],
            replan_period=0.3,
            wall_s=time.perf_counter() - start,
            evaluation_seed=self.evaluation_seed,
        )
        print("CAMERA_SPATIAL_QUERY " + json.dumps(dict(t0=o["t0"], **info)), flush=True)
        return result, info


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-path", type=Path, required=True)
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, required=True)
    args = p.parse_args()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(2)
    server = PolicyServer(Policy(args.model_path), host=args.host, port=args.port)
    try:
        server.run()
    finally:
        server.close()


if __name__ == "__main__":
    main()
