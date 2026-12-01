"""Use GR00T's saved processor and native policy without an alternate decoder."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


class Policy:
    def __init__(self, metadata, args):
        from gr00t.policy.gr00t_policy import Gr00tPolicy

        self.policy = Gr00tPolicy(
            "new_embodiment", metadata["checkpoint"], device=args.device, strict=True
        )
        steps = self.policy.model.action_head.config.num_inference_timesteps
        if steps != 4:
            raise ValueError(f"Expected checkpoint-native four-step sampler, got {steps}")

    def reset(self, seed):
        self.policy.reset({"evaluation_seed": seed})

    def infer(self, wire, sample):
        action, _ = self.policy.get_action(wire)
        return np.concatenate(
            [
                np.asarray(action[k]).reshape(60, width)
                for k, width in [
                    ("future_heading_xy_world_z_key_pos", 18),
                    ("future_heading_key_rot", 24),
                    ("extra_control_target", 20),
                ]
            ],
            axis=-1,
        )
