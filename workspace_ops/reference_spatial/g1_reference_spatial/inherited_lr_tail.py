"""Reuse the established resume-tail callback, anchoring to the saved LR.

Only the remaining cosine endpoint changes; model/Adam/RNG are never reset.
"""

import json
import logging
import math
import os
from pathlib import Path

from transformers import TrainerCallback


class ResumeTailLearningRateCallback(TrainerCallback):
    """Restore optimizer moments while explicitly restarting the cosine tail."""

    def __init__(self, learning_rate, expected_step, origin_step=None):
        self.learning_rate = learning_rate
        self.expected_step = expected_step
        self.origin_step = expected_step if origin_step is None else origin_step

    def on_train_begin(self, args, state, control, optimizer=None, lr_scheduler=None, **kwargs):
        if state.global_step != self.expected_step:
            raise ValueError(f"Expected resume step {self.expected_step}, got {state.global_step}")
        if optimizer is None or lr_scheduler is None:
            raise ValueError("Resume LR override requires restored optimizer and scheduler")
        minimum_lr = float(os.environ.get("GROOT_RESUME_TAIL_MIN_LR", "1e-6"))
        if (
            not 0 <= minimum_lr <= self.learning_rate
            or not self.origin_step <= self.expected_step < args.max_steps
        ):
            raise ValueError("Invalid continuation LR floor or final step")
        ratio = minimum_lr / self.learning_rate

        def tail_factor(step):
            progress = min(
                1.0, max(0.0, (step - self.origin_step) / (args.max_steps - self.origin_step))
            )
            return ratio + (1 - ratio) * 0.5 * (1 + math.cos(math.pi * progress))

        lr_scheduler.lr_lambdas = [tail_factor] * len(optimizer.param_groups)
        current_lr = self.learning_rate * tail_factor(state.global_step)
        for group in optimizer.param_groups:
            group["lr"] = current_lr
            group["initial_lr"] = self.learning_rate
        lr_scheduler.base_lrs = [self.learning_rate] * len(optimizer.param_groups)
        lr_scheduler._last_lr = [current_lr] * len(optimizer.param_groups)
        state.save_steps = args.save_steps
        logging.info(
            "Restored step %s; preserved cosine origin=%s, current LR=%s, floor=%s at step %s; save_steps=%s",
            state.global_step,
            self.origin_step,
            current_lr,
            minimum_lr,
            args.max_steps,
            state.save_steps,
        )
        return control


class InheritedLRTail(ResumeTailLearningRateCallback):
    def __init__(self, profile_path, expected_step):
        self.profile = json.loads(Path(profile_path).read_text())
        p = self.profile
        if p["final_lr"] != 0 or not p["origin_step"] <= expected_step < p["target_step"]:
            raise ValueError("Invalid inherited LR extension")
        super().__init__(p["origin_learning_rate"], expected_step, p["origin_step"])

    def on_train_begin(self, args, state, control, optimizer=None, lr_scheduler=None, **kwargs):
        if args.max_steps != self.profile["target_step"]:
            raise ValueError("LR endpoint and Trainer target differ")
        lr_scheduler = getattr(lr_scheduler, "scheduler", lr_scheduler)
        before = [float(g["lr"]) for g in optimizer.param_groups]
        factor = 0.5 * (
            1
            + math.cos(
                math.pi
                * (self.expected_step - self.origin_step)
                / (args.max_steps - self.origin_step)
            )
        )
        expected = self.learning_rate * factor
        if any(abs(v - expected) > 1e-12 for v in before):
            raise ValueError("Tail extension would jump saved LR")
        saved = os.environ.get("GROOT_RESUME_TAIL_MIN_LR")
        os.environ["GROOT_RESUME_TAIL_MIN_LR"] = "0"
        try:
            result = super().on_train_begin(
                args, state, control, optimizer=optimizer, lr_scheduler=lr_scheduler, **kwargs
            )
        finally:
            if saved is None:
                os.environ.pop("GROOT_RESUME_TAIL_MIN_LR", None)
            else:
                os.environ["GROOT_RESUME_TAIL_MIN_LR"] = saved
        after = [float(g["lr"]) for g in optimizer.param_groups]
        if before != after:
            raise ValueError("Inherited optimizer LR changed at switch")
        if state.is_world_process_zero:
            Path(args.output_dir, "LR_EXTENSION_VERIFIED.json").write_text(
                json.dumps(
                    dict(
                        passed=True,
                        origin_step=self.origin_step,
                        resume_step=self.expected_step,
                        target_step=args.max_steps,
                        source_learning_rates=before,
                        resumed_learning_rates=after,
                        final_lr=0,
                        reused_callback="ResumeTailLearningRateCallback",
                        optimizer_moments_untouched=True,
                    ),
                    indent=2,
                )
            )
        return result
