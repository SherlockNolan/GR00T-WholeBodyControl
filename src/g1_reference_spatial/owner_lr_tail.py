"""Record the owner-authorized LR restart using the established tail callback."""

import json
from pathlib import Path

from .inherited_lr_tail import ResumeTailLearningRateCallback


class OwnerLRTail(ResumeTailLearningRateCallback):
    def __init__(self, path, expected_step):
        self.profile = json.loads(Path(path).read_text())
        p = self.profile
        if not (
            p["origin_step"] == expected_step == 45000
            and p["target_step"] == 70000
            and p["origin_learning_rate"] == 1e-5
            and p["final_lr"] == 0
            and p["approved_lr_restart"]
        ):
            raise ValueError("Owner45k-to70k LR restart contract differs")
        super().__init__(p["origin_learning_rate"], expected_step, p["origin_step"])

    def on_train_begin(self, args, state, control, optimizer=None, lr_scheduler=None, **kwargs):
        if args.max_steps != self.profile["target_step"]:
            raise ValueError("Owner LR tail and training endpoint differ")
        scheduler = getattr(lr_scheduler, "scheduler", lr_scheduler)
        before = [float(g["lr"]) for g in optimizer.param_groups]
        steps_before = [int(v["step"].item()) for v in optimizer.state.values() if "step" in v]
        if (
            not steps_before
            or min(steps_before) != self.expected_step
            or max(steps_before) != self.expected_step
        ):
            raise ValueError("LR tail requires restored Adam45k moments")
        result = super().on_train_begin(
            args, state, control, optimizer=optimizer, lr_scheduler=scheduler, **kwargs
        )
        after = [float(g["lr"]) for g in optimizer.param_groups]
        assert all(abs(v - 1e-5) < 1e-12 for v in after)
        assert scheduler.last_epoch == self.expected_step
        if state.is_world_process_zero:
            Path(args.output_dir, "LR_TAIL_VERIFIED.json").write_text(
                json.dumps(
                    dict(
                        passed=True,
                        origin_step=45000,
                        target_step=70000,
                        saved_learning_rates=before,
                        restarted_learning_rates=after,
                        final_lr=0,
                        optimizer_min_step=min(steps_before),
                        optimizer_max_step=max(steps_before),
                        optimizer_moments_preserved=True,
                        scheduler_position_preserved=True,
                        reused_callback="ResumeTailLearningRateCallback",
                        save_steps=state.save_steps,
                    ),
                    indent=2,
                )
                + "\n"
            )
        return result
