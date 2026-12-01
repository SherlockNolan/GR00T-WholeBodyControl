"""SwanLab panels and scalar logs for SpatialVLA training and checkpoint evaluation."""

import json
import logging
import math
import os
from pathlib import Path
import re
import statistics

import swanlab
from swanlab.integration.transformers import SwanLabCallback


LOGGER = logging.getLogger(__name__)
SECTIONS = {
    "closed_loop": "Closed-Loop Task Performance",
    "offline_action": "Offline Action Quality",
    "optimization": "Training Convergence",
    "rtc_feedback": "RTC & Feedback",
    "performance": "Runtime Performance",
}
OPTIMIZATION_METRICS = (
    "loss/total",
    "loss/primary",
    "loss/keypoint/position_weighted",
    "loss/rotation/so3_flow_weighted",
    "loss/rotation/geodesic_weighted",
    "loss/control/wrist_weighted",
    "loss/control/hand_joint_weighted",
    "loss/temporal/weighted",
    "grad_norm",
    "learning_rate",
)
RTC_METRICS = (
    "metric/previous/model_fraction",
    "metric/previous/gt_fraction",
    "metric/previous/fallback_rate",
    "metric/previous/requests_per_batch",
    "metric/rtc/prefix_steps_mean",
    "metric/rtc/supervised_steps_mean",
    "metric/temporal/schedule_scale",
    "metric/temporal/budget_scale",
    "metric/temporal/fraction",
)
RESULT_NAME = re.compile(r"(closed_loop|offline_action)-(\d+)\.json")


def training_panels(logs):
    metrics = {
        f"optimization/{key}": logs[key] for key in OPTIMIZATION_METRICS if key in logs
    }
    metrics.update(
        (f"optimization/action/{key.removeprefix('metric/action/')}", value)
        for key, value in logs.items()
        if key.startswith("metric/action/")
    )
    metrics.update(
        (f"rtc_feedback/{key.removeprefix('metric/')}", logs[key])
        for key in RTC_METRICS
        if key in logs
    )
    if "loss" in logs and "optimization/loss/total" not in metrics:
        metrics["optimization/loss/total"] = logs["loss"]
    return metrics


class SpatialSwanLabCallback(SwanLabCallback):
    def __init__(self, *, project, experiment_name, output):
        super().__init__(
            project=project,
            experiment_name=experiment_name,
            log_dir=os.getenv("SWANLAB_LOG_DIR", str(output / "metrics" / "swanlab")),
        )
        self.metrics_dir = Path(output) / "metrics"
        self.sections_defined = False
        self.evaluated = set()
        self.step_times = []
        self.window_seconds = 0.0
        self.query_pairs = 0.0

    def setup(self, args, state, model=None):
        if not state.is_world_process_zero:
            return
        super().setup(args, state, model)
        if not self.sections_defined:
            for prefix, section in SECTIONS.items():
                swanlab.define_metric(f"{prefix}/*", section_name=section)
            self.metrics_dir.mkdir(parents=True, exist_ok=True)
            self.sections_defined = True
            self.log_evaluations(state.global_step)

    def performance(self, logs):
        step_time = logs.get("seconds_per_step")
        if step_time is None or not math.isfinite(step_time) or step_time <= 0:
            return {}
        self.step_times.append(step_time)
        steps = logs.get("steps_in_log_interval", 1)
        self.window_seconds += step_time * steps
        self.query_pairs += logs.get("metric/batch/query_pairs", 0) * steps
        if self.window_seconds < 60:
            return {}
        ordered = sorted(self.step_times)
        metrics = {
            "performance/seconds_per_step_p50": statistics.median(ordered),
            "performance/seconds_per_step_p95": ordered[math.ceil(0.95 * len(ordered)) - 1],
        }
        if self.query_pairs:
            metrics["performance/query_pairs_per_second"] = self.query_pairs / self.window_seconds
        if "peak_gpu_allocated_mib" in logs:
            metrics["performance/peak_gpu_allocated_mib"] = logs["peak_gpu_allocated_mib"]
        self.step_times.clear()
        self.window_seconds = 0.0
        self.query_pairs = 0.0
        return metrics

    def record(self, metrics, step, filename):
        if metrics:
            with (self.metrics_dir / filename).open("a") as stream:
                stream.write(json.dumps({"step": step, **metrics}, allow_nan=False) + "\n")
            swanlab.log(metrics, step=step)

    def log_evaluations(self, current_step):
        for path in sorted((self.metrics_dir / "evaluation").glob("*.json")):
            match = RESULT_NAME.fullmatch(path.name)
            if match is None or path in self.evaluated:
                continue
            panel, checkpoint = match.groups()
            step = int(checkpoint)
            if step > current_step:
                continue
            try:
                values = json.loads(path.read_text())
            except (OSError, json.JSONDecodeError):
                LOGGER.warning("Could not read evaluation result: %s", path)
                continue
            if not isinstance(values, dict) or not values or not all(
                isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
                for v in values.values()
            ):
                LOGGER.warning("Ignoring evaluation result with invalid scalar metrics: %s", path)
                self.evaluated.add(path)
                continue
            self.record(
                {f"{panel}/{key}": value for key, value in values.items()},
                step,
                "evaluation.jsonl",
            )
            self.evaluated.add(path)

    def on_log(self, args, state, control, model=None, logs=None, **kwargs):
        if not state.is_world_process_zero or not logs:
            return
        self.setup(args, state, model)
        metrics = training_panels(logs)
        performance = self.performance(logs)
        step_time = logs.get("seconds_per_step")
        if logs.get("steps_in_log_interval") == 1 and step_time is not None and step_time > 0:
            metrics["performance/seconds_per_step"] = step_time
        scalars = {k: v for k, v in {**metrics, **performance}.items() if math.isfinite(v)}
        if dropped := len(metrics) + len(performance) - len(scalars):
            scalars["optimization/nonfinite_metrics"] = dropped
        self.record(scalars, state.global_step, "training.jsonl")
        if performance:
            self.log_evaluations(state.global_step)

    def on_train_end(self, args, state, control, **kwargs):
        if state.is_world_process_zero:
            self.log_evaluations(state.global_step)
