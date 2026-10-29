# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Custom Trainer with simple profiling utilities.

This subclass of HuggingFace's ``Trainer`` measures:
1. Data loading latency (time between the end of the previous ``training_step`` and
   the start of the current ``training_step``).
2. Forward-pass latency (time spent inside the base ``training_step`` implementation,
   which essentially wraps the model's forward / loss computation).

The statistics are logged via ``self.log`` every ``profile_log_interval`` steps and
also sent to the standard ``logging`` logger.  This is *not* meant to be a fully
fledged profiler – it is a quick, lightweight way to confirm whether the training
pipeline is bottlenecked by data loading or by the model's computation.
"""

from __future__ import annotations

import json
import logging
import math
import os
from pathlib import Path
import queue
import threading
from typing import Any, Optional

import torch
from transformers.trainer import TRAINER_STATE_NAME, Trainer, TrainerState, get_last_checkpoint
from transformers.trainer_callback import TrainerCallback


def gather_component_metrics(metrics, device, gather):
    """Reduce all scalar log metrics in one collective, without touching loss.

    Keep a leading rank dimension so gathering produces [world, metrics],
    including the one-metric case. Sorting fixes collective order on all ranks.
    """
    names, values = [], []
    for name, value in sorted(metrics.items()):
        if value is None:
            continue
        if not torch.is_tensor(value):
            value = torch.tensor(float(value), device=device)
        if value.numel() != 1:
            continue
        names.append(name)
        values.append(value.detach().to(device=device, dtype=torch.float32).reshape(()))
    if not values:
        return {}
    averaged = gather(torch.stack(values).unsqueeze(0)).mean(dim=0).cpu().tolist()
    return {f"component/{name}": value for name, value in zip(names, averaged)}


class ProfCallback(TrainerCallback):
    def __init__(self, prof):
        self.prof = prof

    def on_step_end(self, args, state, control, **kwargs):
        self.prof.step()


class _BatchIterator:
    """Lightweight iterator that yields pre-collated batches."""

    def __init__(self, buffer, bs, collator, total_steps):
        self._buffer = buffer
        self._bs = bs
        self._collate = collator
        self._total_steps = total_steps
        self._produced = 0

    def __iter__(self):
        return self

    def __len__(self):
        return self._total_steps

    def __next__(self):
        if self._produced >= self._total_steps:
            raise StopIteration

        # Fast path – single lock acquisition inside ``sample_batch``.
        batch_samples = self._buffer.sample_batch(self._bs)  # type: ignore[attr-defined]
        self._produced += 1
        return self._collate(batch_samples)


class _PrefetchIterator:
    def __init__(self, buffer, bs, collate_fn, total_steps):
        self.buffer = buffer
        self.bs = bs
        self.collate = collate_fn
        self.total = total_steps
        self.produced = 0

        self._q = queue.Queue(maxsize=4)
        self._stop = False

        # Start background worker
        self._worker = threading.Thread(target=self._fill)
        self._worker.daemon = True
        self._worker.start()

    def _fill(self):
        while not self._stop:
            if self.produced + self._q.qsize() >= self.total:
                break
            # block if queue is full
            samples = self.buffer.sample_batch(self.bs)
            batch = self.collate(samples)
            self._q.put(batch)

    def __iter__(self):
        return self

    def __len__(self):
        return self.total

    def __next__(self):
        if self.produced >= self.total:
            self._stop = True
            # in case worker is blocked on put()
            raise StopIteration
        batch = self._q.get()  # this will block until the next batch is ready
        self.produced += 1
        return batch


def _batch_accuracy(
    preds: torch.Tensor, labels: torch.Tensor, action_offset: Optional[int] = None
) -> torch.Tensor:  # noqa: D401
    """Compute token-level accuracy, ignoring ``-100`` label positions.

    Args:
        preds: Predicted token ids of shape ``(batch, seq_len)``.
        labels: Ground-truth label ids with the same shape as ``preds``.

    Returns:
        Scalar tensor with the fraction of correctly predicted labels in the
        current batch.
    """
    # casual prediction
    # Shift so that tokens < n predict n
    # https://github.com/huggingface/transformers/blob/main/src/transformers/loss/loss_utils.py#L60
    preds = preds[:, :-1]
    labels = labels[:, 1:]

    # Ignore positions with label == -100 (HF convention)
    mask = labels != -100

    if action_offset is not None:
        # we offset the labels to the action tokens range, with normal tokens in the negatives
        labels = labels - action_offset

    correct = (preds == labels) & mask

    # Avoid division by zero for empty masks (should not happen in practice)
    denom = mask.sum().clamp(min=1)
    accuracy = correct.sum().float() / denom.float()
    return accuracy


class ImportanceFlushCallback(TrainerCallback):
    def __init__(self, trainer):
        self.trainer = trainer

    def on_train_end(self, args, state, control, **kwargs):
        self.trainer._flush_importance_feedback()
        return control


class ResumeSaveIntervalCallback(TrainerCallback):
    """Apply a requested save interval after HF restores TrainerState."""

    def __init__(self, save_steps: int):
        if save_steps <= 0:
            raise ValueError("Resume save interval must be positive")
        self.save_steps = save_steps

    def on_train_begin(self, args, state, control, **kwargs):
        if state.global_step <= 0 or args.save_steps != self.save_steps:
            raise ValueError("Resume save interval requires a matching resumed run")
        state.save_steps = self.save_steps
        logging.info("Resumed at step %s with save_steps=%s", state.global_step, state.save_steps)
        print(
            f"[resume-save-interval] step={state.global_step} save_steps={state.save_steps}",
            flush=True,
        )
        return control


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


class Gr00tTrainer(Trainer):
    """Trainer that bypasses torch dataloader and makes data collator async."""

    def __init__(
        self,
        *args: Any,
        **kwargs: Any,
    ) -> None:  # noqa: D401 – simple description above
        """Initialize the trainer.

        Args:
            *args: Positional arguments forwarded to ``Trainer``.
        """
        self.action_offset = kwargs.pop("action_offset", None)
        self.multiprocessing_context = kwargs.pop("multiprocessing_context", "fork")
        if os.environ.get("GROOT_DISABLE_UNUSED_DEEPSPEED") == "1":
            # Single-GPU runs pass deepspeed=None, but Accelerate still imports
            # an installed DeepSpeed package merely to extend its unwrap type
            # tuple.  Runtime-only compute images may intentionally omit nvcc,
            # which makes that optional import fail before the first step.
            import accelerate.accelerator as accelerate_accelerator
            import accelerate.utils.other as accelerate_other

            accelerate_accelerator.is_deepspeed_available = lambda: False
            accelerate_other.is_deepspeed_available = lambda: False
            logging.info("Disabled unused DeepSpeed detection for this Trainer")
        super().__init__(*args, **kwargs)
        self._importance_enabled = os.environ.get(
            "G1_SPATIAL_ADAPTIVE_IMPORTANCE_SAMPLING", "0"
        ).strip().lower() in {"1", "true", "yes", "on"}
        self._importance_state_path = os.environ.get("G1_SPATIAL_IMPORTANCE_STATE_PATH", "").strip()
        self._importance_update_steps = int(
            os.environ.get("G1_SPATIAL_IMPORTANCE_UPDATE_STEPS", "500")
        )
        self._importance_ema = float(os.environ.get("G1_SPATIAL_IMPORTANCE_EMA", "0.90"))
        self._importance_eta = float(os.environ.get("G1_SPATIAL_IMPORTANCE_ETA", "0.70"))
        self._importance_min_weight = float(
            os.environ.get("G1_SPATIAL_IMPORTANCE_MIN_WEIGHT", "0.50")
        )
        self._importance_max_weight = float(
            os.environ.get("G1_SPATIAL_IMPORTANCE_MAX_WEIGHT", "4.00")
        )
        self._importance_interval_stats: dict[int, list[float]] = {}
        self._importance_ema_scores: dict[int, float] = {}
        self._importance_last_update_step = -1
        self._importance_granularity = os.environ.get(
            "G1_SPATIAL_IMPORTANCE_GRANULARITY", "progress"
        )
        self._importance_exposure_counts: dict[int, int] = {}
        if self._importance_state_path and Path(self._importance_state_path).exists():
            saved = json.loads(Path(self._importance_state_path).read_text())
            if saved.get("granularity", "progress") != self._importance_granularity:
                raise ValueError("Importance state granularity mismatch; use a new state path")
            self._importance_ema_scores = {
                int(k): float(v) for k, v in saved.get("ema_quality_scores", {}).items()
            }
            self._importance_exposure_counts = {
                int(k): int(v) for k, v in saved.get("exposure_counts", {}).items()
            }
        if self._importance_enabled:
            if not self._importance_state_path:
                raise ValueError(
                    "G1_SPATIAL_IMPORTANCE_STATE_PATH is required when adaptive sampling is enabled"
                )
            if self._importance_update_steps <= 0:
                raise ValueError("importance update steps must be positive")
            if not 0.0 <= self._importance_ema < 1.0:
                raise ValueError("importance EMA must be in [0,1)")
            if not 0.0 < self._importance_min_weight <= self._importance_max_weight:
                raise ValueError("invalid importance weight bounds")
            if self._importance_granularity == "query":
                catalog_path = Path(self._importance_state_path + ".catalog.json")
                catalog_ids = {int(k) for k in json.loads(catalog_path.read_text())["groups"]}
                if not set(self._importance_ema_scores).issubset(catalog_ids):
                    raise ValueError("Query importance state belongs to another training dataset")
            self.add_callback(ImportanceFlushCallback(self))

    def _load_optimizer_and_scheduler(self, checkpoint):
        if checkpoint is None or os.environ.get("GROOT_RESUME_ACTION_HEAD_FROM_FULL") != "1":
            result = super()._load_optimizer_and_scheduler(checkpoint)
            if checkpoint is not None and os.environ.get("GROOT_OPTIMIZER") == "adamw_torch_fused":
                from gr00t.experiment.optimizer_runtime import restore_fused_adamw_runtime

                logging.info(
                    "FUSED_ADAMW_RESUME_RUNTIME %s", restore_fused_adamw_runtime(self.optimizer)
                )
            return result
        if (
            os.environ.get("G1_ACTION_HEAD_ONLY") != "1"
            or self.is_deepspeed_enabled
            or self.is_fsdp_enabled
            or str(self.args.optim.value) != "adamw_torch"
        ):
            raise ValueError(
                "Full-to-head optimizer migration supports only audited head-only AdamW/DDP"
            )
        from gr00t.experiment.action_head_resume import prepare_action_head_optimizer_view

        view = Path(self.args.output_dir) / "action_head_optimizer_resume"
        if self.accelerator.is_main_process:
            receipt = prepare_action_head_optimizer_view(
                checkpoint,
                view,
                self.model,
                self.optimizer,
                self.get_decay_parameter_names(self.model),
            )
            logging.info(
                "ACTION_HEAD_OPTIMIZER_SUBSET %s",
                {k: v for k, v in receipt.items() if k != "target_names"},
            )
        self.accelerator.wait_for_everyone()
        # Reuse HF loading for AdamW and the original scheduler. Model/TrainerState
        # and per-rank RNG still restore from the untouched original checkpoint.
        super()._load_optimizer_and_scheduler(str(view))
        expected = int(os.environ["GROOT_EXPECTED_RESUME_STEP"])
        if self.lr_scheduler.last_epoch != expected:
            raise ValueError("Head-only transition lost the original scheduler step")
        logging.info(
            "ACTION_HEAD_OPTIMIZER_RESUMED step=%s groups=%s lr=%s",
            expected,
            [len(g["params"]) for g in self.optimizer.param_groups],
            self.lr_scheduler.get_last_lr(),
        )

    def _flush_importance_feedback(self):
        if not self._importance_enabled:
            return
        self._importance_force_flush = True
        try:
            self._record_importance_feedback(
                {
                    "importance_group_ids": torch.empty(0, dtype=torch.int64),
                    "importance_quality_scores": torch.empty(0),
                },
                torch.tensor(0.0),
            )
        finally:
            self._importance_force_flush = False

    def _record_importance_feedback(self, outputs: dict[str, Any], loss: torch.Tensor) -> None:
        """Update query or progress priorities and cumulative realized exposure."""

        if not self._importance_enabled:
            return
        group_ids = outputs.get("importance_group_ids")
        scores = outputs.get("importance_quality_scores")
        if group_ids is None or scores is None:
            raise KeyError("Adaptive importance training did not return group feedback")
        group_ids = group_ids.detach().reshape(-1).to(device="cpu", dtype=torch.int64)
        scores = scores.detach().reshape(-1).to(device="cpu", dtype=torch.float64)
        if group_ids.numel() != scores.numel():
            raise ValueError("Importance group/score lengths differ")
        for group_id, score in zip(group_ids.tolist(), scores.tolist()):
            if not math.isfinite(score):
                raise FloatingPointError(f"Non-finite importance score for group {group_id}")
            accumulator = self._importance_interval_stats.setdefault(int(group_id), [0.0, 0.0])
            accumulator[0] += float(score)
            accumulator[1] += 1.0

        step = int(self.state.global_step)
        if step <= 0 or (
            not getattr(self, "_importance_force_flush", False)
            and (
                step % self._importance_update_steps != 0
                or step == self._importance_last_update_step
            )
        ):
            return
        self._importance_last_update_step = step
        local_stats = self._importance_interval_stats
        self._importance_interval_stats = {}
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            gathered: list[dict[int, list[float]] | None] = [
                None for _ in range(torch.distributed.get_world_size())
            ]
            torch.distributed.all_gather_object(gathered, local_stats)
        else:
            gathered = [local_stats]

        merged: dict[int, list[float]] = {}
        for rank_stats in gathered:
            if rank_stats is None:
                continue
            for group_id, (score_sum, count) in rank_stats.items():
                total = merged.setdefault(int(group_id), [0.0, 0.0])
                total[0] += float(score_sum)
                total[1] += float(count)
        for group_id, (score_sum, count) in merged.items():
            if count <= 0:
                continue
            current = score_sum / count
            self._importance_exposure_counts[group_id] = self._importance_exposure_counts.get(
                group_id, 0
            ) + int(count)
            previous = self._importance_ema_scores.get(group_id)
            self._importance_ema_scores[group_id] = (
                current
                if previous is None
                else self._importance_ema * previous + (1.0 - self._importance_ema) * current
            )

        if self.args.process_index != 0 or not self._importance_ema_scores:
            return
        sorted_scores = sorted(self._importance_ema_scores.values())
        middle = len(sorted_scores) // 2
        if len(sorted_scores) % 2:
            median = sorted_scores[middle]
        else:
            median = 0.5 * (sorted_scores[middle - 1] + sorted_scores[middle])
        median = max(float(median), 1e-6)
        weights = {
            group_id: min(
                self._importance_max_weight,
                max(
                    self._importance_min_weight,
                    math.exp(min(50.0, self._importance_eta * (score / median - 1.0))),
                ),
            )
            for group_id, score in self._importance_ema_scores.items()
        }
        state_path = Path(self._importance_state_path)
        state_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema": "g1_spatial_adaptive_importance_v2",
            "granularity": self._importance_granularity,
            "score": "noise_corrected_normalized_reconstruction_loss_mean_and_top10pct"
            if self._importance_granularity == "query"
            else "physical_quality",
            "exposure_counts": {
                str(k): v for k, v in sorted(self._importance_exposure_counts.items())
            },
            "global_step": step,
            "update_steps": self._importance_update_steps,
            "ema": self._importance_ema,
            "eta": self._importance_eta,
            "median_quality_score": median,
            "ema_quality_scores": {
                str(key): value for key, value in sorted(self._importance_ema_scores.items())
            },
            "weights": {str(key): value for key, value in sorted(weights.items())},
        }
        temporary = state_path.with_suffix(state_path.suffix + f".tmp.{os.getpid()}")
        temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        os.replace(temporary, state_path)
        self.log(
            {
                "adaptive_sampling/groups": float(len(weights)),
                "adaptive_sampling/quality_median": median,
                "adaptive_sampling/weight_min": min(weights.values()),
                "adaptive_sampling/weight_max": max(weights.values()),
            }
        )

    def log(self, logs: dict[str, float], start_time: Optional[float] = None) -> None:
        # Hide epoch from logged metrics as it's misleading for Iterable datasets.
        epoch = self.state.epoch
        self.state.epoch = None
        super().log(logs, start_time=start_time)
        self.state.epoch = epoch

    def get_train_dataloader(self):  # noqa: D401
        """Return a iterable dataloader without skipping the data during resume, but reseed the dataset instead."""

        # Fall back to default behaviour if not using the custom buffer.
        # During resume, don't skip the data
        self.args.ignore_data_skip = True
        curr_global_step = self.state.global_step
        print(f"Current global step: {curr_global_step}")
        if curr_global_step > 0:
            # ``new_seed`` MUST be the same on every rank: ``ShardedMixtureDataset``
            # builds its shard schedule from this seed and partitions disjointly
            # by index, so a per-rank delta here would cause sample duplication
            # / loss across ranks. Both inputs are rank-symmetric (the dataset's
            # own seed was set rank-symmetrically at __init__, and global_step
            # is read from TrainerState which is broadcast via rendezvous).
            new_seed = self.train_dataset.seed + curr_global_step
            self.train_dataset.reset_seed(new_seed)
            print(
                f"Resetting seed to {new_seed}. Please note that this will make the experiment non-reproducible."
            )

        print("Creating custom train dataloader")
        # Handle the case where the dataset is an IterableDataset
        data_collator = self.data_collator
        data_collator = self._get_collator_with_removed_columns(
            data_collator, description="training"
        )
        # Use persistent workers for sharded dataset if num_workers is greater than 0
        persistent_workers = self.args.dataloader_num_workers > 0

        if os.environ.get("GROOT_ENFORCE_CONFIGURED_BATCH") == "1":
            self._train_batch_size = self.args.per_device_train_batch_size
            self.state.train_batch_size = self._train_batch_size
            logging.info(
                "Enforced per-rank query-pair batch=%s, world size=%s",
                self._train_batch_size,
                self.args.world_size,
            )

        dataloader_params = {
            # HF restores the old per-rank batch on resume, even when the
            # world size changed. Explicitly honor this run's batch contract.
            "batch_size": self._train_batch_size,
            "collate_fn": data_collator,
            "num_workers": self.args.dataloader_num_workers,
            "pin_memory": self.args.dataloader_pin_memory,
            "persistent_workers": persistent_workers,
        }

        # multiprocessing_context can only be used with num_workers > 0
        if self.args.dataloader_num_workers > 0:
            dataloader_params["multiprocessing_context"] = self.multiprocessing_context

        return torch.utils.data.DataLoader(self.train_dataset, **dataloader_params)

    def train(
        self,
        resume_from_checkpoint=None,
        **kwargs,
    ):
        """Pre-load TrainerState before super().train() so get_train_dataloader
        can read self.state.global_step (stateful samplers rely on this).
        ``resume_from_checkpoint=True`` with no checkpoint raises rather than
        silently starting fresh.
        """
        if resume_from_checkpoint is True:
            latest_checkpoint = os.environ.get(
                "GROOT_RESUME_CHECKPOINT_PATH"
            ) or get_last_checkpoint(self.args.output_dir)
            if latest_checkpoint is None:
                raise ValueError(
                    f"No valid checkpoint found in output directory ({self.args.output_dir})"
                )
        elif resume_from_checkpoint in (False, None):
            latest_checkpoint = None
        else:
            latest_checkpoint = resume_from_checkpoint  # caller passed an explicit path

        if latest_checkpoint is not None:
            logging.info(f"Resuming from checkpoint {latest_checkpoint}")
            # In case of repeating the find_executable_batch_size, set `self._train_batch_size` properly
            self.state = TrainerState.load_from_json(
                os.path.join(latest_checkpoint, TRAINER_STATE_NAME)
            )

        resumed_save_steps = os.environ.get("GROOT_RESUME_SAVE_STEPS", "").strip()
        if resumed_save_steps:
            if latest_checkpoint is None:
                raise ValueError("GROOT_RESUME_SAVE_STEPS requires a checkpoint")
            self.add_callback(ResumeSaveIntervalCallback(int(resumed_save_steps)))

        tail_lr = os.environ.get("GROOT_RESUME_TAIL_INITIAL_LR")
        if tail_lr is not None:
            expected_step = int(os.environ["GROOT_EXPECTED_RESUME_STEP"])
            lr = float(tail_lr)
            if latest_checkpoint is None or not math.isfinite(lr) or lr <= 0:
                raise ValueError("Continuation LR requires a checkpoint and positive finite LR")
            if str(self.args.lr_scheduler_type.value) != "cosine_with_min_lr":
                raise ValueError("GROOT_RESUME_TAIL_INITIAL_LR requires cosine_with_min_lr")
            self.add_callback(
                ResumeTailLearningRateCallback(
                    lr,
                    expected_step,
                    int(os.environ.get("GROOT_RESUME_TAIL_ORIGIN_STEP", expected_step)),
                )
            )

        return super().train(resume_from_checkpoint=latest_checkpoint, **kwargs)

    # ------------------------------------------------------------------
    # Loss / accuracy computation override
    # ------------------------------------------------------------------

    def compute_loss(
        self,
        model,
        inputs,
        return_outputs: bool = False,
        num_items_in_batch: int | None = None,
    ):  # type: ignore[override]
        """Compute loss *and* log token-level accuracy every training step.

        We delegate the heavy-lifting (including label smoothing, custom loss
        functions, etc.) to the parent ``Trainer.compute_loss`` implementation
        by calling it with ``return_outputs=True``.  After obtaining the loss
        *and* model outputs, we calculate accuracy and push it to the logger.
        """

        # The overlap objective has an optimizer-step schedule.  Keep the
        # current step out of observations/checkpoints and attach it only to
        # the Spatial action head immediately before forward.  Traverse the
        # small set of wrappers used by DDP/Accelerate without assuming one
        # particular distributed layout.
        pending = [model]
        visited: set[int] = set()
        spatial_action_head = None
        while pending:
            candidate = pending.pop()
            if id(candidate) in visited:
                continue
            visited.add(id(candidate))
            action_head = getattr(candidate, "action_head", None)
            if action_head is not None:
                action_head._g1_spatial_trainer_global_step = int(self.state.global_step)
                spatial_action_head = action_head
            for attribute in ("module", "model", "base_model", "_orig_mod"):
                wrapped = getattr(candidate, attribute, None)
                if wrapped is not None and wrapped is not candidate:
                    pending.append(wrapped)
        if os.environ.get("G1_SPATIAL_FEEDBACK_REQUESTS"):
            rtc = bool(
                getattr(
                    getattr(spatial_action_head, "config", None), "g1_spatial_rtc_enabled", False
                )
            )
            rtc_feedback = os.environ.get("G1_SPATIAL_RTC_PREDICTED_PREFIX", "0") == "1"
            prefix_source = getattr(
                getattr(spatial_action_head, "config", None),
                "g1_spatial_rtc_training_prefix_source",
                "demonstration",
            )
            if rtc != rtc_feedback or (rtc and prefix_source != "mixed_predicted"):
                if rtc or rtc_feedback:
                    raise ValueError(
                        "RTC demand injection must explicitly enable mixed_predicted prefix training"
                    )
            feedback_step_path = os.environ.get("G1_SPATIAL_FEEDBACK_STEP_PATH")
            step = int(self.state.global_step)
            if (
                feedback_step_path
                and self.args.process_index == 0
                and step % 25 == 0
                and step != getattr(self, "_feedback_last_published_step", -1)
            ):
                from gr00t.data.query_adaptive import atomic_json

                atomic_json(feedback_step_path, {"global_step": step})
                self._feedback_last_published_step = step
            if not hasattr(self, "_late_feedback"):
                from gr00t.data.demand_previous import LateFeedback

                self._late_feedback = LateFeedback(self.train_dataset, rtc_prefix_only=rtc)
            self._late_feedback.apply(inputs["inputs"], self.state.global_step)
        elif (
            spatial_action_head is not None
            and getattr(
                spatial_action_head.config, "g1_spatial_rtc_training_prefix_source", "demonstration"
            )
            == "mixed_predicted"
        ):
            raise ValueError("Mixed RTC training requires live demand requests and fresh producers")

        # Use parent implementation to preserve built-in functionality.
        loss, outputs = super().compute_loss(
            model,
            inputs,
            return_outputs=True,
            num_items_in_batch=num_items_in_batch,
        )
        # import ipdb; ipdb.set_trace()
        # # save the model's embedding for the first step
        # input_embeddings = model.get_input_embeddings().weight.data.cpu()
        # output_embeddings = model.get_output_embeddings().weight.data.cpu()
        # torch.save(input_embeddings, f"input_embeddings_{self.state.global_step}.pt")
        # torch.save(output_embeddings, f"output_embeddings_{self.state.global_step}.pt")

        # Record last loss for testing purposes.
        self.loss = loss
        if isinstance(outputs, dict):
            self._record_importance_feedback(outputs, loss)

        # --------------------------------------------------------------
        # Component loss logging
        # --------------------------------------------------------------
        if (
            self.state.global_step % self.args.logging_steps == 0
            and model.training
            and isinstance(outputs, dict)
            and "loss_metrics" in outputs
        ):
            component_logs = gather_component_metrics(
                outputs["loss_metrics"], loss.device, self._nested_gather
            )

            if component_logs and self.args.local_rank in (-1, 0):
                self.log(component_logs)

        # --------------------------------------------------------------
        # Accuracy calculation
        # --------------------------------------------------------------
        if (
            self.state.global_step % self.args.logging_steps == 0
            and model.training
            and "labels" in inputs
        ):
            if self.action_offset is not None:
                preds = outputs.logits.detach()[:, :, self.action_offset :].argmax(dim=-1).cpu()
            else:
                preds = outputs.logits.detach().argmax(dim=-1).cpu()
            with torch.no_grad():
                acc_local = _batch_accuracy(
                    preds, inputs["labels"].to(device=preds.device), self.action_offset
                )
            acc_tensor = torch.tensor(acc_local.item(), device=loss.device)
            acc_mean = self._nested_gather(acc_tensor).mean().item()

            if self.args.local_rank in (-1, 0):
                self.log({"train_accuracy": acc_mean})

                # Log a sample of ground-truth vs predicted action tokens from
                # the first batch element so users can verify the model is
                # learning the right behaviors.
                shifted_labels = inputs["labels"][:1, 1:].cpu()
                shifted_preds = preds[:1, :-1]
                mask_0 = shifted_labels[0] != -100
                gt_tokens = shifted_labels[0][mask_0][:20]
                if self.action_offset is not None:
                    gt_tokens = gt_tokens - self.action_offset
                gt_sample = gt_tokens.tolist()
                pred_sample = shifted_preds[0][mask_0[: shifted_preds.shape[1]]][:20].tolist()
                logging.info(
                    "Step %d — GT vs Pred (first 20 action tokens, batch[0]):\n"
                    "  GT:   %s\n  Pred: %s",
                    self.state.global_step,
                    gt_sample,
                    pred_sample,
                )

        if model.training and os.environ.get("GROOT_ALLOW_UNEVEN_DDP_BATCH") == "1":
            from gr00t.experiment.uneven_batch import ddp_mean_weight

            weight = ddp_mean_weight(
                int(os.environ["GROOT_DDP_GLOBAL_PAIRS"]),
                self.args.world_size,
                self.args.process_index,
            )
            loss = loss * weight
        return (loss, outputs) if return_outputs else loss

    def training_step(self, model, inputs, num_items_in_batch=None):
        loss = super().training_step(model, inputs, num_items_in_batch)
        check_steps = int(os.environ.get("G1_SPATIAL_GRAD_FINITE_CHECK_STEPS", "0"))
        if check_steps > 0 and self.state.global_step < check_steps:
            for name, parameter in model.named_parameters():
                gradient = parameter.grad
                if gradient is None or torch.isfinite(gradient).all():
                    continue
                invalid = int((~torch.isfinite(gradient)).sum().item())
                raise FloatingPointError(
                    "Non-finite G1 gradient before optimizer step: "
                    f"parameter={name}, invalid={invalid}/{gradient.numel()}, "
                    f"shape={tuple(gradient.shape)}, dtype={gradient.dtype}"
                )
        return loss
