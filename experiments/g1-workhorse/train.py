#!/usr/bin/env python3
"""Explicit camera-contract preparation/training. Never inherits legacy cache flags.

Run --prepare-only to audit dense geometry and fit NEW normalization. For actual
DDP training use torchrun with --global-batch-size divisible by world size.
The base model is an existing LOCAL checkpoint; no implicit model download.
"""

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path

import torch

from g1_workhorse.dataset import (
    WorkhorseDataset,
    WorkhorseNormalizer,
)
from g1_workhorse.runtime import load_camera_calibration


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--base-model", type=Path)
    parser.add_argument("--max-steps", type=int, default=50000)
    parser.add_argument("--global-batch-size", type=int, default=132)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=7e-5)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--validated-data", type=Path)
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--save-steps", type=int, default=5000)
    parser.add_argument("--augmentation-config", type=Path)
    parser.add_argument(
        "--no-augmentation", action="store_true", help="Explicit clean baseline for A/B tests"
    )
    parser.add_argument(
        "--backbone",
        choices=("gr00t", "psi0", "pi05"),
        default=json.loads((Path(__file__).parent / "backbone.json").read_text())["backbone"],
    )
    parser.add_argument(
        "--head-base", type=Path, help="Native Psi0/Pi0.5: local GR00T N1.7 DiT weights"
    )
    parser.add_argument(
        "--processor-path", type=Path, help="Native local Qwen processor / Pi0.5 tokenizer"
    )
    parser.add_argument("--vlm-config", type=Path, help="Native VLM HF config, required for Psi0")
    parser.add_argument("--swanlab-project")
    parser.add_argument("--swanlab-run")
    args = parser.parse_args()
    own_kind = json.loads((Path(__file__).parent / "backbone.json").read_text())["backbone"]
    if args.backbone != own_kind:
        parser.error("Use the selected backbone's repository; do not silently switch environments")
    _, calibration_hash = load_camera_calibration(args.calibration)
    data = WorkhorseDataset(args.manifest, calibration_sha256=calibration_hash)
    args.output.mkdir(parents=True, exist_ok=True)
    stats_path = args.output / "workhorse_normalization.json"
    if args.prepare_only:
        if stats_path.exists():
            raise FileExistsError(
                "Use a fresh preparation directory; do not overwrite run statistics"
            )
        normalizer = WorkhorseNormalizer.fit(data.normalization_samples())
        stats_path.write_text(json.dumps(normalizer.statistics, indent=2) + "\n")
        # Save the exact calibrated artifact consumed by all inference adapters.
        (args.output / "camera_parameters.json").write_bytes(args.calibration.read_bytes())
        (args.output / "data_contract.json").write_text(
            json.dumps(
                dict(
                    manifest=str(args.manifest.resolve()),
                    manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
                    queries=len(data),
                    calibration_sha256=calibration_hash,
                    contract=normalizer.statistics["contract"],
                    rgb_validation="performed by dataset at sample read, not claimed by geometry-only preparation",
                ),
                indent=2,
            )
            + "\n"
        )
        print(f"Prepared {len(data)} dense camera-frame queries; no training launched")
        return
    if not stats_path.is_file() or not args.base_model or not args.base_model.is_dir():
        parser.error("Run preparation first and provide an existing --base-model directory")
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if args.global_batch_size % world_size:
        parser.error("global batch must be divisible by DDP world size")
    from g1_workhorse.augmentation import WorkhorseAugmentationConfig

    augmentation = (
        WorkhorseAugmentationConfig.from_json(args.augmentation_config)
        if args.augmentation_config
        else WorkhorseAugmentationConfig()
    )
    if not args.no_augmentation:
        data.enable_augmentation(args.calibration, augmentation)
    augmentation_record = dict(
        enabled=not args.no_augmentation,
        config=augmentation.to_dict(),
        logic="workhorse_backward_history_only",
        legacy_state_noise=False,
        previous_noise=False,
        clean_future_targets=True,
    )

    # Import the established GR00T model, processor and collator only in its
    # complete training environment. Geometry preparation stays CPU-only.
    from transformers import Trainer, TrainerCallback, TrainingArguments, set_seed

    if os.environ.get("GROOT_DISABLE_UNUSED_DEEPSPEED") == "1":
        # Same runtime-only-image compatibility as Gr00tTrainer: this job uses
        # native DDP/AdamW, so Accelerate must not import an unused CUDA builder.
        import accelerate.accelerator as accelerate_accelerator
        import accelerate.utils.other as accelerate_other

        accelerate_accelerator.is_deepspeed_available = lambda: False
        accelerate_other.is_deepspeed_available = lambda: False

    set_seed(42)
    # Serialize cold model imports/NAS reads, retaining the successful shared-host
    # initialization pattern. This lock never monitors or stops a live learner.
    normalizer = WorkhorseNormalizer(json.loads(stats_path.read_text()))
    if (args.output / "camera_parameters.json").read_bytes() != args.calibration.read_bytes():
        raise ValueError("Preparation/training camera calibration changed")
    contract = json.loads((args.output / "data_contract.json").read_text())
    if (
        contract["manifest"] != str(args.manifest.resolve())
        or contract["queries"] != len(data)
        or contract["manifest_sha256"] != hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    ):
        raise ValueError("Preparation/training data manifest changed")
    with (args.output / "model_initialization.lock").open("a") as initialization_lock:
        fcntl.flock(initialization_lock, fcntl.LOCK_EX)
        if args.backbone == "gr00t":
            sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
            from gr00t.model.gr00t_n1d7.gr00t_n1d7 import Gr00tN1d7
            from gr00t.model.gr00t_n1d7.processing_gr00t_n1d7 import Gr00tN1d7Processor

            model = Gr00tN1d7.from_pretrained(
                str(args.base_model), local_files_only=True, torch_dtype=torch.bfloat16
            )
            # Native GR00T head class remains in gr00t, not the vendored namespace.
            from gr00t.data.workhorse_dataset import initialize_workhorse_from_groot as migrate

            migration = migrate(
                model,
                calibration_sha256=calibration_hash,
                normalization_sha256=normalizer.fingerprint(),
            )
            model.backbone.requires_grad_(False).eval()
            processor = Gr00tN1d7Processor.from_pretrained(
                str(args.base_model), local_files_only=True
            )
        else:
            if not args.head_base or not args.processor_path:
                parser.error("Psi0/Pi0.5 need --head-base and --processor-path")
            from g1_workhorse.native import initialize

            model, processor, migration = initialize(
                args.backbone,
                args.base_model,
                args.processor_path,
                args.head_base,
                calibration_hash=calibration_hash,
                normalizer_hash=normalizer.fingerprint(),
                vlm_config_path=args.vlm_config,
            )
    model.action_head.float().requires_grad_(True)
    data.processor = processor
    data.normalizer = normalizer
    # Force actual stereo input decoding before allocating an optimizer/job.
    if args.validated_data:
        receipt = json.loads(args.validated_data.read_text())
        if not (
            receipt.get("passed")
            and receipt["manifest_sha256"] == hashlib.sha256(args.manifest.read_bytes()).hexdigest()
            and receipt["calibration_sha256"] == calibration_hash
            and receipt["episodes"] == len(data.rows)
            and receipt["queries"] == len(data)
        ):
            raise ValueError("Prepared data receipt does not certify this exact dataset")
        data[0]
    else:
        seen = set()
        for first, (episode, _) in enumerate(data.index):
            if episode not in seen:
                data[first]
                seen.add(episode)
    if int(os.environ.get("RANK", "0")) == 0:
        (args.output / "architecture_migration.json").write_text(
            json.dumps(migration, indent=2) + "\n"
        )
        (args.output / "workhorse_augmentation.json").write_text(
            json.dumps(augmentation_record, indent=2) + "\n"
        )
    training_args = TrainingArguments(
        output_dir=str(args.output),
        max_steps=args.max_steps,
        per_device_train_batch_size=args.global_batch_size // world_size,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_steps=1000,
        lr_scheduler_type="cosine",
        optim="adamw_torch_fused",
        bf16=True,
        dataloader_num_workers=args.workers,
        dataloader_prefetch_factor=1 if args.workers > 0 else None,
        dataloader_persistent_workers=args.workers > 0,
        remove_unused_columns=False,
        save_steps=args.save_steps,
        save_total_limit=3,
        logging_steps=args.logging_steps,
        logging_first_step=True,
        logging_nan_inf_filter=False,
        disable_tqdm=True,
        report_to="none",
        ddp_find_unused_parameters=False,
    )

    def save_runtime_artifacts(target):
        target.mkdir(parents=True, exist_ok=True)
        for name in (
            "workhorse_normalization.json",
            "camera_parameters.json",
            "data_contract.json",
            "architecture_migration.json",
            "workhorse_augmentation.json",
        ):
            shutil.copy2(args.output / name, target / name)
        processor.save_pretrained(target)

    class SaveCameraContract(TrainerCallback):
        def __init__(self):
            self.last_time = time.monotonic()
            self.last_step = 0

        def on_log(self, arguments, state, control, logs=None, **kwargs):
            if state.is_world_process_zero and logs:
                now = time.monotonic()
                values = dict(logs, step=state.global_step)
                if state.global_step > self.last_step:
                    values["seconds_per_step"] = (now - self.last_time) / (
                        state.global_step - self.last_step
                    )
                print(json.dumps(values), flush=True)
                self.last_time, self.last_step = now, state.global_step

        def on_save(self, arguments, state, control, **kwargs):
            if state.is_world_process_zero:
                save_runtime_artifacts(
                    Path(arguments.output_dir) / f"checkpoint-{state.global_step}"
                )

    class WorkhorseTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            # GR00T returns BatchFeature (a Mapping, not a built-in dict).
            # Generic Trainer otherwise treats it as a tuple and indexes [0].
            # Keep the head's exact per-sample mean; there is no legacy loss.
            outputs = dict(model(**inputs))
            loss = outputs["loss"]
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite clean Workhorse flow loss")
            return (loss, outputs) if return_outputs else loss

    callbacks = [SaveCameraContract()]
    if args.swanlab_project:
        from swanlab.integration.transformers import SwanLabCallback

        callbacks.append(
            SwanLabCallback(project=args.swanlab_project, experiment_name=args.swanlab_run)
        )
    trainer = WorkhorseTrainer(
        model=model,
        args=training_args,
        train_dataset=data,
        data_collator=model.collator,
        callbacks=callbacks,
    )
    trainer.train()
    trainer.save_model(str(args.output / "final"))
    if trainer.is_world_process_zero():
        save_runtime_artifacts(args.output / "final")


if __name__ == "__main__":
    main()
