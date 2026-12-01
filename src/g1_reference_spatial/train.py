#!/usr/bin/env python3
"""Explicit camera-contract preparation/training. Never inherits legacy cache flags.

Run --prepare-only to audit dense geometry and fit NEW normalization. For actual
DDP training uses exact masked padding when132pairs do not divide5ranks.
The base model is an existing LOCAL checkpoint; no implicit model download.
"""

import argparse
import os

from g1_reference_spatial import quota
from g1_reference_spatial.sharded_pair_order import configured_sampling

os.environ.setdefault("GROOT_VLM_FEATURES_ONLY", "1")
import fcntl
import hashlib
import json
import shutil
import time
from pathlib import Path

import torch

from g1_reference_spatial.history_dataset import (
    WorkhorseDataset,
    WorkhorseNormalizer,
    initialize_workhorse_from_groot,
)
from g1_reference_spatial.prepare import (
    CAMERA_LOSS_RECIPE,
    camera_loss_recipe,
    prepare_statistics,
)
from g1_reference_spatial.runtime import load_camera_calibration


def compile_dit_blocks(dit):
    from torch._dynamo import config as dynamo_config

    # DDPOptimizer cannot split this dynamic-shape graph in PyTorch 2.9.
    # The regular DDP reducer still synchronizes gradients between blocks.
    dynamo_config.optimize_ddp = False
    for block in dit.transformer_blocks:
        # PyTorch 2.9's coalescing analysis can evaluate a symbolic index
        # with a negative value while compiling the Ravenna attention mask.
        block.compile(
            backend="inductor",
            dynamic=True,
            options={"triton.coalesce_tiling_analysis": False},
        )


def main():
    profile_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--camera-spatial", action="store_true")
    parser.add_argument("--feedback-root", type=Path)
    parser.add_argument("--feedback-control-root", type=Path)
    parser.add_argument("--feedback-start-step", type=int, default=0)
    parser.add_argument("--feedback-query-pool-size", type=int, default=0)
    parser.add_argument("--feedback-validation-gate", type=Path)
    parser.add_argument("--feedback-lookahead-steps", type=int, default=128)
    parser.add_argument("--single-query", action="store_true", help="Explicit unpaired diagnostic")
    parser.add_argument("--base-model", type=Path)
    parser.add_argument("--resume-from-checkpoint", type=Path)
    parser.add_argument("--max-steps", type=int, default=50000)
    parser.add_argument("--global-batch-size", type=int, default=132)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=7e-5)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--compile-dit", action="store_true", help="Compile the action DiT blocks with Inductor")
    parser.add_argument("--ddp-bucket-cap-mb", type=int, help="DDP gradient bucket capacity in MiB")
    parser.add_argument("--tf32", action="store_true", default=None, help="Enable TF32 matmul")
    parser.add_argument("--logging-steps", type=int, default=10)
    parser.add_argument("--save-steps", type=int, default=5000)
    parser.add_argument("--augmentation-config", type=Path)
    parser.add_argument("--swanlab-project")
    parser.add_argument("--swanlab-run")
    parser.add_argument("--wandb-project", help="Enable rank-zero W&B metrics")
    parser.add_argument("--wandb-run")
    parser.add_argument(
        "--no-augmentation", action="store_true", help="Explicit clean baseline for A/B tests"
    )
    parser.add_argument(
        "--backbone",
        choices=["gr00t", "psi0", "pi05"],
        default=json.loads((profile_dir / "backbone.json").read_text())["backbone"],
    )
    parser.add_argument("--processor-path", type=Path)
    parser.add_argument(
        "--action-head-base",
        type=Path,
        help="GR00T checkpoint supplying the identical shared DiT; required for Psi0/Pi0.5",
    )
    parser.add_argument("--vlm-config", type=Path)
    parser.set_defaults(
        camera_spatial=True,
        feedback_start_step=5000,
        global_batch_size=132,
        workers=8,
        save_steps=5000,
    )
    args = parser.parse_args()
    if args.ddp_bucket_cap_mb is not None and args.ddp_bucket_cap_mb < 1:
        parser.error("DDP bucket capacity must be positive")
    if not args.prepare_only and (profile_dir / "DO_NOT_START_TRAINING").exists():
        parser.error("Owner architecture review pending; no learner may start")
    if (
        args.backbone
        != json.loads((profile_dir / "backbone.json").read_text())["backbone"]
    ):
        parser.error("Use the selected native backbone repository/environment")
    if args.camera_spatial and not args.single_query and args.feedback_query_pool_size:
        parser.error("Paired training uses exact future demand; disable --feedback-query-pool-size")
    if not args.prepare_only and "RAVENNA_REPO" in os.environ and os.environ.get("RANK", "0") == "0":
        from g1_reference_spatial.ravenna_run import record_training

        with record_training(args):
            run(args, parser)
    else:
        run(args, parser)


def run(args, parser):
    _, calibration_hash = load_camera_calibration(args.calibration)
    dataset_type, normalizer_type, initializer = (
        WorkhorseDataset,
        WorkhorseNormalizer,
        initialize_workhorse_from_groot,
    )
    if args.camera_spatial:
        from g1_reference_spatial.dataset import (
            CameraSpatialDataset,
            CameraSpatialNormalizer,
            initialize_camera_spatial,
        )

        dataset_type, normalizer_type, initializer = (
            CameraSpatialDataset,
            CameraSpatialNormalizer,
            initialize_camera_spatial,
        )
    data = dataset_type(args.manifest, calibration_sha256=calibration_hash)
    args.output.mkdir(parents=True, exist_ok=True)
    prefix = "camera_spatial" if args.camera_spatial else "workhorse"
    stats_name = prefix + "_normalization.json"
    augmentation_name = prefix + "_augmentation.json"
    stats_path = args.output / stats_name
    from g1_reference_spatial.augmentation import WorkhorseAugmentationConfig

    augmentation = (
        WorkhorseAugmentationConfig.from_json(args.augmentation_config)
        if args.augmentation_config
        else WorkhorseAugmentationConfig()
    )
    if args.camera_spatial:
        from dataclasses import replace

        augmentation = replace(augmentation, joint_measurement_noise_probability=0)
    if args.prepare_only:
        prepare_statistics(
            data,
            normalizer_type,
            augmentation,
            manifest=args.manifest,
            calibration=args.calibration,
            calibration_hash=calibration_hash,
            output=args.output,
            stats_path=stats_path,
            camera_spatial=args.camera_spatial,
        )
        return
    if not stats_path.is_file() or not args.base_model or not args.base_model.is_dir():
        parser.error("Run preparation first and provide an existing --base-model directory")
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if args.global_batch_size % world_size and (not args.camera_spatial or args.single_query):
        parser.error("global batch must be divisible by DDP world size")
    normalizer = normalizer_type(json.loads(stats_path.read_text()))
    resume_state = None
    if args.resume_from_checkpoint:
        if not args.camera_spatial:
            parser.error("Full-state resume here requires the explicit camera-Spatial contract")
        from g1_reference_spatial.resume import validate_camera_resume

        resume_state = validate_camera_resume(
            args.resume_from_checkpoint,
            world_size=world_size,
            calibration_hash=calibration_hash,
            normalizer_hash=normalizer.fingerprint(),
        )
        if resume_state["global_step"] >= args.max_steps:
            parser.error("Resume checkpoint already reached the configured total target")
    if (
        not args.camera_spatial
        and not args.no_augmentation
        and augmentation.probability > 0
        and augmentation.joint_measurement_noise_probability > 0
    ):
        normalizer.validate_joint_noise_scales(
            augmentation.wrist_measurement_noise_std_rad,
            augmentation.finger_measurement_noise_std_rad,
        )
    if not args.no_augmentation:
        data.enable_augmentation(args.calibration, augmentation)
    if data.augmenter is not None:
        augmentation = data.augmenter.config
    augmentation_record = dict(
        enabled=not args.no_augmentation,
        config=augmentation.to_dict(),
        logic="workhorse_backward_history_plus_joint_sensing",
        legacy_state_noise=False,
        previous_noise=False,
        clean_future_targets=not args.camera_spatial,
        clean_current_camera_and_geometry=not args.camera_spatial,
        clean_actual_camera_anchor=True,
    )

    if args.camera_spatial:
        loss_path = args.output / "camera_spatial_loss_normalization.json"
        from g1_reference_spatial.feedback import save_json

        if not loss_path.exists() or json.loads(loss_path.read_text()).get("recipe") != CAMERA_LOSS_RECIPE:
            save_json(loss_path, camera_loss_recipe())
        data.loss_scales = None
        augmentation_record.update(
            logic="world_common_body_xyz_so3_walk_then_measured_camera_heading_v1",
            previous_noise=False,
            reference_observation_noise=dict(
                probability=0.8,
                history_correlation=0.8,
                rotation_sigma_rad=0.0,
                history_walk=__import__(
                    "g1_reference_spatial.history_walk_profile", fromlist=["contract"]
                ).contract(),
                wrist_sigma_rad=0.01,
                finger_sigma_rad=0.02,
                clip_std=3,
                position_white_noise=False,
            ),
            walk_fields=["world_sixpoint_positions", "world_sixpoint_rotations"]
            + (
                ["historical_RGBD_images"]
                if data.augmenter and data.augmenter.config.image_random_walk
                else []
            ),
            image_random_walk=bool(data.augmenter and data.augmenter.config.image_random_walk),
            image_geometric_policy="recorded RGB preserved in state-only mode; existing photometric unchanged",
            walk_before_unified_reference_anchor=True,
            query_anchor_source="measured_input_camera_groundXY_optical_forward_heading",
            state_shape=[10, 62],
            image_shape=[3, len(data.rows[0]["images"]), 320, 320, 3],
            state_dropout_probability=0.2,
            previous_mixture=dict(
                model=quota.model_limit(),
                dropout=0.0,
                random_walk=0.0,
                gt=1.0 - quota.model_limit(),
            ),
            temporal_total_fraction_cap=0.20,
            loss_recipe=CAMERA_LOSS_RECIPE,
            query_pairs=not args.single_query,
            global_query_pairs=args.global_batch_size if not args.single_query else None,
            global_query_observations=args.global_batch_size * (1 if args.single_query else 2),
            gt_blend_start_tick=15,
            gt_blend_full_tick=30,
            derivative_reference="same detached previous-to-GT blended trajectory",
            temporal_recipe=json.loads(
                (Path(__file__).resolve().with_name("rtc_native_config.json")).read_text()
            ),
            supervision_reference="ALL branches:RTC0:15 unscored,C2blend15:30,GT30:45; GT previous equals GT, model previous is detached aligned prediction",
            previous_target_source="cleanGT or anchor-corrected model feedback; no previous augmentation",
            paired_flow_time=True,
            rotation_flow_source="identity",
            independent_continuity_loss=False,
            cross_query_consistency=False,
            derivative_boundary_context="RTC ticks13/14 included, scored endpoints start15",
            derivative_orders=[1, 2],
            rotation_derivatives="SO3 spatial increments and increment differences",
            adjacent_rotation_smooth_weight=0.0,
            adjacent_rotation_smooth_formula="mean((1-abs(quat_dot))**2)",
        )
        if not args.feedback_root and not args.no_augmentation:
            parser.error("Camera-Spatial augmented training requires --feedback-root")
        if args.feedback_root:
            from g1_reference_spatial.feedback import CameraPreviousStore, save_json

            namespace = hashlib.sha256(
                (
                    str(args.output.resolve())
                    + json.dumps(configured_sampling(), sort_keys=True)
                    + calibration_hash
                    + normalizer.fingerprint()
                    + hashlib.sha256(args.manifest.read_bytes()).hexdigest()
                    + hashlib.sha256(loss_path.read_bytes()).hexdigest()
                ).encode()
            ).hexdigest()
            data.feedback = CameraPreviousStore(
                args.feedback_root,
                namespace=namespace,
                control_root=args.feedback_control_root,
                start_step=args.feedback_start_step,
                readiness_gate=args.feedback_validation_gate,
                query_pool=args.feedback_query_pool_size > 0,
            )
            data.feedback.exact_demand = not args.single_query
            save_json(
                args.output / "feedback_profile.json",
                dict(
                    root=str(args.feedback_root.resolve()),
                    namespace=namespace,
                    max_checkpoint_age_steps=6500,
                    target_model_fraction=quota.model_limit(),
                    previous_selection=quota.contract(),
                    injection_start_step=args.feedback_start_step,
                    query_pool_size=args.feedback_query_pool_size,
                    exact_future_demand=not args.single_query,
                    lookahead_steps=args.feedback_lookahead_steps,
                    global_query_pairs=args.global_batch_size if not args.single_query else None,
                    world_size=world_size,
                    sampler_seed=42,
                    query_sampling=configured_sampling(),
                    training_max_steps=args.max_steps,
                    backbone_kind=args.backbone,
                    loss_recipe=CAMERA_LOSS_RECIPE,
                    control_root=str(data.feedback.control_root.resolve()),
                    validation_gate=str(args.feedback_validation_gate.resolve())
                    if args.feedback_validation_gate
                    else None,
                    manifest_sha256=hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
                    normalization_sha256=normalizer.fingerprint(),
                    calibration_sha256=calibration_hash,
                    contract=data.contract.to_dict(),
                ),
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
    if (args.output / "camera_parameters.json").read_bytes() != args.calibration.read_bytes():
        raise ValueError("Prepared and training calibration differ")
    prepared_contract = json.loads((args.output / "data_contract.json").read_text())
    if prepared_contract["manifest"] != str(args.manifest.resolve()) or prepared_contract[
        "queries"
    ] != len(data):
        raise ValueError("Prepared and training query manifest differ")
    with (args.output / "model_initialization.lock").open("a") as initialization_lock:
        fcntl.flock(initialization_lock, fcntl.LOCK_EX)
        if args.backbone == "gr00t":
            from gr00t.model.gr00t_n1d7.gr00t_n1d7 import Gr00tN1d7
            from gr00t.model.gr00t_n1d7.processing_gr00t_n1d7 import Gr00tN1d7Processor

            model = Gr00tN1d7.from_pretrained(
                str(args.resume_from_checkpoint or args.base_model),
                local_files_only=True,
                torch_dtype=torch.float32 if resume_state else torch.bfloat16,
            )
            if resume_state is None:
                migration = initializer(
                    model,
                    calibration_sha256=calibration_hash,
                    normalization_sha256=normalizer.fingerprint(),
                )
            else:
                from g1_reference_spatial.resume import restore_saved_backbone_precision

                restored = restore_saved_backbone_precision(model, args.resume_from_checkpoint)
                migration = dict(
                    resume=str(args.resume_from_checkpoint),
                    step=resume_state["global_step"],
                    full_optimizer_scheduler_rng=True,
                    restored_backbone_dtypes=restored,
                    no_head_reinitialization=True,
                )
            model.backbone.requires_grad_(False).eval()
            model.action_head.float().requires_grad_(True)
            model.action_head.state_encoder.requires_grad_(False)
            processor = Gr00tN1d7Processor.from_pretrained(
                str(args.base_model), local_files_only=True
            )
        else:
            from g1_reference_spatial.native import initialize, load_checkpoint

            if resume_state is not None:
                model, processor = load_checkpoint(args.resume_from_checkpoint)
                if model.config.backbone_kind != args.backbone:
                    raise ValueError("Resume checkpoint belongs to another native backbone")
                migration = dict(
                    resume=str(args.resume_from_checkpoint),
                    step=resume_state["global_step"],
                    full_optimizer_scheduler_rng=True,
                    no_head_reinitialization=True,
                )
            else:
                if not args.action_head_base:
                    parser.error(
                        "Psi0/Pi0.5 require --action-head-base pointing to the same GR00T checkpoint"
                    )
                if not args.processor_path:
                    parser.error("Native backbone requires --processor-path")
                model, processor, migration = initialize(
                    args.backbone,
                    args.base_model,
                    args.processor_path,
                    calibration_hash=calibration_hash,
                    normalizer_hash=normalizer.fingerprint(),
                    vlm_config_path=args.vlm_config,
                    action_head_base=args.action_head_base,
                )
            model.finalize_trainable()
        for config in (model.config, model.action_head.config):
            from g1_reference_spatial.trajectory_supervision import configure_supervision

            configure_supervision(config)
            config.g1_reference_spatial_previous_model_fraction = quota.model_limit()
            config.g1_camera_loss_recipe = "rtc15-single-blend-pose-derivatives-v1"
            config.g1_spatial_unified_temporal_max_total_fraction = 0.20
    if args.compile_dit:
        # Compile the repeated blocks in place so DDP and checkpoint names
        # keep referring to the same trainable tensors across resume.
        compile_dit_blocks(model.action_head.model)
    data.processor = processor
    data.normalizer = normalizer
    if int(os.environ.get("RANK", "0")) == 0:
        (args.output / "architecture_migration.json").write_text(
            json.dumps(migration, indent=2) + "\n"
        )
        (args.output / augmentation_name).write_text(
            json.dumps(augmentation_record, indent=2) + "\n"
        )
    training_args = TrainingArguments(
        output_dir=str(args.output),
        max_steps=args.max_steps,
        per_device_train_batch_size=(
            (args.global_batch_size + world_size - 1) // world_size
            if args.camera_spatial and not args.single_query
            else args.global_batch_size // world_size
        ),
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        warmup_steps=1000,
        lr_scheduler_type="cosine",
        optim="adamw_torch_fused",
        bf16=True,
        tf32=args.tf32,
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
        ddp_find_unused_parameters=True,
        ddp_bucket_cap_mb=args.ddp_bucket_cap_mb,
    )

    def save_runtime_artifacts(target):
        target.mkdir(parents=True, exist_ok=True)
        for name in (
            stats_name,
            "camera_parameters.json",
            "data_contract.json",
            "architecture_migration.json",
            augmentation_name,
        ):
            shutil.copy2(args.output / name, target / name)
        if (args.output / "feedback_profile.json").exists():
            shutil.copy2(args.output / "feedback_profile.json", target / "feedback_profile.json")
        if args.camera_spatial:
            shutil.copy2(
                args.output / "camera_spatial_loss_normalization.json",
                target / "camera_spatial_loss_normalization.json",
            )
        processor.save_pretrained(target)
        if args.camera_spatial:
            from g1_reference_spatial.feedback import save_json

            save_json(
                target / "CAMERA_RUNTIME_READY.json",
                dict(
                    contract=data.contract.to_dict(),
                    calibration_sha256=calibration_hash,
                    normalization_sha256=normalizer.fingerprint(),
                ),
            )

    class SaveCameraContract(TrainerCallback):
        def __init__(self):
            self.last_time = time.monotonic()
            self.last_step = 0
            self.reported_compilation = False

        def on_epoch_begin(self, arguments, state, control, **kwargs):
            if args.camera_spatial:
                data.epoch.value = int(state.epoch or 0)

        def on_step_end(self, arguments, state, control, **kwargs):
            if args.camera_spatial:
                from g1_reference_spatial.pairs import camera_checkpoint_step_end

                camera_checkpoint_step_end(
                    data.feedback,
                    step=state.global_step,
                    start_step=args.feedback_start_step,
                    world_process_zero=state.is_world_process_zero,
                    control=control,
                )

        def on_train_begin(self, arguments, state, control, **kwargs):
            self.last_time, self.last_step = time.monotonic(), state.global_step
            if state.is_world_process_zero and (args.compile_dit or args.ddp_bucket_cap_mb):
                print("RAVENNA_ACCELERATION " + json.dumps({
                    "step": state.global_step,
                    "compile_dit_blocks": args.compile_dit,
                    "backend": torch.distributed.get_backend() if torch.distributed.is_initialized() else None,
                    "nccl_buffer_bytes": os.getenv("NCCL_BUFFSIZE"),
                    "ddp_bucket_cap_mib": args.ddp_bucket_cap_mb,
                    "tf32": args.tf32,
                }), flush=True)
            if args.camera_spatial and data.feedback and state.is_world_process_zero:
                data.feedback.write_training_step(state.global_step)
            if resume_state is not None:
                optimizer = kwargs["optimizer"]
                steps = [int(v["step"].item()) for v in optimizer.state.values() if "step" in v]
                expected = int(resume_state["global_step"])
                if (
                    state.global_step != expected
                    or not steps
                    or min(steps) != expected
                    or max(steps) != expected
                ):
                    raise ValueError("Full-state resume did not restore the optimizer step")
                saved = torch.load(
                    args.resume_from_checkpoint / "scheduler.pt",
                    map_location="cpu",
                    weights_only=True,
                )
                actual = kwargs["lr_scheduler"].state_dict()
                if actual["last_epoch"] != saved["last_epoch"]:
                    raise ValueError("Resume changed scheduler position")
                if any(
                    abs(group["lr"] - lr) > 1e-12
                    for group, lr in zip(optimizer.param_groups, saved["_last_lr"])
                ):
                    raise ValueError("Resume changed saved learning rate")
                if state.is_world_process_zero:
                    (args.output / "RESUME_VERIFIED.json").write_text(
                        json.dumps(
                            dict(
                                checkpoint=str(args.resume_from_checkpoint),
                                step=expected,
                                optimizer_min_step=min(steps),
                                optimizer_max_step=max(steps),
                                scheduler_last_epoch=actual["last_epoch"],
                                learning_rates=saved["_last_lr"],
                                global_query_pairs=args.global_batch_size,
                                global_observations=2 * args.global_batch_size,
                                no_head_reinitialization=True,
                            ),
                            indent=2,
                        )
                    )

        def on_log(self, arguments, state, control, logs=None, **kwargs):
            if state.is_world_process_zero and logs:
                now = time.monotonic()
                if state.global_step > self.last_step:
                    step_count = state.global_step - self.last_step
                    logs["seconds_per_step"] = (now - self.last_time) / step_count
                    logs["steps_in_log_interval"] = step_count
                    if args.compile_dit and not self.reported_compilation:
                        from torch._dynamo.utils import counters

                        print("RAVENNA_COMPILED_GRAPHS " + json.dumps({
                            "step": state.global_step,
                            "unique_graphs": counters["stats"]["unique_graphs"],
                        }), flush=True)
                        self.reported_compilation = True
                print(json.dumps(dict(logs, step=state.global_step)), flush=True)
                self.last_time, self.last_step = now, state.global_step

        def on_save(self, arguments, state, control, **kwargs):
            if state.is_world_process_zero:
                save_runtime_artifacts(
                    Path(arguments.output_dir) / f"checkpoint-{state.global_step}"
                )

    class WorkhorseTrainer(Trainer):
        def _wrap_model(self, model, *positional, **kwargs):
            wrapped = super()._wrap_model(model, *positional, **kwargs)
            handler = self.accelerator.ddp_handler
            if args.ddp_bucket_cap_mb is not None and handler is not None:
                handler.gradient_as_bucket_view = True
            return wrapped

        def _load_optimizer_and_scheduler(self, checkpoint):
            super()._load_optimizer_and_scheduler(checkpoint)
            migration_path = Path(checkpoint) / "history3_migration.json" if checkpoint else None
            if migration_path is None or not migration_path.exists():
                return
            migration = json.loads(migration_path.read_text())
            indices = migration["source_state_indices"]
            mapped = []
            for name, parameter in self.model.named_parameters():
                state = self.optimizer.state.get(parameter, {})
                for key in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                    value = state.get(key)
                    if value is None or value.shape == parameter.shape:
                        continue
                    if not name.endswith("g1_spatial_conditioner.time_embedding"):
                        raise ValueError("Unexpected optimizer shape mismatch: " + name)
                    if value.shape[1] != 13 or parameter.shape[1] != 3:
                        raise ValueError("Unexpected history time-embedding dimensions")
                    state[key] = value[:, indices].contiguous()
                    mapped.append(name + ":" + key)
            if self.is_world_process_zero():
                (args.output / "OPTIMIZER_HISTORY_MIGRATION.json").write_text(
                    json.dumps(
                        dict(mapped=mapped, source_indices=indices, other_moments_unchanged=True)
                    )
                )

        def _load_rng_state(self, checkpoint):
            super()._load_rng_state(checkpoint)
            if args.resume_from_checkpoint:
                (args.output / f"RNG_RESUME_RANK{self.args.process_index}.json").write_text(
                    json.dumps(
                        dict(
                            checkpoint=str(checkpoint),
                            rank=self.args.process_index,
                            native_rng_loader_completed=True,
                        )
                    )
                )

        def _get_train_sampler(self, train_dataset=None):
            if args.camera_spatial and not args.single_query:
                from g1_reference_spatial.pairs import CameraPairDemandSampler

                return CameraPairDemandSampler(
                    train_dataset if train_dataset is not None else self.train_dataset,
                    global_pairs=args.global_batch_size,
                    feedback=data.feedback,
                    seed=self.args.seed,
                    rank=self.args.process_index,
                    world_size=world_size,
                    lookahead_steps=args.feedback_lookahead_steps,
                )
            return super()._get_train_sampler(train_dataset)

        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            if args.camera_spatial and not args.single_query:
                from g1_reference_spatial.pairs import bind_demand_previous

                bind_demand_previous(
                    inputs["inputs"], data, data.feedback, training_step=self.state.global_step
                )
            # GR00T returns BatchFeature (a Mapping, not a built-in dict).
            # Generic Trainer otherwise treats it as a tuple and indexes [0].
            # Keep the head's exact per-sample mean; there is no legacy loss.
            target_model = model.module if hasattr(model, "module") else model
            target_model.action_head._g1_spatial_trainer_global_step = self.state.global_step
            outputs = dict(model(**inputs))
            loss = outputs["loss"]
            if args.camera_spatial:
                metrics = dict(outputs.get("loss_metrics", {}))
                observed = inputs["inputs"]
                if (
                    data.feedback is not None
                    and data.feedback.exact_demand
                    and not quota.enabled()
                    and self.state.global_step >= data.feedback.start_step
                ):
                    request = observed["camera_feedback_requested"].flatten().float()
                    source = observed["camera_previous_source"].flatten()
                    weight = observed.get("camera_sample_weight", torch.ones_like(request))
                    requested = (request > 0.5).float() * weight.flatten()
                    metrics["metric/previous/requests_per_batch"] = requested.sum()
                    metrics["metric/previous/fallbacks_per_batch"] = (requested * (source != 0)).sum()
                for name in [
                    "applied",
                    "state_walk",
                    "image_walk",
                    "attempts",
                    "border",
                    "invalid",
                    "translation_sq",
                    "rotation_sq",
                ]:
                    value = observed.get("camera_augmentation_" + name)
                    if value is not None:
                        weight = observed.get(
                            "camera_sample_weight", torch.ones_like(value)
                        ).float()
                        metrics["metric/augmentation/" + name] = (
                            value.float() * weight
                        ).sum() / weight.sum().clamp_min(1)
                if not hasattr(self, "camera_metrics"):
                    self.camera_metrics = {}
                for key, value in metrics.items():
                    self.camera_metrics.setdefault(key, []).append(value.detach())
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite clean Workhorse flow loss")
            return (loss, outputs) if return_outputs else loss

        def log(self, logs, *positional, **kwargs):
            if args.camera_spatial and not args.single_query:
                logs["metric/batch/query_pairs"] = args.global_batch_size
                logs["metric/batch/query_observations"] = 2 * args.global_batch_size
                logs["metric/batch/padded_query_pairs"] = (
                    (args.global_batch_size + world_size - 1) // world_size * world_size
                )
            if args.camera_spatial and getattr(self, "camera_metrics", None):
                keys = sorted(self.camera_metrics)
                values = torch.stack(
                    [torch.stack(self.camera_metrics[key]).float().mean() for key in keys]
                )
                # One collective / CPU transfer for the same ordered metrics,
                # rather than a separate synchronization for every loss term.
                gpu = self.accelerator.device.type == "cuda"
                if gpu:
                    peak_mib = torch.cuda.max_memory_allocated() / (1024**2)
                    values = torch.cat((values, values.new_tensor([peak_mib])))
                gathered = self.accelerator.gather(values[None])
                logs.update(zip(keys, gathered[:, :len(keys)].mean(0).cpu().tolist()))
                if gpu:
                    logs["peak_gpu_allocated_mib"] = gathered[:, -1].max().item()
                if "metric/previous/requests_per_batch" in logs:
                    requests = logs["metric/previous/requests_per_batch"] * world_size
                    fallbacks = logs.pop("metric/previous/fallbacks_per_batch") * world_size
                    logs["metric/previous/requests_per_batch"] = requests
                    if requests:
                        logs["metric/previous/fallback_rate"] = fallbacks / requests
                if "metric/augmentation/translation_sq" in logs:
                    logs["metric/augmentation/translation_rms_cm"] = (
                        100 * max(0.0, logs["metric/augmentation/translation_sq"]) ** 0.5
                    )
                    logs["metric/augmentation/rotation_rms_deg"] = (
                        max(0.0, logs["metric/augmentation/rotation_sq"]) ** 0.5
                    )
                self.camera_metrics.clear()
            return super().log(logs, *positional, **kwargs)

    train_dataset = data
    if args.camera_spatial and not args.single_query:
        from g1_reference_spatial.pairs import CameraSpatialQueryPairs

        train_dataset = CameraSpatialQueryPairs(data)
    callbacks = [SaveCameraContract()]
    if os.environ.get("CAMERA_LR_EXTENSION_PROFILE"):
        from g1_reference_spatial.owner_lr_tail import OwnerLRTail

        callbacks.append(
            OwnerLRTail(os.environ["CAMERA_LR_EXTENSION_PROFILE"], resume_state["global_step"])
        )

    if args.swanlab_project:
        from g1_reference_spatial.swanlab_logging import SpatialSwanLabCallback

        callbacks.append(
            SpatialSwanLabCallback(
                project=args.swanlab_project, experiment_name=args.swanlab_run, output=args.output
            )
        )
    if args.wandb_project:
        from g1_reference_spatial.wandb_logging import make_callback

        callbacks.append(
            make_callback(TrainerCallback, project=args.wandb_project, name=args.wandb_run)
        )
    trainer = WorkhorseTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        data_collator=model.collator,
        callbacks=callbacks,
    )
    if args.camera_spatial and data.feedback is not None:
        bootstrap_step = resume_state["global_step"] if resume_state is not None else 0
        bootstrap = args.output / f"checkpoint-{bootstrap_step}"
        same_checkpoint = (
            resume_state is not None and bootstrap.resolve() == args.resume_from_checkpoint.resolve()
        )
        if bootstrap.exists() and not same_checkpoint:
            raise FileExistsError(
                "Use a fresh run; do not overwrite an existing producer bootstrap"
            )
        # All ranks must finish the existence check before rank0 creates it.
        trainer.accelerator.wait_for_everyone()
        if not same_checkpoint:
            trainer.save_model(str(bootstrap))
        if trainer.is_world_process_zero():
            if not same_checkpoint:
                save_runtime_artifacts(bootstrap)
                if resume_state is not None:
                    (bootstrap / "RESUME_SOURCE.json").write_text(json.dumps(migration, indent=2))
            data.feedback.write_training_step(bootstrap_step)
        trainer.accelerator.wait_for_everyone()
    trainer.train(resume_from_checkpoint=str(args.resume_from_checkpoint) if resume_state else None)
    trainer.save_model(str(args.output / "final"))
    if trainer.is_world_process_zero():
        save_runtime_artifacts(args.output / "final")


if __name__ == "__main__":
    main()
