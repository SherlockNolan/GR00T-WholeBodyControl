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

import json
import logging
import os
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoProcessor

from gr00t.configs.base_config import Config
from gr00t.configs.model.gr00t_n1d7 import Gr00tN1d7Config
from gr00t.data.dataset.factory import DatasetFactory
from gr00t.model.base.model_pipeline import ModelPipeline
from gr00t.model.gr00t_n1d7.gr00t_n1d7 import Gr00tN1d7
from gr00t.model.gr00t_n1d7.processing_gr00t_n1d7 import Gr00tN1d7Processor
from gr00t.model.registry import register_model
from gr00t.utils.dist_utils import run_or_wait_on_rank0


# Convert tensors to lists for JSON serialization
def convert_tensors_to_lists(obj):
    """Recursively convert tensors to lists in nested dictionaries/lists."""
    if torch.is_tensor(obj) or isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {key: convert_tensors_to_lists(value) for key, value in obj.items()}
    elif isinstance(obj, (list, tuple)):
        return [convert_tensors_to_lists(item) for item in obj]
    else:
        return obj


class Gr00tN1d7Pipeline(ModelPipeline):
    model_class = Gr00tN1d7
    processor_class = Gr00tN1d7Processor

    def __init__(self, config: Config, save_cfg_dir: Path):
        super().__init__(config)
        self.save_cfg_dir = save_cfg_dir

        # Build transformers loading kwargs from training config
        transformers_loading_kwargs = {
            "trust_remote_code": self.config.training.transformers_trust_remote_code,
            "local_files_only": self.config.training.transformers_local_files_only,
        }
        if self.model_config.model_revision is not None:
            transformers_loading_kwargs["revision"] = self.model_config.model_revision
        if self.config.training.transformers_cache_dir is not None:
            transformers_loading_kwargs["cache_dir"] = self.config.training.transformers_cache_dir
        if self.config.training.transformers_access_token is not None:
            transformers_loading_kwargs["token"] = self.config.training.transformers_access_token

        self.transformers_loading_kwargs = transformers_loading_kwargs

    @property
    def model_config(self):
        return self.config.model

    def setup(self):
        self.model = self._create_model()
        self.train_dataset, self.eval_dataset = self._create_dataset(self.save_cfg_dir)
        self.data_collator = self._create_collator()

    def _create_model(self):
        """Setup model with proper vocabulary expansion."""
        # Optional shared-host admission: serialize checkpoint materialization.
        # Release before any distributed collective so other ranks can enter.
        initialization_lock = None
        lock_path = os.environ.get("GROOT_MODEL_INITIALIZATION_LOCK")
        if lock_path:
            import fcntl
            import subprocess
            import time

            initialization_lock = open(lock_path, "a")
            fcntl.flock(initialization_lock.fileno(), fcntl.LOCK_EX)
            healthy = 0
            while healthy < 3:
                row = (
                    subprocess.check_output(["vmstat", "1", "2"], text=True)
                    .splitlines()[-1]
                    .split()
                )
                ok = (
                    100 - int(row[14]) < 60
                    and int(row[0]) < os.cpu_count()
                    and int(row[1]) < 8
                    and os.getloadavg()[0] < os.cpu_count()
                )
                healthy = healthy + 1 if ok else 0
                if not ok:
                    time.sleep(5)
        skip_weight_loading = getattr(self.config.training, "skip_weight_loading", False)
        if self.config.training.start_from_checkpoint is not None and not skip_weight_loading:
            allow_g1_spatial_mismatch = bool(
                getattr(self.config.model, "use_g1_spatial_ref_head", False)
            )
            if allow_g1_spatial_mismatch:
                model, loading_info = AutoModel.from_pretrained(
                    self.config.training.start_from_checkpoint,
                    config=self.config.model,
                    transformers_loading_kwargs=self.transformers_loading_kwargs,
                    output_loading_info=True,
                    ignore_mismatched_sizes=True,
                    **self.transformers_loading_kwargs,
                )
            else:
                model, loading_info = AutoModel.from_pretrained(
                    self.config.training.start_from_checkpoint,
                    tune_llm=self.config.model.tune_llm,
                    tune_visual=self.config.model.tune_visual,
                    tune_projector=self.config.model.tune_projector,
                    tune_diffusion_model=self.config.model.tune_diffusion_model,
                    tune_vlln=self.config.model.tune_vlln,
                    state_dropout_prob=self.config.model.state_dropout_prob,
                    backbone_trainable_params_fp32=self.config.model.backbone_trainable_params_fp32,
                    load_bf16=self.config.model.load_bf16,
                    transformers_loading_kwargs=self.transformers_loading_kwargs,
                    output_loading_info=True,
                    **self.transformers_loading_kwargs,
                )

            missing_keys = loading_info.get("missing_keys", [])
            mask_token_missing = any("mask_token" in key for key in missing_keys)
            if mask_token_missing and model.action_head.mask_token is not None:
                with torch.no_grad():
                    model.action_head.mask_token.data.copy_(
                        0.02 * torch.randn_like(model.action_head.mask_token)
                    )
                logging.info("mask_token not in checkpoint - initialized")

            unexpected_keys = loading_info.get("unexpected_keys", [])
            mismatched_keys = loading_info.get("mismatched_keys", [])
            other_missing = [k for k in missing_keys if "mask_token" not in k]
            if allow_g1_spatial_mismatch:
                expected_missing_prefixes = (
                    "action_head.action_decoder.",
                    "action_head.action_decoder.decoders.",
                    "action_head.g1_spatial_conditioner.",
                    "action_head.g1_spatial_previous_chunk_segment_embedding",
                    "action_head.g1_spatial_trigger_classifier.",
                )
                expected_unexpected_prefixes = (
                    "action_head.action_decoder.layer1.",
                    "action_head.action_decoder.layer2.",
                    # Retired request-level and horizon classification heads.
                    # Trigger is now part of the 15-step diffusion trajectory.
                    "action_head.g1_spatial_trigger_classifier.",
                    "action_head.action_decoder.gripper_head.",
                )
                expected_mismatched_prefixes = (
                    "action_head.state_encoder.",
                    "action_head.action_encoder.W1.",
                    "action_head.action_decoder.",
                    "action_head.g1_spatial_conditioner.",
                    "action_head.g1_spatial_previous_chunk_segment_embedding",
                    "action_head.g1_spatial_trigger_classifier.",
                )

                def key_name(key):
                    return str(key[0] if isinstance(key, (list, tuple)) and key else key)

                ignored_missing = [
                    key
                    for key in other_missing
                    if key_name(key).startswith(expected_missing_prefixes)
                ]
                ignored_unexpected = [
                    key
                    for key in unexpected_keys
                    if key_name(key).startswith(expected_unexpected_prefixes)
                ]
                ignored_mismatched = [
                    key
                    for key in mismatched_keys
                    if key_name(key).startswith(expected_mismatched_prefixes)
                ]
                other_missing = [
                    key
                    for key in other_missing
                    if not key_name(key).startswith(expected_missing_prefixes)
                ]
                unexpected_keys = [
                    key
                    for key in unexpected_keys
                    if not key_name(key).startswith(expected_unexpected_prefixes)
                ]
                mismatched_keys = [
                    key
                    for key in mismatched_keys
                    if not key_name(key).startswith(expected_mismatched_prefixes)
                ]
                if ignored_missing or ignored_unexpected or ignored_mismatched:
                    logging.info(
                        "Ignored expected G1 spatial action-head checkpoint differences: "
                        "missing=%d unexpected=%d mismatched=%d",
                        len(ignored_missing),
                        len(ignored_unexpected),
                        len(ignored_mismatched),
                    )
            errors = []
            if other_missing:
                errors.append(f"Missing keys ({len(other_missing)}): {other_missing}")
            if unexpected_keys:
                errors.append(f"Unexpected keys ({len(unexpected_keys)}): {unexpected_keys}")
            if mismatched_keys:
                errors.append(f"Mismatched keys ({len(mismatched_keys)}): {mismatched_keys}")
            if errors:
                raise RuntimeError(
                    "Checkpoint weight mismatch for "
                    f"{self.config.training.start_from_checkpoint}:\n" + "\n".join(errors)
                )

            if allow_g1_spatial_mismatch:
                missing_names = [key_name(key) for key in missing_keys]
                mismatched_names = [
                    key_name(key) for key in loading_info.get("mismatched_keys", [])
                ]
                if any(
                    name.startswith("action_head.g1_spatial_conditioner.")
                    for name in missing_names + mismatched_names
                ):
                    model.action_head.g1_spatial_conditioner.reset_parameters()
                    logging.info("Initialized missing G1 spatial conditioner parameters")
                missing_other_decoder = [
                    name
                    for name in missing_names
                    if name.startswith("action_head.action_decoder.")
                    and not name.startswith("action_head.action_decoder.extra_head.")
                ]
                if missing_other_decoder:
                    model.action_head.action_decoder.reset_parameters()
                    logging.info("Initialized missing G1 spatial decoder parameters")
                elif any(
                    name.startswith("action_head.action_decoder.extra_head.")
                    for name in missing_names + mismatched_names
                ):
                    model.action_head.action_decoder.reset_extra_head_parameters()
                    logging.info("Initialized upgraded G1 wrist/hand-joint flow decoder")
                if any(
                    name.startswith("action_head.action_encoder.W1.") for name in mismatched_names
                ):
                    model.action_head.action_encoder.W1.reset_parameters()
                    logging.info("Initialized mismatched G1 action encoder input parameters")
                if any(
                    name.startswith("action_head.g1_spatial_previous_chunk_segment_embedding")
                    for name in missing_names + mismatched_names
                ):
                    segment_embedding = (
                        model.action_head.g1_spatial_previous_chunk_segment_embedding
                    )
                    if segment_embedding is None:
                        raise RuntimeError(
                            "checkpoint expects previous-chunk conditioning but the "
                            "action head has no previous-chunk segment embedding"
                        )
                    # ``from_pretrained`` constructs missing parameters under
                    # ``no_init_weights``.  Unlike the conditioner/decoder this
                    # standalone parameter has no reset_parameters() hook, so
                    # leaving it untouched can feed uninitialised (and in bf16,
                    # often non-finite) values into every DiT token.
                    with torch.no_grad():
                        torch.nn.init.normal_(segment_embedding, mean=0.0, std=0.02)
                    logging.info("Initialized missing G1 previous-chunk segment embedding")

            # from_pretrained materialization can reset requires_grad. Reapply
            # the requested finetuning policy after all checkpoint weights exist.
            model.backbone.set_trainable_parameters(
                self.config.model.tune_llm,
                self.config.model.tune_visual,
                self.config.model.tune_top_llm_layers,
            )
            if self.config.model.backbone_trainable_params_fp32:
                model.backbone.cast_trainable_parameters_to_fp32()
            # Non-persistent RoPE buffers are not restored by the checkpoint;
            # rebuild them after the outer HF materialization completes.
            model.backbone._reset_rotary_inv_freq()
            model.action_head.set_trainable_parameters(
                self.config.model.tune_projector,
                self.config.model.tune_diffusion_model,
                self.config.model.tune_vlln,
            )

        else:
            model = self.model_class(
                self.config.model,
                transformers_loading_kwargs=self.transformers_loading_kwargs,
            )

        if os.environ.get("GROOT_FULL_MODEL_FINETUNE") == "1":
            assert self.config.model.tune_llm and self.config.model.tune_visual
            assert self.config.model.tune_projector and self.config.model.tune_diffusion_model

            def audit_first_gradient(name):
                seen = False

                def hook(gradient):
                    nonlocal seen
                    if not seen:
                        assert torch.isfinite(gradient).all(), (
                            f"Nonfinite full-model gradient: {name}"
                        )
                        logging.info(
                            "FULL_MODEL_GRAD %s max_abs=%g",
                            name,
                            gradient.detach().abs().max().item(),
                        )
                        seen = True
                    return gradient

                return hook

            for name, module in (
                ("vision", model.backbone._visual_model()),
                ("language", model.backbone._language_model()),
            ):
                assert module is not None
                assert all(p.requires_grad for p in module.parameters()), f"Partially frozen {name}"
                next(module.parameters()).register_hook(audit_first_gradient(name))
            for group in ("backbone.", "action_head."):
                count = sum(
                    p.numel()
                    for name, p in model.named_parameters()
                    if name.startswith(group) and p.requires_grad
                )
                assert count > 0, f"Full-model finetune unexpectedly froze {group}"
                logging.info("FULL_MODEL_TRAINABLE %s %d", group, count)

        if os.environ.get("G1_ACTION_HEAD_ONLY") == "1":
            if self.config.model.tune_llm or self.config.model.tune_visual:
                raise ValueError("Action-head-only mode must disable visual and language tuning")
            model.backbone.requires_grad_(False)
            model.backbone.eval()
            unexpected = [
                name
                for name, parameter in model.named_parameters()
                if parameter.requires_grad and not name.startswith("action_head.")
            ]
            if unexpected:
                raise RuntimeError(
                    "GR00T action-head-only comparison found trainable non-action parameters: "
                    f"{unexpected[:20]}"
                )
            trainable = [
                name for name, parameter in model.named_parameters() if parameter.requires_grad
            ]
            if not trainable:
                raise RuntimeError(
                    "GR00T action-head-only comparison selected no trainable parameters"
                )
            logging.info("GR00T action-head-only audit passed with %d tensors", len(trainable))
            logging.info(
                "ACTION_HEAD_ONLY_TRAINABLE backbone=0 action_head=%d",
                sum(p.numel() for p in model.action_head.parameters() if p.requires_grad),
            )
            seen = False

            def audit_head_gradient(gradient):
                nonlocal seen
                if not seen:
                    assert torch.isfinite(gradient).all(), "Nonfinite action-head gradient"
                    assert all(
                        p.grad is None and not p.requires_grad for p in model.backbone.parameters()
                    )
                    logging.info(
                        "ACTION_HEAD_ONLY_GRAD finite; backbone_frozen_no_grad; max_abs=%g",
                        gradient.detach().abs().max().item(),
                    )
                    seen = True
                return gradient

            model.action_head.action_encoder.W1.W.register_hook(audit_head_gradient)

        if initialization_lock is not None:
            initialization_lock.close()
        logging.debug(f"Model Config: {model.config}")
        with run_or_wait_on_rank0(label="final_model_config.json write") as is_rank0:
            if is_rank0:
                with open(self.save_cfg_dir / "final_model_config.json", "w") as f:
                    f.write(model.config.to_filtered_json())
        # Print parameter statistics
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        logging.info(f"Total parameters: {total_params:,}")
        logging.info(
            f"Trainable parameters: {trainable_params:,} ({100 * trainable_params / total_params:.2f}%)"
        )
        logging.debug(f"Model architecture: {model}")

        return model

    def _get_statistics(
        self,
    ) -> dict[str, dict[str, dict[str, dict[str, list[float]]]]] | None:
        return None

    def _get_embodiment_id_mapping(self) -> dict[str, int]:
        return None

    def _create_dataset(self, save_cfg_dir: Path):
        """Create appropriate dataset based on task and mode."""
        letter_box_transform = self.model_config.letter_box_transform
        # The action head already performs per-sample state dropout. Applying
        # the same probability again in the processor compounds it (for p=.2,
        # only 64% of samples retain state in both places) and makes paired
        # queries disagree before the consistency objective is evaluated.
        processor_state_dropout_prob = (
            0.0
            if bool(getattr(self.model_config, "use_g1_spatial_ref_head", False))
            else self.model_config.state_dropout_prob
        )
        logging.info("N1.7 letter_box_transform=%s", letter_box_transform)
        if self.config.training.start_from_checkpoint is not None:
            processor = AutoProcessor.from_pretrained(
                self.config.training.start_from_checkpoint,
                # Overrides
                modality_configs=self.config.data.modality_configs,
                replace_modality_configs=True,
                use_percentiles=self.model_config.use_percentiles,
                image_crop_size=self.model_config.image_crop_size,
                image_target_size=self.model_config.image_target_size,
                random_rotation_angle=self.model_config.random_rotation_angle,
                color_jitter_params=self.model_config.color_jitter_params,
                model_name=self.model_config.model_name,
                model_type=self.model_config.backbone_model_type,
                formalize_language=self.model_config.formalize_language,
                apply_sincos_state_encoding=self.model_config.apply_sincos_state_encoding,
                max_state_dim=self.model_config.max_state_dim,
                max_action_dim=self.model_config.max_action_dim,
                max_action_horizon=self.model_config.action_horizon,
                use_albumentations=self.model_config.use_albumentations_transforms,
                extra_augmentation_config=self.model_config.extra_augmentation_config,
                shortest_image_edge=self.model_config.shortest_image_edge,
                crop_fraction=self.model_config.crop_fraction,
                letter_box_transform=letter_box_transform,
                transformers_loading_kwargs=self.transformers_loading_kwargs,
                use_alternate_vl_dit=self.model_config.use_alternate_vl_dit,
                use_relative_action=self.model_config.use_relative_action,
                # State augmentation overrides
                exclude_state=self.model_config.exclude_state,
                state_dropout_prob=processor_state_dropout_prob,
                g1_spatial_state_noise=self.model_config.g1_spatial_state_noise,
                temporal_image_dropout_probs=(
                    self.model_config.g1_spatial_temporal_image_dropout_probs
                    if bool(getattr(self.model_config, "use_g1_spatial_ref_head", False))
                    else None
                ),
                use_mean_std=self.model_config.use_mean_std,
                **self.transformers_loading_kwargs,
            )
        else:
            processor = self.processor_class(
                modality_configs=self.config.data.modality_configs,
                use_percentiles=self.model_config.use_percentiles,
                statistics=self._get_statistics(),  # By default is None, so this will be computed and set later.
                embodiment_id_mapping=self._get_embodiment_id_mapping(),  # By default is None, so this will be set later.
                image_crop_size=self.model_config.image_crop_size,
                image_target_size=self.model_config.image_target_size,
                random_rotation_angle=self.model_config.random_rotation_angle,
                color_jitter_params=self.model_config.color_jitter_params,
                model_name=self.model_config.model_name,
                model_type=self.model_config.backbone_model_type,
                formalize_language=self.model_config.formalize_language,
                max_state_dim=self.model_config.max_state_dim,
                max_action_dim=self.model_config.max_action_dim,
                apply_sincos_state_encoding=self.model_config.apply_sincos_state_encoding,
                max_action_horizon=self.model_config.action_horizon,
                use_albumentations=self.model_config.use_albumentations_transforms,
                extra_augmentation_config=self.model_config.extra_augmentation_config,
                shortest_image_edge=self.model_config.shortest_image_edge,
                crop_fraction=self.model_config.crop_fraction,
                letter_box_transform=letter_box_transform,
                use_relative_action=self.model_config.use_relative_action,
                # State augmentation
                exclude_state=self.model_config.exclude_state,
                state_dropout_prob=processor_state_dropout_prob,
                g1_spatial_state_noise=self.model_config.g1_spatial_state_noise,
                temporal_image_dropout_probs=(
                    self.model_config.g1_spatial_temporal_image_dropout_probs
                    if bool(getattr(self.model_config, "use_g1_spatial_ref_head", False))
                    else None
                ),
                use_mean_std=self.model_config.use_mean_std,
                transformers_loading_kwargs=self.transformers_loading_kwargs,
            )

        logging.debug(
            f"Processor configs for training: {json.dumps({k: str(v) for k, v in vars(processor).items()}, indent=2)}"
        )
        with run_or_wait_on_rank0(label="final_processor_config.json write") as is_rank0:
            if is_rank0:
                with open(self.save_cfg_dir / "final_processor_config.json", "w") as f:
                    json.dump({k: str(v) for k, v in vars(processor).items()}, f, indent=2)

        self.processor = processor
        dataset_factory = DatasetFactory(config=self.config)
        train_dataset, eval_dataset = dataset_factory.build(processor=self.processor)

        with run_or_wait_on_rank0(label="dataset_statistics.json write") as is_rank0:
            if is_rank0:
                stats = train_dataset.get_dataset_statistics()
                stats_dict = convert_tensors_to_lists(stats)
                with open(save_cfg_dir / "dataset_statistics.json", "w") as f:
                    json.dump(stats_dict, f, indent=2)
                logging.info("Saved dataset statistics for inference")

        return train_dataset, eval_dataset

    def _create_collator(self):
        data_collator = self.processor.collator
        return data_collator


register_model(Gr00tN1d7Config, Gr00tN1d7Pipeline)
