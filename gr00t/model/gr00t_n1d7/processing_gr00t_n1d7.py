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

from copy import deepcopy
import json
import logging
import os
from pathlib import Path
import random
import re
from typing import Any, Dict
import warnings

import albumentations as A
import numpy as np
from PIL import Image
import torch
import torchvision.transforms.v2 as transforms
from transformers import AutoProcessor
from transformers.feature_extraction_utils import BatchFeature
from transformers.utils import cached_file

from gr00t.configs.data.embodiment_configs import ModalityConfig
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.interfaces import BaseProcessor
from gr00t.data.state_action.g1_state_noise import augment_ground_state27, validate_state_noise
from gr00t.data.state_action.state_action_processor import StateActionProcessor
from gr00t.data.utils import parse_modality_configs, to_json_serializable

from .g1_stereo_crop import crop_source, validate_profile
from .image_augmentations import (
    apply_with_replay,
    build_image_transformations,
    build_image_transformations_albumentations,
)


try:
    from transformers import Qwen3VLProcessor
except ImportError:
    Qwen3VLProcessor = None

# Suppress protobuf deprecation warnings
warnings.filterwarnings("ignore", category=DeprecationWarning, module="google.protobuf")

logger = logging.getLogger(__name__)


def mean_std_physical_decode_params(
    mean: np.ndarray, std: np.ndarray
) -> tuple[torch.Tensor, torch.Tensor]:
    """Affine decode matching mean/std normalization, including constants."""

    mean_tensor = torch.from_numpy(np.asarray(mean))
    std_tensor = torch.from_numpy(np.asarray(std))
    nonconstant = std_tensor.abs() > 1e-8
    offset = torch.where(nonconstant, mean_tensor, torch.zeros_like(mean_tensor))
    scale = torch.where(nonconstant, std_tensor, torch.ones_like(std_tensor))
    return offset, scale


### Projector-index assignments, declared as ``{projector_index: {tags}}``.
#
# This grouped form is the source of truth: a tag only shares a projector with
# another tag if it is deliberately placed inside that index's set, so an
# accidental collision can't slip in unnoticed. Multiple tags share an index
# only when they describe the *same physical embodiment*. To add a brand-new
# embodiment, give it an unused index; to add a data-source/subtask variant of
# an existing one, add its tag to that group.
#
# ``EMBODIMENT_TAG_TO_PROJECTOR_INDEX`` below is derived from this and is the
# public, tag-keyed lookup used everywhere else.
_PROJECTOR_INDEX_GROUPS: dict[int, set[str]] = {
    0: {"simpler_env_google"},
    1: {"simpler_env_widowx"},
    2: {"libero_sim"},
    # Finetune placeholder projector; sim-eval robocasa tags piggyback on
    # `new_embodiment`.
    10: {"new_embodiment", "robocasa_panda_omron", "robocasa_gr1_tabletop"},
    11: {"unitree_g1_sonic"},
    24: {"oxe_droid_relative_eef_relative_joint"},
    # Same G1 embodiment either side of the pretrain/posttrain boundary
    # (`real_g1_*` is pretrain, `unitree_g1_full_body_*` is posttrain).
    25: {
        "real_g1_relative_eef_relative_joints",
        "unitree_g1_full_body_with_waist_height_nav_cmd",
    },
    # One R1 Pro Sharpa robot, four data-source variants.
    26: {
        "real_r1_pro_sharpa_relative_eef",
        "real_r1_pro_sharpa_relative_eef_human",
        "real_r1_pro_sharpa_relative_eef_maxinsights",
        "real_r1_pro_sharpa_relative_eef_mecka",
    },
    # xdof base + subtask refinement.
    27: {
        "xdof_relative_eef_relative_joint",
        "xdof_relative_eef_relative_joint_subtask",
    },
}


def _build_tag_to_projector_index(groups: dict[int, set[str]]) -> dict[str, int]:
    """Flatten ``{index: {tags}}`` into ``{tag: index}``.

    Guards against a tag accidentally appearing in two groups, which would
    otherwise be silently resolved by insertion order into a single mapping.
    """
    mapping: dict[str, int] = {}
    for index, tags in groups.items():
        for tag in tags:
            if tag in mapping:
                raise ValueError(
                    f"Embodiment tag {tag!r} is assigned to multiple projector "
                    f"indices ({mapping[tag]} and {index}) in "
                    "_PROJECTOR_INDEX_GROUPS; each tag must map to exactly one index."
                )
            mapping[tag] = index
    return mapping


EMBODIMENT_TAG_TO_PROJECTOR_INDEX: dict[str, int] = _build_tag_to_projector_index(
    _PROJECTOR_INDEX_GROUPS
)


def build_processor(model_name: str, transformers_loading_kwargs: dict) -> Qwen3VLProcessor:
    if Qwen3VLProcessor is None:
        raise ImportError(
            "Qwen3VLProcessor is not available. "
            "Please upgrade transformers: pip install transformers>=4.52.0"
        )
    fallback_model = (
        os.environ.get("GROOT_BACKBONE_PROCESSOR_MODEL", "").strip()
        or os.environ.get("GROOT_BACKBONE_INIT_CONFIG_MODEL", "").strip()
    )
    if fallback_model and model_name.startswith("nvidia/Cosmos-Reason2"):
        logger.warning(
            "Loading Qwen3-VL processor from fallback '%s' instead of gated '%s'.",
            fallback_model,
            model_name,
        )
        model_name = fallback_model
    return Qwen3VLProcessor.from_pretrained(model_name, **transformers_loading_kwargs)


def validate_action_horizons(modality_configs, max_action_horizon: int) -> None:
    """Fail at processor construction if any configured embodiment's action horizon
    (the number of action ``delta_indices``) exceeds ``max_action_horizon``.

    ``max_action_horizon`` is set from the model's ``action_horizon``; without this
    check a horizon/model mismatch (e.g. a 50-step embodiment on a 40-step model)
    surfaces only deep in the first forward, after the model and dataset are built.
    """
    offenders: dict[str, int] = {}
    for tag, config in modality_configs.items():
        action = config.get("action") if isinstance(config, dict) else None
        delta_indices = getattr(action, "delta_indices", None)
        if delta_indices is None:
            continue
        chunk_horizon = getattr(action, "action_chunk_horizon", None)
        horizon = int(chunk_horizon) if chunk_horizon is not None else len(delta_indices)
        if horizon > max_action_horizon:
            offenders[tag] = horizon
    if offenders:
        required = max(offenders.values())
        details = ", ".join(f"{tag}={horizon}" for tag, horizon in sorted(offenders.items()))
        raise ValueError(
            f"Embodiment action horizon exceeds max_action_horizon ({max_action_horizon}): "
            f"{details}. Increase model config action_horizon to >= {required} (or reduce the "
            "embodiment action delta_indices)."
        )


class Gr00tN1d7DataCollator:
    def __init__(
        self,
        model_name: str,
        model_type: str = "qwen",
        transformers_loading_kwargs: dict = {},
    ):
        ### We need to use the same processor for padding input ids and concat
        self.processor = build_processor(model_name, transformers_loading_kwargs)
        # Offline config-only bundles may keep the Qwen chat template only in
        # tokenizer_config.json. AutoProcessor does not consistently promote it
        # to the multimodal processor, which otherwise fails while caching the
        # first training shard. Use the already-loaded tokenizer copy.
        if not getattr(self.processor, "chat_template", None):
            tokenizer_template = getattr(self.processor.tokenizer, "chat_template", None)
            if tokenizer_template:
                self.processor.chat_template = tokenizer_template
        # Set padding side to 'left' for Flash Attention compatibility
        self.processor.tokenizer.padding_side = "left"
        self.model_type = model_type
        self.model_name = model_name

    def __call__(self, features: list[Dict[str, Any]]) -> BatchFeature:
        pair_key = "g1_spatial_consistency_pair"
        paired = [feature.get(pair_key) for feature in features]
        if any(value is not None for value in paired):
            if not all(value is not None and len(value) == 2 for value in paired):
                raise ValueError("A batch cannot mix paired and unpaired consistency samples")
            pair_count = len(paired)
            # Keep current queries in the first half and following queries in
            # the second half. The action head relies on this deterministic
            # layout for overlap alignment. Each row intentionally receives
            # independent diffusion noise, matching separate deployment calls.
            flattened = [value[0] for value in paired] + [value[1] for value in paired]
            collated = self(flattened)
            # DeepSpeed may cast every floating input to BF16 before the model
            # sees it.  Absolute episode times above 64 s then lose enough
            # precision that adjacent 0.4 s queries can become identical.  The
            # overlap loss only uses each pair's time difference, so rebase
            # both halves against their own current-query origin while values
            # are still FP32: current -> 0, following -> positive delta.
            origin_key = "g1_spatial_trajectory_origin_time_s"
            origin = collated["inputs"].get(origin_key)
            if origin is not None:
                if origin.shape[0] != 2 * pair_count:
                    raise ValueError(
                        f"Paired trajectory origins need {2 * pair_count} rows, "
                        f"got shape {tuple(origin.shape)}"
                    )
                current_origin = origin[:pair_count]
                collated["inputs"][origin_key] = origin - torch.cat(
                    (current_origin, current_origin), dim=0
                )
            collated["inputs"]["g1_spatial_consistency_pair_count"] = torch.tensor(
                pair_count, dtype=torch.int64
            )
            return collated

        batch = {}
        keys = list(set().union(*(elem.keys() for elem in features)))

        for key in keys:
            values = [elem[key] for elem in features if key in elem]
            if key == "vlm_content":
                # Handle vlm_content specially - extract text and images
                text_list = []
                image_inputs = []
                for v in values:
                    curr_text_list = [v["text"]]

                    text_list += curr_text_list
                    curr_image_inputs = v["images"]
                    image_inputs += curr_image_inputs

                vlm_inputs = self.processor(
                    text=text_list,
                    images=image_inputs,
                    return_tensors="pt",
                    padding=True,
                )
                for k, v in vlm_inputs.items():
                    batch[k] = v
            elif key in (
                "pixel_values",
                "image_grid_thw",
                "attention_mask",
                "input_ids",
            ):
                raise Exception("Not implemented")
            else:
                # state, state_mask, action and action_mask - stack to form batch dimension
                batch[key] = torch.from_numpy(np.stack(values))
        return BatchFeature(data={"inputs": batch})

    def __str__(self):
        return f"Gr00tN1d7DataCollator(model_name={self.model_name}, model_type={self.model_type})"


class Gr00tN1d7Processor(BaseProcessor):
    data_collator_class = Gr00tN1d7DataCollator

    def __init__(
        self,
        modality_configs: dict[str, dict[str, ModalityConfig]],
        statistics: (dict[str, dict[str, dict[str, dict[str, list[float]]]]] | None) = None,
        use_percentiles: bool = False,
        clip_outliers: bool = True,
        image_crop_size: list[int] = None,
        image_target_size: list[int] = None,
        shortest_image_edge: int = 256,
        crop_fraction: float = 0.95,
        random_rotation_angle: int | None = None,
        color_jitter_params: dict[str, float] | None = None,
        formalize_language: bool = True,
        model_name: str = "nvidia/Cosmos-Reason2-2B",
        model_type: str = "qwen",
        max_state_dim: int = 29,
        max_action_dim: int = 29,
        max_action_horizon: int = 50,
        apply_sincos_state_encoding: bool = False,
        use_albumentations: bool = False,
        extra_augmentation_config: dict | None = None,
        use_relative_action: bool = False,
        embodiment_id_mapping: dict[str, int] | None = None,
        transformers_loading_kwargs: dict = {"trust_remote_code": True},
        # State augmentation
        exclude_state: bool = False,
        state_dropout_prob: float = 0.0,
        g1_spatial_state_noise: dict | None = None,
        g1_spatial_video_source_crop_profile: str | None = None,
        # Spatial temporal-image robustness.  Historical frames may be
        # replaced by the next newer frame during training, simulating a
        # missing/stale camera sample without ever dropping the current image.
        temporal_image_dropout_probs: list[float] | None = None,
        # Normalization
        use_mean_std: bool = False,
        letter_box_transform: bool = False,
    ):
        self.modality_configs = parse_modality_configs(modality_configs)

        # Initialize StateActionProcessor for state/action normalization
        self.state_action_processor = StateActionProcessor(
            modality_configs=modality_configs,
            statistics=statistics,
            use_percentiles=use_percentiles,
            clip_outliers=clip_outliers,
            apply_sincos_state_encoding=apply_sincos_state_encoding,
            use_relative_action=use_relative_action,
        )

        # Save state action processor settings
        self.use_percentiles = use_percentiles
        self.use_mean_std = use_mean_std
        self.clip_outliers = clip_outliers
        self.apply_sincos_state_encoding = apply_sincos_state_encoding
        self.use_relative_action = use_relative_action
        self.extra_augmentation_config = extra_augmentation_config

        # State augmentation settings
        self.exclude_state = exclude_state
        self.state_dropout_prob = state_dropout_prob
        self.g1_spatial_state_noise = validate_state_noise(g1_spatial_state_noise)
        self.g1_spatial_video_source_crop_profile = validate_profile(
            g1_spatial_video_source_crop_profile
            or os.environ.get("G1_SPATIAL_VIDEO_SOURCE_CROP_PROFILE")
        )
        self.temporal_image_dropout_probs = [
            float(value) for value in (temporal_image_dropout_probs or [])
        ]
        if any(value < 0.0 or value >= 1.0 for value in self.temporal_image_dropout_probs):
            raise ValueError("temporal image dropout probabilities must be in [0, 1)")
        if self.temporal_image_dropout_probs and self.temporal_image_dropout_probs[-1] != 0.0:
            raise ValueError("the current query image must never be dropped")

        self.letter_box_transform = letter_box_transform

        # Save VLM settings
        self.formalize_language = formalize_language
        self.model_name = model_name
        self.model_type = model_type

        self.max_state_dim = max_state_dim
        self.max_action_dim = max_action_dim
        self.max_action_horizon = max_action_horizon
        validate_action_horizons(self.modality_configs, self.max_action_horizon)

        # Save image processing settings
        self.image_crop_size = image_crop_size
        self.image_target_size = image_target_size
        self.random_rotation_angle = random_rotation_angle
        self.color_jitter_params = color_jitter_params
        self.processor = build_processor(model_name, transformers_loading_kwargs)
        # Set padding side to 'left' for Flash Attention compatibility
        self.processor.tokenizer.padding_side = "left"
        self.embodiment_id_mapping = embodiment_id_mapping or EMBODIMENT_TAG_TO_PROJECTOR_INDEX
        # Merge any missing pre-trained embodiment tags into the custom mapping
        for k, v in EMBODIMENT_TAG_TO_PROJECTOR_INDEX.items():
            if k not in self.embodiment_id_mapping:
                self.embodiment_id_mapping[k] = v
        self.shortest_image_edge = shortest_image_edge
        self.crop_fraction = crop_fraction

        # Statistics cache (mirrors state_action_processor.statistics for serialization)
        self.statistics: dict[str, dict[str, dict[str, dict[str, list[float]]]]] = {}

        # Choose between torchvision and albumentations transforms
        self.use_albumentations = use_albumentations
        if use_albumentations:
            self.train_image_transform, self.eval_image_transform = (
                build_image_transformations_albumentations(
                    image_target_size,
                    image_crop_size,
                    random_rotation_angle,
                    color_jitter_params,
                    shortest_image_edge,
                    crop_fraction,
                    extra_augmentation_config=self.extra_augmentation_config,
                    letter_box_transform=self.letter_box_transform,
                )
            )
        else:
            self.train_image_transform, self.eval_image_transform = build_image_transformations(
                image_target_size,
                image_crop_size,
                random_rotation_angle,
                color_jitter_params,
                letter_box_transform=self.letter_box_transform,
            )
        self._collator = self.data_collator_class(
            model_name=model_name,
            model_type=model_type,
            transformers_loading_kwargs=transformers_loading_kwargs,
        )
        self._paired_image_replay_active = False
        self._paired_image_replay = None
        self.train()

    @property
    def collator(self):
        return self._collator

    def train(self):
        super().train()
        self.state_action_processor.train()

    def eval(self):
        super().eval()
        self.state_action_processor.eval()

    def set_statistics(
        self,
        statistics: dict[str, dict[str, dict[str, dict[str, list[float]]]]],
        override: bool = False,
    ) -> None:
        """Set dataset statistics for normalization."""
        for key in statistics:
            if key not in self.statistics or override:
                if override:
                    logger.info("Overriding statistics for embodiment %r", key)
                self.statistics[key] = deepcopy(statistics[key])
            else:
                # Surfaced as a warning (not print) because callers running with
                # override_pretraining_statistics=False on a mixture dataset will
                # otherwise silently keep the pre-existing pretraining stats and
                # discard newly-merged per-dataset stats — training proceeds with
                # the wrong mean/std and only an easy-to-miss stdout line records
                # the drop.
                logger.warning(
                    "Statistics for embodiment %r already present; new stats "
                    "DISCARDED (override=False). If the new data differs from "
                    "the existing distribution this will cause silent "
                    "normalization mismatch — pass override=True (or "
                    "override_pretraining_statistics=True at the dataset level) "
                    "to use the merged stats instead.",
                    key,
                )

        self.state_action_processor.set_statistics(statistics, override=override)

        # Compute action dimensions for convenience
        self.action_dim = {}
        for embodiment_tag in self.state_action_processor.statistics:
            self.action_dim[embodiment_tag] = self.state_action_processor.get_action_dim(
                embodiment_tag
            )

    def _action_horizon_for_embodiment(self, embodiment_tag: EmbodimentTag) -> int:
        action_config = self.modality_configs[embodiment_tag.value]["action"]
        chunk_horizon = getattr(action_config, "action_chunk_horizon", None)
        if chunk_horizon is not None:
            return int(chunk_horizon)
        return len(action_config.delta_indices)

    def decode_action(
        self,
        action: np.ndarray,
        embodiment_tag: EmbodimentTag,
        state: dict[str, np.ndarray] | None = None,
    ):
        """Undo action normalization and convert relative actions to absolute."""
        # Split concatenated action into joint groups
        out_dict = {}
        start_idx = 0
        joint_groups = self.modality_configs[embodiment_tag.value]["action"].modality_keys
        action_horizon = self._action_horizon_for_embodiment(embodiment_tag)
        for key in joint_groups:
            joint_dim = self.state_action_processor.norm_params[embodiment_tag.value]["action"][
                key
            ]["dim"].item()
            out_dict[key] = action[..., :action_horizon, start_idx : start_idx + joint_dim]
            start_idx += joint_dim

        # Use StateActionProcessor to unnormalize and convert to absolute.
        result = self.state_action_processor.unapply_action(
            out_dict, embodiment_tag.value, state=state
        )
        return result

    def unapply(
        self,
        action: np.ndarray,
        embodiment_tag: EmbodimentTag,
        state: dict[str, np.ndarray] | None = None,
        prev_action: dict[str, np.ndarray] | None = None,
    ) -> dict[str, np.ndarray]:
        """Undo action normalization and convert relative→absolute.

        Args:
            action: Normalized action array of shape (..., action_horizon, action_dim)
            embodiment_tag: Embodiment tag
            state: State observations with "state." prefixed keys (for relative actions)
            prev_action: Unused (kept for API compatibility)

        Returns:
            Dict mapping "action.<key>" to unnormalized (absolute) action arrays.
        """
        out_dict = {}
        start_idx = 0
        joint_groups = self.modality_configs[embodiment_tag.value]["action"].modality_keys
        action_horizon = self._action_horizon_for_embodiment(embodiment_tag)
        for key in joint_groups:
            joint_dim = self.state_action_processor.norm_params[embodiment_tag.value]["action"][
                key
            ]["dim"].item()
            out_dict[key] = action[..., :action_horizon, start_idx : start_idx + joint_dim]
            start_idx += joint_dim

        # Strip "state." prefix for StateActionProcessor
        stripped_state = None
        if state is not None:
            stripped_state = {k.replace("state.", ""): v for k, v in state.items()}

        result = self.state_action_processor.unapply_action(
            out_dict, embodiment_tag.value, state=stripped_state
        )
        return {f"action.{key}": value for key, value in result.items()}

    def process_observation(self, observation: dict[str, Any], embodiment_tag: EmbodimentTag):
        """Process batched observation tensors for inference.

        Args:
            observation: Dict with keys like "video.<view>", "state.<key>", "<language_key>"
                Video values expected as numpy arrays of shape (B, T, H, W, C).
            embodiment_tag: Embodiment tag identifying the robot configuration.

        Returns:
            BatchFeature with tokenized VLM inputs, state, embodiment_id, and action_mask.
        """
        modality_config = self.modality_configs[embodiment_tag.value]
        transformed_observation = {}

        # Normalize states
        state_keys = modality_config["state"].modality_keys
        state_data = {key: observation[f"state.{key}"] for key in state_keys}
        exclude_state = self.exclude_state or getattr(
            modality_config["state"], "exclude_state", False
        )
        if exclude_state:
            normalized_states = torch.cat(
                [torch.from_numpy(np.zeros_like(state_data[key])) for key in state_keys], dim=-1
            )
        else:
            norm_state_dict = self.state_action_processor.apply_state(
                state=state_data, embodiment_tag=embodiment_tag.value
            )
            normalized_states = torch.cat(
                [torch.from_numpy(norm_state_dict[key]) for key in state_keys], dim=-1
            )

        assert normalized_states.shape[1] <= self.max_state_dim, (
            f"State dimension {normalized_states.shape[1]} exceeds max_state_dim {self.max_state_dim}"
        )
        padding_shape = (
            *normalized_states.shape[:-1],
            self.max_state_dim - normalized_states.shape[-1],
        )
        normalized_states = torch.cat([normalized_states, torch.zeros(padding_shape)], dim=-1)
        transformed_observation["state"] = normalized_states

        # Process images: observation values are (B, T, H, W, C) numpy arrays
        image_keys = modality_config["video"].modality_keys
        images_dict = {
            view: torch.from_numpy(
                np.asarray(
                    crop_source(
                        observation[f"video.{view}"],
                        view,
                        getattr(self, "g1_spatial_video_source_crop_profile", None),
                    )
                )
            )
            for view in image_keys
        }
        images = torch.stack(
            [images_dict[view] for view in image_keys], dim=2
        )  # (B, T, V, H, W, C)
        assert images.ndim == 6
        B, T, V, img_H, img_W, img_C = images.shape

        if self.use_albumentations:
            images_flat = images.reshape(B * T * V, img_H, img_W, img_C)
            pil_images = [Image.fromarray(img.numpy()) for img in images_flat]
            transformed_pil, _ = apply_with_replay(self.eval_image_transform, pil_images)
            transformed_stacked = torch.stack(transformed_pil)  # (B*T*V, C, H_new, W_new)
            _, img_C_new, img_H_new, img_W_new = transformed_stacked.shape
            transformed_images = transformed_stacked.reshape(
                B, T * V, img_C_new, img_H_new, img_W_new
            ).numpy()
        else:
            # Rearrange (B, T, V, H, W, C) → (B, T*V, C, H, W) for torchvision
            images_perm = images.permute(0, 1, 2, 5, 3, 4).reshape(B, T * V, img_C, img_H, img_W)
            transformed_images = self.eval_image_transform(images_perm).numpy()

        language_key = modality_config["language"].modality_keys[0]
        language = [
            re.sub(r"[^\w\s]", "", lang.lower()) if self.formalize_language else lang
            for lang in observation[language_key]
        ]

        texts, all_images = [], []
        for i in range(B):
            vlm_inputs = self._apply_vlm_processing(transformed_images[i], language[i])
            vc = vlm_inputs["vlm_content"]
            texts.append(vc["text"])
            all_images.extend(vc["images"])
        tokenized = self.processor(text=texts, images=all_images, return_tensors="pt", padding=True)
        for k, v in tokenized.items():
            transformed_observation[k] = v

        embodiment_id = (
            torch.ones(B, dtype=torch.int32) * self.embodiment_id_mapping[embodiment_tag.value]
        )
        transformed_observation["embodiment_id"] = embodiment_id

        # Action mask: shape (B, max_action_horizon), 1 in the valid horizon
        # window. Packed G1 rows deliberately use delta_indices=[0] while the
        # action cell itself stores a complete [15, D] chunk, so resolve the
        # explicit action_chunk_horizon instead of mistaking this for H=1.
        action_horizon = self._action_horizon_for_embodiment(embodiment_tag)
        assert action_horizon <= self.max_action_horizon, (
            f"Action horizon {action_horizon} (from delta_indices) exceeds"
            f" max_action_horizon {self.max_action_horizon}. Increase model config"
            f" action_horizon to >= {action_horizon}."
        )
        action_mask = torch.zeros((B, self.max_action_horizon), dtype=torch.float32)
        if action_horizon > 0:
            action_mask[:, :action_horizon] = 1.0
        transformed_observation["action_mask"] = action_mask

        return BatchFeature(transformed_observation)

    def _apply_vlm_processing(self, images: np.ndarray, language: str) -> BatchFeature:
        """
        Args:
            batch:
                video: [T, C, H, W]
        Returns: vlm_content format for collation
        """
        frames = [torch.as_tensor(v) for v in images]

        # Create conversation with images and text
        conversation = [
            {
                "role": "user",
                "content": [
                    *[{"type": "image", "image": img} for img in frames],
                    {"type": "text", "text": language},
                ],
            }
        ]

        # Offline checkpoint reloads can drop the processor-level template even
        # though the already-loaded tokenizer still carries it.
        if not getattr(self.processor, "chat_template", None):
            tokenizer_template = getattr(self.processor.tokenizer, "chat_template", None)
            if tokenizer_template:
                self.processor.chat_template = tokenizer_template

        # Apply chat template but don't process yet - let collator handle it
        text = self.processor.apply_chat_template(
            conversation, tokenize=False, add_generation_prompt=False
        )

        # Return vlm_content format for collation
        return {
            "vlm_content": {
                "text": text,
                "images": frames,
                "conversation": conversation,
            }
        }

    def __call__(
        self,
        messages: list[dict[str, Any]],
    ):
        assert len(messages) == 1
        content = messages[0]["content"]
        embodiment_tag = content.embodiment
        action_data = content.actions
        state_data = content.states

        # Use StateActionProcessor to handle relative conversion and normalization
        norm_state_dict, normalized_actions = self.state_action_processor.apply(
            state=state_data,
            action=action_data,
            embodiment_tag=embodiment_tag.value,
        )

        action_keys = self.modality_configs[embodiment_tag.value]["action"].modality_keys
        is_g1_spatial_action = tuple(action_keys) == (
            "future_heading_xy_world_z_key_pos",
            "future_heading_key_rot",
            "extra_control_target",
        )
        if normalized_actions and is_g1_spatial_action:
            # Pure physical endpoint losses supervise the original meter/radian
            # targets. Clipping mean/std-normalized labels to [-1, 1] would put
            # the noised training trajectory at a different endpoint (16% of
            # position values and 41% of wrists in the audited 200 rollouts).
            # Recompute only the action without clipping; state processing keeps
            # the repository-wide behavior above.
            normalized_actions = self.state_action_processor.apply_action(
                action_data,
                embodiment_tag.value,
                state=state_data,
                clip_outliers=False,
            )

        if normalized_actions:
            # Concatenate actions
            normalized_actions = torch.cat(
                [torch.from_numpy(normalized_actions[key]) for key in action_keys],
                dim=-1,
            )  # (t, d)
            action_dim = normalized_actions.shape[1]
            if action_dim > self.max_action_dim:
                raise ValueError(
                    f"Action width {action_dim} exceeds max_action_dim {self.max_action_dim} "
                    f"for embodiment {embodiment_tag.value!r}. Check the modality action keys "
                    "and the model action ABI."
                )
            # Pad action to max_action_dim
            normalized_actions = torch.cat(
                [
                    normalized_actions,
                    torch.zeros(
                        normalized_actions.shape[0],
                        self.max_action_dim - normalized_actions.shape[1],
                    ),
                ],
                dim=-1,
            )  # (t, max_action_dim)
            # Pad action to max_action_horizon
            action_horizon = normalized_actions.shape[0]
            assert action_horizon <= self.max_action_horizon, (
                f"Action sequence length {action_horizon} exceeds max_action_horizon"
                f" {self.max_action_horizon}. Increase model config action_horizon to"
                f" >= {action_horizon}."
            )
            normalized_actions = torch.cat(
                [
                    normalized_actions,
                    torch.zeros(
                        self.max_action_horizon - normalized_actions.shape[0],
                        self.max_action_dim,
                    ),
                ],
                dim=0,
            )  # (max_action_horizon, max_action_dim)
            # Create action mask
            action_mask = torch.ones_like(normalized_actions)
            action_mask[action_horizon:] = 0
            action_mask[:, action_dim:] = 0
            valid_key = "g1_spatial_v2_action_valid_mask"
            if valid_key in content.metadata:
                valid_rows = np.asarray(content.metadata[valid_key], dtype=bool).reshape(-1)
                if valid_rows.shape != (action_horizon,):
                    raise ValueError(
                        f"Spatial v2 action-valid mask has shape {valid_rows.shape}; "
                        f"expected {(action_horizon,)}"
                    )
                action_mask[:action_horizon, :action_dim] *= torch.from_numpy(
                    valid_rows.astype(np.float32)
                )[:, None]
        else:
            assert not self.training, "Action is required in training mode"
            normalized_actions = None
            action_mask = None

        # Only conditioning sees observation noise. Labels and any relative
        # action conversion above ALWAYS use the clean measured state.
        if (
            self.training
            and self.g1_spatial_state_noise
            and float(self.g1_spatial_state_noise.get("probability", 0)) > 0
        ):
            normalization_std = None
            if self.g1_spatial_state_noise.get("relative_std", 0.0) > 0:
                state_statistics = self.state_action_processor.norm_params[embodiment_tag.value][
                    "state"
                ]
                noise_keys = (
                    ("wrist_pos", "hand_joint_pos", "measured_key_pos", "body_joint_pos")
                    if "body_joint_pos" in state_data
                    else ("wrist_pos", "hand_joint_pos", "pelvis_heading_xy_world_z_pos")
                )
                normalization_std = {key: state_statistics[key]["std"] for key in noise_keys}
            noisy_state = augment_ground_state27(
                state_data,
                self.g1_spatial_state_noise,
                training=True,
                normalization_std=normalization_std,
            )
            norm_state_dict = self.state_action_processor.apply_state(
                noisy_state, embodiment_tag.value
            )
            if not getattr(self, "_g1_state_noise_audited", False):
                logger.warning(
                    "G1_STATE_NOISE_ACTIVE physical_before_normalization train_only "
                    "xyzw_left_SO3_anchor %s",
                    self.g1_spatial_state_noise,
                )
                self._g1_state_noise_audited = True

        # Concatenate states with optional dropout/noise augmentation
        state_keys = self.modality_configs[embodiment_tag.value]["state"].modality_keys
        exclude_state = self.exclude_state or getattr(
            self.modality_configs[embodiment_tag.value]["state"], "exclude_state", False
        )
        if exclude_state or (
            self.state_dropout_prob > 0
            and random.random() < self.state_dropout_prob
            and self.training
        ):
            normalized_states = torch.cat(
                [torch.from_numpy(np.zeros_like(state_data[key])) for key in state_keys], dim=-1
            )
        else:
            normalized_states = torch.cat(
                [torch.from_numpy(norm_state_dict[key]) for key in state_keys], dim=-1
            )
        normalized_states = torch.cat(
            [
                normalized_states,
                torch.zeros(
                    normalized_states.shape[0],
                    self.max_state_dim - normalized_states.shape[1],
                ),
            ],
            dim=-1,
        )

        # Crop and resize images.
        if self.training:
            image_transform = self.train_image_transform
        else:
            image_transform = self.eval_image_transform
        image_keys = self.modality_configs[embodiment_tag.value]["video"].modality_keys

        if self.formalize_language:
            language = content.text.lower()
            language = re.sub(r"[^\w\s]", "", language)
        else:
            language = content.text

        vlm_inputs = self._get_vlm_inputs(
            image_keys=image_keys,
            images=content.images,
            masks=content.masks,
            image_transform=image_transform,
            language=language,
        )

        transformed_inputs = {
            "state": normalized_states.to(torch.get_default_dtype()),
        }
        if self.training and os.environ.get("G1_SPATIAL_SELF_FORCING_ANCHOR") == "1":
            if self.state_dropout_prob:
                raise ValueError("Self-forcing late reanchoring requires non-dropped state inputs")
            # State-only observation noise is applied above in physical units.
            # Late reanchoring transforms that observed state, while action
            # targets and the committed reference anchor remain clean.
            state_config = self.modality_configs[embodiment_tag.value]["state"]
            identity = set(state_config.identity_embedding_keys or [])
            mean_std = set(state_config.mean_std_embedding_keys or [])
            params = self.state_action_processor.norm_params[embodiment_tag.value]["state"]
            offsets, scales = [], []
            for key in state_keys:
                if key in identity:
                    offset = torch.zeros_like(torch.from_numpy(params[key]["mean"]))
                    scale = torch.ones_like(offset)
                elif key in mean_std:
                    offset, scale = mean_std_physical_decode_params(
                        params[key]["mean"], params[key]["std"]
                    )
                else:
                    raise ValueError(
                        "Self-forcing state affine supports mean/std and identity only"
                    )
                offsets.append(offset)
                scales.append(scale)
            offset, scale = torch.cat(offsets), torch.cat(scales)
            transformed_inputs["g1_spatial_state_width"] = torch.tensor(
                offset.numel(), dtype=torch.int64
            )
            transformed_inputs["g1_spatial_state_offset"] = torch.cat(
                (offset, torch.zeros(self.max_state_dim - offset.numel()))
            ).float()
            transformed_inputs["g1_spatial_state_scale"] = torch.cat(
                (scale, torch.ones(self.max_state_dim - scale.numel()))
            ).float()
        if normalized_actions is not None:
            transformed_inputs["action"] = normalized_actions.to(torch.get_default_dtype())
            # G1 geometry losses use physical heading-XY/world-Z coordinates.
            # Keep this auxiliary target out of the diffusion ABI.
            if embodiment_tag.value == "new_embodiment":
                raw_actions = torch.cat(
                    [torch.from_numpy(action_data[key]) for key in action_keys], dim=-1
                )
                raw_actions = torch.cat(
                    [
                        raw_actions,
                        torch.zeros(
                            raw_actions.shape[0], self.max_action_dim - raw_actions.shape[1]
                        ),
                    ],
                    dim=-1,
                )
                if raw_actions.shape[0] > self.max_action_horizon:
                    raise ValueError(
                        f"Action sequence length {raw_actions.shape[0]} exceeds "
                        f"max_action_horizon {self.max_action_horizon}"
                    )
                raw_actions = torch.cat(
                    [
                        raw_actions,
                        torch.zeros(
                            self.max_action_horizon - raw_actions.shape[0], self.max_action_dim
                        ),
                    ],
                    dim=0,
                )
                transformed_inputs["g1_spatial_action_target"] = raw_actions.to(
                    torch.get_default_dtype()
                )
                action_params = self.state_action_processor.norm_params[embodiment_tag.value][
                    "action"
                ]
                action_config = self.modality_configs[embodiment_tag.value]["action"]
                identity_keys = set(getattr(action_config, "identity_embedding_keys", None) or [])
                mean_std_keys = set(getattr(action_config, "mean_std_embedding_keys", None) or [])
                offsets = []
                scales = []
                for key in action_keys:
                    params = action_params[key]
                    if key in identity_keys:
                        offset = torch.zeros_like(torch.from_numpy(params["mean"]))
                        scale = torch.ones_like(offset)
                    elif key in mean_std_keys:
                        # Mean/std normalization passes zero-variance values
                        # through unchanged, and inference unnormalization does
                        # the same. Decode those model slots with identity
                        # affine parameters during physical endpoint losses;
                        # using scale=1e-8 suppresses their training gradient.
                        offset, scale = mean_std_physical_decode_params(
                            params["mean"], params["std"]
                        )
                    else:
                        minimum = torch.from_numpy(params["min"])
                        maximum = torch.from_numpy(params["max"])
                        offset = 0.5 * (minimum + maximum)
                        scale = (0.5 * (maximum - minimum)).clamp_min(1e-8)
                    offsets.append(offset)
                    scales.append(scale)
                offsets = torch.cat(offsets)
                scales = torch.cat(scales)
                transformed_inputs["g1_spatial_action_offset"] = torch.cat(
                    [offsets, torch.zeros(self.max_action_dim - offsets.numel())]
                ).to(torch.get_default_dtype())
                transformed_inputs["g1_spatial_action_scale"] = torch.cat(
                    [scales, torch.ones(self.max_action_dim - scales.numel())]
                ).to(torch.get_default_dtype())
                # True per-channel physical sigma; never infer it from identity
                # affine scales of constant channels. Quaternion components are
                # metadata only; SO3 noise uses its own angular scale.
                actual_std = torch.cat(
                    [torch.from_numpy(np.asarray(action_params[key]["std"])) for key in action_keys]
                )
                transformed_inputs["g1_spatial_action_data_std"] = torch.cat(
                    [actual_std, torch.zeros(self.max_action_dim - actual_std.numel())]
                ).float()
        # Add VLM inputs
        transformed_inputs.update(vlm_inputs)
        if action_mask is not None:
            transformed_inputs["action_mask"] = action_mask
        transformed_inputs["embodiment_id"] = self.embodiment_id_mapping[embodiment_tag.value]
        legacy_previous_chunk_key = "g1_spatial_previous_chunk_aligned_action"
        residual_previous_chunk_key = "g1_spatial_residual_previous_chunk_aligned_action"
        present_previous_keys = [
            key
            for key in (legacy_previous_chunk_key, residual_previous_chunk_key)
            if key in content.metadata
        ]
        if len(present_previous_keys) > 1:
            raise ValueError("Spatial v2 sample mixes legacy and residual previous-chunk ABIs")
        previous_chunk_key = present_previous_keys[0] if present_previous_keys else None
        if previous_chunk_key is not None:
            raw_previous = np.asarray(content.metadata[previous_chunk_key], dtype=np.float32)
            expected_widths = [
                int(
                    np.asarray(
                        self.state_action_processor.norm_params[embodiment_tag.value]["action"][
                            key
                        ]["mean"]
                    ).size
                )
                for key in action_keys
            ]
            expected_width = sum(expected_widths)
            if previous_chunk_key == residual_previous_chunk_key and expected_width != 62:
                raise ValueError(
                    "Residual previous40 is a [40,62] ABI; action modality "
                    f"width is {expected_width}"
                )
            if previous_chunk_key == residual_previous_chunk_key:
                previous_horizon = 40
            elif raw_previous.shape[0] in (40, self.max_action_horizon):
                # Direct-absolute previous40 datasets use the generic previous
                # keys and carry only the useful overlap. Legacy recurrent-v2
                # datasets retain the full action horizon.
                previous_horizon = int(raw_previous.shape[0])
            else:
                previous_horizon = self.max_action_horizon
            if previous_horizon == 40 and expected_width != 62:
                raise ValueError(
                    f"Previous40 is a [40,62] ABI; action modality width is {expected_width}"
                )
            if raw_previous.shape != (previous_horizon, expected_width):
                raise ValueError(
                    f"Previous Spatial chunk has shape {raw_previous.shape}; expected "
                    f"{(previous_horizon, expected_width)}"
                )
            split_previous = {}
            cursor = 0
            for key, width in zip(action_keys, expected_widths):
                split_previous[key] = raw_previous[:, cursor : cursor + width]
                cursor += width
            normalized_previous = self.state_action_processor.apply_action(
                split_previous,
                embodiment_tag.value,
                state=state_data,
                clip_outliers=False,
            )
            normalized_previous = torch.cat(
                [torch.from_numpy(normalized_previous[key]) for key in action_keys], dim=-1
            )
            if normalized_previous.shape[-1] < self.max_action_dim:
                normalized_previous = torch.cat(
                    [
                        normalized_previous,
                        torch.zeros(
                            normalized_previous.shape[0],
                            self.max_action_dim - normalized_previous.shape[-1],
                        ),
                    ],
                    dim=-1,
                )
            transformed_inputs[previous_chunk_key] = normalized_previous.to(
                torch.get_default_dtype()
            )
        for key, value in content.metadata.items():
            if key in present_previous_keys:
                continue
            array = np.asarray(value)
            if not (np.issubdtype(array.dtype, np.number) or np.issubdtype(array.dtype, np.bool_)):
                raise TypeError(
                    f"Loss-only metadata {key!r} must be numeric, got dtype {array.dtype}"
                )
            transformed_inputs[key] = array.astype(np.float32, copy=False)
        return transformed_inputs

    def process_paired_steps(
        self,
        current_messages: list[dict[str, Any]],
        following_messages: list[dict[str, Any]],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Process adjacent queries with identical stochastic augmentation.

        Pairing is a training-only loss contract. It does not add recurrence or
        timing fields to the VLA observation. ReplayCompose shares the visual
        transform while RNG replay also shares state dropout/noise decisions.
        """

        if self.training and not self.use_albumentations:
            raise ValueError(
                "Paired consistency training requires albumentations replay transforms"
            )
        python_state = random.getstate()
        numpy_state = np.random.get_state()
        torch_state = torch.random.get_rng_state()
        self._paired_image_replay_active = True
        self._paired_image_replay = None
        try:
            current = self(current_messages)
            python_after = random.getstate()
            numpy_after = np.random.get_state()
            torch_after = torch.random.get_rng_state()

            random.setstate(python_state)
            np.random.set_state(numpy_state)
            torch.random.set_rng_state(torch_state)
            following = self(following_messages)

            # A pair consumes one set of augmentation randomness. This keeps
            # later samples independent without making the following query a
            # second random view of the same physical scene.
            random.setstate(python_after)
            np.random.set_state(numpy_after)
            torch.random.set_rng_state(torch_after)
        finally:
            self._paired_image_replay_active = False
            self._paired_image_replay = None
        return current, following

    def _get_vlm_inputs(
        self,
        image_keys: list[str],
        images: list[Image.Image],
        masks: dict[str, list[np.ndarray]] | None,
        image_transform: transforms.Compose | A.Compose,
        language: str,
    ):
        temporal_stacked_images = {}
        if getattr(self, "g1_spatial_video_source_crop_profile", None):
            if masks is not None:
                raise ValueError("Outer-square RGB profile does not accept ambiguous masks")
            images = {
                key: [
                    Image.fromarray(
                        np.asarray(crop_source(img, key, self.g1_spatial_video_source_crop_profile))
                    )
                    for img in images[key]
                ]
                for key in image_keys
            }

        if self.temporal_image_dropout_probs:
            expected = len(self.temporal_image_dropout_probs)
            actual_lengths = {key: len(images[key]) for key in image_keys}
            if any(length != expected for length in actual_lengths.values()):
                raise ValueError(
                    "Temporal image dropout contract mismatch: expected "
                    f"{expected} frames, got {actual_lengths}"
                )
            if self.training:
                # Draw one history-drop pattern and share it across camera
                # views.  Geometry and temporal availability must not disagree
                # across views.  Replacing with the immediately newer source
                # frame matches runtime repeat-nearest padding.
                drop_history = [
                    random.random() < probability
                    for probability in self.temporal_image_dropout_probs[:-1]
                ]
                images = {key: list(value) for key, value in images.items()}
                if masks is not None:
                    masks = {key: list(value) for key, value in masks.items()}
                for key in image_keys:
                    source_images = list(images[key])
                    source_masks = list(masks[key]) if masks is not None else None
                    for index, drop in enumerate(drop_history):
                        if not drop:
                            continue
                        images[key][index] = source_images[index + 1]
                        if source_masks is not None:
                            masks[key][index] = source_masks[index + 1]

        if self.use_albumentations:
            # Use albumentations transforms
            replay = self._paired_image_replay if self._paired_image_replay_active else None
            for view in image_keys:
                assert view in images, f"{view} not in {images}"
                if masks is not None:
                    assert view in masks, f"{view} not in masks"
                view_masks = masks.get(view) if masks else None
                view_images = images[view]

                # Apply transforms with replay for consistency
                transformed_images, replay = apply_with_replay(
                    image_transform, view_images, view_masks, replay
                )
                temporal_stacked_images[view] = torch.stack(transformed_images)  # (T, C, H, W)
            if self._paired_image_replay_active:
                self._paired_image_replay = replay
        else:
            if masks is not None:
                raise ValueError(
                    "Mask transforms require albumentations. Set use_albumentations_transforms=True."
                )
            # Use torchvision transforms
            for view in image_keys:
                assert view in images, f"{view} not in {images}"
                temporal_stacked_images[view] = torch.stack(
                    [image_transform(img) for img in images[view]]
                )  # (T, C, H, W)

        for k, v in temporal_stacked_images.items():
            assert isinstance(k, str), f"{k} is not a string"
            assert isinstance(v, torch.Tensor), f"{v} is not a torch tensor"
            assert v.ndim == 4, f"{v} is not a 4D tensor"
            assert v.dtype == torch.uint8, f"{v} is not a uint8 tensor"
            assert v.shape[1] == 3, f"{v} is not a 3 channel tensor"

        stacked_images = torch.stack(
            [temporal_stacked_images[view] for view in image_keys], dim=1
        ).flatten(0, 1)  # (T*V, C, H, W)

        vlm_inputs = self._apply_vlm_processing(stacked_images, language)
        return vlm_inputs

    def save_pretrained(self, save_directory: str | Path) -> list[Path]:
        save_directory = Path(save_directory)
        save_directory.mkdir(parents=True, exist_ok=True)
        main_config_file = save_directory / "processor_config.json"
        statistics_file = save_directory / "statistics.json"
        embodiment_id_file = save_directory / "embodiment_id.json"

        config = {
            "processor_class": self.__class__.__name__,
            "processor_kwargs": {
                "modality_configs": to_json_serializable(self.modality_configs),
                # Image processing settings
                "image_crop_size": self.image_crop_size,
                "image_target_size": self.image_target_size,
                "use_albumentations": self.use_albumentations,
                "random_rotation_angle": self.random_rotation_angle,
                "color_jitter_params": self.color_jitter_params,
                "shortest_image_edge": self.shortest_image_edge,
                "crop_fraction": self.crop_fraction,
                "letter_box_transform": self.letter_box_transform,
                # VLM settings
                "model_name": self.model_name,
                "model_type": self.model_type,
                "formalize_language": self.formalize_language,
                # State action dimensions
                "max_state_dim": self.max_state_dim,
                "max_action_dim": self.max_action_dim,
                "max_action_horizon": self.max_action_horizon,
                # StateActionProcessor settings
                "use_percentiles": self.use_percentiles,
                "use_mean_std": self.use_mean_std,
                "clip_outliers": self.clip_outliers,
                "apply_sincos_state_encoding": self.apply_sincos_state_encoding,
                "use_relative_action": self.use_relative_action,
                # State augmentation
                "exclude_state": self.exclude_state,
                "state_dropout_prob": self.state_dropout_prob,
                "g1_spatial_state_noise": self.g1_spatial_state_noise,
                "g1_spatial_video_source_crop_profile": self.g1_spatial_video_source_crop_profile,
                "temporal_image_dropout_probs": self.temporal_image_dropout_probs,
            },
        }
        with open(main_config_file, "w") as f:
            json.dump(config, f, indent=2)
        # Save statistics
        with open(statistics_file, "w") as f:
            json.dump(
                to_json_serializable(self.state_action_processor.statistics),
                f,
                indent=2,
            )
        # Save embodiment id mapping
        with open(embodiment_id_file, "w") as f:
            json.dump(self.embodiment_id_mapping, f, indent=2)
        return [main_config_file, statistics_file, embodiment_id_file]

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path: str | Path, **kwargs):
        transformers_loading_kwargs = kwargs.pop(
            "transformers_loading_kwargs", {"trust_remote_code": True}
        )
        hub_keys = (
            "_commit_hash",
            "cache_dir",
            "force_download",
            "local_files_only",
            "proxies",
            "revision",
            "subfolder",
            "token",
        )
        hub_kwargs = {key: kwargs.pop(key) for key in hub_keys if key in kwargs}
        use_auth_token = kwargs.pop("use_auth_token", None)
        if "token" not in hub_kwargs and use_auth_token is not None:
            hub_kwargs["token"] = use_auth_token
        pretrained_model_name_or_path = Path(pretrained_model_name_or_path)
        config_file = pretrained_model_name_or_path / "processor_config.json"
        statistics_file = pretrained_model_name_or_path / "statistics.json"
        embodiment_id_file = pretrained_model_name_or_path / "embodiment_id.json"
        is_local = os.path.isdir(pretrained_model_name_or_path)
        if not is_local:
            config_file = Path(
                cached_file(pretrained_model_name_or_path, "processor_config.json", **hub_kwargs)
            )
            statistics_file = Path(
                cached_file(pretrained_model_name_or_path, "statistics.json", **hub_kwargs)
            )
            embodiment_id_file = Path(
                cached_file(pretrained_model_name_or_path, "embodiment_id.json", **hub_kwargs)
            )

        with open(config_file, "r") as f:
            config = json.load(f)
        with open(statistics_file, "r") as f:
            statistics = json.load(f)
        if embodiment_id_file.exists():
            with open(embodiment_id_file, "r") as f:
                embodiment_id_mapping = json.load(f)
        else:
            embodiment_id_mapping = None
        processor_kwargs = config["processor_kwargs"]
        processor_kwargs["statistics"] = statistics
        processor_kwargs["embodiment_id_mapping"] = embodiment_id_mapping

        # Backfill fields that older checkpoints may not have serialized.
        # Without these, __init__ defaults silently apply — correct today but
        # fragile if defaults ever change.
        processor_kwargs.setdefault("model_name", "nvidia/Cosmos-Reason2-2B")
        processor_kwargs.setdefault("model_type", "qwen")
        processor_kwargs.setdefault("clip_outliers", True)

        # Directly override other processor kwargs
        if kwargs:
            replace_modality_configs = kwargs.pop("replace_modality_configs", False)
            modality_configs = kwargs.pop("modality_configs", {})
            if replace_modality_configs:
                processor_kwargs["modality_configs"] = modality_configs
                processor_kwargs["statistics"] = {
                    tag: stats
                    for tag, stats in processor_kwargs["statistics"].items()
                    if tag in modality_configs
                }
            else:
                # Preserve pretrained embodiments for inference and multi-task use.
                for embodiment_tag, modality_config in modality_configs.items():
                    processor_kwargs["modality_configs"][embodiment_tag] = modality_config
            override_keys = [
                # Training explicitly supplies these through setup._create_dataset.
                # Do not silently keep the pretrained256/.95 image recipe.
                # A plain checkpoint reload supplies no overrides and keeps
                # its saved preprocessing unchanged.
                "image_crop_size",
                "image_target_size",
                "use_albumentations",
                "shortest_image_edge",
                "crop_fraction",
                "letter_box_transform",
                "extra_augmentation_config",
                "random_rotation_angle",
                "color_jitter_params",
                "use_relative_action",
                "exclude_state",
                "state_dropout_prob",
                "g1_spatial_state_noise",
                "g1_spatial_video_source_crop_profile",
                "temporal_image_dropout_probs",
                "use_mean_std",
                "model_name",
                "model_type",
                "max_action_horizon",
                "max_state_dim",
                "max_action_dim",
            ]
            for key in override_keys:
                if key in kwargs:
                    override = kwargs.pop(key)
                    if override is not None:
                        processor_kwargs[key] = override
        return cls(**processor_kwargs, transformers_loading_kwargs=transformers_loading_kwargs)


AutoProcessor.register("Gr00tN1d7", Gr00tN1d7Processor)
