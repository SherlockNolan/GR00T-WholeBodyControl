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

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np

from gr00t.data.embodiment_tags import EmbodimentTag


class MessageType(Enum):
    START_OF_EPISODE = "start_of_episode"
    END_OF_EPISODE = "end_of_episode"
    EPISODE_STEP = "episode_step"
    IMAGE = "image"
    TEXT = "text"


class ActionRepresentation(Enum):
    RELATIVE = "relative"
    DELTA = "delta"
    ABSOLUTE = "absolute"


class ActionType(Enum):
    EEF = "eef"
    NON_EEF = "non_eef"


class ActionFormat(Enum):
    DEFAULT = "default"
    XYZ_ROT6D = "xyz+rot6d"
    XYZ_ROTVEC = "xyz+rotvec"


def _parse_enum(value: Any, enum_cls: type[Enum], field_name: str) -> Enum:
    """Accept both enum names and serialized enum values.

    ``Config.save`` intentionally writes values such as ``"absolute"`` for
    portable YAML.  Older modality parsing accepted only member names such as
    ``"ABSOLUTE"``, which made a saved training config impossible to reload.
    """
    if isinstance(value, enum_cls):
        return value
    if isinstance(value, str):
        try:
            return enum_cls[value]
        except KeyError:
            pass
    try:
        return enum_cls(value)
    except (TypeError, ValueError) as exc:
        choices = ", ".join(member.name for member in enum_cls)
        raise ValueError(
            f"Invalid {field_name}={value!r}; expected one of enum names or values for {choices}"
        ) from exc


@dataclass
class VLAStepData:
    """
    Represents a single step of VLA (Vision-Language-Action) data.

    This is the core data structure returned by datasets, containing raw observation
    and action data that will be processed by the SequenceVLAProcessor.
    """

    # Core data
    images: dict[str, list[np.ndarray]]  # view_name -> list[np.ndarray] (for temporal stacking)
    states: dict[
        str, np.ndarray
    ]  # state_name -> np.ndarray (dim,) for single step or (horizon, dim) for trajectory
    actions: dict[str, np.ndarray]  # action_name -> np.ndarray (horizon, dim) for action chunk
    masks: dict[str, list[np.ndarray]] | None = None  # view_name -> list[np.ndarray] (H, W)
    text: str | None = None  # Optional task description or instruction
    embodiment: EmbodimentTag = (
        EmbodimentTag.NEW_EMBODIMENT
    )  # Optional embodiment tag for cross-embodiment training
    is_demonstration: bool = False  # Whether the step is a demonstration. If True, no loss should be computed for this step.

    # Flexible metadata that can be extended by users
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ActionConfig:
    rep: ActionRepresentation
    type: ActionType
    format: ActionFormat
    state_key: str | None = None


@dataclass
class ModalityConfig:
    """Configuration for a modality defining how data should be sampled and loaded.

    This class specifies which indices to sample relative to a base index and which
    keys to load for a particular modality (e.g., video, state, action).
    """

    delta_indices: list[int]
    """Delta indices to sample relative to the current index. The returned data will correspond to the original data at a sampled base index + delta indices."""
    modality_keys: list[str]
    """The keys to load for the modality in the dataset."""
    sin_cos_embedding_keys: list[str] | None = None
    """Optional list of keys to apply sin/cos encoding. If None or empty, use min/max normalization for all keys."""
    mean_std_embedding_keys: list[str] | None = None
    """Optional list of keys to apply mean/std normalization. If None or empty, use min/max normalization for all keys."""
    identity_embedding_keys: list[str] | None = None
    """Optional list of keys to pass through without normalization. Use for manifold-valued slots whose raw values carry physical constraints."""
    action_configs: list[ActionConfig] | None = None
    action_chunk_horizon: int | None = None
    """Optional horizon stored inside each sampled action row. If set, action.delta_indices can remain [0]."""
    paired_step_offset: int | None = None
    """Optional positive episode-row offset for paired consistency supervision."""
    paired_validity_key: str | None = None
    """Optional boolean parquet column selecting rows eligible for paired supervision."""
    paired_focus_action_key: str | None = None
    """Optional action key whose transition defines a high-value paired-training region."""
    paired_focus_channel: int = -1
    """Channel inside ``paired_focus_action_key`` used to detect the transition."""
    paired_focus_threshold: float = 0.5
    """First row whose step-zero value reaches this threshold anchors the focus region."""
    paired_focus_pre_steps: int = 0
    """Number of paired query rows before the transition included in the focus region."""
    paired_focus_post_steps: int = 0
    """Number of paired query rows after the transition included in the focus region."""
    paired_focus_repeat: int = 1
    """Total sampling multiplicity for rows in the focus region; one disables oversampling."""
    paired_focus_motion_width: int = 0
    """Leading channels used to detect within-chunk motion; zero disables motion focus."""
    paired_focus_motion_threshold: float = 0.0
    """Minimum max channel span inside a stored action chunk for motion focus."""
    metadata_keys: list[str] | None = None
    """Numeric parquet columns retained as loss-only metadata, never as VLA modalities."""

    def __post_init__(self):
        """Validate fields and set default values."""
        if self.delta_indices is None or not isinstance(self.delta_indices, list):
            raise ValueError(f"delta_indices must be a non-None list, got {self.delta_indices!r}")
        if self.action_chunk_horizon is not None and int(self.action_chunk_horizon) <= 0:
            raise ValueError(
                f"action_chunk_horizon must be positive when set, got {self.action_chunk_horizon!r}"
            )
        if self.paired_step_offset is not None and int(self.paired_step_offset) <= 0:
            raise ValueError(
                f"paired_step_offset must be positive when set, got {self.paired_step_offset!r}"
            )
        if int(self.paired_focus_repeat) <= 0:
            raise ValueError(
                f"paired_focus_repeat must be positive, got {self.paired_focus_repeat!r}"
            )
        if int(self.paired_focus_pre_steps) < 0 or int(self.paired_focus_post_steps) < 0:
            raise ValueError("paired focus pre/post steps must be non-negative")
        if int(self.paired_focus_motion_width) < 0:
            raise ValueError("paired_focus_motion_width must be non-negative")
        if float(self.paired_focus_motion_threshold) < 0.0:
            raise ValueError("paired_focus_motion_threshold must be non-negative")
        if self.paired_focus_action_key is not None and self.paired_step_offset is None:
            raise ValueError("paired_focus_action_key requires paired_step_offset")
        if self.paired_validity_key is not None and self.paired_step_offset is None:
            raise ValueError("paired_validity_key requires paired_step_offset")
        if self.metadata_keys is not None and not isinstance(self.metadata_keys, list):
            raise ValueError(f"metadata_keys must be a list when set, got {self.metadata_keys!r}")
        if (
            self.modality_keys is None
            or not isinstance(self.modality_keys, list)
            or len(self.modality_keys) == 0
        ):
            raise ValueError(f"modality_keys must be a non-empty list, got {self.modality_keys!r}")
        if self.action_configs is not None:
            assert len(self.action_configs) == len(self.modality_keys), (
                f"Number of action configs ({len(self.action_configs)}) must match number of modality keys ({len(self.modality_keys)})"
            )
            parsed_action_configs = []
            for action_config in self.action_configs:
                if isinstance(action_config, dict):
                    action_config = ActionConfig(
                        rep=_parse_enum(
                            action_config["rep"], ActionRepresentation, "action_configs.rep"
                        ),
                        type=_parse_enum(
                            action_config["type"], ActionType, "action_configs.type"
                        ),
                        format=_parse_enum(
                            action_config["format"], ActionFormat, "action_configs.format"
                        ),
                        state_key=action_config.get("state_key", None),
                    )
                parsed_action_configs.append(action_config)
            self.action_configs = parsed_action_configs
