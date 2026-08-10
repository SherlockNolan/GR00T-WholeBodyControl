# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import os

from gr00t.configs.data.embodiment_configs import register_modality_config
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import (
    ActionConfig,
    ActionFormat,
    ActionRepresentation,
    ActionType,
    ModalityConfig,
)


def _env_int_list(name: str, default: list[int]) -> list[int]:
    value = os.environ.get(name)
    if not value:
        return default
    return [int(item.strip()) for item in value.split(",") if item.strip()]


G1_STATE_DELTA_INDICES = _env_int_list("G1_SPATIAL_STATE_DELTA_INDICES", [-4, -3, -2, -1, 0])


g1_spatial_config = {
    "video": ModalityConfig(
        delta_indices=[0],
        modality_keys=["ego_view"],
    ),
    "state": ModalityConfig(
        delta_indices=G1_STATE_DELTA_INDICES,
        modality_keys=[
            "proprio",
            "local_key_rot",
            "extra_control",
        ],
        mean_std_embedding_keys=[
            "proprio",
            "extra_control",
        ],
        identity_embedding_keys=[
            "local_key_rot",
        ],
    ),
    # Each dataset row is one 3-4Hz VLA decision. Its action cell stores the
    # complete 15-step low-level spatial-ref chunk as [15, 80].
    "action": ModalityConfig(
        delta_indices=[0],
        action_chunk_horizon=15,
        modality_keys=[
            "future_dif_local_key_pos",
            "future_local_key_pos",
            "future_local_key_rot",
            "extra_control_target_q",
        ],
        mean_std_embedding_keys=[
            "future_dif_local_key_pos",
            "future_local_key_pos",
            "extra_control_target_q",
        ],
        identity_embedding_keys=[
            "future_local_key_rot",
        ],
        action_configs=[
            ActionConfig(
                rep=ActionRepresentation.ABSOLUTE,
                type=ActionType.NON_EEF,
                format=ActionFormat.DEFAULT,
            ),
            ActionConfig(
                rep=ActionRepresentation.ABSOLUTE,
                type=ActionType.NON_EEF,
                format=ActionFormat.DEFAULT,
            ),
            ActionConfig(
                rep=ActionRepresentation.ABSOLUTE,
                type=ActionType.NON_EEF,
                format=ActionFormat.DEFAULT,
            ),
            ActionConfig(
                rep=ActionRepresentation.ABSOLUTE,
                type=ActionType.NON_EEF,
                format=ActionFormat.DEFAULT,
            ),
        ],
    ),
    "language": ModalityConfig(
        delta_indices=[0],
        modality_keys=["task"],
    ),
}


register_modality_config(g1_spatial_config, embodiment_tag=EmbodimentTag.NEW_EMBODIMENT)
