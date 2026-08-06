# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from gr00t.configs.data.embodiment_configs import register_modality_config
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import (
    ActionConfig,
    ActionFormat,
    ActionRepresentation,
    ActionType,
    ModalityConfig,
)


g1_spatial_config = {
    "video": ModalityConfig(
        delta_indices=[0],
        modality_keys=["ego_view"],
    ),
    "state": ModalityConfig(
        delta_indices=[0],
        modality_keys=[
            "proprio",
            "local_key_rot",
            "extra_control",
        ],
        mean_std_embedding_keys=[
            "proprio",
            "local_key_rot",
            "extra_control",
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
            "future_local_key_rot",
            "extra_control_target_q",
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
