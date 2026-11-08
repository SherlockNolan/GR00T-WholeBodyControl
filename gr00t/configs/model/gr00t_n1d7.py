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

from dataclasses import MISSING, asdict, dataclass, field, is_dataclass
from enum import Enum
import json
from pathlib import Path

import torch
from transformers import PretrainedConfig

from . import register_model_config


@dataclass
class Gr00tN1d7Config(PretrainedConfig):
    """Unified configuration for Gr00tN1d7 model with backbone and action head.

    Gr00tN1d7 uses the Cosmos-Reason2-2B (Qwen3-VL architecture) VLM backbone,
    replacing the Eagle backbone used in Gr00tN1d6.
    """

    # Model identification
    model_type: str = "Gr00tN1d7"
    model_dtype: str = "bfloat16"  # Use bfloat16 for Flash Attention compatibility

    # Backbone configuration
    model_name: str = "nvidia/Cosmos-Reason2-2B"
    backbone_model_type: str = "qwen"
    model_revision: str | None = None
    tune_top_llm_layers: int = 0  # Number of top LLM layers to tune
    backbone_embedding_dim: int = 2048  # project_to_dim; must match Cosmos-Reason2-2B hidden size
    tune_llm: bool = False
    tune_visual: bool = False
    select_layer: int = 12
    reproject_vision: bool = False
    use_flash_attention: bool = True
    load_bf16: bool = False  # Enable BF16 loading
    backbone_trainable_params_fp32: bool = True

    ### Processing parameters
    image_crop_size: tuple[int, int] | None = (230, 230)
    image_target_size: tuple[int, int] | None = (256, 256)

    shortest_image_edge: int | None = None
    crop_fraction: float | None = None

    random_rotation_angle: int | None = None
    color_jitter_params: dict[str, float] | None = None
    use_albumentations_transforms: bool = True
    letter_box_transform: bool = False
    # Extra augmentation config (mask-based and others).
    extra_augmentation_config: dict | None = None
    formalize_language: bool = True
    apply_sincos_state_encoding: bool = (
        False  # Global flag to enable per-embodiment sin/cos encoding
    )
    use_percentiles: bool = True
    use_relative_action: bool = False

    # Action head configuration parameters
    use_g1_camera_spatial_head: bool = False
    use_g1_reference_spatial_head: bool = False
    g1_reference_spatial_contract: dict | None = None
    g1_reference_spatial_calibration_sha256: str = ""
    g1_reference_spatial_normalization_sha256: str = ""
    g1_camera_spatial_contract: dict | None = None
    g1_camera_spatial_calibration_sha256: str = ""
    g1_camera_spatial_normalization_sha256: str = ""
    max_state_dim: int = 132  # Default from state_shape
    max_action_dim: int = 132  # Default from action_shape
    action_horizon: int = 40
    hidden_size: int = 1024
    input_embedding_dim: int = 1536

    # State history: number of consecutive state timesteps fed to the state encoder
    state_history_length: int = 1

    # Global parameters
    add_pos_embed: bool = True
    attn_dropout: float = 0.2
    use_vlln: bool = True
    max_seq_len: int = 1024
    use_alternate_vl_dit: bool = True  # True for AlternateVLDiT, False for DiT
    attend_text_every_n_blocks: int = 2

    diffusion_model_cfg: dict = field(
        default_factory=lambda: {
            "positional_embeddings": None,
            "num_layers": 16,
            "num_attention_heads": 32,
            "attention_head_dim": 48,
            "norm_type": "ada_norm",
            "dropout": 0.2,
            "final_dropout": True,
            "output_dim": 1024,
            "interleave_self_attention": True,
        }
    )

    # Flow matching parameters
    num_inference_timesteps: int = 4
    noise_beta_alpha: float = 1.5
    noise_beta_beta: float = 1.0
    noise_s: float = 0.999
    num_timestep_buckets: int = 1000

    # Training parameters
    tune_projector: bool = True
    tune_diffusion_model: bool = True
    tune_vlln: bool = True

    # State augmentation parameters
    state_dropout_prob: float = 0.8  # State dropout probability
    exclude_state: bool = False  # Zero out all state inputs (ablation)
    use_mean_std: bool = False  # Use mean/std normalization instead of min/max

    # Multi-embodiment parameters
    max_num_embodiments: int = 32

    # Optional G1 spatial-reference action head. Disabled by default to preserve
    # official GR00T N1.7 behavior.
    use_g1_spatial_ref_head: bool = False
    # Independent 60x62 dense-trajectory ABI. This is valid only together
    # with use_g1_spatial_ref_head and selects the v2-only decoder/conditioner;
    # legacy checkpoints leave it false and retain their exact code path.
    use_g1_spatial_receding_v2_head: bool = False
    # Opt-in recurrent v2 ABI.  The preceding query's still-future trajectory
    # is supplied as 60 extra condition tokens.  It remains false so existing
    # native, v1 and unconditional-v2 checkpoints keep their exact behavior.
    g1_spatial_previous_chunk_conditioning: bool = False
    g1_spatial_previous_chunk_dropout_prob: float = 0.10
    # Independent residual-recurrent Spatial-v2 ABI.  It consumes only the
    # forty rows that overlap the preceding 60-row query and reconstructs an
    # absolute 60-row action internally.  Defaults keep every existing native,
    # v1 and previous_chunk_v1 checkpoint on its original contract.
    g1_spatial_residual_previous40: bool = False
    # Clean ablation of the residual-recurrent ABI: consume the exact same
    # aligned 40-row preceding plan, but diffuse the public absolute 60-row
    # action directly.  This must never be enabled together with the residual
    # flag; keeping it explicit prevents an accidental fallback to the legacy
    # padded 60-token previous_chunk_v1 contract.
    g1_spatial_absolute_previous40: bool = False
    # Reuses aligned previous40 as transport, NOT as extra condition tokens.
    # Training-time RTC freezes only its first20 rows in the action stream.
    g1_spatial_rtc_enabled: bool = False
    g1_spatial_rtc_soft_overlap: bool = False
    g1_spatial_rtc_action_prior: bool = False
    g1_spatial_self_forcing_anchor: bool = False
    g1_spatial_previous_noise_anchor: bool = False
    g1_spatial_previous_noise_require_data_std: bool = False
    g1_spatial_state_measured_sixpoint_pose: bool = False
    g1_spatial_state_body_joint_angles: bool = False
    g1_spatial_unified_temporal_consistency: bool = False
    g1_spatial_unified_temporal_cross_query: bool = False
    g1_spatial_unified_temporal_derivatives_only: bool = False
    g1_spatial_unified_temporal_loss_weight: float = 0.01
    g1_spatial_unified_temporal_max_total_fraction: float = 0.20
    g1_spatial_rtc_prefix_steps: int = 20
    g1_spatial_rtc_training_prefix_source: str = "demonstration"
    g1_spatial_rtc_predicted_prefix_fraction: float = 0.0
    g1_spatial_previous_chunk_horizon: int = 0
    g1_spatial_previous_chunk_abi: str = ""
    g1_spatial_rotation_residual_convention: str = ""
    g1_spatial_absolute_action_output: bool = False
    g1_spatial_previous_chunk_noise_probability: float = 0.0
    g1_spatial_previous_chunk_clean_prob: float = 1.0
    g1_spatial_previous_noise_temporal_kernel: int = 7
    g1_spatial_previous_noise_min_action_scale: float = 1e-5
    g1_spatial_previous_noise_relative_std: float = 0.0
    # Physical noise magnitudes are checkpoint values, never paths to a local
    # calibration file.  A dedicated open-loop evaluator emits suitable
    # numeric values for a new run.
    g1_spatial_previous_position_noise_std_m: float = 0.0
    g1_spatial_previous_position_noise_clip_m: float = 0.0
    g1_spatial_previous_rotation_noise_std_rad: float = 0.0
    g1_spatial_previous_rotation_noise_clip_rad: float = 0.0
    g1_spatial_previous_wrist_noise_std_rad: float = 0.0
    g1_spatial_previous_wrist_noise_clip_rad: float = 0.0
    g1_spatial_previous_hand_joint_noise_std_rad: float = 0.0
    g1_spatial_previous_hand_joint_noise_clip_rad: float = 0.0
    # Opt-in query-image history for the recurrent Spatial v2 ABI.  The
    # default remains one so official/native and existing Spatial checkpoints
    # retain their exact visual input contract.
    g1_spatial_visual_history_frames: int = 1
    g1_spatial_temporal_image_dropout_probs: list[float] = field(default_factory=list)
    g1_spatial_condition_dim: int = 0
    g1_spatial_condition_state_start: int = 0
    g1_spatial_condition_state_end: int = 0
    g1_spatial_zero_init_conditioner: bool = False
    g1_spatial_action_groups: dict[str, int] = field(default_factory=dict)
    # This list is the ABI for concatenated G1 spatial action tensors. JSON
    # object key order is not stable across HF save/load, so never infer the
    # action layout from ``g1_spatial_action_groups`` alone.
    g1_spatial_action_group_order: list[str] = field(
        default_factory=lambda: [
            "future_heading_xy_world_z_key_pos",
            "future_heading_key_rot",
            "extra_control_target",
        ]
    )
    g1_spatial_action_loss_weights: dict[str, float] = field(default_factory=dict)
    # Packed G1 dataset rows contain one complete [15, 62] action chunk.  Do
    # not silently accept a partially masked chunk: position, rotation, wrist
    # and hand-joint objectives supervise every configured horizon timestep.
    g1_spatial_require_full_horizon_supervision: bool = True
    # G1 is supervised only through decoded physical endpoint objectives. The
    # raw flow-velocity MSE remains observable as a metric but is not optimized.
    g1_spatial_flow_loss_weight: float = 0.0
    g1_spatial_quat_group: str = "future_heading_key_rot"
    g1_spatial_quat_width: int = 4
    g1_spatial_project_quat_actions: bool = True
    # Current-frame heading-key rotations inside the 79-D semantic G1 state. Rotation
    # flow starts from a wrapped Gaussian around these poses, not Haar SO(3).
    g1_spatial_state_rotation_start: int = 47
    g1_spatial_state_rotation_end: int = 71
    g1_spatial_state_gravity_hands_only: bool = False
    g1_spatial_state_pelvis_anchor_pose: bool = False
    g1_spatial_state_noise: dict = field(default_factory=dict)
    g1_spatial_rotation_flow_reference: str = "measured_key_rotations"
    g1_spatial_query_anchor_source: str = "measured_pelvis"
    # The shared trajectory conditioner reads all 79 semantic dimensions. The
    # final two values are current left/right closure and are needed now that
    # hand pose is part of the same diffusion trajectory instead of a side head.
    g1_spatial_state_gripper_start: int = 77
    g1_spatial_state_gripper_end: int = 79
    g1_spatial_trigger_state_dim: int = 79  # legacy checkpoint field
    g1_spatial_rotation_base_noise_std_rad: float = 0.5
    # SO(3) flow stays on-manifold through exponential-map integration.
    g1_spatial_project_quat_each_denoising_step: bool = False  # legacy no-op
    g1_spatial_physics_loss_weight: float = 0.05
    g1_spatial_quat_unit_loss_weight: float = 0.0
    g1_spatial_quat_smooth_loss_weight: float = 0.0
    g1_spatial_temporal_accel_loss_weight: float = 0.01
    g1_spatial_keypoint_position_loss_weight: float = 8.5
    g1_spatial_keypoint_pair_loss_weight: float = 0.25
    g1_spatial_rotation_flow_loss_weight: float = 1.0
    g1_spatial_rotation_geodesic_loss_weight: float = 0.10
    g1_spatial_rotation_relative_loss_weight: float = 0.05
    g1_spatial_rotation_quat_norm_loss_weight: float = 0.0
    g1_spatial_extra_control_loss_weight: float = 1.0
    g1_spatial_extra_control_wrist_dim: int = 6
    g1_spatial_extra_control_wrist_loss_weight: float = 1.0
    g1_spatial_hand_joint_loss_weight: float = 1.0
    # Adjacent asynchronous queries are decoded to world coordinates and
    # matched over their fractional 15-step overlap. These are robust Huber
    # scales set from same-stage p95 data stability, not the looser 3 cm / 5
    # degree open-loop acceptance criteria.
    g1_spatial_reference_step_s: float = 0.1
    g1_spatial_consistency_position_tolerance_m: float = 0.01
    g1_spatial_consistency_rotation_tolerance_rad: float = 0.03490658503988659
    g1_spatial_consistency_wrist_tolerance_rad: float = 0.03
    g1_spatial_consistency_hand_joint_tolerance_rad: float = 0.10
    g1_spatial_consistency_decay_s: float = 0.5
    # Optional deployment-aware overlap weighting.  A negative activation row
    # preserves the historical exponential decay used by existing models.
    g1_spatial_consistency_activation_step: int = -1
    g1_spatial_consistency_pre_activation_weight: float = 1.0
    g1_spatial_consistency_position_velocity_tolerance_m_s: float = 0.10
    g1_spatial_consistency_position_acceleration_tolerance_m_s2: float = 1.0
    g1_spatial_consistency_rotation_velocity_tolerance_rad_s: float = 0.35
    g1_spatial_consistency_position_velocity_loss_weight: float = 0.0
    g1_spatial_consistency_position_acceleration_loss_weight: float = 0.0
    g1_spatial_consistency_rotation_velocity_loss_weight: float = 0.0
    g1_spatial_consistency_position_loss_weight: float = 0.05
    g1_spatial_consistency_rotation_loss_weight: float = 0.05
    g1_spatial_consistency_wrist_loss_weight: float = 0.05
    g1_spatial_consistency_hand_joint_loss_weight: float = 0.02
    # Consistency is an auxiliary objective.  Let the supervised physical
    # endpoint losses establish an accurate predictor first, then introduce
    # overlap consistency gradually.  The relative budget prevents agreement
    # between adjacent chunks from overwhelming agreement with ground truth.
    g1_spatial_consistency_warmup_steps: int = 0
    g1_spatial_consistency_ramp_steps: int = 0
    # Non-positive keeps the legacy uncapped behavior. New runs opt in.
    g1_spatial_consistency_max_primary_fraction: float = 0.0
    # Raw Euclidean flow MSE is not optimized by the Spatial head and the SO(3)
    # quaternion slice is produced by a separate tangent flow.  Keep this
    # misleading diagnostic opt-in instead of showing it as an action loss.
    g1_spatial_log_unoptimized_flow_diagnostics: bool = False

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        for key, value in kwargs.items():
            setattr(self, key, value)

        # Ensures that all dataclass defaults (including those using default_factory)
        # are explicitly assigned to the instance, even if dataclasses initialization or subclassing
        # (PretrainedConfig) interferes with normal default injection.
        for f in self.__dataclass_fields__.values():
            if not hasattr(self, f.name):
                if f.default is not MISSING:
                    setattr(self, f.name, f.default)
                elif getattr(f, "default_factory", MISSING) is not MISSING:
                    setattr(self, f.name, f.default_factory())

    def to_filtered_dict(self, exclude_augment: bool = True) -> dict:
        """Return a dictionary representation of this config, optionally excluding augmentation keys."""
        # ``Gr00tN1d7Config`` is both a dataclass and a Hugging Face
        # ``PretrainedConfig``.  A checkpoint can contain valid architecture
        # keys that were not declared as dataclass fields by this checkout.
        # Start from HF's full serialization so those keys remain part of the
        # saved architecture contract, then overwrite with dataclass defaults
        # where applicable.
        cfg = super().to_dict()
        if is_dataclass(self):
            cfg.update(asdict(self))
        else:
            cfg.update(self.__dict__)

        if exclude_augment:
            exclude_keys = {
                "random_rotation_angle",
                "color_jitter_params",
                "use_albumentations_transforms",
                "formalize_language",
                "image_crop_size",
                "image_target_size",
                "shortest_image_edge",
                "crop_fraction",
            }
            cfg = {k: v for k, v in cfg.items() if k not in exclude_keys}

        return cfg

    def to_filtered_json(self, exclude_augment: bool = True, **kwargs) -> str:
        """Return a JSON string of this config, optionally excluding augmentation keys."""

        def default(o):
            if isinstance(o, (Path, torch.dtype, torch.device)):
                return str(o)
            if isinstance(o, Enum):
                return o.value
            return str(o)

        return json.dumps(
            self.to_filtered_dict(exclude_augment),
            indent=2,
            default=default,
            **kwargs,
        )


register_model_config("Gr00tN1d7", Gr00tN1d7Config)
