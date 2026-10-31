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

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

from gr00t.data.interfaces import ShardedDataset
from gr00t.data.query_adaptive import PredictedPreviousCache, dataset_fingerprint, query_id
from gr00t.data.types import EmbodimentTag, MessageType, ModalityConfig, VLAStepData
from gr00t.data.utils import as_float32_array

from .lerobot_episode_loader import LeRobotEpisodeLoader


def extract_step_data(
    episode_data: pd.DataFrame,
    step_index: int,
    modality_configs: dict[str, ModalityConfig],
    embodiment_tag: EmbodimentTag,
    allow_padding: bool = False,
) -> VLAStepData:
    step_data = {}

    # Extract data for each configured modality
    for modality, config in modality_configs.items():
        step_data[modality] = {}
        # Sample timesteps according to delta indices configuration
        indices_to_load = [step_index + delta_index for delta_index in config.delta_indices]
        if allow_padding:
            indices_to_load = [max(0, min(idx, len(episode_data) - 1)) for idx in indices_to_load]
        for key in config.modality_keys:
            if f"{modality}.{key}" in episode_data.columns:
                modality_data = episode_data[f"{modality}.{key}"].iloc[indices_to_load]
            else:
                raise KeyError(
                    f"{modality}.{key} not found in episode data, available keys: {episode_data.columns}"
                )
            if modality in ["state", "action"]:
                # Stack arrays for numerical modalities
                step_data[modality][key] = np.vstack(
                    [as_float32_array(modality_data.iloc[i]) for i in range(len(modality_data))]
                )
            else:
                # Keep as lists for other modalities (video, language)
                step_data[modality][key] = modality_data.tolist()

    # Parse extracted data into VLAStepData structure
    video_data = step_data.get("video", {})
    mask_data = step_data.get("mask", {})
    state_data = step_data.get("state", {})
    # The raw row stores pelvis pose in THAT row's query anchor. All three
    # historical poses must instead be expressed in THIS sample's anchor.
    pose_key, rot_key = "pelvis_heading_xy_world_z_pos", "pelvis_heading_rot"
    if pose_key in state_data or rot_key in state_data or "measured_key_pos" in state_data:
        from gr00t.data.predicted_previous import reexpress_pelvis_history_in_query_anchor

        if (pose_key in state_data) != (rot_key in state_data):
            raise ValueError("Ground pelvis history requires both position and xyzw rotation")
        deltas = modality_configs["state"].delta_indices
        if deltas not in ([0], [-2, -1, 0]):
            raise ValueError(
                "Ground pelvis state requires explicit current-only or legacy three-frame indices"
            )
        indices = [step_index + d for d in deltas]
        if allow_padding:
            indices = np.clip(indices, 0, len(episode_data) - 1).tolist()
        root_key, yaw_key = "g1_spatial_v2_query_root_xyz", "g1_spatial_v2_query_root_heading_yaw"
        roots = np.stack([as_float32_array(v) for v in episode_data[root_key].iloc[indices]])
        yaws = np.asarray(episode_data[yaw_key].iloc[indices], np.float64)
        if pose_key in state_data:
            state_data[pose_key], state_data[rot_key] = reexpress_pelvis_history_in_query_anchor(
                state_data[pose_key],
                state_data[rot_key],
                roots,
                yaws,
                as_float32_array(episode_data[root_key].iloc[step_index]),
                float(episode_data[yaw_key].iloc[step_index]),
            )
    if "measured_key_pos" in state_data:
        from gr00t.data.state_action.g1_measured_sixpoint import reanchor_sixpoint

        state_data["measured_key_pos"], state_data["measured_key_rot"] = reanchor_sixpoint(
            state_data["measured_key_pos"],
            state_data["measured_key_rot"],
            roots,
            yaws,
            as_float32_array(episode_data[root_key].iloc[step_index]),
            float(episode_data[yaw_key].iloc[step_index]),
        )
    action_data = step_data.get("action", {})
    language_data = step_data.get("language", {})
    assert len(language_data) == 1, f"Expected 1 language, got {len(language_data)}"
    text = language_data[list(language_data.keys())[0]][0]

    vla_step_data = VLAStepData(
        images=video_data,
        masks=mask_data if mask_data else None,
        states=state_data,
        actions=action_data,
        text=text,
        embodiment=embodiment_tag,
    )
    metadata_keys = {
        key
        for config in modality_configs.values()
        for key in (getattr(config, "metadata_keys", None) or [])
    }
    for key in metadata_keys:
        if key not in episode_data.columns:
            raise KeyError(f"Configured loss metadata {key!r} is absent from episode data")
        vla_step_data.metadata[key] = as_float32_array(episode_data[key].iloc[step_index])
    return vla_step_data


class ShardedSingleStepDataset(ShardedDataset):
    """
    Single-step dataset that creates shards from individual timesteps across episodes.

    This dataset implementation provides step-level data access for VLA training by:
    1. Loading episodes using LeRobotEpisodeLoader
    2. Splitting episodes into individual timesteps
    3. Organizing timesteps into balanced shards for efficient loading
    4. Supporting episode subsampling for data efficiency

    The sharding strategy ensures balanced shard sizes while maintaining randomization
    across episodes and timesteps within episodes. Each shard contains a mix of
    timesteps from different episodes to improve training diversity.

    Key features:
    - Step-level data access (vs episode-level)
    - Balanced sharding for consistent batch sizes
    - Episode subsampling via sampling rate
    - Integration with LeRobot data format
    - Support for multi-modal data (video, state, action, language)

    Args:
        dataset_path: Path to LeRobot format dataset directory
        embodiment_tag: Embodiment identifier for cross-embodiment training
        modality_configs: Configuration for each modality (sampling, keys)
        shard_size: Target number of timesteps per shard
        episode_sampling_rate: Fraction of episode timesteps to use (for efficiency)
        seed: Random seed for reproducible sharding and sampling
        allow_padding: Whether to allow padding of indices to valid range [0, max_length - 1]

    Example:
        >>> dataset = ShardedSingleStepDataset(
        ...     dataset_path="/path/to/lerobot_dataset",
        ...     embodiment_tag=EmbodimentTag.FRANKA,
        ...     modality_configs={
        ...         "video": ModalityConfig(delta_indices=[0], modality_keys=["front_cam"]),
        ...         "state": ModalityConfig(delta_indices=[0], modality_keys=["joint_positions"]),
        ...         "action": ModalityConfig(
        ...             delta_indices=list(range(8)), modality_keys=["joint_velocities"]
        ...         ),
        ...     },
        ...     shard_size=1024,
        ...     episode_sampling_rate=0.1,
        ... )
        >>> shard_data = dataset.get_shard(0)  # Get first shard of processed timesteps
    """

    def __init__(
        self,
        dataset_path: str | Path,
        embodiment_tag: EmbodimentTag,
        modality_configs: dict[str, ModalityConfig],
        shard_size: int = 2**10,  # 1024 steps
        episode_sampling_rate: float = 0.1,
        seed: int = 42,
        allow_padding: bool = False,
    ):
        """Initialize single-step dataset with sharding configuration."""
        super().__init__(dataset_path)
        self.embodiment_tag = embodiment_tag
        self.modality_configs = modality_configs
        self.shard_size = shard_size
        self.episode_sampling_rate = episode_sampling_rate
        self.seed = seed
        self.allow_padding = allow_padding
        self.adaptive_importance_sampling = os.environ.get(
            "G1_SPATIAL_ADAPTIVE_IMPORTANCE_SAMPLING", "0"
        ).strip().lower() in {"1", "true", "yes", "on"}
        self.importance_granularity = os.environ.get(
            "G1_SPATIAL_IMPORTANCE_GRANULARITY", "progress"
        )
        if self.importance_granularity not in {"progress", "query"}:
            raise ValueError("Unknown importance granularity")
        self.query_fingerprint = (
            dataset_fingerprint(dataset_path)
            if self.importance_granularity == "query"
            or os.environ.get("G1_SPATIAL_FEEDBACK_REQUESTS")
            else None
        )
        self.predicted_previous_probability = float(
            os.environ.get("G1_SPATIAL_PREDICTED_PREVIOUS_PROBABILITY", "0")
        )
        if not 0 <= self.predicted_previous_probability <= 1:
            raise ValueError("Invalid predicted previous probability")
        cache_root = os.environ.get("G1_SPATIAL_PREDICTED_PREVIOUS_CACHE", "")
        self.predicted_previous_cache = None
        if (
            os.environ.get("G1_SPATIAL_SELF_FORCING_ANCHOR") == "1"
            and self.predicted_previous_probability
        ):
            raise ValueError(
                "Self-forcing requires fresh late binding, not shard-preloaded feedback"
            )
        if self.predicted_previous_probability:
            if not cache_root:
                raise ValueError("Predicted previous requires a committed cache")
            self.predicted_previous_cache = PredictedPreviousCache(
                cache_root, dataset_fingerprint(dataset_path)
            )
        self.importance_progress_bins = int(
            os.environ.get("G1_SPATIAL_IMPORTANCE_PROGRESS_BINS", "20")
        )
        if self.adaptive_importance_sampling and self.importance_progress_bins < 2:
            raise ValueError("G1 spatial importance sampling needs at least two progress bins")
        self.processor = None
        self.rng = np.random.default_rng(seed)
        action_delta_indices = modality_configs["action"].delta_indices
        self.action_horizon = max(action_delta_indices) - min(action_delta_indices) + 1
        self.paired_step_offset = getattr(modality_configs["action"], "paired_step_offset", None)
        if self.paired_step_offset is not None:
            self.paired_step_offset = int(self.paired_step_offset)
        self.paired_validity_key = getattr(modality_configs["action"], "paired_validity_key", None)
        action_config = modality_configs["action"]
        self.paired_focus_action_key = getattr(action_config, "paired_focus_action_key", None)
        self.paired_focus_channel = int(getattr(action_config, "paired_focus_channel", -1))
        self.paired_focus_threshold = float(getattr(action_config, "paired_focus_threshold", 0.5))
        self.paired_focus_pre_steps = int(getattr(action_config, "paired_focus_pre_steps", 0))
        self.paired_focus_post_steps = int(getattr(action_config, "paired_focus_post_steps", 0))
        self.paired_focus_repeat = int(getattr(action_config, "paired_focus_repeat", 1))
        self.paired_focus_motion_width = int(getattr(action_config, "paired_focus_motion_width", 0))
        self.paired_focus_motion_threshold = float(
            getattr(action_config, "paired_focus_motion_threshold", 0.0)
        )

        self.episode_loader = LeRobotEpisodeLoader(
            dataset_path=dataset_path,
            modality_configs=modality_configs,
        )

        # Create balanced shards from episode timesteps
        self.shard_dataset()

    @staticmethod
    def _importance_task_code(task_text: str) -> int:
        """Return a stable, compact task code that stays exact in float32 logs."""

        digest = hashlib.blake2s(task_text.encode("utf-8"), digest_size=2).digest()
        return int.from_bytes(digest, byteorder="big", signed=False)

    def _importance_group(self, task_text: str, step_index: int, length: int) -> int:
        denominator = max(1, int(length) - 1)
        progress = min(1.0, max(0.0, float(step_index) / float(denominator)))
        progress_bin = min(
            self.importance_progress_bins - 1,
            int(progress * self.importance_progress_bins),
        )
        return self._importance_task_code(task_text) * self.importance_progress_bins + progress_bin

    def get_query_shard_ids(self):
        return [
            [query_id(self.query_fingerprint, ep, step) for ep, steps in shard for step in steps]
            for shard in self.sharded_episodes
        ]

    def get_importance_group_catalog(self) -> dict[int, dict[str, object]]:
        """Describe task/progress groups without adding task semantics to the model."""

        if not self.adaptive_importance_sampling:
            return {}
        if getattr(self, "importance_granularity", "progress") == "query":
            return {
                query_id(self.query_fingerprint, ep, step): {
                    "dataset": self.query_fingerprint,
                    "episode": int(ep),
                    "query": int(step),
                }
                for shard in self.sharded_episodes
                for ep, steps in shard
                for step in steps
            }
        catalog: dict[int, dict[str, object]] = {}
        for task_text in sorted(set(self.episode_loader.tasks_map.values())):
            task_code = self._importance_task_code(str(task_text))
            for progress_bin in range(self.importance_progress_bins):
                group_id = task_code * self.importance_progress_bins + progress_bin
                entry = {
                    "task": str(task_text),
                    "task_code": task_code,
                    "progress_bin": progress_bin,
                    "progress_start": progress_bin / self.importance_progress_bins,
                    "progress_stop": (progress_bin + 1) / self.importance_progress_bins,
                }
                previous = catalog.get(group_id)
                if previous is not None and previous != entry:
                    raise ValueError(
                        "Importance task-code collision; increase the digest width: "
                        f"{previous} vs {entry}"
                    )
                catalog[group_id] = entry
        return catalog

    def _focused_pair_step_indices(self, episode_index: int, effective_length: int) -> np.ndarray:
        """Return paired rows around close events and wrist-motion chunks."""

        if (
            self.paired_step_offset is None
            or self.paired_focus_action_key is None
            or self.paired_focus_repeat <= 1
            or effective_length <= 0
        ):
            return np.empty((0,), dtype=np.int64)
        # Index construction needs only parquet action columns.  Calling the
        # full episode loader here also decodes every video frame, turning a
        # one-time metadata pass into minutes of unnecessary MP4 I/O.
        episode = self.episode_loader._load_parquet_data(episode_index)
        column = f"action.{self.paired_focus_action_key}"
        if column not in episode.columns:
            raise KeyError(f"Paired focus action {column!r} is absent from episode {episode_index}")
        focused_steps: set[int] = set()
        transition = None
        for step_index in range(effective_length):
            action = np.asarray(episode[column].iloc[step_index], dtype=np.float32)
            if action.ndim == 0:
                raise ValueError(f"Paired focus action {column!r} must have a channel axis")
            first_row = action[0] if action.ndim > 1 else action
            if (
                transition is None
                and -first_row.size <= self.paired_focus_channel < first_row.size
                and float(first_row[self.paired_focus_channel]) >= self.paired_focus_threshold
            ):
                transition = step_index
            motion_width = int(getattr(self, "paired_focus_motion_width", 0))
            motion_threshold = float(getattr(self, "paired_focus_motion_threshold", 0.0))
            if motion_width > 0:
                if action.ndim < 2:
                    raise ValueError(
                        f"Motion-focused action {column!r} must be [horizon, channels], "
                        f"got {action.shape} in episode {episode_index} step {step_index}"
                    )
                width = motion_width
                if action.shape[-1] < width:
                    raise ValueError(
                        f"Motion-focused action {column!r} width {action.shape[-1]} "
                        f"is smaller than requested {width}"
                    )
                motion = action[..., :width]
                if not np.isfinite(motion).all():
                    raise ValueError(f"Motion-focused action {column!r} contains non-finite values")
                channel_span = np.max(motion, axis=0) - np.min(motion, axis=0)
                if float(np.max(np.abs(channel_span))) >= motion_threshold:
                    focused_steps.add(step_index)

        if transition is not None:
            focused_steps.add(transition)
        if not focused_steps:
            return np.empty((0,), dtype=np.int64)

        expanded: set[int] = set()
        for focus_step in focused_steps:
            start = max(0, focus_step - self.paired_focus_pre_steps)
            stop = min(
                effective_length,
                focus_step + self.paired_focus_post_steps + 1,
            )
            expanded.update(range(start, stop))
        return np.asarray(sorted(expanded), dtype=np.int64)

    def _valid_pair_step_indices(self, episode_index: int, effective_length: int) -> np.ndarray:
        """Return rows whose adjacent pair shares one predictable motion segment."""

        indices = np.arange(0, effective_length, dtype=np.int64)
        if self.paired_step_offset is None or self.paired_validity_key is None:
            return indices
        # Pair validity is parquet metadata; never decode video while building
        # the sharded timestep index.
        episode = self.episode_loader._load_parquet_data(episode_index)
        column = str(self.paired_validity_key)
        if column not in episode.columns:
            raise KeyError(
                f"Paired validity column {column!r} is absent from episode {episode_index}"
            )
        validity = np.asarray(episode[column].iloc[:effective_length], dtype=bool)
        if validity.shape != (effective_length,):
            raise ValueError(
                f"Paired validity column {column!r} has shape {validity.shape}, "
                f"expected {(effective_length,)}"
            )
        return indices[validity]

    def shard_dataset(self):
        """
        Create balanced shards by distributing episode timesteps across shards.

        The sharding process:
        1. Shuffle episode order for randomization
        2. Split each episode into multiple sub-sequences based on sampling rate
        3. Distribute sub-sequences across shards to balance shard sizes
        4. Use greedy assignment to minimize shard size variance

        This approach ensures:
        - Balanced shard sizes for consistent training batches
        - Diversity within shards (mix of episodes and timesteps)
        - Reproducible sharding based on seed
        """
        shuffled_episode_indices = self.rng.permutation(len(self.episode_loader.episode_lengths))
        num_splits = int(1 / self.episode_sampling_rate)

        assert len(shuffled_episode_indices) > 0, (
            f"No valid trajectories found for dataset {self.dataset_path}"
        )

        # Build non-empty episode sub-sequences first. Small datasets can have fewer
        # non-empty sub-sequences than the shard count implied by shard_size.
        episode_splits = []
        total_steps = 0
        for ep_idx in shuffled_episode_indices:
            effective_length = self.get_effective_episode_length(ep_idx)
            step_indices = self._valid_pair_step_indices(ep_idx, effective_length)
            focused = self._focused_pair_step_indices(ep_idx, effective_length)
            if focused.size:
                # The base copy is already present. Append repeat-1 copies so
                # final approach/contact receives extra optimization without
                # discarding walking and lift supervision.
                focused = np.intersect1d(focused, step_indices, assume_unique=False)
                step_indices = np.concatenate(
                    [step_indices] + [focused for _ in range(self.paired_focus_repeat - 1)]
                )
            self.rng.shuffle(step_indices)
            total_steps += len(step_indices)
            for i in range(num_splits):
                split_step_indices = step_indices[i::num_splits]
                if len(split_step_indices) > 0:
                    episode_splits.append((ep_idx, split_step_indices))

        assert total_steps > 0 and len(episode_splits) > 0, (
            f"No valid timesteps found for dataset {self.dataset_path}; "
            f"episode lengths may be shorter than action horizon {self.action_horizon}"
        )

        # Calculate num_shards: bounded by total_steps/shard_size and episode_splits count
        # Never more shards than episode_splits to ensure all shards are non-empty
        num_shards = min(np.ceil(total_steps / self.shard_size).astype(int), len(episode_splits))

        # Initialize shard containers
        sharded_episodes = [[] for _ in range(num_shards)]
        shard_lengths = np.zeros(num_shards, dtype=int)

        # Distribute episode sub-sequences across shards
        # First pass: ensure each shard gets at least one episode_split (round-robin)
        # This guarantees no shard is empty when num_shards <= len(episode_splits)
        for i, (ep_idx, split_step_indices) in enumerate(episode_splits):
            if i < num_shards:
                # First num_shards items: one per shard (guarantees non-empty)
                shard_index = i
            else:
                # Remaining items: assign to shard with minimum current length (greedy balancing)
                shard_index = np.argmin(shard_lengths)
            sharded_episodes[shard_index].append((ep_idx, split_step_indices))
            shard_lengths[shard_index] += len(split_step_indices)

        # Validate shard creation
        assert all(shard_lengths[i] > 0 for i in range(num_shards)), (
            "All shards must have length greater than 0"
        )

        print(f"Generated {num_shards} shards for dataset {self.dataset_path}")
        print(
            f"Total steps: {total_steps}, average shard length: {total_steps / num_shards}, shard length std: {np.std(shard_lengths)}"
        )
        self.sharded_episodes = sharded_episodes
        self.shard_lengths = shard_lengths

    def get_effective_episode_length(self, episode_index: int) -> int:
        """Get the effective episode length accounting for action horizon."""
        original_length = self.episode_loader.get_episode_length(episode_index)
        paired_tail = self.paired_step_offset or 0
        return max(0, original_length - self.action_horizon + 1 - paired_tail)

    def __len__(self):
        """Return the number of shards in the dataset."""
        return len(self.shard_lengths)

    def get_datapoint(
        self, episode_data: pd.DataFrame, step_index: int, episode_index: int | None = None
    ) -> dict:
        """
        Extract and process a single timestep from episode data.

        Converts raw episode data into a VLAStepData structure and applies
        the configured processor to create model-ready inputs.

        Args:
            episode_data: Complete episode DataFrame from LeRobotEpisodeLoader
            step_index: Timestep index within the episode to extract

        Returns:
            Processed datapoint ready for model training

        Raises:
            AssertionError: If processor is not set before calling this method
        """
        assert self.processor is not None, "Processor must be set before getting datapoints"
        vla_step_data = extract_step_data(
            episode_data,
            step_index,
            self.modality_configs,
            self.embodiment_tag,
            self.allow_padding,
        )
        if episode_index is None:
            if "episode_index" in episode_data.columns:
                episode_index = int(episode_data["episode_index"].iloc[0])
            elif (
                self.importance_granularity == "query" or self.predicted_previous_cache is not None
            ):
                raise ValueError("Query sampling/feedback requires the loader episode index")
            else:
                episode_index = 0
        episode_index = int(episode_index)
        vla_step_data.metadata["g1_spatial_predicted_previous"] = np.asarray(0, dtype=np.int64)
        probability = getattr(
            self, "_predicted_previous_current_probability", self.predicted_previous_probability
        )
        eligible = (
            self.predicted_previous_cache is not None
            and episode_index in self.predicted_previous_cache.available_episodes
        )
        vla_step_data.metadata["g1_spatial_predicted_previous_eligible"] = np.asarray(
            int(eligible), dtype=np.int64
        )
        use_prediction = eligible and self.rng.random() < probability
        if use_prediction:
            self.predicted_previous_cache.apply(
                vla_step_data, episode_index, int(step_index), len(episode_data)
            )
        # Apply processor to convert to model inputs
        messages = [{"type": MessageType.EPISODE_STEP.value, "content": vla_step_data}]
        importance_group = None
        if self.adaptive_importance_sampling:
            effective_length = max(
                1,
                len(episode_data) - self.action_horizon + 1 - int(self.paired_step_offset or 0),
            )
            importance_group = (
                query_id(self.query_fingerprint, episode_index, step_index)
                if self.importance_granularity == "query"
                else self._importance_group(
                    str(vla_step_data.text), int(step_index), effective_length
                )
            )
        if self.paired_step_offset is None:
            current = self.processor(messages)
            if importance_group is not None:
                current["g1_spatial_importance_group_id"] = np.asarray(
                    importance_group, dtype=np.int64
                )
            return current

        paired_vla_step_data = extract_step_data(
            episode_data,
            step_index + self.paired_step_offset,
            self.modality_configs,
            self.embodiment_tag,
            self.allow_padding,
        )
        paired_vla_step_data.metadata["g1_spatial_predicted_previous"] = np.asarray(
            0, dtype=np.int64
        )
        paired_vla_step_data.metadata["g1_spatial_predicted_previous_eligible"] = np.asarray(
            int(eligible), dtype=np.int64
        )
        if use_prediction:
            self.predicted_previous_cache.apply(
                paired_vla_step_data,
                episode_index,
                int(step_index) + self.paired_step_offset,
                len(episode_data),
            )
        paired_messages = [
            {"type": MessageType.EPISODE_STEP.value, "content": paired_vla_step_data}
        ]
        process_pair = getattr(self.processor, "process_paired_steps", None)
        if not callable(process_pair):
            raise TypeError(
                f"Processor {type(self.processor).__name__} does not support paired-step data"
            )
        current, following = process_pair(messages, paired_messages)
        if os.environ.get("G1_SPATIAL_FEEDBACK_REQUESTS"):
            for item, query in (
                (current, step_index),
                (following, step_index + self.paired_step_offset),
            ):
                item["g1_spatial_feedback_dataset_id"] = np.asarray(
                    query_id(self.query_fingerprint, -1, -1), dtype=np.int64
                )
                item["g1_spatial_feedback_episode_index"] = np.asarray(
                    episode_index, dtype=np.int64
                )
                item["g1_spatial_feedback_query_index"] = np.asarray(query, dtype=np.int64)
        if importance_group is not None:
            # Sampling operates on the adjacent-query pair as one unit.  Give
            # both rows the current pair's group so the feedback score can be
            # averaged without moving the pair across a progress boundary.
            for item in (current, following):
                item["g1_spatial_importance_group_id"] = np.asarray(
                    importance_group, dtype=np.int64
                )
        return {
            "g1_spatial_consistency_pair": (current, following),
        }

    def get_shard_length(self, idx: int) -> int:
        """Get the number of timesteps in a specific shard."""
        return self.shard_lengths[idx]

    def get_shard(self, idx: int) -> list:
        """
        Load and process all timesteps in a specific shard.

        Loads the required episodes and extracts all timesteps assigned to this shard,
        applying the configured processor to each timestep.

        Args:
            idx: Shard index to load

        Returns:
            List of processed timesteps ready for model training
        """
        if getattr(self, "predicted_previous_cache", None) is not None:
            self.predicted_previous_cache.refresh()
            ramp = int(os.environ.get("G1_SPATIAL_PREDICTED_PREVIOUS_RAMP_STEPS", "5000"))
            state_path = os.environ.get("G1_SPATIAL_IMPORTANCE_STATE_PATH", "")
            step = (
                json.loads(Path(state_path).read_text()).get("global_step", 0)
                if state_path and Path(state_path).exists()
                else 0
            )
            step = max(
                0, step - int(os.environ.get("G1_SPATIAL_PREDICTED_PREVIOUS_RAMP_START_STEP", "0"))
            )
            self._predicted_previous_current_probability = self.predicted_previous_probability * (
                min(1.0, step / ramp) if ramp > 0 else 1.0
            )
        episodes = self.sharded_episodes[idx]
        datapoints = []
        for ep_idx, step_indices in episodes:
            # Load episode data once per episode in shard
            episode_data = self.episode_loader[ep_idx]
            for step_index in step_indices:
                datapoints.append(
                    self.get_datapoint(episode_data, step_index, episode_index=int(ep_idx))
                )
        return datapoints

    def get_dataset_statistics(self) -> dict:
        """Get dataset statistics from the underlying episode loader."""
        return self.episode_loader.get_dataset_statistics()

    def get_initial_actions(self):
        """Get initial actions from the underlying episode loader."""
        return self.episode_loader.get_initial_actions()
