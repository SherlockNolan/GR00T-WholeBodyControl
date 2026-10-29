#!/usr/bin/env python3
"""One real paired forward per dataset and one backward; never steps an optimizer."""

import argparse
import json
import os
from pathlib import Path
from types import SimpleNamespace

from gr00t.data.dataset.sharded_single_step_dataset import ShardedSingleStepDataset
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.query_adaptive import atomic_json, dataset_fingerprint, query_id
from gr00t.experiment.trainer import Gr00tTrainer
from gr00t.policy.gr00t_policy import Gr00tPolicy
import numpy as np  # noqa: F401
import torch


p = argparse.ArgumentParser()
p.add_argument("--model-path", required=True)
p.add_argument("--dataset-path", action="append", type=Path, required=True)
p.add_argument("--cache", type=Path, required=True)
p.add_argument("--report", type=Path, required=True)
a = p.parse_args()
os.environ["G1_SPATIAL_ADAPTIVE_IMPORTANCE_SAMPLING"] = "1"
os.environ["G1_SPATIAL_IMPORTANCE_GRANULARITY"] = "query"
os.environ["G1_SPATIAL_PREDICTED_PREVIOUS_CACHE"] = str(a.cache)
os.environ["G1_SPATIAL_PREDICTED_PREVIOUS_PROBABILITY"] = "1"
os.environ["G1_SPATIAL_PREDICTED_PREVIOUS_RAMP_STEPS"] = "0"
torch.set_num_threads(2)
policy = Gr00tPolicy(
    embodiment_tag=EmbodimentTag.NEW_EMBODIMENT, model_path=a.model_path, device="cuda"
)
policy.processor.train()
policy.model.train()
# Test the requested synthetic-noise settings as well as the unperturbed cache branch.
config = policy.model.action_head.config
for name, value in {
    "g1_spatial_previous_position_noise_std_m": 0.03,
    "g1_spatial_previous_position_noise_clip_m": 0.09,
    "g1_spatial_previous_rotation_noise_std_rad": 0.075,
    "g1_spatial_previous_rotation_noise_clip_rad": 0.225,
    "g1_spatial_previous_wrist_noise_std_rad": 0.03,
    "g1_spatial_previous_wrist_noise_clip_rad": 0.09,
    "g1_spatial_previous_hand_joint_noise_std_rad": 0.045,
    "g1_spatial_previous_hand_joint_noise_clip_rad": 0.15,
}.items():
    setattr(config, name, value)
trainer = Gr00tTrainer.__new__(Gr00tTrainer)
trainer._importance_enabled = True
trainer._importance_granularity = "query"
trainer._importance_state_path = str(a.report) + ".importance.json"
trainer._importance_update_steps = 1
trainer._importance_ema = 0.9
trainer._importance_eta = 0.7
trainer._importance_min_weight = 0.5
trainer._importance_max_weight = 4.0
trainer._importance_interval_stats = {}
trainer._importance_ema_scores = {}
trainer._importance_exposure_counts = {}
trainer._importance_last_update_step = -1
trainer.state = SimpleNamespace(global_step=1)
trainer.args = SimpleNamespace(process_index=0)
trainer.log = lambda data: None
manifest = json.loads((a.cache / "manifest.json").read_text())
records = []
for index, path in enumerate(a.dataset_path):
    dataset = ShardedSingleStepDataset(
        path,
        EmbodimentTag.NEW_EMBODIMENT,
        policy.modality_configs,
        episode_sampling_rate=1.0,
        allow_padding=True,
    )
    dataset.processor = policy.processor
    fingerprint = dataset_fingerprint(path)
    episode = manifest["datasets"][fingerprint]["episodes"][0]
    trajectory = dataset.episode_loader[episode]
    point = dataset.get_datapoint(trajectory, 8, episode_index=episode)
    pair = point["g1_spatial_consistency_pair"]
    expected = query_id(fingerprint, episode, 8)
    assert all(int(row["g1_spatial_importance_group_id"]) == expected for row in pair)
    assert all(float(row["g1_spatial_predicted_previous"]) == 1 for row in pair)
    batch = policy.processor.collator([point])
    assert batch["inputs"]["g1_spatial_importance_group_id"].dtype == torch.int64
    result = policy.model(**batch)
    assert result["importance_group_ids"].tolist() == [expected]
    assert (
        torch.isfinite(result["loss"]) and torch.isfinite(result["importance_quality_scores"]).all()
    )
    assert float(result["loss_metrics"]["metric/previous/predicted_fraction"]) == 1
    assert float(result["loss_metrics"]["metric/previous/noisy_fraction"]) == 0
    assert float(result["loss_metrics"]["metric/previous/dropout_fraction"]) == 0
    if index == 0:
        result["loss"].backward()
        grads = [v.grad for v in policy.model.action_head.parameters() if v.grad is not None]
        assert grads and all(torch.isfinite(g).all() for g in grads)
        policy.model.zero_grad(set_to_none=True)
    trainer.state.global_step = index + 1
    trainer._record_importance_feedback(result, result["loss"])
    # Explicitly cover the teacher branch, including its stronger synthetic noise.
    dataset.predicted_previous_probability = 0
    config.g1_spatial_previous_chunk_noise_probability = 1.0
    config.g1_spatial_previous_chunk_clean_prob = 0.0
    config.g1_spatial_previous_chunk_dropout_prob = 0.0
    teacher = dataset.get_datapoint(trajectory, 9, episode_index=episode)
    assert all(
        float(r["g1_spatial_predicted_previous"]) == 0
        for r in teacher["g1_spatial_consistency_pair"]
    )
    with torch.no_grad():
        teacher_result = policy.model(**policy.processor.collator([teacher]))
    assert torch.isfinite(teacher_result["loss"])
    assert float(teacher_result["loss_metrics"]["metric/previous/noisy_fraction"]) == 1.0
    records.append(
        {
            "dataset": str(path),
            "episode": episode,
            "query_id": expected,
            "loss": float(result["loss"].detach()),
            "priority_loss": float(result["importance_quality_scores"][0]),
            "teacher_loss": float(teacher_result["loss"]),
            "predicted_fraction": 1.0,
            "backward_checked": index == 0,
        }
    )
    print(json.dumps(records[-1]), flush=True)
    del result, teacher_result, batch
state = json.loads(Path(trainer._importance_state_path).read_text())
assert sum(state["exposure_counts"].values()) == len(a.dataset_path)
atomic_json(
    a.report, {"passed": True, "optimizer_steps": 0, "records": records, "importance_state": state}
)
print("PASSED", a.report, flush=True)
