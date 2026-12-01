"""Parameter-only successor of state23_feedback_smoke: real RTC demand cache.

Requires explicit model/data/output paths. Run inside an owned GPU/host guard.
No optimizer, training launcher or physical simulator is started.
"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace

from gr00t.data.demand_previous import RTC_PREFIX_CACHE_CONTRACT, LateFeedback
from gr00t.data.query_adaptive import atomic_json, dataset_fingerprint, query_id
from gr00t.model.modules.g1_spatial_rtc import (
    clamp_rtc_prefix,
    prepare_rtc_prefix,
    rtc_suffix_loss_mask,
)
import numpy as np
import torch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    out = a.output.resolve()
    repo = Path(__file__).resolve().parents[2]
    assert not out.exists(), "Use a fresh diagnostic output; old cache is not a bootstrap"
    out.mkdir(parents=True)
    cfg = json.loads((a.model / "config.json").read_text())
    assert cfg["g1_spatial_rtc_enabled"]
    assert cfg["g1_spatial_query_anchor_source"] == "reference_pelvis"
    step = int(a.model.name.split("-")[-1])
    fp = dataset_fingerprint(a.dataset)
    now = time.time()
    requests = out / "requests"
    atomic_json(
        requests / "rank0_worker0.json",
        dict(
            created_at=now,
            expires_at=now + 1800,
            optimizer_step=step,
            requests=[
                dict(dataset=fp, episode=0, mass=1, queries=3, through_query=3, deadline=now + 1200)
            ],
        ),
    )
    args = [
        sys.executable,
        str(repo / "examples/G1Spatial/build_predicted_previous_cache.py"),
        "--model-path",
        str(a.model),
        "--dataset-path",
        str(a.dataset),
        "--output",
        str(out / "cache"),
        "--requests-path",
        str(requests),
        "--rolling",
        "--batch-size",
        "1",
        "--initial-batch-size",
        "1",
        "--refresh-episodes",
        "1",
        "--max-commits",
        "1",
        "--denoising-steps",
        "4",
    ]
    with (out / "producer.log").open("ab", buffering=0) as f:
        subprocess.run(args, stdout=f, stderr=subprocess.STDOUT, check=True, timeout=900)
    events = []
    for line in (out / "producer.log").read_text(errors="replace").splitlines():
        if line.startswith("{"):
            try:
                events.append(json.loads(line))
            except ValueError:
                pass
    assert next(e for e in events if e.get("event") == "model_loaded")["checkpoint_step"] == step
    generated = next(e for e in events if e.get("event") == "batch_complete")["queries"]
    assert generated == 4
    manifest = json.loads((out / "cache/manifest.json").read_text())
    assert manifest["rtc_prefix_conditioning"] == RTC_PREFIX_CACHE_CONTRACT
    entry = manifest["datasets"][fp]["entries"]["0"]
    assert entry["through_query"] == 3
    with np.load(
        out / "cache" / entry["generation"] / fp / "episode_000000.npz", allow_pickle=False
    ) as f:
        raw = {k: f[k] for k in ["previous", "mask", "available"]}
    assert (
        not raw["available"][0].any()
        and raw["available"][1:4].all()
        and not raw["available"][4:].any()
    )
    os.environ.update(
        G1_SPATIAL_PREDICTED_PREVIOUS_CACHE=str(out / "cache"),
        G1_SPATIAL_FEEDBACK_REQUESTS=str(requests),
        G1_SPATIAL_FEEDBACK_FRACTION=".12",
        G1_SPATIAL_PREDICTED_PREVIOUS_RAMP_START_STEP="0",
        G1_SPATIAL_PREDICTED_PREVIOUS_RAMP_STEPS="0",
        G1_SPATIAL_FEEDBACK_MAX_AGE="6500",
    )
    source = SimpleNamespace(
        query_fingerprint=fp, episode_loader=SimpleNamespace(episode_lengths=[len(raw["previous"])])
    )
    feedback = LateFeedback(SimpleNamespace(datasets=[source]), rtc_prefix_only=True)
    identity = query_id(fp, -1, -1)
    used = 0
    total = 0
    for i in range(100):
        n = 33
        previous = torch.zeros(2 * n, 40, 128)
        previous[:, :, 21:42:4] = 1
        b = dict(
            g1_spatial_consistency_pair_count=torch.tensor(n),
            g1_spatial_feedback_dataset_id=torch.full((2 * n,), identity, dtype=torch.int64),
            g1_spatial_feedback_episode_index=torch.zeros(2 * n, dtype=torch.int64),
            g1_spatial_feedback_query_index=torch.tensor([1] * n + [2] * n),
            g1_spatial_previous_chunk_aligned_action=previous,
            g1_spatial_previous_chunk_valid_mask=torch.ones(2 * n, 40),
            g1_spatial_previous_chunk_available=torch.ones(2 * n, 1),
            g1_spatial_action_offset=torch.zeros(2 * n, 128),
            g1_spatial_action_scale=torch.ones(2 * n, 128),
            g1_spatial_predicted_previous=torch.zeros(2 * n),
        )
        tail = previous[:, 20:].clone()
        feedback.apply(b, step + i)
        flags = b["g1_spatial_predicted_previous"]
        torch.testing.assert_close(flags[:n], flags[n:])
        used += flags.sum().item()
        total += 2 * n
        torch.testing.assert_close(previous[:, 20:], tail, rtol=0, atol=0)
        selected = torch.nonzero(flags, as_tuple=False).flatten()
        if len(selected):
            row = int(selected[0])
            q = int(b["g1_spatial_feedback_query_index"][row])
            np.testing.assert_allclose(
                previous[row, :20, :62].numpy(), raw["previous"][q, :20], atol=1e-6
            )
        prefix, mask = prepare_rtc_prefix(
            dict(previous=previous[..., :62], valid=b["g1_spatial_previous_chunk_valid_mask"])
        )
        prediction = clamp_rtc_prefix(torch.randn(2 * n, 60, 62), prefix, mask)
        torch.testing.assert_close(prediction[:, :20], prefix[:, :20])
        loss_mask = rtc_suffix_loss_mask(torch.ones_like(prediction), mask)
        assert not loss_mask[:, :20].any() and loss_mask[:, 20:].all()
    fraction = used / total
    assert 0.116 <= fraction <= 0.124
    receipt = dict(
        passed=True,
        checkpoint=str(a.model),
        dataset=str(a.dataset),
        reused_producer=str(repo / "examples/G1Spatial/build_predicted_previous_cache.py"),
        real_model_prediction_cache=True,
        demand_generated_queries=generated,
        stored_episode_queries=len(raw["previous"]),
        consumer_batches=100,
        measured_predicted_prefix_fraction=fraction,
        configured_target_fraction=0.12,
        mask_prefix_steps=20,
        supervised_suffix_steps=40,
        teacher_tail_unchanged=True,
        pair_selection_consistent=True,
        formal_training_started=False,
    )
    atomic_json(out / "passed.json", receipt)
    print(json.dumps(receipt), flush=True)


if __name__ == "__main__":
    main()
