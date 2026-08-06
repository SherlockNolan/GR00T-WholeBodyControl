# G1 Spatial GR00T Fine-tuning

This directory contains the Unitree G1 spatial-reference fine-tuning path added
on top of NVIDIA Isaac GR00T N1.7.

The goal is to train GR00T to output the same physically meaningful reference
inputs consumed by the existing G1 low-level whole-body controller. The labels
come from successful rollouts after `UpdateObs()` and before the low-level
policy call, so they are the references that actually drove the robot.

## Action Contract

Each dataset row is one low-frequency VLA decision, sampled at the deployed
3-4Hz cadence. The row action is a complete 15-step low-level future reference
chunk:

```text
action shape: [15, 80]

per future ref step:
  future_dif_local_key_pos: 18
  future_local_key_pos:     18
  future_local_key_rot:     24
  extra_control_target_q:   20
```

The action modality keeps `delta_indices=[0]` and sets
`action_chunk_horizon=15`. This is intentional: GR00T should read one VLA
decision row and predict the 15-step low-level reference chunk stored inside
that row. It should not consume 15 adjacent VLA decision rows as one action
chunk.

## Important Files

- `g1_spatial_config.py` registers the G1 modality config.
- `finetune_g1_spatial_ref.sh` wraps the official fine-tuning launcher with G1
  defaults.
- `smoke_g1_spatial_head.py` checks the structured G1 spatial decoder.
- `benchmark_g1_spatial_latency.py` benchmarks the synthetic action head or a
  full `Gr00tPolicy.get_action` path.
- `benchmark_g1_spatial_latency.sh` is a convenience wrapper for latency runs.

The companion data exporter lives in the sibling `vla-humanoid` repository:

```text
/data/cgy/vla-humanoid/scripts/export_g1_rollout_refs_to_groot_dataset.py
```

It exports LeRobot/GR00T style episodes with `observation.state` shape `[132]`
and `action` shape `[15, 80]`.

## Fine-tuning

Example:

```bash
cd /data/cgy/Isaac-GR00T-spatial

DATASET_PATH=/path/to/g1_groot_dataset \
OUTPUT_DIR=/path/to/output/g1_spatial_run \
BASE_MODEL_PATH=nvidia/GR00T-N1.7-3B \
NUM_GPUS=1 \
GLOBAL_BATCH_SIZE=32 \
MAX_STEPS=10000 \
RUN_STATS=1 \
USE_WANDB=0 \
bash examples/G1Spatial/finetune_g1_spatial_ref.sh \
  --dataset-path "$DATASET_PATH" \
  --output-dir "$OUTPUT_DIR"
```

Defaults set by the wrapper:

```text
G1_SPATIAL_MAX_STATE_DIM=132
G1_SPATIAL_MAX_ACTION_DIM=80
G1_SPATIAL_ACTION_HORIZON=15
G1_SPATIAL_CONDITION_DIM=122
G1_SPATIAL_ACTION_GROUPS_JSON={
  "future_dif_local_key_pos": 18,
  "future_local_key_pos": 18,
  "future_local_key_rot": 24,
  "extra_control_target_q": 20
}
```

The wrapper runs stats through module mode:

```bash
python -m gr00t.data.stats \
  --dataset-path "$DATASET_PATH" \
  --embodiment-tag NEW_EMBODIMENT \
  --modality-config-path examples/G1Spatial/g1_spatial_config.py
```

This avoids direct-script import shadowing from `gr00t/data/types.py`.

## Smoke Tests

Structured decoder smoke test:

```bash
/data/cgy/envs/clot_cai_vla/bin/python \
  examples/G1Spatial/smoke_g1_spatial_head.py
```

Expected output includes:

```text
"action_shape": [2, 15, 80]
"loss_weight_shape": [80]
```

Tiny CPU action-head benchmark:

```bash
/data/cgy/envs/clot_cai_vla/bin/python \
  examples/G1Spatial/benchmark_g1_spatial_latency.py \
  --mode action-head \
  --preset tiny \
  --device cpu \
  --dtype float32 \
  --warmup 1 \
  --iters 2 \
  --batch-size 1 \
  --num-vl-tokens 8
```

## Dataset Validation

After exporting a dataset, these metadata fields should match:

```text
meta/info.json:
  features.action.shape = [15, 80]
  g1_spatial_export.action_chunk_horizon = 15
  g1_spatial_export.action_step_dim = 80

meta/modality.json action slices:
  future_dif_local_key_pos: 0:18
  future_local_key_pos:     18:36
  future_local_key_rot:     36:60
  extra_control_target_q:   60:80
```

`meta/stats.json` stores per-step 80-dimensional action statistics, aggregated
over all exported VLA decisions and all 15 future-reference steps.

## Runtime Notes

- `torchcodec` remains the preferred video decoder.
- `gr00t/utils/video_utils.py` also supports an `imageio` fallback so local
  smoke tests can run in environments where `torchcodec` is not installed.
- For real training, use a GR00T environment with the official video and GPU
  dependencies installed.
