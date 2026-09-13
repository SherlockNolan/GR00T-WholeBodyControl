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
action shape: [15, 62]

per future ref step:
  future_heading_xy_world_z_key_pos: 18
  future_heading_key_rot:             24  # 6 xyzw unit quaternions
  extra_control_target:                20  # wrist6 + left hand7 + right hand7
```

The top-level position frame is intentionally hybrid: XY is relative to the
request root and rotated by inverse request yaw, while Z is the unchanged
absolute world Z recorded by the dataset. Rotation is full SO(3) relative only
to request yaw. The pelvis-base-relative `future_local_key_pos` and
`future_dif_local_key_pos` names belong exclusively to the frozen low-level
ONNX ABI and are derived during deployment; they are not VLA modalities.

The action modality keeps `delta_indices=[0]` and sets
`action_chunk_horizon=15`. This is intentional: GR00T should read one VLA
decision row and predict the 15-step low-level reference chunk stored inside
that row. It should not consume 15 adjacent VLA decision rows as one action
chunk.

## State History Contract

The G1 state modality now samples a lightweight history by default:

```text
state.delta_indices: [-4, -3, -2, -1, 0]
state shape before padding per frame:
  proprio:        29  # omega 3 + gravity 3 + body q 23
  heading_xy_world_z_key_pos: 18  # root-heading-relative XY, absolute world Z
  heading_key_rot:            24  # six current yaw-heading xyzw keypoints
  wrist_pos:       6  # achieved wrist joint state, never the command target
  gripper_state:   2  # achieved 0..1 closure state, never the command target
  total:          79

model state tensor: [5, 132]
G1 trajectory conditioner: state[..., 0:79] -> [5, 79]
G1 DiT state: state[..., 0:79] -> [5, 79], including current left/right closure
```

The last 53 state dimensions are padding/reserved capacity. The G1 trajectory
conditioner receives the semantic `[5, 79]` slice and projects each
history frame into one DiT state token:

```text
[B, 5, 79] -> frame projector -> [B, 5, E]

main DiT sequence:
  G1 state history tokens: [B, 5,  E]
  noised action tokens:    [B, 15, E]
  ------------------------------------
  sa_embs:                 [B, 20, E]
```

There is no separate pre-DiT state self-attention block. The main DiT performs
the mixing between state-history tokens and future-ref action tokens.

The history is intentionally not a strict reconstruction of the low-level actor
obs history; it gives the VLA action head recent G1 state trend without
changing the rollout-ref action label contract.

The `extra_control_target` action group is target-valued by design. Its first
six channels supervise the recorded wrist actuator targets for all 15 rows;
its last fourteen channels supervise the commanded absolute joints of the left
and right hands. At deployment, wrists feed the wrist PID and hand joints are
sent directly to the configured hand actuators without thresholding or a
closure-template expansion. Measured wrist or hand state is never used as the
action label.

## SO(3) and Temporal Physical Constraints

`future_heading_key_rot` is manifold-valued, not a generic Euclidean vector. In
the G1 rollout collector it is produced from `quat_mul(..., w_last=True)`, so
the 24-D slot is interpreted as 6 local-key rotations in xyzw quaternion order.

The G1 spatial path now handles that slot specially:

- `heading_key_rot` and `future_heading_key_rot` use `identity_embedding_keys`, so
  quaternion values are not destroyed by per-dimension mean/std or min/max
  normalization.
- During inference, after every flow-matching Euler update, the
  `future_heading_key_rot` slice is projected back to unit quaternions on
  `S^3`, and adjacent timesteps are sign-canonicalized into the same
  hemisphere. This guarantees legal quaternion output before deployment.
- During training, physical losses use the rectified-flow endpoint reconstructed
  from the sampled state: `x_hat_1 = x_t + (1 - t) * pred_velocity`. Rotation
  uses the matching SO(3) exponential-map endpoint. The head also adds
  unit-quaternion loss,
  quaternion geodesic smoothness, and second-difference temporal acceleration
  smoothness for the non-rotation ref groups.
- The flow-matching velocity loss keeps the vector field sampleable, while the
  physical position, rotation, wrist, and gripper objectives provide the main
  G1 supervision. Their weights are independently configurable.

This is a practical SO(3)-aware projection/regularization layer. It is inspired
by manifold-aware rotation/action literature, but it keeps compatibility with
GR00T N1.7's existing Euclidean flow-matching implementation.

## Spatial-Temporal Action Head

The G1 spatial action head is no longer a set of independent per-group MLPs.
It now follows a lightweight version of the recent SE(3)/Riemannian policy
designs:

1. The DiT output for every future action step is converted to a global action
   token.
2. Six learned key-body tokens are attached to every timestep, matching the G1
   spatial refs used by the bottom policy.
3. A spatial transformer layer mixes the 6 key-body tokens inside each future
   timestep. This models the robot-body/keypoint structure used by KADP/KStar
   style policies.
4. A temporal transformer layer mixes each key body across the 15-step action
   chunk. This is the trajectory-level component inspired by ET-SEED/SDP/E3Flow.
5. Physical heads decode:
   - per-key `future_heading_xy_world_z_key_pos` velocities `[15,6,3]`
   - per-key SO(3) tangent velocities `[15,6,3]`
  - global `extra_control_target` velocities `[15,20]`
6. After flow integration, the quaternion action slice is projected onto the
   unit-quaternion manifold and sign-canonicalized along time.

So the MLPs are only small local readout heads after spatial-temporal mixing.
They are no longer the whole action head.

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
and `action` shape `[15, 62]`.

## Fine-tuning

The prepared 200-episode, 50D physical-loss run can be launched from the local
workspace onto the four-GPU offline server with one command:

```bash
bash /home/fangzhen/workspace/scripts/start_g1_spatial_30k.sh
```

It defaults to 30,000 steps, learning rate 2.5e-5, global batch size 640 (with
an OOM fallback to 512), and `/mnt/workspace/vla_work/data/g1_collect200_groot_119d`. Set the
corresponding environment variable before the command to override a default.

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
G1_SPATIAL_MAX_ACTION_DIM=62
G1_SPATIAL_ACTION_HORIZON=15
G1_SPATIAL_STATE_DELTA_INDICES=-4,-3,-2,-1,0
G1_SPATIAL_STATE_HISTORY_LENGTH=5
G1_SPATIAL_ALLOW_HISTORY_PADDING=1
G1_SPATIAL_CONDITION_DIM=79
G1_SPATIAL_ACTION_GROUPS_JSON={
  "future_heading_xy_world_z_key_pos": 18,
  "future_heading_key_rot": 24,
  "extra_control_target": 20
}
G1_SPATIAL_FLOW_LOSS_WEIGHT=0.0
G1_SPATIAL_QUAT_GROUP=future_heading_key_rot
G1_SPATIAL_PROJECT_QUAT_ACTIONS=1
G1_SPATIAL_PHYSICS_LOSS_WEIGHT=0.05
G1_SPATIAL_QUAT_UNIT_LOSS_WEIGHT=0.0
G1_SPATIAL_QUAT_SMOOTH_LOSS_WEIGHT=0.0
G1_SPATIAL_TEMPORAL_ACCEL_LOSS_WEIGHT=0.01
G1_SPATIAL_KEYPOINT_POSITION_LOSS_WEIGHT=8.5
G1_SPATIAL_KEYPOINT_PAIR_LOSS_WEIGHT=0.25
G1_SPATIAL_ROTATION_GEODESIC_LOSS_WEIGHT=0.25
G1_SPATIAL_ROTATION_RELATIVE_LOSS_WEIGHT=0.10
G1_SPATIAL_ROTATION_QUAT_NORM_LOSS_WEIGHT=0.01
G1_SPATIAL_EXTRA_CONTROL_LOSS_WEIGHT=1.0
G1_SPATIAL_EXTRA_CONTROL_WRIST_DIM=6
G1_SPATIAL_EXTRA_CONTROL_WRIST_LOSS_WEIGHT=1.0
G1_SPATIAL_HAND_JOINT_LOSS_WEIGHT=1.0
G1_SPATIAL_CONSISTENCY_POSITION_TOLERANCE_M=0.01
G1_SPATIAL_CONSISTENCY_ROTATION_TOLERANCE_DEG=2.0
G1_SPATIAL_CONSISTENCY_WRIST_TOLERANCE_RAD=0.03
G1_SPATIAL_CONSISTENCY_HAND_JOINT_TOLERANCE_RAD=0.10
G1_SPATIAL_CONSISTENCY_POSITION_LOSS_WEIGHT=0.05
G1_SPATIAL_CONSISTENCY_ROTATION_LOSS_WEIGHT=0.05
G1_SPATIAL_CONSISTENCY_WRIST_LOSS_WEIGHT=0.05
G1_SPATIAL_CONSISTENCY_HAND_JOINT_LOSS_WEIGHT=0.02
```

The consistency tolerances above are normalized-Huber scales derived from
the p95 overlap stability of same-stage collected chunks. They are not the
open-loop acceptance limits: evaluation still targets position error below
3 cm and SO(3) error below 5 degrees. Rows that cross a causal rollout-stage
boundary are retained for ordinary physical supervision but excluded from
adjacent-chunk consistency pairing.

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
"action_shape": [2, 15, 50]
"projected_action_shape": [2, 15, 50]
"quat_norm_max_error": near 0
"loss_weight_shape": [50]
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
  features.action.shape = [15, 62]
  g1_spatial_export.action_chunk_horizon = 15
  g1_spatial_export.action_step_dim = 62

meta/modality.json action slices:
  future_heading_xy_world_z_key_pos: 0:18
  future_heading_key_rot:            18:42
  extra_control_target:              42:62
```

`meta/stats.json` stores per-step 62-dimensional action statistics, aggregated
over all exported VLA decisions and all 15 future-reference steps.

## Runtime Notes

- `torchcodec` remains the preferred video decoder.
- `gr00t/utils/video_utils.py` also supports an `imageio` fallback so local
  smoke tests can run in environments where `torchcodec` is not installed.
- For real training, use a GR00T environment with the official video and GPU
  dependencies installed.

## References

- Ding et al., "Fast and Robust Visuomotor Riemannian Flow Matching Policy",
  arXiv 2024 / IEEE T-RO 2025. This is the closest reference for our choice to
  keep GR00T's flow-style action generation while adding explicit Riemannian
  constraints for robot action spaces.
  https://arxiv.org/abs/2412.10855
- Tie et al., "ET-SEED: Efficient Trajectory-Level SE(3) Equivariant Diffusion
  Policy", ICLR 2025. This supports trajectory-level SE(3)-aware action
  generation instead of independent per-step scalar regression.
  https://arxiv.org/abs/2411.03990
- Zhu et al., "SE(3)-Equivariant Diffusion Policy in Spherical Fourier Space",
  2025. This is a recent reference for embedding states, actions, and denoising
  in an SE(3)-aware space with spatiotemporal equivariance.
  https://arxiv.org/abs/2507.01723
- Zhang et al., "Efficient Hybrid SE(3)-Equivariant Visuomotor Flow Policy via
  Spherical Harmonics for Robot Manipulation", CVPR 2026. This further supports
  efficient rectified/flow-style policies with rigorous SO(3) equivariance.
  https://arxiv.org/abs/2603.23227
- Lv et al., "Kinematics-Aware Diffusion Policy with Consistent 3D Observation
  and Action Space for Whole-Arm Robotic Manipulation", 2025. This aligns with
  our use of body/key-point spatial refs rather than only end-effector commands.
  https://arxiv.org/abs/2512.17568
- Lv et al., "Spatial-Temporal Graph Diffusion Policy with Kinematic Modeling
  for Bimanual Robotic Manipulation", 2025. This supports using physical robot
  structure and temporal graph/trajectory constraints in the action head.
  https://arxiv.org/abs/2503.10743
- Zhang et al., "From Spatial to Actions: Grounding Vision-Language-Action
  Model in Spatial Foundation Priors", 2025. This supports injecting spatial
  tokens into the action head rather than contaminating the VLM backbone.
  https://arxiv.org/abs/2510.17439

Older background only:

- Zhou et al., "On the Continuity of Rotation Representations in Neural
  Networks", CVPR 2019. This is still the standard background for why rotation
  outputs should be handled as SO(3)-valued quantities.
  https://zhouyisjtu.github.io/project_rotation/rotation.html
- Chi et al., "Diffusion Policy", RSS 2023 / IJRR 2024, and ACT, RSS 2023,
  remain useful background for action chunks and diffusion-policy training, but
  they are not the main references for the SO(3)/spatial head design.
