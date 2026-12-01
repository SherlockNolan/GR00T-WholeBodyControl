# Camera Spatial85: history3, image3 and demand-driven previous30

This is the active training/deployment profile for GR00T, Psi0 and Pi0.5.
Use `experiments/g1-camera-spatial` in the selected repository. Historical
previous40, RTC, Workhorse and13-state/4-image profiles remain separate.

## Model and data contract

- State85 at[-0.6,-0.3,0]s: wrist6, fingers14, measured six-point XYZ18,
  measured six-point XYZW quaternions24, body joint angles23. No velocity inputs.
- Each eye supplies3 images at those times: calibrated left-outer/right-outer
  square crops320x320. Pi0.5 retains its native internal224 resize.
- Anchor: actual calibrated LEFT optical-camera full SE3 at the newest exposure.
  State, labels, previous tokens and deployment world recovery use that anchor.
- Action45x62 at20ms, replan15ticks/0.3s; previous30 are condition tokens, with
  four denoising steps. No RTC clamping. Native GR00T DiT, Psi0 action transformer
  and Pi0.5 Gemma expert are retained individually.
- Uniform native query pairs. Global132pairs=264observations, accumulation1.
  Five ranks allocate27pairs each with3 zero-loss fillers; effective batch stays132.
- Head-only50k, initial LR2e-5, warmup1000, cosine to0, weight decay7e-5.
  Same-contract resume preserves optimizer, scheduler and every rank RNG.
  A13/4 checkpoint cannot be loaded directly as3/3; it needs an explicit weight
  and Adam time-embedding migration. No silent mismatched-shape loading.

## Loss and previous mix

The flow, reconstructed endpoint, velocity and acceleration terms share one
immutable detached trajectory, constructed before the model forward:

- Ticks0–14 follow the actual previous condition AFTER random-walk noise or
  predicted-cache binding; invalid/bootstrap/dropout previous falls back to GT.
- Ticks15–29 use a C2/quintic transition from that previous toward clean GT;
  ticks30–44 use clean GT. Rotations interpolate along the shortest SO(3) arc.
- Euclidean flow uses the native Gaussian source. Rotations start from identity
  plus0.5rad/axis tangent noise in both training and inference. Paired queries
  share flow time t, while their Gaussian and SO(3) noise remain independent.
- The original physical-unit position/relative-position, SO(3) flow/endpoint,
  wrist and finger primary terms remain. Velocity/acceleration track the same
  blended trajectory across the full query. No separate competing cross-query
  positional/derivative target is added. Temporal loss stays capped at15% of
  total loss; I/O normalization remains and empirical loss normalization is off.
- Accuracy metrics remain against clean GT, with separate target metrics. A
  biased previous therefore cannot make the reported clean-GT error disappear.

Previous categories are model10%, dropout10%, random-walk50%, cleanGT30%.
Before step5000 the model branch falls back to GT. Missing, expired or invalid
predictions are also honestly counted as GT; the configured10% is not a measured
hit rate. Synthetic noise does not corrupt clean labels or a model-prefix branch.

## Launch in another server's native environment

Install this repository's native environment first, then the additional
`experiments/g1-camera-spatial/requirements.txt` dependencies. Preserve the native
torch/transformers/OpenPI patches rather than upgrading them across backbones.
All model/processor assets below are local paths. No credential or checkpoint is
included in this source publication.

Set the placeholders to your prepared dense manifest, calibrated cameras, local
native pretrained model and fresh output directories. `NPROC` is your number of
admitted learner GPUs; `TRAIN_GPUS` and `CACHE_GPU` must follow local ownership.

```bash
export PYTHONPATH="$PWD/experiments/g1-camera-spatial:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
export GROOT_DISABLE_UNUSED_DEEPSPEED=1 GROOT_VLM_FEATURES_ONLY=1

python experiments/g1-camera-spatial/train.py \
  --manifest "$MANIFEST" --calibration "$CALIBRATION" --output "$OUTPUT" \
  --prepare-only

CUDA_VISIBLE_DEVICES="$TRAIN_GPUS" torchrun --nproc_per_node="$NPROC" \
  experiments/g1-camera-spatial/train.py \
  --manifest "$MANIFEST" --calibration "$CALIBRATION" --output "$OUTPUT" \
  --base-model "$BASE_MODEL" \
  --feedback-root "$FEEDBACK_ROOT" --feedback-control-root "$CONTROL_ROOT" \
  --feedback-start-step 5000 --feedback-lookahead-steps 128 \
  --global-batch-size 132 --max-steps 50000 --learning-rate 2e-5 \
  --weight-decay 7e-5 --workers 8 --save-steps 3000 \
  --swanlab-project g1-vla-six-task-absolute-spatial --swanlab-run "$RUN_NAME"
```

For Psi0/Pi0.5 add `--processor-path "$NATIVE_PROCESSOR"` to training; specify
`--vlm-config "$VLM_CONFIG"` only when needed by that native pretrained asset.
For full-state same-contract resume add `--resume-from-checkpoint "$CHECKPOINT"`;
keep the original max-steps/LR schedule. Use a unique run, feedback root and private
`/dev/shm/...` control root. Do not point different experiments at the same cache.

Start the producer after `OUTPUT/feedback_profile.json` exists:

```bash
CUDA_VISIBLE_DEVICES="$CACHE_GPU" python experiments/g1-camera-spatial/produce_previous.py \
  --run "$OUTPUT" --manifest "$MANIFEST" \
  --batch-size "$PRODUCER_BATCH" --request-budget 120000 \
  --demand-lookahead-steps 4096
```

`PRODUCER_BATCH=96` was exercised on the current H200 GR00T producer; it is not
an established safe batch for other GPUs or native decoders. For an explicitly
approved shared GPU add `--memory-fraction 0.5`, preserving other users' jobs.
The producer raises its FD soft limit up to32768, bounds mmap/geometry LRUs and
uses at most8 read threads. `CAMERA_PRODUCER_WORKERS` can lower that resource
setting. Batch resources may be changed atomically through a JSON file named by
`CAMERA_PRODUCER_RESOURCE_FILE` containing `{"batch_size": 96}`.

The producer automatically starts a CPU-only exact native-sampler companion:
future4096steps, verified against ALL original rank slots before publication.
It uses the saved world size/seed and leaves uniform sampling unchanged. For an
older feedback profile lacking world size, add `--world-size "$NPROC"`.
Forecast lease expires after45s or64 optimizer steps; the producer falls back to
native128step requests. `--demand-lookahead-steps 0` explicitly disables the
companion. An externally managed forecast may use `CAMERA_FUTURE_DEMAND_FILE`.

Only genuinely requested model prefixes and their causal dependencies are
computed. No ready-query pool, GT warm-start or full-dataset previous build.
Same-checkpoint causal progress is reused within a bounded RAM LRU; a checkpoint
transition clears those states. Cache entries retain their ACTUAL checkpoint
step. Maximum age6500 is checked at actual learner consumption; recomputing the
same weights never refreshes age. Calibration, normalizer, manifest and run
namespace must match. Demand/index failures never count as successful injection.

## Deployment and validation

Use `serve.py`, `controller.py`, `runtime_contract.py` and `run_suite.py` from THIS
folder with the matching3/3 checkpoint, camera calibration and existing verified
physics/runtime assets. They reject incompatible contracts, physical-eye crops
and calibration. Keep original success criteria and low-level tracker settings.

CPU checks in each native environment:

```bash
CUDA_VISIBLE_DEVICES='' python -m pytest --noconftest -q \
  experiments/g1-camera-spatial/test_contract.py \
  experiments/g1-camera-spatial/test_pairs_training.py \
  experiments/g1-camera-spatial/test_demand_producer.py \
  experiments/g1-camera-spatial/test_runtime.py
```

Psi0/Pi0.5 also run `test_native.py` with `-k 'not pi05'` / `-k 'not psi0'`.
These test real tiny native models and checkpoint reload; they are not evidence
of full-scale native GPU training or closed-loop task success.

The current H200 GR00T repair has real commits and rising learner injection, but
has NOT passed sustained10% acceptance at publication time. Measure actual
`metric/previous/model_fraction` over100/200/500optimizer steps AND a checkpoint
transition. Process liveness, planned ratios and cache file counts are not proof.
A learned run continues through completion unless the owner stops it; cache/load
monitoring must never terminate the learner.


## 2026-11-05 identity/blended-reference architecture release

Recipe: `camera-pairs-identity-blended-reference15-temporal15-v4`. This update
ships the model/training mathematics validated in the current H200 GR00T
continuation, with identical objective mathematics in the native Psi0 action
transformer and Pi0.5 Gemma expert. Inference calls the same rotation-source
function as training. Keep each native pretrained encoder/decoder, precision,
resize and calibrated camera-SE3 world-recovery path.

Use checkpoints trained with this recipe together with this source version.
Older checkpoints need their matching historical code or an explicit training
migration. Same tensor shapes alone do not establish identical flow semantics.

The architecture-only publication initially retained the previous producer.
The subsequent injection release below supersedes that source baseline, with
its measured injection ratios recorded separately from the configured target.
Missing/expired feedback remains honest GT fallback. The H200 operator-specific
21k→60k inherited-LR continuation is recorded separately from the default50k
fresh-training example; do not change an existing scheduler by merely changing
its max-steps argument.

Validation covers native CPU forward/backward/checkpoint reload and geometric
contracts. It is not a claim of full-scale Psi0/Pi0.5 training or physical
closed-loop success for the new recipe. No weights, data, credentials or
machine-specific job controllers are included.


## 2026-11-05 single-GPU demand-injection release

This release packages the active H200 producer's same-checkpoint causal-prefix
reuse, disk-tail continuation, bounded observation prefetch, indexed pruning,
continuous lane cohorts, and exact episode-local query-shard forecasting.
Sampling remains uniform over the unpadded epoch: each genuine query pair
appears once, original padding/source draws are retained, no importance
sampling or ready-query replacement. The shard profile is part of the run
namespace. It changes locality/order, not dataset membership or batch size.

Enable the provided32-episode profile BEFORE launching the learner; preserve
that same environment for its producer. The provided origin0 is for fresh
training. A planned mid-epoch migration must record the exact resume step as
origin_step in a NEW profile/run/namespace, preserving the consumed prefix.
Never edit the active run's profile or cache namespace in place.

```bash
export CAMERA_QUERY_SAMPLING_PROFILE="$PWD/experiments/g1-camera-spatial/sampler_profile.json"
# Launch the normal train.py command from this README with this environment.
# Once feedback_profile.json and the first usable ready checkpoint exist:
CAMERA_PRODUCER_WORKERS=8 CAMERA_PRODUCER_SLICE_SECONDS=10 \
CAMERA_PRODUCER_RESOURCE_FILE="$PWD/experiments/g1-camera-spatial/producer_resources.json" \
CUDA_VISIBLE_DEVICES="$INJECTOR_GPU" python experiments/g1-camera-spatial/produce_previous.py \
  --run "$RUN" --manifest "$MANIFEST" --batch-size 96 --request-budget 120000 \
  --demand-lookahead-steps 4096 --memory-fraction 0.5
```

Select a permitted GPU and batch/memory budget for the actual machine. H200's
measured batch96 is not a claim that every GPU can run96. The producer starts
one CPU-only forecaster automatically. It validates every learner-rank slot,
keeps at most11 upcoming shards/4096steps, and prioritizes service5 shards
ahead. A stale45-second/64-step forecast falls back to native128-step demand.
Only requested prefixes and causal dependencies are computed; no full-dataset
cache. Same-checkpoint RAM/disk continuation never re-labels cache age. All
namespace, identity, calibration, SO3/camera-frame and6500-step checks remain.
The original10%model/10%drop/50%random-walk/30%GT mix,132pairs/264observations,
loss recipe and optimizer settings are unchanged.

For GR00T only, native per-image vision outputs and integer RoPE metadata can
be reused; the sparse final decoder hook retains the native UNNORMALIZED
recorder. First real fast-path calls verify RoPE/decoder equality against native
outputs. Set CAMERA_VISION_MEMO, CAMERA_ROPE_INDEX_CPU or CAMERA_LAST_HIDDEN_ONLY
to0 to disable each. Full language/action inference still runs on each causal
query; no anchor/state/text/action feature memo or feature-compression prototype
is enabled. Native Psi0 and Pi0.5 retain their own loaders/attention/resize and
share the scheduler/prefix machinery, without these GR00T-only hooks.

Publication observation on H200 at step23500: last500 steps actual injection
7.5568%, last200 7.7140%, last100 7.4091%, no zero log points. Configured target
remains10%; sustained9.5% acceptance and checkpoint-transition coverage have
NOT been established by this observation. Source publication was explicitly
requested; it must not be read as a throughput guarantee for other backbones.

Run test_prefix_reuse.py, test_sharded_pairs.py, test_demand_producer.py and the
existing contract/native tests. They cover same-model reuse, disk reload, model
transition invalidation, world-camera alignment, prefetch bounds, missing tails,
native recorder/RoPE behavior and exact sampler equality. Do not stop an admitted
learner for load or injection fluctuations. No host-specific controllers,
credentials, datasets or model weights are shipped.


## 2026-11-06 continuous rotation-flow and startup repair

Training recipe: `camera-pairs-identity-continuous-flow-blended-reference15-temporal15-v5`.
The rotation bridge uses a detached, vectorized continuous quaternion lift over
each valid trajectory segment/keypoint. A whole segment chooses one log chart,
so smooth target rotations crossing pi no longer produce opposing per-tick
flow labels. Physical endpoints are unchanged. Pose/temporal distance metrics
retain the principal shortest-path SO(3) log. Unsupported full-winding log-pole
cases raise explicitly; no zero tangent or weaker output guard is substituted.

No extra neural forward, RNG draw, context token or denoising step is added.
Identity-source0.5rad/axis,132query-pairs264observations, state/image history3,
previous10/10/50/30, original primary weights and15%temporal cap stay unchanged.
`metric/rotation_flow/continuous_bridge=1` identifies the corrected forward.
Existing weight/optimizer shapes remain compatible; weights trained underv4
need further training to learn the new flow path. A compatible tensor shape
is not evidence that an unchanged old checkpoint has improved behavior.

The native robot's Reset.UpdateObs calls are gated while routing `_ref_pid<0`.
Only actual control tick0 submits the first query; duplicate observations at
the same tick do not resubmit or activate. The first query activates no earlier
than15ticks. Handshake reset(None) preserves the explicit case seed. The camera
runtime factory uses `G1_CAMERA_SPATIAL_ENABLED`, not the legacy Workhorse flag.

Regression coverage includes pi crossings, q/-q invariance, padding/gaps,
small-angle/FP32/BF16/FP16 labels, oracle endpoints, full-turn rejection,512
random smooth trajectories without RNG changes, startup/reset and native
forward/backward/reload. Real GR00T54-observation head fwd+bwd measured
0.292160s→0.292848s(+0.235%); VLM/DDP/dataIO are excluded from that A/B.
The original real-data tangent jumps6.275/6.273rad fell to0.0496/0.0511rad
with endpoint errors<5.1e-7rad. Full-size native Psi0/Pi0.5 GPU cost is unmeasured.

The current operator experiment resumes60k→70k with explicit LR1e-6→0 and
queues the same fixed10-scene physical comparison. This is an experimental
continuation, not a claim of completed closed-loop improvement. Keep4-step
inference and the90deg/20ms protection for a fair comparison.

For a fresh continuation, let the native trainer create its producer bootstrap;
do not precreate checkpoint-<resume-step>. Use a fresh feedback namespace/control
root after changing output paths or the loss recipe. Materialize the desired
loss metadata before DDP admission to avoid concurrent recipe-upgrade hashing;
never relabel a foreign cache to bypass its contract. Do not overwrite an active
run's code or original checkpoint. See rotation_flow_release_20261106.json for
the measured validation boundary. No host credentials or weights are shipped.


The matching evaluator derives3state/3image history from CONTRACT instead of
legacy13/4 constants. Suite summaries preserve task IDs without duplicate-key
construction errors. Raw mathematically rejected predictions are recorded under
policy_rejections while the original guards remain active. Such model failures
remain failed outcomes in the fixed-suite denominator; runtime_valid stays false,
and evaluation_valid is true only with valid scene preflight, actual observations,
initialization and finite replay. Infrastructure/observation failures still stop
the suite. Rotated container openings use the native object-frame majority
geometry with the same physical support/release/stability/area thresholds.


## Restored adjacent rotation regularizer (2026-11-06, v6)

New training uses `camera-pairs-continuous-flow-adjacent-rotation-temporal20-v6`.
The historical direct quaternion penalty `mean((1-abs(dot(q[t],q[t+1])))**2)`
is restored on the reconstructed physical endpoint, with raw coefficient0.25.
It shares ONE20% final-total-loss budget with existing blended-target velocity/
acceleration tracking; it does not get a separate20% allowance. Pair validity,
zero-weight DDP padding, q/-q equivalence and FP32 normalization are preserved.
This term is separate from matching target angular derivatives. The old code
contained the term, but inspected recent configurations set its weight to0;
0.25 is this newly enabled recipe, not a verified past successful-run setting.
No parameters/tokens/normalizer or inference updates are added. Current admitted
v5 runs keep their frozen code; v6 takes effect only in a new training launch.

Metrics include `loss/temporal/rotation_smooth_raw`, its actual budget-scaled
`rotation_smooth_weighted`, and `within_weighted`; the latter two sum to
`loss/temporal/weighted`. This is a soft training regularizer, not a guarantee
that every four-step inference output is smooth.


### Single-GPU demand supply with coherent model branches

For fresh runs export both `CAMERA_QUERY_SAMPLING_PROFILE` (32-episode shard
profile) and `CAMERA_MODEL_BRANCH_PROFILE` (the included origin-zero
`model_branch_profile.json`) in the learner AND producer environment. The
forecaster inherits and verifies both profiles against all rank demand slots.
For full-state resume set origin_step to the consumed step to preserve the old
source assignments in the consumed prefix. Without the model-branch environment
variable the legacy independent source assignment remains available.

The query order, coverage and 10/10/50/30 model/drop/walk/GT marginal mix stay
unchanged. Model-source choices are correlated within causal episode/phase
lanes using a uniformly positioned circular interval. This avoids unrolling
nearly every lane just to provide randomly scattered model previous tokens.
It does not sample by cache readiness, task success or prediction error.
Native atomic causal commits are published in parallel by the existing I/O
executor. Previous tokens still come from actual earlier same-checkpoint
model predictions; no GT warm start or future labels are used.

Measured on the GitHub 12,000-episode Pi0.5 run, the repair reduced causal
forward demand by 6.25x on eight actual native shard spans and attained
9.94% actual model-source observations over a 500-step window with seven
learners and one producer. This validates supply, not physical task success.
The new v6 rotation regularizer is retained independently.
