# Camera-frame Workhorse-style GR00T

This is our implementation inspired by [Workhorse §IV](https://arxiv.org/html/2610.09117v2#S4),
not the authors' released code or an exact reproduction. Owner correction:
**use the calibrated G1 camera, not a human torso, as the planner reference**.

## Architecture

```
timestamped physical L/R RGB, 4 frames per eye, 0.30 s spacing
       -> existing GR00T vision/language backbone -------------------+
                                                                  |
actual six-link pose history, 13 samples, 0.10 s spacing            |
       -> latest calibrated LEFT OPTICAL camera coordinates         |
       -> projected gravity + camera world height + actual hands   |
       -> state78 encoder, 13 time-labelled context tokens ---------+
                                                                  v
Gaussian noisy action45x74 -> existing DiT weights, unified context cross-attention
                          -> action74 velocity decoder
                          -> 10 Euler flow steps
previous COMMITTED world plan -> new camera/time alignment -> RTC inpainting ONLY
                          -> rotation6d projection, inverse normalization
                          -> immutable capture-time camera pose -> WORLD six-link trajectory
                          -> timestamped active window -> native low-level tracker ABI
```

State per sample: six positions18, six rotation6d36, gravity in that sample's
optical camera3, world camera height1, measured wrist6/fingers14 =78. All six
poses share the newest image's measured camera frame. Link order remains
pelvis, left wrist, right wrist, head, left foot, right foot. Rotation6d is the
first matrix column followed by the second, not a row-major flattened3x2.

Action per tick: positions18 + rotations36 + wrist/finger20 =74;45ticks,20ms.
All45 clean actions are supervised with masked flow-velocity MSE. Previous
prediction tokens, reference-selected anchors, rolling previous caches,
synthetic previous augmentation, old cross-query losses and auxiliary smoothness
terms are absent from this mode. No second cache GPU is required.

Workhorse's five-link interface is extended to six links and twenty controls
because our existing tracker needs them. The GR00T VLM and compatible DiT tensors
are retained. Cross-attention now reads the combined VLM/actual-history context;
state tokens no longer join action self-attention. New state/action I/O layers
are initialized afresh; the old62D optimizer is not resumable across this74D ABI.

The existing `Gr00tN1d7` factory selects the new head ONLY with saved config
`use_g1_workhorse_head=true`. Original checkpoints default to the old head.
Use `initialize_workhorse_from_groot` for the explicit one-time migration.

## Camera and time contract

Current cadence: images at t0+[-0.9,-0.6,-0.3,0]s; measured states at
t0+[-1.2,-1.1,...,-0.1,0]s. The state window preserves the requested1.2s
coverage by using13frames at100ms spacing. Contractv4 rejects old cadence
manifests/normalizers instead of silently mixing time grids.

The reference is **physical left optical**, Xright/Ydown/Zforward. Right images
keep their own calibrated extrinsics; neither image is geometrically flipped.
Historical filenames can have swapped physical-eye labels: the manifest must
state `physical_eye` explicitly. Existing calibrated outer-square stereo320
is required; there is no new implicit data crop. Internal VLM preprocessing is
still owned by the VLM.

Calibration artifact: delivered `camera_parameters.json`, SHA256
`a3962afb498a14abae9ab7696646546ce97f1fe8b61f90d52770c7096fd5f5a7`.
`world_T_camera = measured_world_T_torso @ torso_T_optical`.
The mount is `torso_link`, with actual waist FK, even though the logical camera
names are `head_camera_left/right`. A reference pelvis or fixed pelvis offset
cannot substitute for the measured mount. FK can use exact replay or the
explicit, hashed calibration XML and measured root/named waist angles.

t0 is the newest LEFT exposure time. Measured states interpolate to it; image
histories select only captures at/before requested times, with80ms maximum age
and20ms maximum inter-eye skew. Bootstrap repeats the first available image;
unavailable measured history is masked. Action k belongs to t0+k*.02 even when
inference arrives late. Runtime skips elapsed actions, interpolates world
positions and SLERPs rotations, and reexpresses the reference for the low-level
tracker. Keep the existing tracker's10samples/.02s; feeding paper6samples/.04s
requires a separately adapted low-level policy.

RTC consumes ONLY the committed world plan, transformed into the new query
camera. It never uses demonstration actions online. Its committed interval is
set by absolute controller time, not a fixed20tick prefix. Inference reuses
the previously successful flow-path inpainting sampler at the network's native
training autocast precision. The prior and integration state remain FP32.
The accepted old trajectory conditions the noisy input at every Euler step,
using the same initial Gaussian realization; it is not injected as a clean
action at an intermediate diffusion time. The committed prefix is exact at
the output. A quintic C2 mask tapers over the ENTIRE remaining valid overlap;
nonexistent old tail has weight0. The mask has zero first and second
derivatives at its transition endpoints. This improves the transition mask's
regularity; it does not claim all neural trajectory samples are C2 smooth.
See `gr00t/model/modules/g1_workhorse_rtc.py`. This sampler is an explicit
engineering adaptation, not the RTC paper's full-Jacobian guidance.
The G1 camera/six-link contract and owner-selected history/horizon remain our
adaptations; this does not claim full reproduction of the Workhorse system.

Target planner period is300ms (about3.33Hz). Output has45samples from t0
through t0+0.88s, with a nominal900ms chunk duration. Forty samples cover the
300ms inference +300ms replan interval +180ms native tracker lookahead case;
five extra samples retain100ms margin in that case. Actual inference delay
still determines temporal coverage. **Full VLM throughput at ten Euler steps
is not yet measured**; CPU canaries do not establish300ms hardware performance.

## Dense data and training

`export_workhorse_dense.py` reuses the successful native
`export_g1_rollout_refs_to_groot_receding_v2_dataset.command_reference_trace`.
It keeps intended commands separate from achieved observations and reconstructs
the calibrated camera from actual FK. Optional `--kinematic-model` consumes
measured root/dof positions with explicit DOF names when full replay was cleaned.
No mesh/render/physics is needed for this FK-only fallback.

The output NPZ contains measured/command times, world positions, world xyzw
quaternions and controls; plus measured camera times/world poses. `build_sample`
and online `CameraHistory` share the exact geometry/interpolation helpers.
Legacy2.5Hz state/video rows cannot supply13/.10s states or4/.30s images; recover
original dense recordings/video or reuse native replay rendering. Do not upsample
query videos or use target commands as fake actual observations.

A JSONL manifest has one row per episode, relative paths rooted at the manifest:

```json
{"contract":"g1-workhorse-camera-sixpoint-v4","calibration_sha256":"a3962afb498a14abae9ab7696646546ce97f1fe8b61f90d52770c7096fd5f5a7","crop_profile":"stereo_outer_square_v1","dense_npz":"episode0.npz","language":"Pick up the Coke bottle and place it inside the trash bin.","query_times":[0.0,0.3,0.6],"embodiment_id":31,"images":{"left":{"path":"left.mp4","physical_eye":"left","timestamps":[0.0,0.02,0.04]},"right":{"path":"right.mp4","physical_eye":"right","timestamps":[0.0,0.02,0.04]}}}
```

The example timestamps are schematic: list EVERY frame, covering every query
and its history, and leave45ticks of future clean commands. Dense videos must
already contain calibrated320x320RGB, or provide mmap `.npy` arrays[T,H,W,C].
Reuse the existing decoded-video cache for actual training throughput. Geometry
preparation alone does not certify RGB availability.

```
python examples/G1Spatial/train_workhorse.py --prepare-only \
  --manifest DATA/manifest.jsonl --calibration camera_parameters.json --output NEW_RUN

# Only after data/geometry/RGB/model and remote admission checks:
torchrun --nproc_per_node=4 examples/G1Spatial/train_workhorse.py \
  --manifest DATA/manifest.jsonl --calibration camera_parameters.json --output NEW_RUN \
  --base-model LOCAL_GR00T_CHECKPOINT --global-batch-size 132 --max-steps 50000
```

The command is a manual invocation, not an automatically queued job.
No training was launched as part of the architecture edit. Training freezes the
VLM and optimizes the new head with an explicitly fresh optimizer. The checkpoint
requires NEW camera-frame statistics: positions/controls mean/std; rotation6d
and projected gravity retain their unit geometric scale. Save the normalization
and calibration alongside every delivered checkpoint. Use `G1WorkhorsePolicy`
for both simulation and real deployment; the old Spatial processor cannot decode
this74D output. Accept candidates with `commit()` before using them as RTC prior.

## Workhorse history augmentation (enabled for new training)

`WorkhorseHistoryAugmenter` is the sole training augmentation path. It does not
call the legacy state27/state85 noise, normalized per-channel white noise,
previous noise or self-forcing caches. `train_workhorse.py` enables it by default;
`--no-augmentation` is the explicit clean A/B baseline. It is not used online.

Every training query gets a continuous backward random walk ending at identity
at t0: a shared body/camera SE(3) walk plus smaller independent wrist/foot walks.
Motion increases the body-walk scale up to2x. Geometry is transformed before
normalization, with gravity/height recomputed. The CURRENT geometric state and
immutable calibrated-camera anchor remain exact; future45-tick GT is untouched.
The actual20wrist/finger angles receive no old additive white noise. Masked old
observations may hide them, just as any other masked observation feature.

Initial tunable hyperparameters (our adaptation, not claimed published numbers):
body step sigma3mm/.003rad per100ms, total cap30mm/.05rad; wrist/foot step
sigma0.8mm/.0015rad, total cap10mm/.025rad. Historical frame masking probability
is5%; per-link masking2%; current state is never masked. Brightness/contrast
are sampled in[.85,1.15], lighting gradient up to.1 per image axis. The SAME
photometric parameters apply to all four stereo pairs. No previous augmentation.

Default RGB augmentation uses the paper-style first-order depth interaction
matrix and inverse bilinear warp. It is an approximation for small camera
motions, not a full occlusion renderer. The same drift controls the historical
state and camera. Projective holes are neutral-filled; above12% in any view,
BOTH geometric state drift and geometric RGB warp roll back together for that
query (photometric/masking may still apply). Labels remain clean. Optional
`rigid_part_reprojection=true` enables the diagnostic segmented z-buffer path;
that requires part masks and is not required for the default paper-style path.

Depth is training-only simulator ground truth from the SAME RGB renderer,
exposure, optics and physical eye. Do not estimate it with another network.
Accepted sources: packed mmap NPY[N,H,W], per-frame NPY, or lossless uint16 PNG.
Use `convention=optical_z_m`, or `convention=optical_z,unit=m/mm`.
Isaac `distance_to_image_plane` in meters is also accepted. Camera Euclidean
range is rejected, not silently mistaken for Z. Input may be native rectified
HD720 or the existing320outer crop. Native depth receives the exact pixel-center
outer crop (leftX0,rightX560) with nearest depth sampling; no RGB Lanczos mixing
across depth edges. Current synchronized depth is not read because its drift
is identity: only six historical eye-frames, about1.17MiB/query in float16.

Example `images.left` addition (right follows the same schema):
```json
{"depth":{"path":"left_depth.npy","convention":"optical_z_m"}}
```
Per-frame PNG variant:
```json
{"depth":{"paths":["depth/left_000000.png","depth/left_000001.png"],"convention":"optical_z","unit":"mm"}}
```
Path counts and order must match the RGB timestamps. Calibration and tensor
shapes are checked; missing depth fails before allocating the model, not through
a state-only fallback. Config is saved as `workhorse_augmentation.json` with each
checkpoint. The owner is arranging capture-side depth; this edit does not claim
all production episodes have depth or restart active training/collection jobs.

CPU profiling uses the existing recorded geometry, a native RGBD replay fixture,
and the actual saved Qwen3VL processor. These timing fixtures are not exported as
matched training episodes. Actual VLM GPU forward, DiT GPU backward, DDP and
cold NAS I/O are NOT measured. See the report under
`ops/workhorse_spatial_20261102/augmentation/benchmark_final_sources.json`.
Network token counts and model invocation counts are unchanged. The new entry
uses4workers/rank with prefetch1, retaining the same four queued batches per rank
as2workers/prefetch2 while increasing preprocessing capacity. Admission still
requires the normal host/GPU checks before any actual launch.

## Evidence and current limits

`validate_workhorse.py` tests actual tiny DiT forward/backward,10-step inference,
checkpoint serialization, masking, rotation6d/coordinate round trips, RTC timing,
and exact train/online state agreement. `--minimal-env` skips only unrelated
eager vision-pipeline imports; the network is the real diffusers-based DiT.

Separate native replay tests compare calibrated FK against full MuJoCo kinematics.
One existing2392-frame trash recording has been converted using the native
reference exporter. These checks are not full3B training, GPU throughput, physical
rollout, sim-to-real success, or proof the new structure eliminates jitter.

For reproducible CUDA evaluation, set `CUBLAS_WORKSPACE_CONFIG=:4096:8`
before importing PyTorch and use `seed_everything(seed, warn_only=False)`.
Each evaluation setting is one physical attempt; enable
`PICK_PLACE_STOP_ON_AUTO_RESET=true` so a fall cannot silently restart inside
the same recorded case. Replay overlays reject non-monotonic clocks/resets.

## RTC correction and validation (2026-11-04)

The attempted full-Jacobian guidance amplified a unit-scale input to RMS574
in the first Euler update, despite a beta5 scalar cap. Smaller beta and FP32
alone did not fix that failure. Step-controlled full VJP and identity-Jacobian
residual candidates were also checked; their two-case physical canaries were
0/2. A fresh two-case rerun of the original sampler was likewise0/2, so these
small canaries do not establish a statistically meaningful task-level ranking.
The retired gradient experiments are retained in the experiment operations
artifacts; they are not the default runtime or a new training objective.

The current correction preserves the successful native sampler/network math,
retains the accepted prior in FP32, uses a full-overlap C2 taper, and checks
actual timestamped positions/rotations passed into the physical tracker.
Six real recorded inputs passed native-head prefix/time/camera/precision and
bit-exact repetition checks before the physical ten-setting retest. Model
weights, training, image/history cadence and the native tracker are unchanged.

Before passing an output to the native tracker, reject camera-relative
six-point positions outside the existing5m deployment bound, steps larger
than1m/20ms, or orientation flips larger than90deg/20ms. These broad checks
reject observed numerical failures; they do not clip outputs, move markers,
repair a trajectory, or convert a failed rollout into a success.
