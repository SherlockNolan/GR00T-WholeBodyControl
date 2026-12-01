# Formal600 current-state27 activation, 2026-10-19

## Both owned H200 learners stopped (2026-10-20 15:11 CST)

Owner subsequently stopped ALL owned work on the two-card host as well.
The stereo full-model supervisor611477 and its14-process tree exited cleanly
at last observed step2770. There is NO complete checkpoint for that run:
it had not reached the first5k save. Logs/data/base weights are retained;
in-memory2770-step training state is not recoverable. SwanLab synced2770,
then its local bridge3231368 was stopped. Both two-card GPUs were verified
at0MiB/0%, with no remaining VLA-work processes. Infrastructure and other
users' services remain. `OWNER_PAUSED` prevents implicit restart. No host
swap,66pairs/rank experiment, or automatic dependent launch is armed.

## Owner pause supersedes prior activation notes (2026-10-20 15:01 CST)

The owner stopped only the six-card-host right-monocular head-only experiment.
Its supervisor437004 and learner tree were stopped; last observed optimizer
step5734, latest complete model/optimizer/scheduler/four-rank RNG checkpoint5000
retained. `runs/<rightmono-run>/OWNER_PAUSED` prevents implicit same-run restart.
The corresponding local SwanLab bridge was stopped after syncing5730.
No other user's task was changed and no data/checkpoint was deleted.

The proposed two-host swap and66pairs/rank benchmark were cancelled BEFORE
launch. `hostswap_rtc20_20261020` contains local draft files only; no queued
controller exists. The original two-card stereo full-model experiment continues
unchanged:2ranks x33pairs x2accum=132pairs, RTC20, target50k.

## Concurrent independent stereo full-model experiment (2026-10-20 11:28)

Owner requested an additional independent two-H200 run, not4+2 DDP:
`stereo2gpu_full_rtc20_20261020/resource_upgrade_20261019/rtc600_stereo2gpu_state27.env`.
Reuse the verified full-RTC model snapshot and15-step full-gradient canary.
Stereo320, original pretrained step0, full vision/language/head tuning, RTC20,
27D current-only noisy state, same600 episodes, uniform132query pairs/264rows,
50k with2e-5/1000warmup/cosine-to0 remain. On the two-card host use2ranks
x33pairs x2accum, standalone master port29988 and separate run/SwanLab ID:
`g1-spatial-stereo600-hands27-statenoise-full-rtc20-fresh-2gpu-50k-20261020`.
No priority changes and no modification to the six-card learner.

The six-card right-monocular head-only run below passed actual activation:
all four live ranks, finite head gradients/frozen backbone, RTC prefix mean19.70,
fresh original-pretrained optimizer schedule. Verified at step80; measured
steps33->83 in112s (0.446step/s, shared-host early window); SwanLab synced110.
Receipt: `rightmono_validation_20261020/rtc20_headonly_activation_verified.json`.

## Current: right-eye320 + RTC20, fresh action-head training (2026-10-20)

Owner superseded the stereo5k continuation. Reuse
`rtc600_rightmono_state27.env` with the same queue/start/canary interfaces.
New resource stage is `rightmono_rtc20_headonly_20261020`; model/runtime code
reuses the immutable `rtc20_headonly_update_20261020` snapshot without changes.
Only video input and initialization change: `ego_right`,320square,three temporal
frames; original pretrained GR00T-N1.7-3B,step0,fresh AdamW/no resume. The5k
stereo bootstrap is NOT loaded. Head-only frozen VLM,27D current state/noise,
RTC20/no external cache,uniform132pairs/264rows,fourGPUs0-3 and50k steps all
remain. LR2e-5,warmup1000,cosine-to0,no floor. Saved processor must contain
ONLY `ego_right` with delta[-2,-1,0]; the real two-query inference canary reads
exactly those keys. Existing verified600-episode export stays unchanged; do
not duplicate videos, reexport labels or alter the stereo provenance receipt.

Use a distinct run/SwanLab ID:
`g1-spatial-rightmono600-hands27-statenoise-headonly-rtc20-fresh-50k-20261020`.
The prior sections are historical evidence, not the active launch configuration.

Owner explicitly authorized startup CPU overload on GPUs0-3 after the shared
host guard caught a concurrent StreamVGGT workload. Current profile skips only
startup CPU admission/model CPU wait;20s rank stagger stays. The opt-in guard
allows startup CPU/load/runnable overload for at most300s, ending on the first
finite head gradient. GPU-idle checks, available RAM and blocked/D-state gates
remain; ordinary steady-state protection resumes afterward. No other workload
is stopped. The two zero-step attempts are retained as scoped startup evidence.

Owner later explicitly accepted sharing GPUs0-3 with StreamVGGT. Current
`TRAIN_ALLOW_SHARED_GPU=1` requires>=96GiB free per selected GPU, and allows
already-large host thread queues only when CPU<60%, available RAM>=64GiB,
blocked/D-state<8. GPU ownership is checked only at startup. The300s startup
CPU exception and normal CPU/RAM/I/O protection remain; no unrelated jobs are
stopped or modified. This exception is opt-in for this profile only.

Cross-host4+2 admission test2026-10-20: direct TCP passed, actual NCCL Socket,
RDMA unavailable inside both containers. Default256MiB allreduce0.375s;
4threads/4sockets/4channels0.176s (~12.2Gbit/s). Action-head tensors are
1,700,636,022 FP32 elements (~6.8GB gradient payload), extrapolated ~4.45s
communication, NOT an end-to-end training benchmark. Thus no full six-rank
training launch; retain4GPUs and leave two-card machine available for later
evaluation. Evidence: `rightmono_validation_20261020/crosshost_link_results.json`.

## Current: RTC20 + action-head-only (2026-10-20)

The owner superseded full-model tuning. Reuse `rtc600_headonly_state27.env`
and the same `queue_train600.py`/`start_train600.sh` interfaces. Current isolated
snapshot is `rtc20_headonly_update_20261020`; the prior full-RTC profile below
is historical. Visual/language backbone is frozen and in eval mode; action
encoder, conditioner, DiT, decoder and head-side VL processing remain trainable.

All inputs/RTC/loss/data/batch remain unchanged:600 episodes, stereo320 x3
query frames, current27D state, clean20-tick demonstrated training prefix,
predicted deployment prefix, bounded physical state noise,132pairs/264rows,
fourGPUs0-3. Freezing the backbone does not remove its visual forward cost.

Latest usable complete source was5k (later RTC progress had not checkpointed).
Its weights and four-rank RNG live in the protected
`checkpoints/g1-stereo600-headonly-bootstrap5k-20261020`. This is a backbone
already fine-tuned5k steps, frozen from this transition onward—not a pristine
pretrained backbone comparison. Original cosine resumes5k->total50k with no
LR floor/reset. `GROOT_RESUME_ACTION_HEAD_FROM_FULL=1` strictly migrates only
head Adam moments via `gr00t/experiment/action_head_resume.py`; original HF
scheduler/RNG restoration is reused. Future head-only checkpoints do not need
that one-time flag. Require actual `ACTION_HEAD_OPTIMIZER_RESUMED` plus frozen
backbone/no-gradient and finite head-gradient evidence before declaring valid.

Validation:8 optimizer migration regressions,16 RTC regressions,5 actual
head-only short-training steps (33pairs), and two own-prediction policy queries
with reference-anchor handoff. Formal speed must be measured from a stable
post-startup optimizer-step interval, not resumed tqdm's inflated initial rate.

Owner-requested obsolete cleanup is exact-tag only (nine stopped/incomplete
stereo600 runs from10/19-20), gated by active head-only step>=5010 and preserved
bootstrap. Reuse `cleanup_stereo600_incomplete_20261020.py`, which calls the
existing fd/no-symlink deletion implementation in
`cleanup_vla_pre20261007.py`; never call its old broad data-discovery mode.
Do not touch data, pretrained models, Pi0.5/Psi0, completed results, or others' jobs.

Activation verified at step5160: four live ranks, backbone0 trainable parameters,
finite head gradients, preserved Adam moments and original cosine scheduler.
Steady50-step window5112->5162 took58s:0.862step/s versus0.424step/s for the
retired full-RTC run (2.03x). SwanLab confirmed synced through5170.
Cleanup applied to14 exact run/output trees belonging to the nine obsolete
experiments:754 files unlinked,38.687GB logical paths removed. Only0.420GB of
allocated file blocks released because the one necessary5k bootstrap retains
hardlinks to its model/optimizer state; do not claim38GB of physical savings.
Receipt: `rtc20_headonly_validation_20261020/stereo600_incomplete_20261020.json`.

## RTC20 transition, 2026-10-20

The owner replaced external predicted-previous injection with standard
[training-time RTC](https://arxiv.org/abs/2512.05964). Use
`rtc600_state27.env` with the SAME queue/start interfaces. Do not launch
`start_cache600.sh` in this mode. Preserve old experiments and snapshots.

- Training uses demonstrated previous; deployment uses the preceding model
  prediction. Reuse existing absolute-control-time alignment and world-to-new
  anchor conversion BEFORE normalization. Nominal prefix is old[20:40] =
  aligned_previous40[:20] = new[0:20]. Delayed queries use their actual step gap.
- Previous40 remains transport only: no40 extra condition tokens. All20 prefix
  action tokens are clean, their per-token flow time is1 in BOTH action encoder
  and DiT AdaLN/output modulation. All physical, SO3, joint, flow, and overlap
  losses exclude the known prefix. Every inference integration step clamps it;
  first-query unavailable prefix uses ordinary unconditioned generation.
- XY is reexpressed in the new immutable ground heading frame; Z stays world
  absolute. Quaternions use heading-left multiplication, unit xyzw, SO3 flow.
  Wrist/finger joint angles are not rotated. No extra model inference or VJP.
- Prefix augmentation is OFF: establish the clean demonstrated-prefix baseline,
  as in the standard method. Current-state observation augmentation remains80%
  probability, XYZ std1cm, SO3 rotvec std0.02rad, wrist std0.01rad, finger
  std0.02rad, bounded3sigma, applied once in physical space before normalization.
  Do not add fresh random prefix noise at each denoising step, perturb pelvis
  anchor inconsistently, or silently re-enable old previous-noise/dropout.
- All unchanged:600 trajectories, stereo centered720square->320, three image
  frames, current-only state27, full-model tuning, uniform132pairs/264rows,
  fourGPUs0-3, AdamW/LR state continuation from5k to total50k, cosine to0.
  This conditioning change has its own run/SwanLab identity. Parameters and
  optimizer parameter ordering are retained; the old segment embedding is
  intentionally unused (DDP find_unused_parameters stays enabled).
- Runtime manifest derives RTC20 metadata from checkpoint config and rejects
  prefix/frame/transport mismatches. Regression: `test_rtc20.py`,47 existing
  spatial/state-noise/controller tests; actual full-model short training and
  two-query prediction/anchor-roundtrip gates precede formal activation.

This removes external cache-generation compute, not a guaranteed fixed fraction
of training FLOPs. The VLM still processes264 observations; measure actual
wall-clock steps/s after activation. The historical demand-cache sections below
remain valid only when RTC is disabled.

Validated:16 RTC regressions,15 full-model training steps (33 pairs/GPU), and
two real policy queries with predicted-prefix and reference-anchor handoff.
Evidence: `rtc20_validation_20261020/`. No physical task-success claim is implied.

## Historical demand12 profile (RTC-disabled only)

Reuse `queue_train600.py`, `start_train600.sh`, `start_cache600.sh` and the
existing full-model stereo600 FA2 workflow. Explicit overrides live in
`formal600_state27.env`. Historical state23/30 snapshots remain separate.

## Fixed configuration

- 600 existing qualified episodes; same video/action/previous labels. New dataset
  contains only current measured wrists6, fingers14, pelvisXYZ3 and quaternion4.
- Query ground anchor `(reference_x, reference_y, 0, reference_yaw)`; XYZ is in
  this frame, so Z is world pelvis height. Quaternion is xyzw relative to yaw.
- No gravity, state history or velocity. Three binocular image frames retained;
  native1280x720 → centered720square → 320square per eye.
- Full GR00T-N1.7-3B tuning from pretrained step0, four idle H200 GPUs,
  132 query pairs /264 observation rows, 33 pairs/rank, accumulation1.
- 50k steps; LR2e-5, warmup2%, cosine to0, no floor. Existing loss unchanged.
- Existing trainer-demand-only previous12% retained. Fresh own5k checkpoint;
  ramp5k→10k; max cache age6500; producer watches NEW active output directory.
  A pre5k zero injection metric is expected, not proof of failed injection.

## State observation noise (new, only owner-requested change)

Applied to80% of training observations, BEFORE normalization. Remaining20%
stay clean. Default standard deviations: XYZ0.01m, rotation-vector components
0.02rad, wrists0.01rad, fingers0.02rad. Translation/joints clipped per component
at3sigma; rotation-vector NORM clipped to0.06rad (~3.44degrees).

`q_noisy = Exp(delta_rotvec_in_anchor) * q_actual_in_anchor`, xyzw, left
composition, unit normalization and canonical hemisphere. Never add Gaussian
noise to four quaternion components. Uses existing scipy Rotation convention.

No noise in labels, immutable query anchor, world recovery, eval/deployment or
cache-generation policy inputs. Processor checkpoint saves the complete noise
config; `.eval()` disables it. Existing paired RNG replay shares augmentation
draws between paired observations. Noise is not a claim of physical disturbance
training or general tracking-error recovery.

## Launch gates and evidence

CPU suite:83 tests passed (including9 new noise tests). Real H200 full-model
2step canary, saved-model2query inference with own reference-anchor handoff,
canonical demand-cache producer and100 LateFeedback consumer hooks must all
pass for this exact source/profile before formal launch. New dataset must pass
all600-episode coordinate/state/statistics verification and transfer hashes.

Launch from the isolated resource directory after sourcing
`formal600_state27.env`: `python queue_train600.py --start` on six-card host;
`bash start_cache600.sh` on two-card host. Keep guards and per-run locks.
Never modify the frozen snapshot underneath an active learner. Stop only
validated exact owned process trees; preserve all prior logs and weights.

Formal sustained previous injection remains pending until its own checkpoint
and100-step rolling consumer evidence exist. A diagnostic cache pass alone
does not establish sustained training coverage.

## Activated evidence

Formal learner verified at step49, four ranks with real vision/language gradients
and finite losses; source hashes unchanged. Eight loader workers confirmed
physical state noise. SwanLab synced through step40 in the same project, new run:
`g1-spatial-recollect600-stereo320-hands27-refanchor-statenoise-full-demand12-eb132-50k-20261019`.
Local/remote run receipt: `state27_noise_activation_verified.json`.

Full600 export covers56825queries. Independent actual-state verification is
exact; world position reconstruction max1.79e-7m, previous-frame alignment
max2.39e-7, model state statistics max2.03e-12. Transfer reuses immutable videos
and only replaces state in hash-verified baseline parquet. Every other decoded
column is compared exactly on both ends; pyarrow21/25 encoding differences are
recorded with canonical and actual file hashes. The resulting transfer payload
is ~7MB rather than1.3GB. Historical datasets are untouched.
