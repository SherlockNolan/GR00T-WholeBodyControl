# Latest real-deploy action-head profile — 2026-10-31

Current entrypoint: [state85/history3/previous40](experiments/g1-realdeploy-previous40/README.md).
It is the completed three-real-task GR00T recipe, adapted to each native backbone.
RTC and residual output are OFF. Older profiles below remain explicit historical options.

---

# Current Spatial action-head contract — 2026-10-29

Latest entrypoint: [current self-reference adapter](archive/20261129T064933Z_workspace_legacy_58901286/current_selfref10/README.md).
This selects current state69, hard RTC20, editable20 condition tokens, the cosine
SO(3) source prior, clean-GT unified temporal objective (≤20% final total loss),
and10% joint model-history/model-reference-anchor self-forcing. Preserve each
backbone's native decoder and vision internals. Historical launchers below remain
available for their original checkpoints; they do not select this new recipe.

---

# Latest unified Spatial RTC autoregressive training — 2026-10-26

The current recipe is **RTC20 with 12% demand-generated predicted prefixes**.
The machine-readable [training contract](archive/20261129T064933Z_workspace_legacy_58901286/rtc_predicted_prefix12/training_contract.json)
is identical in GR00T, Psi0 and Pi0.5. Each keeps its native pretrained decoder,
native flow-time direction, normalization and vision encoder internals.
The shared Spatial action ABI, query pairing, conditioning semantics, masks,
state noise, loss recipe and optimizer settings are aligned.

A producer advances each requested episode causally from query0 using its own
previous predictions and recorded observations. It generates only up to the
requested query. At the consumer, about12% of adjacent query pairs use that
prediction for the first20 action ticks. The other pairs retain demonstration
prefixes. All prefix rows remain clean, clamped, detached and excluded from
supervision. This is prefix autoregression on recorded observations, not new
physics rollout or on-policy recovery demonstration.

The learner and producer are separate required processes. Launching just the
learner does not prove prediction injection. Give each run its own requests,
step file and cache; follow checkpoints from the CURRENT learner output.
Keep the6500-optimizer-step age cap and1000-step early refresh. Fresh runs start
at the first5k checkpoint and ramp through10k. Verify actual injection fraction
through checkpoint transitions; availability and target fraction are not coverage.

Entrypoints and producer commands: [GR00T adapter guide](experiments/g1-realdeploy-rtc20/RTC_PREDICTED_PREFIX12.md).
This publication starts no jobs and includes no checkpoints or datasets.

2026-10-26 publication includes the GR00T explicit-prefix startup validation fix
and the native Psi0/Pi0.5 locked manifest writer, ENOENT/ESTALE read retry and
required RTC identity preservation. Psi0's optional bounded demand RGB cache
accelerates input reads without changing pixels or sampling; Pi0.5 retains its
existing RGB/table I/O path. The native action-decoder architecture is unchanged.

Historical baseline descriptions below remain provenance, not current commands.

---

# G1 Spatial final-version — 2026-10-21

This branch preserves historical implementations but the current trained recipe
is **RTC20**. The default historical baseline uses demonstrated prefixes;
the owner-selected2026-10-23 opt-in adds12% fresh demand-generated prediction
prefixes, using the same RTC action tokens (no extra conditioning tokens).
See `experiments/g1-realdeploy-rtc20/RTC_PREDICTED_PREFIX12.md`.

- Right-eye centered-square camera input at 320×320; three image query frames.
- Current-only state27: wrist6 + finger14 + measured pelvis position3 and
  xyzw orientation4 in the immutable ground heading anchor. No velocities,
  gravity duplicate, or historical state. Anchor XY/yaw comes from the committed
  previous reference at the query time; anchor Z is zero, not pelvis height.
- Absolute 60×62 output: six XYZ positions18, six xyzw orientations24,
  wrist6 and finger14. World reconstruction uses that same query anchor.
- Training RTC prefix: aligned demonstrated previous40[:20]; deployment:
  previous predicted trajectory, aligned by absolute control time and converted
  to the new anchor **before normalization**. No residual output, no extra
  previous40 conditioning tokens, no extra previous-model forward pass, and no
  external previous-cache producer in the default baseline. The explicit12%
  mode reuses LateFeedback and a demand-only producer. Known prefix rows are clamped at every
  denoising step and excluded from supervised/consistency losses.
- Uniform query-pair sampling; effective batch132 pairs /264 observations.
  Latest head-only run used2 ranks×66 pairs,50k steps, LR2e-5,1000 warmup,
  cosine to0; checkpoint/processor metadata remains authoritative.
- State physical noise remains enabled; demonstrated RTC prefix noise is off.

The decoded-video cache in `gr00t/utils/decoded_video_cache.py` is **I/O only**:
it accelerates pixel reading and never creates or injects model predictions.

Verified RTC config, tests, original host profiles and historical transition
notes: `experiments/g1-realdeploy-rtc20/`. Historical launchers are not
generic new-run defaults: do not launch old predicted-previous producers or
source old non-RTC profiles. Generic model dataclass defaults remain backward
compatible; use the verified RTC configuration explicitly.

Companion shared collection/deployment source is in the private
`GuanyuCai-SJTU/vla-humanoid` repository, same `final-version` branch. Publication
contains source/config only, not datasets, checkpoints, optimizer state or tokens.
