# Left Coke800: RTC20 + editable20 condition tokens + switch continuity

Owner2026-10-26: resume the latest recalibrated left-hand Coke/green-box50k
checkpoint through80k. Initial LR5e-6, cosine-to0 over the extra30k, no new
warmup. Preserve full optimizer moments/scheduler state and four-rank RNG,
original head-only Spatial architecture, original800 episodes, stereo outer
square320, state27, uniform132 adjacent-query pairs/264 observations.

Latest owner corrections supersede the temporary pure previous40 plan and the
intermediate loss-only variant. For consecutive queries20 ticks apart:

- old[20:40] == current[0:20]: committed RTC action prefix, fixed at inference;
- old[40:60] == current[20:40]:20 DETACHED condition tokens, editable output;
- current[40:60]: freely generated, ordinary supervision.

One state token +20 editable-plan tokens +60 action tokens =81 DiT tokens.
No additional model forward, decoder layers, learnable parameter tensors or
inference-time blending. Existing previous segment embedding becomes active.
Its optimizer moment may legitimately be initialized on its first gradient;
all pre-existing trained parameter moments retain source50k values.

## Conditioning branches

Use the same run-bound causal demand cache/coordinate contract/freshness6500,
refresh-ahead1000, checkpoint watch and10% target. New mode late-binds full
aligned40 rows from the same predicted chain, not a predicted prefix mixed
with a teacher future tail. State and GT are unchanged.

Preserve predictions without extra synthetic noise/dropout. On remaining
teacher-plan rows reuse the original mutually exclusive70%noise/20%clean/
10%condition-token dropout. Dropout only masks the editable20 condition tokens;
it never invalidates the committed RTC20 or the detached continuity reference.
Only genuinely missing/bootstrap previous removes RTC. The dropout branch
keeps a clean demonstrated RTC prefix. Expected total mix:10%predicted,
63%noisy teacher,18%clean teacher,9%clean RTC with condition tokens dropped.
Noise is applied ONCE to all40 aligned rows before splitting:
RTC prefix and editable tokens share the same time-correlated corruption.
It is not two independent20-row corruptions. Noise amplitudes remain .03m,
.075rad rotation,.03rad wrist,.045rad finger, temporal kernel7 and old clips.
Synthetic corruption is train-only; inference uses actual preceding predictions.

## Losses

Keep original suffix supervision and paired consistency. Add a decaying soft
reference on editable[20:40] (weights1 to.05) and independent seam losses across
19->20, using rows18:22. Reuse existing world-position/SO3 consistency geometry,
Huber scales and weights. Seam terms compare to the old plan's intended
linear/angular velocity and acceleration, never a zero-velocity target.
Reference values are detached; fixed-prefix coordinates receive no gradient.
No reference is invented for bootstrap/missing/tail-invalid rows.

Existing weights: soft position.01,SO3.01,wrist.01,finger.005; seam velocity.002,
acceleration.001,angular velocity.002,wrist.01,finger.005. All auxiliary terms,
including original paired consistency, share its original20%-of-primary budget.
Metrics expose raw/effective soft/switch losses and actual injection/noise/dropout.

## Operations

Reuse previous start_train600.sh, training_env600.sh, start_cache600.sh,
exact-PID injection guard and report-only storage preflight. Only explicit tail
parameters and owner-selected conditioning flags were patched in this isolated
resource copy. Startup GPU/resource checks remain; running learner is not
stopped for host load. Data-quality injection checks remain. No evaluation or
subsequent training is automatically chained by this task.

Learner: six-card H2000-3. Producer: H2005,16->32->64 under original batch
admission. Foreign Mamba3R on GPU4 and other users' two-card jobs are untouched.
Psi0 learner/producer stopped by explicit owner request. Complete30k preserved;
its unsaved progress at33.3k was not claimed as checkpointed.

Remote paths and exact source checkpoint: config.json. Original50k is immutable;
bootstrap/checkpoint-50000 is a source-linked view with only the new mode's config.
Code/config payload SHA256s are in payload_manifest.json and remote run_contract.
SwanLab uses a fresh run identity and --min-step50000; old curves are not appended.

CPU regression:30 cache/conditioning/geometry tests +25 real tiny-head/resume
regressions pass. Full-size GPU startup, actual injection and throughput require
separate live verification; neither config nor model_loaded proves them.
