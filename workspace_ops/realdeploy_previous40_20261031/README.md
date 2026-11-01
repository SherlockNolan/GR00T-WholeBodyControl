# Current real-deploy action head: state85 ×3, previous40 — 2026-10-31

This is the completed GR00T real3x800 fresh50k recipe, adapted to the three native
backbones. The `training_contract.json` is byte-identical in all three repositories.
No jobs, checkpoints, datasets, machine credentials or auto-start controllers ship.
Historical RTC/state27/state69 launchers remain available for old checkpoints.

## Inputs, frames and predictions

Each eye: already baked outer-square320×320; left retains the leftmost square,
right the rightmost. Three image frames/eye at[-.8,-.4,0]seconds. Preserve native
vision internals; Pi0.5 still resizes internally to its pretrained224 input.
State:85 per frame = wrist6, finger14, measured six-point XYZ18, xyzw24, body23
excluding wrists. Three real state frames, all reexpressed into the CURRENT query
anchor BEFORE normalization/noise. Pelvis is six-point0 only; no duplicate pelvis,
gravity or velocities. Joints remain bitwise unchanged under frame transport.
Constant channels use identity affine; unit quaternions bypass scalar normalization.

The query anchor is committed previous MODEL ref at the CURRENT query tick,
measured pelvis only for bootstrap. AnchorZ=0. World recovery rotates/translates
XY and left-composes yaw quaternion; Z stays absolute world height. Old[20:60]
is transformed into the new anchor and encoded as40 conditioning tokens.
All60 output ticks are editable. RTC clamping, residual output and source-prior
blending are OFF. Native decoders remain GR00T32×1536, Psi0 six×1536 and
Pi0.5 eighteen×1024; action output is always absolute60×62.

At steady injection coverage the disjoint mixture is10% predicted,10% dropout,
30% noisyGT,50% cleanGT. Non-model conditional probabilities are1/9,3/9,5/9;
5k→10k injection ramp precedes steady mixture. Paired queries share branch draws.
Predicted rows are never further noised/dropped. Dropout keeps GT anchors; noisy
GT uses its own previous[0] pelvis XY/yaw. Clean labels, all state history and
previous are transported together inFP32, once. No second augmentation in a
native action decoder. Euclidean noise uses the actual per-channel DATA std,
not decode affine: physical sigma≤min(cap,.05*data_std); near constants<1e-5 are
not perturbed. SO3 tangent perturbations, not independent quaternion noise.
Caps: position.02m, rotation.05rad, wrists.02rad, fingers.03rad.

State noise remains80%, relative cap.1, XYZ.01m, SO3.02rad, wrists/body.01rad,
fingers.02rad, clipped3sigma; whole-state token dropout20% with paired masks.

## One temporal budget

Primary:8.5*(XYZ MSE+.25*relative-point MSE) +SO3 flow MSE
+.1*(absolute angle²+.05*relative angle²) +4*wrist MSE+finger MSE.
Within-query: clean-GT velocity/acceleration errors only, original12-term divisor;
no repeated order0 pose term. Full cross-query compares TWO MODEL outputs at the
same world time: position/rotation/wrist/fingers plus historical dynamic terms,
not model-to-injected-previous imitation. Weight.00504118762977 for within-query;
cross weights and warmup are in the contract. They share ONE detached cap:
R=within_weight*within+cross;alpha=min(1,.25*detach(primary)/detach(R));L=P+alpha*R.
Thus combined auxiliaries never exceed20% of final total. No hidden second cap
or zero-acceleration penalty. Cached predictions are inputs, never clean labels.

## Entry points

GR00T: `examples/G1Spatial/finetune_real3_previous40.sh` reuses its production
launcher. Source `profile.env` for both learner and producer. Reuse the existing
`examples/G1Spatial/build_predicted_previous_cache.py` condition-token mode.

Psi0: `scripts/train/psi0/finetune-g1-spatial-real3-previous40.sh` reuses the existing
absolute trainer. Supply foundation paths and measured state85 datasets. Use new,
run-specific `PSI0_G1_SPATIAL_PREDICTED_PREVIOUS_CACHE`,
`PSI0_G1_SPATIAL_FEEDBACK_REQUESTS`, `PSI0_G1_SPATIAL_FEEDBACK_STEP_PATH`.
Producer: existing `scripts/train/psi0/build_g1_predicted_previous_cache.py` with
`--previous40-condition --rolling --watch --watch-run-dir CURRENT_RUN --run-dir
CURRENT_RUN --output CACHE --requests REQUESTS --training-step-path STEP_JSON
--max-age 6500 --refresh-ahead 3000 --query-budget 12000`. Supply the existing checkpoint/native320/dataset arguments.

Pi0.5: first `scripts/g1_pi05_parity/experiment/prepare_real3_baseline.py --dataset
DATASET --output BASELINE.json`; it reads real state85 statistics, never pads
missing joints. Set `G1_BASELINE_JSON=BASELINE.json`, foundation/data paths and
run-specific `PI05_G1_SPATIAL_*` cache/request/step paths, then use
`scripts/run_pi05_g1_spatial_real3_previous40.sh`. Producer: existing
`scripts/g1_pi05_parity/experiment/build_predicted_previous_cache.py` with
`--previous40-condition --rolling --watch --watch-checkpoints CURRENT_OUTPUT`,
its existing required paths and the same6500/3000 freshness/refresh settings.

Both native producers require the new explicit `--previous40-condition` for new
checkpoints; they must not present these caches as RTC caches. Their manifest
uses `previous_conditioning` with `previous40_condition_tokens_v1`, exact request
path and backbone identity. Old RTC, foreign, future and expired caches fail
closed. Generate only requested causal prefixes; do not sweep the entire dataset.
Read actual injected fraction through checkpoint transitions, not just target.

Fresh recipe: original pretrained backbone, frozen VL + native head tuning,
50k,LR2e-5,warmup1000,cosine→0,AdamW(.9,.999),eps1e-8,wd7e-5,clip1.0.
132query pairs=264observations, accumulation1;4GPUs×33pairs or2GPUs×66pairs.
Uniform valid adjacent pairs and task mixing, no importance sampling. Retain
save5k/keep3. New runtime paths are mandatory. This release starts no training
and is not evidence of new native-backbone closed-loop success rates.


## 2026-11-01 chain audit correction

The current profile explicitly uses `g1_spatial_rotation_flow_reference=identity`,
matching GR00T's reduced-state source. This applies to training, native inference,
and predicted-previous generation. Measured six-point rotations remain state
conditions. Historical defaults remain `measured`; never relabel an old checkpoint
or reuse its previous cache as a newly trained identity-source model.

Pi0.5's generic normalizer now handles85/255 state layouts, quaternion identity
statistics and constant channels. The historical generic LeRobot factory rejects
the current recipe: use the documented native paired trainer, whose history
reanchoring, self-forcing and rolling-demand lifecycle implement this profile.

CPU verification:105 GR00T tests in the actual H200 environment,36 Psi0 tests,
35 Pi0.5 tests, native Psi0 six-layer1536-wide forward/backward and real Pi0.5
suffix embedding backward. Twelve real dataset queries match the saved GR00T
online processor exactly (state, pixels, language and previous). This does not
claim a new end-to-end GPU/physical success evaluation for all backbones.
