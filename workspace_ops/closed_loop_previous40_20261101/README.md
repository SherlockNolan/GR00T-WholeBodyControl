# Current Spatial closed-loop evaluation

Each training repository ships this same scene/controller/scorer protocol and
its own `native_policy.py`. `backbone.json` fixes the repository's backbone;
there is no automatic fallback to another loader or to a historical model.

The current profile is **state85 × 3, physical stereo320 × 3 frames/eye,
absolute60 × 62, previous40 condition tokens, reference-pelvis anchors,
identity SO3 source, four native denoising steps, RTC/prior/clamping off**.
Historical 79×5 mono, state27 RTC, measured-SO3 and residual checkpoints are
rejected. Use their original evaluated code rather than relabeling them.

## Native adapters

- GR00T: `Gr00tPolicy`, strict saved processor and native DiT. Whole-checkpoint
  artifact identity and normalization remain native.
- Psi0: native `Psi0Model.from_pretrained`, saved `LaunchConfig`/FieldTransform,
  six-layer decoder and `predict_action`. No inference-time resize, crop, state
  noise, previous noise or dropout. The checkpoint is
  `RUN/checkpoints/ckpt_STEP`, with `RUN/run_config.json` and `RUN/argv.txt`.
- Pi0.5: saved `training.pt` baseline/native_config/model, native PiVelocity
  wrapper/Gemma expert, exact parity Transform with `augment=False` and native
  internal224 preprocessing. `sample_previous40.py` is shared with the rolling
  producer. Its checkpoint is `OUTPUT/checkpoint-STEP`; native foundation
  weights and SentencePiece tokenizer must also be supplied.

The simulator already supplies state history and previous in the current query
reference frame. The bridge must not reanchor them again. Previous old[20:60]
becomes current[0:40], in FP32 physical units before native normalization.
The simulator's committed reference at the **current query tick**, not the last
tick of an old chunk, owns the anchor; first query bootstraps measured pelvis.
Availability/masks are checked, reset clears the case RNG, and each case starts
a fresh native worker. Runtime and native-policy environments may use different
Python/NumPy versions: their loopback worker uses byte-array serialization.

## Runtime prerequisites

Use the existing installed **vla-humanoid** runtime with its MuJoCo/ONNX/robot
assets and SONIC stack, and that runtime's clot interpreter. Install this
training repository and its native dependencies in a separate policy environment.
The runtime interpreter needs numpy, scipy, mujoco, onnxruntime, msgpack,
msgpack-numpy, pyzmq and ffmpeg; the policy interpreter needs its training model
dependencies plus numpy/Pillow. No weights, scenes, meshes, drivers or Python
environments are distributed in this code publication.

`prepare_runtime.py` creates a **new private merged runtime tree** under the
evaluation output: four audited source files override the installed runtime,
remaining files/assets are linked read-only in use. The original runtime is
never patched. Overlay hashes are checked; the private physical scorer is the
exact source from completed real3 eval15, with the authored containment/release/
drawer-closure checks and its existing no-minimum-drawer-opening correction.
Tasks1–6 are supported; task7 is rejected because it has a separate acceptance
contract. Do not treat a saved success from a different task or tracker as proof.

## Freeze the shared suite

Create a description following `suite.example.json`, replacing paths with
absolute paths on the evaluation host. Each case explicitly supplies its task,
scene, policy/SONIC seed and prepared scene manifest. Use the same resulting
frozen JSON for all backbones. Camera calibration examples in `cameras/` are the
proven outer-stereo320 profiles; check applicability to the dataset. Scoring
profiles are explicit: the supplied majority profile applies only to the
corresponding Coke/green-box cohort, never blindly to drawer/trash tasks.

```bash
EVAL=workspace_ops/closed_loop_previous40_20261101
"$SIM_PYTHON" "$EVAL/suite.py" \
  --input /absolute/suite-description.json --output /absolute/frozen-suite.json
```

Freezing records hashes of each camera, tracker/ABI, prepared scene, scene
metadata, task plan and initial motion. It does not create scenes or silently
change robot starts. To vary only initial robot pose between seeds, first supply
the corresponding prepared manifests/bootstrap motions with unchanged object
layout; a different RNG seed alone does not promise a different initial pose.
Scene construction and collection-success verification remain the existing
collector's responsibility. Declare training-scene versus unseen scope explicitly.

## Preflight and run

```bash
"$SIM_PYTHON" "$EVAL/run_eval.py" \
  --checkpoint "$MODEL_CKPT" --suite /absolute/frozen-suite.json \
  --runtime-repo "$ROBOT_REPO" --workspace "$VLA_WORKSPACE" \
  --policy-python "$POLICY_PYTHON" --output /absolute/new-eval-output \
  --gpu 0 --sim-gpu 1
```

Default is **CPU preflight only**: inspect actual saved model/normalization,
validate every scene/camera/tracker ABI and write the resolved commands and
identities. Add `--run` to execute sequential cases. Add `--resume` to rescore
and retain exact complete cases; interrupted incomplete case directories are
preserved and require an explicit new output or repair, never silently deleted.
Add `--render` for native replay third-person visualization with VLA targets.

For Pi0.5 also pass `--weights /absolute/pi05_base_pytorch --tokenizer
/absolute/paligemma_tokenizer.model`. GR00T/Psi0 can pass `--vlm-assets
/absolute/native-config-and-processor` after relocation; this is an explicit
recorded asset-path override, not an architecture or normalization override.
Offline native config/tokenizer assets must match the original foundation.

Policy and simulator GPU IDs are explicit; occupied cards are refused. Reused
guards monitor only this evaluation's process tree and yield if a foreign GPU
job appears or host safety limits are crossed. They never stop foreign jobs.
One case at a time and a 50Hz current-inclusive tracker preserve the established
evaluation topology. This does not start/resume training or a cache producer.

Each case saves native input arrays (first/sixth queries), inference timing,
seed acknowledgement, checkpoint/config bindings, actual replay, control-chain
logs and physical `score.json`. Top-level `summary.json` is complete only when
every requested case is present; runtime-invalid cases stop further admission.
An output lock and identity checks refuse concurrent coordinators or checkpoint/
suite changes under an old output. MuJoCo and Isaac shading remain different.

CPU regression tests and their scope are recorded in `VALIDATION.json`. They
are not a new pretrained-model GPU rollout success-rate measurement.

## GR00T parity recheck

`GR00T_PARITY_RECHECK.json` records that the controller, contract and camera
source are byte-identical to the runnable GR00T baseline; all60 simulator
environment assignments match, and scoring function ASTs match after import
alias sorting. The runtime shell is unchanged. Reset uses the original GR00T
`seed_everything`, including CUDA/cuDNN deterministic settings. The service
transport/checkpoint inspectors and audit files are the adapted portions.
This source/CPU check is not a new full GPU physical rollout comparison.

The original low-level `config.yaml` is required beside the ONNX (or one
directory above it). It defines native actuator gains and the simulation
contract; ONNX+ABI alone are insufficient. Suite freezing binds its hash, and
CPU preflight runs the exact physical launcher's full low-level validator
before a policy GPU is allocated. Do not invent a substitute config.
