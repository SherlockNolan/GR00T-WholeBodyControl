# AGENTS.md — Isaac GR00T N1.7

## Project overview

Isaac GR00T N1.7 is an open vision-language-action (VLA) model for generalized humanoid robot skills.
The repo contains the model, training pipeline, evaluation harness, and deployment tooling.

- **Language:** Python 3.12 (dGPU, Thor, DGX Spark); Python 3.10 (Orin — see deployment dir)
- **Package manager:** [uv](https://docs.astral.sh/uv/)
- **Build system:** setuptools (see `pyproject.toml`)

## Quick-start commands

```bash
# Install (dev mode with all extras)
uv sync --all-extras

# Lint and format (uses ruff via pre-commit)
pre-commit run --all-files

# Run CPU tests
python -m pytest tests/ -m "not gpu" -v --timeout=300

# Run GPU tests
python -m pytest tests/ -m gpu -v --timeout=300

# Build package
uv build

# Validate lockfile
uv lock --locked
```

## Code style

- Formatter: `ruff format` (double quotes, spaces, line-length 100)
- Linter: `ruff check` with rules E, F, I (ignores E501)
- Config lives in `pyproject.toml` under `[tool.ruff]`
- Run `pre-commit run --all-files` before committing

## Directory layout

```
gr00t/              # Main package
  configs/          #   Training, data, and model configs
  data/             #   Data loading, embodiment tags, dataset processing
  eval/             #   Evaluation (run_gr00t_server.py)
  experiment/       #   Training pipeline (launch_finetune.py, trainer.py)
  model/            #   Model architecture (N1.7, base, modules)
  policy/           #   Policy inference (Gr00tPolicy, server/client)
examples/           # Per-embodiment example configs and READMEs
scripts/            # Deployment, conversion, and utility scripts
  deployment/       #   Platform install scripts (dgpu, orin, thor, spark)
tests/              # pytest suite (markers: gpu, not gpu)
getting_started/    # User-facing guides and notebooks
```

### Ravenna SpatialVLA

- `gr00t/` is the upstream package. `src/g1_reference_spatial/` is the installed SpatialVLA
  package and preserves its import name for ScaleGen and existing checkpoints.
- `experiments/ravenna-gr00t/configs/` owns the experiment defaults and RTC feedback
  profiles. The launcher applies TOML defaults, then environment overrides, then CLI
  overrides. `scripts/ravenna.sh` is the launch entry point. ScaleGen owns raw collection
  conversion. The `prepare` stage owns geometry validation and fitting normalization.
- Ravenna uses the root uv environment with the `ravenna` extra for SwanLab. Keep large
  datasets in the configured shared data directory and use an ignored `datasets` symlink
  when needed.
- A new Run lives at `outputs/ravenna-gr00t/<UTC timestamp>_seed42_<8 hex>/`. Keep the
  native `checkpoint-*` directories at the Run root, where saving and resume expect them.
  Store configuration and provenance in `config.yaml` and `metadata.json`, human-readable
  logs in `logs/`, and numeric records in `metrics/`. Use `docs/checkpoints.md` when
  designating a checkpoint for future reference and record its native path.
- Keep temporary checks under `scratch/` and their outputs under `outputs/_checks/`.
  Use `outputs/_analysis/` for analysis runs, and create `artifacts/` or `results/` for
  curated deliverables as needed. Preserve historical Run paths.
- `experiments/g1-bottle-to-box/` owns the stereo bottle-to-box evaluator and
  its runtime overlay. `experiments/g1-camera-spatial/`,
  `experiments/g1-workhorse/` and `experiments/g1-closed-loop-previous40/` keep their
  experiment-specific runners, tests and pinned resources. Existing real-deploy
  examples use profiles under `experiments/g1-realdeploy-*/`.
- `configs/algorithm/spatial_action_head.json` records the shared head contract and
  implementation locations. Retired H200 material is indexed in the
  [archive batch](archive/20261129T064933Z_workspace_legacy_58901286/README.md).
- Use `python -m g1_reference_spatial.serve` for shared reference-Spatial inference.
  See the [Ravenna experiment](experiments/ravenna-gr00t/README.md) for the local
  training workflow and checkpoint reuse.

## Key entry points

- **Fine-tune:** `bash examples/finetune.sh --base-model-path <path> --dataset-path <path> --embodiment-tag <tag> --output-dir <dir>`
- **Inference server:** `python gr00t/eval/run_gr00t_server.py --model-path <path> --embodiment-tag <tag>`
- **ONNX export:** `python scripts/deployment/export_onnx_n1d7.py`
- **TensorRT build:** `python scripts/deployment/build_trt_pipeline.py`
- **Benchmark:** `python scripts/deployment/benchmark_inference.py`

## Testing

- Test markers: `gpu` (requires GPU), default is CPU-safe
- Fixtures live in `tests/fixtures/` and `demo_data/`
- CI runs CPU and GPU tests in separate jobs with 300s timeout

## Deployment platforms

- **dGPU (H100, A100, RTX):** CUDA 12.8 — install via `scripts/deployment/dgpu/install_deps.sh`, container via top-level `docker/Dockerfile` (supports x86_64 and aarch64)
- **Jetson Orin:** CUDA 12.6 — install via `scripts/deployment/orin/install_deps.sh`, container via `scripts/deployment/orin/Dockerfile`
- **Jetson Thor:** CUDA 13.0 — install via `scripts/deployment/thor/install_deps.sh`, container via `scripts/deployment/thor/Dockerfile`
- **DGX Spark:** CUDA 13.0 — install via `scripts/deployment/spark/install_deps.sh`, container via `scripts/deployment/spark/Dockerfile`

Each Jetson/Spark platform ships an `activate_*.sh` helper (`scripts/activate_orin.sh`, `scripts/activate_spark.sh`, `scripts/activate_thor.sh`) that exports platform-specific library paths. For dGPU, the standard `source .venv/bin/activate` is sufficient.
