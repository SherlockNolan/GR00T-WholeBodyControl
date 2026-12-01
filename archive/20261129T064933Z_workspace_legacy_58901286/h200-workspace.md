# GR00T workspace entrypoints

These are versioned copies of existing training, cache and monitoring scripts.
Paths below this directory are relative to the parent workspace, alongside
`Isaac-GR00T-spatial-g1/`. Deploy the selected files to those relative paths.
Hostnames, data/model paths and GPU admission checks describe the H200 runs;
configure them for another host before execution.

The latest continuation entrypoints are the paired `scripts/resume_g1_room2000_`
and `scripts/queue_g1_room2000_` scripts. Despite the historical `previous18`
filename, their continuation profile requests 12% predicted previous feedback.
The earlier room200 launchers retain their original experiment configuration.

The seven-task fresh run uses the parameterized existing
`scripts/start_g1_room50_nested_demand12_4gpu_20261012.sh` and
`scripts/start_g1_room50_nested_cache_2gpu_20261012.sh`. Set `RUN_OVERRIDE`,
`DATA_OVERRIDE`, `TRAIN_TASKS='1 2 3 4 5 6 7'`, and
`EXPECTED_EPISODES=2000`; the historical filename does not set the dataset
size. The collection repository's incremental CPU export controller publishes
`datasets/READY` only after all seven tasks pass provenance/statistics and
official ABI validation.

Fresh training uses pretrained GR00T, the dense action head, 50k steps,
global batch 132 query pairs on GPUs 0–3, LR 2e-5 cosine to zero. Previous
feedback starts from the new run's own checkpoint-5000 and ramps to 12% by
10k. It must not use `--bootstrap-step-zero` to disguise old model predictions.
Producer GPU0 covers tasks 1/3/5/7, GPU1 covers 2/4/6; each follows the active
output, uses demand requests, and safely ramps tensor batch 64→128. The
injection guard checks independent 500-step windows after the ramp, and
completion also requires a healthy final feedback window. The parameterized
SwanLab wrapper is `start_g1_uniform5000_demand18_swanlab_bridge_20261008.sh`.

The producer loads its initial checkpoint from `SOURCE_RUN`, then watches the
current `RUN_OVERRIDE` output directory for new checkpoints. Only upcoming
requested query prefixes are generated. Refresh starts 1,000 optimizer steps
before the 6,500-step cache age limit. Two independent cache lanes publish
separate manifests. The injection guard checks sustained observed injection
against the configured target; see
`experiments/room_randomization_20261009/PREVIOUS_CACHE_RECOVERY.md`.

The reusable backbone code and generic launcher live in `gr00t/` and
`examples/G1Spatial/`. Checkpoints, backbone weights, training data, generated
feedback caches and SwanLab logs are external artifacts. This source snapshot
contains no such artifacts and does not start any training or cache process.
