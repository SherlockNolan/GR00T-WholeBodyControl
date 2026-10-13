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
