# G1 native/spatial comparison preparation

No dataset is read and no training is started by files in this directory.

The native comparison uses the repository's public Whole-Body Control path:
`UNITREE_G1_SONIC`, scalar 50 Hz `motion_token + hands` dataset rows, a 40-row
future horizon assembled by the GR00T loader, and GEAR-SONIC. It is exported
from the continuous expert rollout and is not aligned to sparse spatial VLA
request/response rows. Because the source demonstrations did not execute a
SONIC controller, each token target is encoded from the future measured motion
that the robot actually achieved; Spatial ``future_ref`` is not used as a
Native action label. Recorded hand commands remain direct hand-action labels.

The spatial comparison uses the already implemented G1 head in this branch:
five 79-D state frames, a 15×50 future reference, SO(3) rotation flow, and a
15-step time-aligned trigger classifier. It continues to use the existing G1 spatial
tracking policy. The two complete stacks are deliberately not cross-wired.

Run the offline preparation check after activating the shared asset paths:

```bash
source ../vla-foundation-models/config/activate.sh
python3 examples/G1Comparison/check_preparation.py
```

The eventual launch remains the normal GR00T entry point. For native use
`--embodiment-tag UNITREE_G1_SONIC`; for spatial use the existing
`examples/G1Spatial/finetune_g1_spatial_ref.sh` only after the canonical
dataset/exporter and split-specific statistics have been frozen.
