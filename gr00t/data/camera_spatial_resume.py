"""Full-state resume validation and exact saved mixed parameter precision."""

import json
from pathlib import Path

from gr00t.data.state_action.g1_camera_spatial import CONTRACT


def validate_camera_resume(path, *, world_size, calibration_hash, normalizer_hash):
    path = Path(path)
    config = json.loads((path / "config.json").read_text())
    if config.get("g1_camera_spatial_contract") != CONTRACT.to_dict():
        raise ValueError("Resume checkpoint has a different camera/action contract")
    for name, expected in (
        ("g1_camera_spatial_calibration_sha256", calibration_hash),
        ("g1_camera_spatial_normalization_sha256", normalizer_hash),
    ):
        if config.get(name) != expected:
            raise ValueError("Resume changes saved calibration/input-output normalization")
    for name in ["optimizer.pt", "scheduler.pt", "trainer_state.json"]:
        if not (path / name).is_file() or (path / name).stat().st_size == 0:
            raise ValueError("Incomplete full-state resume checkpoint: " + name)
    rng = sorted(path.glob("rng_state_*.pth"))
    if world_size > 1 and len(rng) != world_size:
        raise ValueError("Full-state resume requires all saved rank RNG files and same world size")
    index = path / "model.safetensors.index.json"
    shards = (
        set(json.loads(index.read_text())["weight_map"].values())
        if index.exists()
        else {"model.safetensors"}
    )
    if not all((path / n).is_file() and (path / n).stat().st_size > 0 for n in shards):
        raise ValueError("Incomplete saved model weights")
    return json.loads((path / "trainer_state.json").read_text())


def restore_saved_backbone_precision(model, checkpoint):
    """Load FP32 trainable weights losslessly; restore frozen dtypes from headers.

    Blanket BF16 loading would round the trained FP32 head before bootstrap.
    Blanket backbone.bfloat16() would also round native FP32 norms/patch params.
    Neither is a valid full-state resume.
    """
    from safetensors import safe_open
    import torch

    checkpoint = Path(checkpoint)
    index = checkpoint / "model.safetensors.index.json"
    shards = (
        set(json.loads(index.read_text())["weight_map"].values())
        if index.exists()
        else {"model.safetensors"}
    )
    dtypes = {"BF16": torch.bfloat16, "F32": torch.float32, "F16": torch.float16}
    stored = {}
    for name in shards:
        with safe_open(str(checkpoint / name), framework="pt", device="cpu") as stream:
            for key in stream.keys():
                if key.startswith("backbone."):
                    stored[key] = dtypes[stream.get_slice(key).get_dtype()]
    count = 0
    for name, parameter in model.named_parameters():
        if name.startswith("backbone."):
            if name not in stored:
                raise ValueError("Saved backbone parameter is absent: " + name)
            parameter.data = parameter.data.to(dtype=stored[name])
            count += 1
    return count
