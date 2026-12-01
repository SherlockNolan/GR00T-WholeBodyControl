"""Inspect native saved configuration, refusing historical or mixed ABIs."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def require(values, expected, context):
    for key, value in expected.items():
        if values.get(key) != value:
            raise ValueError(f"{context}.{key}: {values.get(key)!r} != {value!r}")


def inspect(checkpoint, backbone):
    root = Path(checkpoint).resolve()
    if backbone == "gr00t":
        config = read(root / "config.json")
        proc = root / "processor_config.json"
        if not proc.exists():
            proc = root / "processor/processor_config.json"
        processor = read(proc)["processor_kwargs"]
        require(
            config,
            dict(
                action_horizon=60,
                max_action_dim=62,
                state_history_length=3,
                g1_spatial_condition_dim=85,
                g1_spatial_query_anchor_source="reference_pelvis",
                g1_spatial_state_measured_sixpoint_pose=True,
                g1_spatial_state_body_joint_angles=True,
                g1_spatial_absolute_previous40=True,
                g1_spatial_previous_chunk_horizon=40,
                g1_spatial_previous_chunk_conditioning=True,
                g1_spatial_rtc_enabled=False,
                g1_spatial_rtc_action_prior=False,
                g1_spatial_rtc_soft_overlap=False,
                g1_spatial_self_forcing_anchor=True,
                g1_spatial_residual_previous40=False,
                num_inference_timesteps=4,
                g1_spatial_rotation_flow_reference="identity",
            ),
            "GR00T",
        )
        mods = processor["modality_configs"]["new_embodiment"]
        require(
            mods["video"],
            dict(modality_keys=["ego_left", "ego_right"], delta_indices=[-2, -1, 0]),
            "video",
        )
        require(
            mods["state"],
            dict(
                modality_keys=[
                    "wrist_pos",
                    "hand_joint_pos",
                    "measured_key_pos",
                    "measured_key_rot",
                    "body_joint_pos",
                ],
                delta_indices=[-2, -1, 0],
            ),
            "state",
        )
        require(
            processor,
            dict(
                g1_spatial_video_source_crop_profile="stereo_outer_square_v1",
                shortest_image_edge=320,
                crop_fraction=1.0,
            ),
            "processor",
        )
        weights = list(root.glob("*.safetensors"))
        if not weights:
            raise FileNotFoundError("GR00T checkpoint has no safetensors")
        index = root / "model.safetensors.index.json"
        if index.exists():
            for shard in set(read(index)["weight_map"].values()):
                if not (root / shard).is_file():
                    raise FileNotFoundError("Incomplete GR00T shard: " + shard)
        bindings = list(
            dict.fromkeys(
                [
                    root / "config.json",
                    proc,
                    *weights,
                    *root.glob("*.json"),
                    *(root / "processor").glob("*.json"),
                ]
            )
        )
        if index.exists():
            bindings.append(index)
        # Preserve the proven whole-directory GR00T artifact identity.
        artifact = root
        run_dir = root.parent
        field = None
    else:
        if backbone == "psi0":
            if root.parent.name != "checkpoints" or not re.fullmatch(r"ckpt_\d+", root.name):
                raise ValueError("Psi0 expects RUN/checkpoints/ckpt_STEP")
            run_dir = root.parent.parent
            run_config = read(run_dir / "run_config.json")
            config, field = run_config["model"], run_config["data"]["transform"]["field"]
            repack = run_config["data"]["transform"]["repack"]
            require(
                repack,
                dict(
                    stereo_image_keys=[
                        "observation.images.ego_left",
                        "observation.images.ego_right",
                    ],
                    state_dim=85,
                    state_history=3,
                ),
                "Psi0.repack",
            )
            transform = run_config["data"]["transform"]["model"]
            for key in ("resize", "center_crop"):
                require(transform[key], dict(size=[320, 320]), "Psi0." + key)
            artifact = root / "model.safetensors"
            bindings = [artifact, run_dir / "run_config.json", run_dir / "argv.txt"]
        elif backbone == "pi05":
            import torch

            state = torch.load(root / "training.pt", map_location="cpu", weights_only=False)
            if not re.fullmatch(r"checkpoint-\d+", root.name) or state["step"] != int(
                root.name.split("-")[-1]
            ):
                raise ValueError("Pi0.5 checkpoint step/name mismatch")
            config = state["baseline"]["model"]
            field = state["baseline"]["data"]["transform"]["field"]
            native = state["native_config"]
            require(
                native,
                dict(
                    g1_spatial_state_dim=85,
                    g1_spatial_state_history=3,
                    g1_spatial_previous40_condition_recipe=True,
                    g1_spatial_self_forcing_anchor=True,
                    g1_spatial_rotation_flow_reference="identity",
                    g1_spatial_stereo=True,
                    g1_spatial_rtc_enabled=False,
                    g1_spatial_rtc_action_prior=False,
                    action_dim=62,
                    action_horizon=60,
                ),
                "Pi0.5.native",
            )
            artifact, bindings, run_dir = root / "training.pt", [root / "training.pt"], root.parent
            del state
        else:
            raise ValueError("unsupported backbone")
        require(
            config,
            dict(
                g1_spatial_state_dim=85,
                g1_spatial_state_history=3,
                g1_spatial_absolute_previous40=True,
                g1_spatial_previous_chunk_conditioning=True,
                g1_spatial_previous40_condition_recipe=True,
                g1_spatial_self_forcing_anchor=True,
                g1_spatial_rtc_enabled=False,
                g1_spatial_rtc_action_prior=False,
                g1_spatial_residual_previous40=False,
                g1_spatial_rotation_flow_reference="identity",
                action_dim=62,
                action_chunk_size=60,
            ),
            backbone,
        )
        require(field, dict(state_dim=85, state_history=3, uses_spatial_v2_mean_std=True), "field")
        if (
            len(field["state_mean"]) != 85
            or len(field["state_std"]) != 85
            or len(field["action_mean"]) != 62
            or len(field["action_std"]) != 62
        ):
            raise ValueError("normalization dimensions differ from state85/action62")
    return dict(
        backbone=backbone,
        checkpoint=str(root),
        artifact=str(artifact),
        run_dir=str(run_dir),
        config=config,
        field=field,
        bindings={str(p): digest(p) for p in bindings},
        profile="realdeploy-state85-h3-previous40-v1",
        rotation_flow_source="identity",
        image_order=["left_t-2", "left_t-1", "left_t0", "right_t-2", "right_t-1", "right_t0"],
    )
