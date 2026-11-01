"""Validate native artifact identity and the actual tracker before simulation."""

import argparse
import sys
from pathlib import Path

from checkpoint import digest, read


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runtime-manifest", type=Path, required=True)
    p.add_argument("--vla-checkpoint", type=Path, required=True)
    p.add_argument("--lowlevel-onnx", type=Path, required=True)
    p.add_argument("--gripper-template-version", required=True)
    a = p.parse_args()
    import os

    sys.path.insert(0, os.environ["G1_EVAL_RUNTIME_REPO"])
    import onnxruntime as ort
    from humanoidverse.utils.g1_spatial_vla_receding_v2_contract import (
        sha256_artifact,
        validate_lowlevel_onnx_session,
        validate_runtime_manifest,
    )

    m = read(a.runtime_manifest)
    validate_runtime_manifest(m)
    if sha256_artifact(a.vla_checkpoint) != m["vla_checkpoint_sha256"]:
        raise ValueError("Native checkpoint artifact hash changed")
    if sha256_artifact(a.lowlevel_onnx) != m["lowlevel_onnx_sha256"]:
        raise ValueError("Tracker hash changed")
    if a.gripper_template_version != m["gripper_template_version"]:
        raise ValueError("Gripper template version changed")
    for path, sha in m["native_policy"]["bindings"].items():
        if digest(path) != sha:
            raise ValueError("Native config/normalization/weight changed: " + path)
    validate_lowlevel_onnx_session(
        ort.InferenceSession(str(a.lowlevel_onnx), providers=["CPUExecutionProvider"])
    )


if __name__ == "__main__":
    main()
