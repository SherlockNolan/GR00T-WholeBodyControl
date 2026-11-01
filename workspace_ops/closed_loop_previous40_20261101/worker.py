"""Checkpoint-native policy worker with seeded reset and input audit artifacts."""

from __future__ import annotations

import argparse
import json
import os
import random
import socket
import time
from pathlib import Path

import numpy as np

from checkpoint import inspect
from protocol import action_response, decode, receive, send


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--port", type=int)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument(
        "--vlm-assets", type=Path, help="Relocated native VLM config/processor assets"
    )
    parser.add_argument("--inspect-output", type=Path)
    parser.add_argument("--audit-dir", type=Path)
    parser.add_argument("--ready-file", type=Path)
    args = parser.parse_args()
    if args.vlm_assets:
        os.environ.update(
            GROOT_BACKBONE_INIT_CONFIG_MODEL=str(args.vlm_assets),
            GROOT_BACKBONE_PROCESSOR_MODEL=str(args.vlm_assets),
        )
    backbone = json.loads(Path(__file__).with_name("backbone.json").read_text())["backbone"]
    metadata = inspect(args.checkpoint, backbone)
    if args.inspect_output:
        args.inspect_output.parent.mkdir(parents=True, exist_ok=True)
        args.inspect_output.write_text(json.dumps(metadata, indent=2) + "\n")
        return
    if args.port is None or args.audit_dir is None:
        parser.error("serving requires --port and --audit-dir")
    import torch

    from native_policy import Policy

    policy = Policy(metadata, args)
    args.audit_dir.mkdir(parents=True, exist_ok=True)
    request_index, seed = 0, None
    with socket.socket() as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("127.0.0.1", args.port))
        listener.listen(2)
        if args.ready_file:
            args.ready_file.write_text(
                json.dumps(dict(pid=os.getpid(), port=args.port, backbone=backbone)) + "\n"
            )
        while True:
            peer, _ = listener.accept()
            with peer:
                while True:
                    try:
                        request = receive(peer)
                    except ConnectionError:
                        break
                    try:
                        if request["endpoint"] == "reset":
                            seed = int(request["seed"])
                            random.seed(seed)
                            np.random.seed(seed)
                            torch.manual_seed(seed)
                            if torch.cuda.is_available():
                                torch.cuda.manual_seed_all(seed)
                            policy.reset(seed)
                            request_index = 0
                            send(peer, dict(evaluation_seed=seed, reset=True, backbone=backbone))
                            continue
                        if seed is None:
                            raise ValueError("reset/evaluation_seed required before inference")
                        sample = decode(request["observation"])
                        started = time.perf_counter()
                        action = policy.infer(request["observation"], sample)
                        action_response(action)
                        if request_index in (0, 5):
                            np.savez_compressed(
                                args.audit_dir / f"request_{request_index:04d}.npz",
                                images=np.stack(sample["images"]),
                                states=sample["states"],
                                previous=sample["previous"],
                                previous_mask=sample["previous_mask"],
                                available=sample["available"],
                                action=action,
                            )
                        with (args.audit_dir / "requests.jsonl").open("a") as log:
                            log.write(
                                json.dumps(
                                    dict(
                                        query=request_index,
                                        seed=seed,
                                        backbone=backbone,
                                        elapsed_s=time.perf_counter() - started,
                                        state_shape=list(sample["states"].shape),
                                        previous_available=sample["available"],
                                        physical_eyes=2,
                                        frames_each=3,
                                    )
                                )
                                + "\n"
                            )
                        request_index += 1
                        send(peer, action)
                    except Exception as exc:
                        send(peer, {"error": f"{type(exc).__name__}: {exc}"})


if __name__ == "__main__":
    main()
