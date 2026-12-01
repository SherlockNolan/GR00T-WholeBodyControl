"""Loopback ZMQ runtime adapter; native policy stays in its own interpreter."""

from __future__ import annotations

import argparse
import json
import os
import socket
from pathlib import Path

from protocol import action_response, decode, receive, send


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--port", type=int, required=True)
    p.add_argument("--worker-port", type=int, required=True)
    p.add_argument("--ready-file", type=Path)
    args = p.parse_args()
    import msgpack
    import msgpack_numpy as mnp
    import zmq

    with socket.create_connection(("127.0.0.1", args.worker_port), timeout=600) as worker:
        context = zmq.Context()
        peer = context.socket(zmq.REP)
        peer.bind(f"tcp://127.0.0.1:{args.port}")
        if args.ready_file:
            args.ready_file.write_text(json.dumps(dict(pid=os.getpid(), port=args.port)) + "\n")
        try:
            while True:
                request = msgpack.unpackb(peer.recv(), object_hook=mnp.decode, raw=False)
                try:
                    endpoint = request.get("endpoint")
                    if endpoint == "ping":
                        response = True
                    elif endpoint == "reset":
                        seed = int(request["data"]["options"]["evaluation_seed"])
                        send(worker, {"endpoint": "reset", "seed": seed})
                        response = receive(worker)
                        if response.get("evaluation_seed") != seed:
                            raise ValueError("native worker did not acknowledge seed reset")
                    elif endpoint == "get_action":
                        wire = request["data"]["observation"]
                        decode(wire)
                        send(worker, {"endpoint": "infer", "observation": wire})
                        response = receive(worker)
                        if isinstance(response, dict) and "error" in response:
                            raise RuntimeError(response["error"])
                        response = action_response(response)
                    else:
                        raise ValueError(f"unknown endpoint {endpoint}")
                except Exception as exc:
                    response = {"error": f"{type(exc).__name__}: {exc}"}
                peer.send(msgpack.packb(response, default=mnp.encode, use_bin_type=True))
        finally:
            peer.close(linger=0)
            context.term()


if __name__ == "__main__":
    main()
