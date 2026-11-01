#!/usr/bin/env python3
import json
import sys
from pathlib import Path

import msgpack
import zmq

port, seed, output, scene_seed = sys.argv[1:]
seed = int(seed)
context = zmq.Context()
socket = context.socket(zmq.REQ)
socket.setsockopt(zmq.RCVTIMEO, 60000)
socket.setsockopt(zmq.SNDTIMEO, 60000)
socket.connect(f"tcp://127.0.0.1:{port}")
try:
    socket.send(
        msgpack.packb({"endpoint": "reset", "data": {"options": {"evaluation_seed": seed}}})
    )
    response = msgpack.unpackb(socket.recv(), raw=False)
    if response.get("evaluation_seed") != seed:
        raise RuntimeError(f"Policy RNG reset not acknowledged: {response}")
    Path(output).write_text(
        json.dumps(
            {
                "scene_seed": int(scene_seed),
                "policy_seed": seed,
                "sonic_seed": seed,
                "acknowledgement": response,
            },
            indent=2,
        )
        + "\n"
    )
finally:
    socket.close(linger=0)
    context.term()
