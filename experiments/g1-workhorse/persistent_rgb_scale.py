"""Keep the native FFmpeg crop/Lanczos filter, with one persistent pipe per eye."""

import atexit
import os
import selectors
import subprocess
import threading
import time

import numpy as np


class ScalePipe:
    def __init__(self, profile):
        self.profile = profile
        self.lock = threading.Lock()
        x, y, w, h = profile["crop_xywh"]
        oh, ow, _ = profile["output_shape"]
        filt = f"crop={w}:{h}:{x}:{y},scale={ow}:{oh}:flags=lanczos"
        command = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-threads",
            "1",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            "1280x720",
            "-analyzeduration",
            "0",
            "-probesize",
            "32",
            "-i",
            "pipe:0",
            "-vf",
            filt,
            "-filter_threads",
            "1",
            "-threads",
            "1",
            "-flush_packets",
            "1",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ]
        self.process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        )
        os.set_blocking(self.process.stdin.fileno(), False)
        os.set_blocking(self.process.stdout.fileno(), False)

    def frame(self, image):
        with self.lock:
            p = self.process
            if p.poll() is not None:
                raise RuntimeError("Persistent native camera scaler exited")
            raw = memoryview(np.ascontiguousarray(image)).cast("B")
            sent = 0
            result = bytearray()
            oh, ow, c = self.profile["output_shape"]
            size = oh * ow * c
            deadline = time.monotonic() + 15
            with selectors.DefaultSelector() as events:
                events.register(p.stdin, selectors.EVENT_WRITE)
                events.register(p.stdout, selectors.EVENT_READ)
                while len(result) < size:
                    if time.monotonic() > deadline:
                        raise TimeoutError("Persistent native camera scaler timed out")
                    for key, mask in events.select(timeout=max(0.001, deadline - time.monotonic())):
                        if key.fileobj is p.stdin:
                            count = os.write(p.stdin.fileno(), raw[sent : sent + 65536])
                            sent += count
                            if sent == len(raw):
                                events.unregister(p.stdin)
                        else:
                            b = os.read(p.stdout.fileno(), size - len(result))
                            if not b:
                                raise RuntimeError(
                                    "Native camera scaler ended before a complete frame"
                                )
                            result.extend(b)
            assert sent == len(raw)
            return np.frombuffer(result, dtype=np.uint8).reshape(oh, ow, c).copy()

    def close(self):
        p = self.process
        if p.poll() is None:
            try:
                p.stdin.close()
                p.wait(timeout=2)
            except Exception:
                p.kill()
                p.wait()
        p.stdout.close()
        p.stderr.close()


_pipes = {}
_lock = threading.Lock()


def preprocess_rgb(frame, profile):
    frame = np.asarray(frame)
    if frame.dtype != np.uint8 or list(frame.shape) != profile["source_shape"]:
        raise ValueError("Native RGB input shape/dtype mismatch")
    key = (tuple(profile["crop_xywh"]), tuple(profile["output_shape"]))
    with _lock:
        if key not in _pipes:
            _pipes[key] = ScalePipe(profile)
        pipe = _pipes[key]
    return pipe.frame(frame)


def close():
    for p in _pipes.values():
        p.close()
    _pipes.clear()


atexit.register(close)
