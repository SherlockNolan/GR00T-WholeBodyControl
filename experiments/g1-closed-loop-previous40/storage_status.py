"""Monitoring writes must never terminate an admitted learner.

Keep the last valid NAS status using fsync+replace. A node-local journal remains
available if NAS fails. This handles telemetry only, never hides model-save errors.
"""

import hashlib
import json
import os
import tempfile
import time
from pathlib import Path


def atomic_write(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix=path.name + ".", suffix=".pending", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temp, path)
    finally:
        try:
            os.unlink(temp)
        except FileNotFoundError:
            pass


def write_monitor_status(path, value):
    path = Path(path)
    payload = (
        (value.rstrip("\n") + "\n")
        if isinstance(value, str)
        else json.dumps(value, indent=2) + "\n"
    )
    local = Path("/tmp/g1_training_status") / hashlib.sha256(str(path).encode()).hexdigest()[:24]
    errors = []
    for target in [local / "latest.json", path]:
        try:
            atomic_write(target, payload)
        except OSError as error:
            errors.append(dict(path=str(target), errno=error.errno, error=str(error)))
    if errors:
        try:
            atomic_write(
                local / "storage_error.json",
                json.dumps(
                    dict(
                        time=time.time(),
                        status_path=str(path),
                        errors=errors,
                        learner_stop_requested=False,
                    ),
                    indent=2,
                )
                + "\n",
            )
        except OSError:
            pass
    return errors


if __name__ == "__main__":
    import sys

    write_monitor_status(sys.argv[1], sys.argv[2])
