#!/usr/bin/env python3
"""Terminate one explicitly identified process tree without name matching."""

from __future__ import annotations

import argparse
import os
import signal
import time
from pathlib import Path


def process_table() -> dict[int, int]:
    table: dict[int, int] = {}
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            # /proc/PID/stat: pid (comm) state ppid ...; comm may contain spaces.
            tail = (entry / "stat").read_text().rsplit(")", 1)[1].split()
            table[int(entry.name)] = int(tail[1])
        except (FileNotFoundError, ProcessLookupError, PermissionError, ValueError, IndexError):
            continue
    return table


def descendants(root: int) -> dict[int, int]:
    table = process_table()
    depth = {root: 0}
    changed = True
    while changed:
        changed = False
        for pid, parent in table.items():
            if pid not in depth and parent in depth:
                depth[pid] = depth[parent] + 1
                changed = True
    return depth


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pid", type=int)
    parser.add_argument("--term-timeout", type=float, default=20.0)
    args = parser.parse_args()
    if args.pid <= 1:
        parser.error("refusing PID <= 1")
    tree = descendants(args.pid)
    if args.pid not in tree or not alive(args.pid):
        print(f"already stopped: {args.pid}")
        return 0
    ordered = sorted(tree, key=lambda pid: tree[pid], reverse=True)
    print(f"terminating root={args.pid} processes={len(ordered)}")
    for pid in ordered:
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    deadline = time.monotonic() + args.term_timeout
    while time.monotonic() < deadline:
        remaining = [pid for pid in ordered if alive(pid)]
        if not remaining:
            print("terminated_cleanly")
            return 0
        time.sleep(0.25)
    remaining = [pid for pid in ordered if alive(pid)]
    for pid in remaining:
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    print(f"killed_after_timeout={len(remaining)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
