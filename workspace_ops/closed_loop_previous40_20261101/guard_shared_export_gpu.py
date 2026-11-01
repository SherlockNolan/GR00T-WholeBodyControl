#!/usr/bin/env python3
"""Yield a borrowed rendering GPU as soon as another program uses it."""

from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from pathlib import Path

from stop_exact_process_tree import descendants


def host_load():
    """Reuse queue_seven_task_collection_20261013.healthy's host measurements."""
    result = subprocess.run(
        ["vmstat", "1", "2"], capture_output=True, text=True, check=True, timeout=6
    )
    row = result.stdout.strip().splitlines()[-1].split()
    assert len(row) >= 17
    d_state = 0
    for path in Path("/proc").glob("[0-9]*/stat"):
        try:
            d_state += path.read_text().rsplit(")", 1)[1].split()[0] == "D"
        except (OSError, IndexError):
            pass
    memory = next(
        int(line.split()[1])
        for line in Path("/proc/meminfo").read_text().splitlines()
        if line.startswith("MemAvailable:")
    )
    return dict(
        cpu_percent=100 - int(row[14]),
        runnable=int(row[0]),
        blocked=int(row[1]),
        d_state=d_state,
        load1=os.getloadavg()[0],
        logical_cpus=os.cpu_count() or 1,
        available_gib=memory / 1024**2,
        iowait_percent=int(row[15]),
        io_read_kib_s=int(row[8]),
        io_write_kib_s=int(row[9]),
    )


def overloaded(sample, *, disable_cpu_load=False):
    cpu_load_high = (
        sample["cpu_percent"] >= 70
        or sample["runnable"] >= sample["logical_cpus"]
        or sample["load1"] >= sample["logical_cpus"]
    )
    return (
        (cpu_load_high and not disable_cpu_load)
        or sample["blocked"] >= 8
        or sample["d_state"] >= 8
        or sample["available_gib"] < 64
    )


def runnable_grace_allowed(sample, *, age_s: float, grace_s: float) -> bool:
    """Owner-authorized six-card tolerance for isolated runnable spikes only.

    No relaxation of CPU, sustained load, blocked/D-state, or memory limits.
    Defaults remain strict for every other caller/host.
    """
    return (
        0 <= age_s < grace_s
        and sample["runnable"] >= sample["logical_cpus"]
        and sample["cpu_percent"] < 60
        and sample["load1"] < sample["logical_cpus"]
        and sample["blocked"] < 8
        and sample["d_state"] < 8
        and sample["available_gib"] >= 64
    )


def startup_cpu_grace_allowed(sample, *, age_s, grace_s, ready):
    # Explicit2026-10-20 owner override: startup CPU/queue overload only.
    # Memory and blocked/D-state protection remain active; never steady-state.
    return (
        not ready
        and 0 <= age_s < grace_s
        and sample["blocked"] < 8
        and sample["d_state"] < 8
        and sample["available_gib"] >= 64
    )


def shared_host_queue_allowed(sample):
    # Owner accepts this already-threaded shared host. Keep CPU/RAM/I/O gates;
    # do not confuse other workloads' large runnable count with CPU saturation.
    return (
        sample["cpu_percent"] < 60
        and sample["blocked"] < 8
        and sample["d_state"] < 8
        and sample["available_gib"] >= 64
    )


def gpu_pids(gpu: int, allow_desktop_graphics: bool = False) -> set[int]:
    result = subprocess.run(
        ["nvidia-smi", "-i", str(gpu), "-q", "-x"],
        capture_output=True,
        text=True,
        check=True,
        timeout=8,
    )
    root = ET.fromstring(result.stdout)
    if len(root.findall("gpu")) != 1:
        raise ValueError("GPU process query did not return exactly one device")
    # XML includes both graphics and compute contexts; compute-only queries miss EGL.
    desktop = {
        "Xorg",
        "gnome-shell",
        "nautilus",
        "xdg-desktop-portal-gnome",
        "firefox",
        "snap-store",
        "gnome-text-editor",
        "ChatGPT",
    }
    return {
        int(row.findtext("pid", "0"))
        for row in root.findall("gpu/processes/process_info")
        if not (
            allow_desktop_graphics
            and row.findtext("type") == "G"
            and Path(row.findtext("process_name", "").split(" ", 1)[0]).name in desktop
        )
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--interval", type=float, default=10)
    parser.add_argument("--status", type=Path, required=True)
    parser.add_argument(
        "--allow-desktop-graphics",
        action="store_true",
        help="Local desktop only: ignore known display apps, never C/C+G jobs",
    )
    parser.add_argument(
        "--host-load-guard",
        action="store_true",
        help="Opt-in shared H200 CPU/queue/memory hard-limit protection",
    )
    parser.add_argument(
        "--startup-only-gpu-check",
        action="store_true",
        help="Owner override: check GPU ownership only before launching; keep host-load protection",
    )
    parser.add_argument(
        "--transient-runnable-grace-s",
        type=float,
        default=0,
        help="Six-card owner override: tolerate a short runnable-only spike while CPU<60 percent",
    )
    parser.add_argument(
        "--startup-cpu-grace-s",
        type=float,
        default=0,
        help="Explicit owner override: allow startup CPU overload until ready-log marker or timeout",
    )
    parser.add_argument("--startup-ready-log", type=Path)
    parser.add_argument(
        "--allow-shared-gpu",
        action="store_true",
        help="Explicit owner authorization to coexist with initial GPU processes",
    )
    parser.add_argument(
        "--allow-shared-host-thread-queues",
        action="store_true",
        help="Owner accepts existing large host queues while CPU<60 percent and RAM/I/O healthy",
    )
    parser.add_argument(
        "--allow-baseline-gpu-pids",
        default="",
        help="Explicit owner-approved co-tenants, pinned by PID and process start time",
    )
    parser.add_argument("command", nargs=argparse.REMAINDER)
    parser.add_argument(
        "--disable-cpu-load-guard",
        action="store_true",
        help="Explicit six-card owner override: keep monitoring but do not stop for CPU/load/runnable",
    )
    args = parser.parse_args()
    if args.disable_cpu_load_guard and (
        socket.gethostname() != "nb-8fvwwk5cke-0"
        or os.environ.get("TRAIN_DISABLE_CPU_LOAD_GUARD") != "1"
    ):
        parser.error(
            "CPU/load override requires six-card host and explicit training profile opt-in"
        )
    host = socket.gethostname()
    two_card_authorized = (
        host == "nb-0vbevnvfe4-0"
        and args.gpu in (0, 1)
        and os.environ.get("TRAIN_EXPECTED_HOST") == host
        and os.environ.get("TRAIN_GPUS") == "0,1"
        and os.environ.get("TRAIN_ALLOW_SHARED_GPU") == "1"
    )
    if args.allow_shared_gpu and (
        not args.startup_only_gpu_check or not (host == "nb-8fvwwk5cke-0" or two_card_authorized)
    ):
        parser.error(
            "Shared GPU override requires startup-only mode and explicitly authorized host/cards"
        )
    if args.allow_shared_host_thread_queues and not args.allow_shared_gpu:
        parser.error("Shared host queue exception requires explicit GPU-sharing authorization")
    if not 0 <= args.startup_cpu_grace_s <= 300:
        parser.error("Startup CPU grace must be between0and300seconds")
    if args.startup_cpu_grace_s and (
        socket.gethostname() != "nb-8fvwwk5cke-0" or args.startup_ready_log is None
    ):
        parser.error("Startup CPU override requires six-card host and an explicit learner log")
    if not 0 <= args.transient_runnable_grace_s <= 60:
        parser.error("Runnable grace must be between0and60seconds")
    if args.transient_runnable_grace_s and socket.gethostname() != "nb-8fvwwk5cke-0":
        parser.error("Owner authorized runnable grace on the six-card host only")
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command or not 1 <= args.interval <= 30:
        parser.error("An export command and a 1–30 second interval are required")
    args.status.parent.mkdir(parents=True, exist_ok=True)

    def record(status: str, **details) -> None:
        from storage_status import write_monitor_status

        # A telemetry write error is not authority to stop an admitted learner.
        write_monitor_status(
            args.status,
            dict(
                status=status,
                gpu=args.gpu,
                checked_at=datetime.now(timezone.utc).isoformat(),
                gpu_ownership_mode="startup_only" if args.startup_only_gpu_check else "continuous",
                cpu_load_guard_disabled=args.disable_cpu_load_guard,
                **details,
            ),
        )

    baseline = {}
    if args.allow_baseline_gpu_pids:
        if (
            host != "nb-8fvwwk5cke-0"
            or args.gpu != 4
            or args.allow_baseline_gpu_pids != os.environ.get("CACHE_ALLOWED_BASELINE_PIDS")
        ):
            parser.error("Baseline sharing requires the explicitly authorized GPU4 cache profile")
        for pid in map(int, args.allow_baseline_gpu_pids.split(",")):
            path = Path(f"/proc/{pid}/stat")
            if path.exists():
                baseline[pid] = path.read_text().rsplit(")", 1)[1].split()[19]

    def approved_baseline():
        result = set()
        for pid, identity in baseline.items():
            try:
                if Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19] == identity:
                    result.add(pid)
            except OSError:
                pass
        return result

    child = None

    def stop() -> None:
        if child is not None and child.poll() is None:
            subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).with_name("stop_exact_process_tree.py")),
                    str(child.pid),
                    "--term-timeout",
                    "5",
                ],
                check=True,
                timeout=40,
            )
            child.wait(timeout=10)

    def interrupted(signum, _frame) -> None:
        stop()
        record("interrupted", signal=signum)
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGINT, interrupted)
    try:
        foreign = gpu_pids(args.gpu, args.allow_desktop_graphics) - approved_baseline()
        if foreign and not args.allow_shared_gpu:
            record("yielded_before_start", foreign_pids=sorted(foreign))
            return 75
        child = subprocess.Popen(command, start_new_session=True)
        runnable_spike_started = None
        child_started = time.monotonic()
        startup_ready = False
        while child.poll() is None:
            load = host_load() if args.host_load_guard else None
            if load is not None:
                if load["runnable"] >= load["logical_cpus"]:
                    if runnable_spike_started is None:
                        runnable_spike_started = time.monotonic()
                else:
                    runnable_spike_started = None
                spike_age = (
                    0
                    if runnable_spike_started is None
                    else time.monotonic() - runnable_spike_started
                )
                grace = runnable_grace_allowed(
                    load, age_s=spike_age, grace_s=args.transient_runnable_grace_s
                )
                if args.startup_ready_log and not startup_ready:
                    try:
                        with args.startup_ready_log.open("rb") as handle:
                            handle.seek(max(0, args.startup_ready_log.stat().st_size - 65536))
                            startup_ready = (
                                b"ACTION_HEAD_ONLY_GRAD finite; backbone_frozen_no_grad"
                                in handle.read()
                            )
                    except FileNotFoundError:
                        pass
                startup_grace = startup_cpu_grace_allowed(
                    load,
                    age_s=time.monotonic() - child_started,
                    grace_s=args.startup_cpu_grace_s,
                    ready=startup_ready,
                )
                shared_queue = args.allow_shared_host_thread_queues and shared_host_queue_allowed(
                    load
                )
                load.update(runnable_grace_active=grace, runnable_spike_age_s=spike_age)
                load.update(
                    startup_cpu_grace_active=startup_grace, learner_gradient_ready=startup_ready
                )
                load.update(owner_shared_host_queue_exception=shared_queue)
                with args.status.with_suffix(".health.jsonl").open("a") as log:
                    log.write(json.dumps(dict(time=time.time(), **load)) + "\n")
                if overloaded(load, disable_cpu_load=args.disable_cpu_load_guard) and not (
                    grace or startup_grace or shared_queue
                ):
                    stop()
                    record("yielded_host_overload", host_load=load)
                    return 75
            if not args.startup_only_gpu_check:
                owned = set(descendants(child.pid))
                foreign = (
                    gpu_pids(args.gpu, args.allow_desktop_graphics) - owned - approved_baseline()
                )
                # A child may be spawned during nvidia-smi; refresh ancestry once.
                if foreign:
                    foreign -= set(descendants(child.pid))
                if foreign:
                    stop()
                    record("yielded_to_other_program", foreign_pids=sorted(foreign))
                    return 75
            record(
                "monitoring", export_pid=child.pid, interval_seconds=args.interval, host_load=load
            )
            try:
                child.wait(timeout=args.interval)
            except subprocess.TimeoutExpired:
                pass
        record(
            "complete" if child.returncode == 0 else "export_failed", returncode=child.returncode
        )
        return child.returncode
    except Exception as exc:
        stop()
        record("yielded_telemetry_error", error=f"{type(exc).__name__}: {exc}")
        return 75


if __name__ == "__main__":
    raise SystemExit(main())
