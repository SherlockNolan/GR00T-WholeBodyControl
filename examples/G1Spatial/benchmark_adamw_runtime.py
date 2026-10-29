"""Bounded optimizer-only A/B on real head shapes; does not load a VLA model."""

import argparse
import copy
import io
import json
import math
from pathlib import Path
import statistics
import time

from gr00t.experiment.optimizer_runtime import restore_fused_adamw_runtime
from safetensors import safe_open
import torch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--max-numel", type=int, default=16_000_000)
    parser.add_argument("--repeats", type=int, default=15)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(313)
    files = sorted(args.model.glob("*.safetensors"))
    catalog = []
    for path in files:
        with safe_open(path, framework="pt", device="cpu") as handle:
            for name in handle.keys():
                if name.startswith("action_head."):
                    shape = tuple(handle.get_slice(name).get_shape())
                    catalog.append((name, shape, math.prod(shape)))
    selected, count = [], 0
    # Include small and large tensors, preserving complete real tensor shapes.
    for item in sorted(catalog, key=lambda row: row[2]):
        if count + item[2] <= args.max_numel:
            selected.append(item)
            count += item[2]
    assert count > 0 and len(selected) > 2
    first = [
        torch.nn.Parameter(torch.randn(shape, device="cuda") * 0.02) for _, shape, _ in selected
    ]
    second = [torch.nn.Parameter(parameter.detach().clone()) for parameter in first]
    for a, b in zip(first, second):
        gradient = torch.randn_like(a) * 0.01
        a.grad = gradient
        b.grad = gradient
    kwargs = dict(lr=2e-5, betas=(0.9, 0.999), eps=1e-8, weight_decay=7e-5)
    standard = torch.optim.AdamW(first, **kwargs)
    fused = torch.optim.AdamW(second, fused=True, **kwargs)
    for _ in range(5):
        standard.step()
        fused.step()
    torch.cuda.synchronize()
    difference = max((a - b).abs().max().item() for a, b in zip(first, second))
    for a, b in zip(first, second):
        torch.testing.assert_close(a, b, rtol=2e-6, atol=5e-7)
        for key in ("exp_avg", "exp_avg_sq"):
            torch.testing.assert_close(
                standard.state[a][key], fused.state[b][key], rtol=2e-6, atol=1e-9
            )
    # Simulate loading an ordinary AdamW checkpoint into the fused optimizer.
    resumed_parameters = [torch.nn.Parameter(parameter.detach().clone()) for parameter in first]
    resumed = torch.optim.AdamW(resumed_parameters, fused=True, **kwargs)
    buffer = io.BytesIO()
    torch.save(standard.state_dict(), buffer)
    buffer.seek(0)
    resumed.load_state_dict(torch.load(buffer, map_location="cpu", weights_only=False))
    before = [copy.copy(group) for group in resumed.param_groups]
    audit = restore_fused_adamw_runtime(resumed)
    for old, group in zip(before, resumed.param_groups):
        for key in ("lr", "betas", "eps", "weight_decay", "amsgrad"):
            assert old[key] == group[key]
    for original, parameter in zip(first, resumed_parameters):
        parameter.grad = original.grad
        for key in ("exp_avg", "exp_avg_sq"):
            torch.testing.assert_close(
                standard.state[original][key], resumed.state[parameter][key], rtol=0, atol=0
            )
        assert standard.state[original]["step"].item() == resumed.state[parameter]["step"].item()
    standard.step()
    resumed.step()
    fused.step()
    for a, b in zip(first, resumed_parameters):
        torch.testing.assert_close(a, b, rtol=2e-6, atol=5e-7)
    del resumed, resumed_parameters, buffer, before
    torch.cuda.empty_cache()
    timings = {"standard": [], "fused": []}
    dispatch = {"standard": [], "fused": []}
    for iteration in range(args.repeats + 3):
        # Alternate order to reduce interference bias from the running trainer.
        order = [("standard", standard), ("fused", fused)]
        if iteration % 2:
            order.reverse()
        for name, optimizer in order:
            torch.cuda.synchronize()
            start, cpu = time.perf_counter(), time.process_time()
            for _ in range(3):
                optimizer.step()
            torch.cuda.synchronize()
            if iteration >= 3:
                timings[name].append((time.perf_counter() - start) / 3)
                dispatch[name].append((time.process_time() - cpu) / 3)
    report = {
        "scope": "optimizer only, concurrent with active training; not whole-step speedup",
        "parameters": count,
        "tensors": len(selected),
        "pixel_or_model_changes": False,
        "torch_version": torch.__version__,
        "max_abs_parameter_error": difference,
        "parameter_and_moment_equivalence_passed": True,
        "ordinary_checkpoint_resume_passed": True,
        "resume_runtime": audit,
        "median_wall_ms": {key: 1000 * statistics.median(value) for key, value in timings.items()},
        "median_cpu_ms": {key: 1000 * statistics.median(value) for key, value in dispatch.items()},
        "all_wall_ms": {key: [1000 * v for v in value] for key, value in timings.items()},
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
