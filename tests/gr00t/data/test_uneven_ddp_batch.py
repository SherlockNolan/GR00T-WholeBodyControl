import importlib.util
from pathlib import Path

import torch


spec = importlib.util.spec_from_file_location(
    "uneven", Path(__file__).resolve().parents[3] / "gr00t/experiment/uneven_batch.py"
)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def test_five_rank_132_gradient_equals_concatenated_global_mean():
    counts = [module.rank_batch_size(132, 5, r) for r in range(5)]
    assert counts == [27, 27, 26, 26, 26] and sum(counts) == 132
    x = torch.linspace(-3, 6, 132)
    w = torch.tensor(0.7, requires_grad=True)
    ((w * x - 1).square().mean()).backward()
    expected = w.grad.clone()
    gradients = []
    start = 0
    for rank, count in enumerate(counts):
        local_w = torch.tensor(0.7, requires_grad=True)
        (
            (local_w * x[start : start + count] - 1).square().mean()
            * module.ddp_mean_weight(132, 5, rank)
        ).backward()
        gradients.append(local_w.grad)
        start += count
    torch.testing.assert_close(torch.stack(gradients).mean(), expected)
