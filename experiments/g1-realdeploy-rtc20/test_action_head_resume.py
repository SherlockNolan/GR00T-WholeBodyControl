import importlib.util
import json
from pathlib import Path

import pytest
import torch
from torch import nn


SOURCE = Path(__file__).resolve().parents[2] / "gr00t/experiment/action_head_resume.py"
spec = importlib.util.spec_from_file_location("head_resume_under_test", SOURCE)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def fixture():
    model = nn.Module()
    model.backbone = nn.Sequential(nn.Linear(3, 4), nn.LayerNorm(4))
    model.action_head = nn.Sequential(nn.Linear(4, 2), nn.LayerNorm(2))
    decay = {n for n, p in model.named_parameters() if p.ndim == 2}

    def optimizer():
        return torch.optim.AdamW(
            [
                dict(
                    params=[
                        p for n, p in model.named_parameters() if p.requires_grad and n in decay
                    ],
                    weight_decay=0.01,
                ),
                dict(
                    params=[
                        p for n, p in model.named_parameters() if p.requires_grad and n not in decay
                    ],
                    weight_decay=0.0,
                ),
            ],
            lr=2e-5,
        )

    full = optimizer()
    for _ in range(2):
        full.zero_grad()
        model.action_head(model.backbone(torch.randn(2, 3))).square().sum().backward()
        full.step()
    for group in full.param_groups:
        group["lr"] = 1.8e-5
    source = full.state_dict()
    model.backbone.requires_grad_(False)
    for p in model.parameters():
        p.grad = None
    return model, source, optimizer(), decay


def test_named_head_moments_steps_and_lr_exactly_preserved_and_backbone_dropped():
    model, source, opt, decay = fixture()
    target, receipt = module.select_action_head_optimizer_state(source, model, opt, decay)
    assert receipt["target_parameter_tensors"] == 4 and receipt["source_parameter_tensors"] == 8
    opt.load_state_dict(target)
    assert len(opt.state) == 4 and all(g["lr"] == 1.8e-5 for g in opt.param_groups)
    original_names = [
        [n for n, p in model.named_parameters() if (n in decay) == d] for d in (True, False)
    ]
    old = {
        n: source["state"][i]
        for names, g in zip(original_names, source["param_groups"])
        for n, i in zip(names, g["params"])
    }
    for n, p in model.named_parameters():
        if n.startswith("action_head."):
            for k, v in old[n].items():
                torch.testing.assert_close(opt.state[p][k], v, rtol=0, atol=0)


def test_real_optimizer_next_step_does_not_update_frozen_backbone():
    model, source, opt, decay = fixture()
    target, _ = module.select_action_head_optimizer_state(source, model, opt, decay)
    opt.load_state_dict(target)
    before = {n: p.clone() for n, p in model.named_parameters()}
    model.action_head(model.backbone(torch.randn(3, 3))).square().sum().backward()
    opt.step()
    for n, p in model.backbone.named_parameters():
        torch.testing.assert_close(p, before["backbone." + n], rtol=0, atol=0)
    assert any(
        not torch.equal(p, before[n])
        for n, p in model.named_parameters()
        if n.startswith("action_head.")
    )


@pytest.mark.parametrize("error", ["count", "shape", "names", "decay", "trainable_backbone"])
def test_invalid_mapping_fails_instead_of_resetting_optimizer(error):
    model, source, opt, decay = fixture()
    if error == "count":
        source["param_groups"][0]["params"].pop()
    elif error == "shape":
        source["state"][0]["exp_avg"] = torch.zeros(999)
    elif error == "names":
        source["param_groups"][0]["param_names"] = ["wrong"] * len(
            source["param_groups"][0]["params"]
        )
    elif error == "decay":
        opt.param_groups[0]["weight_decay"] = 0.03
    else:
        model.backbone.requires_grad_(True)
    with pytest.raises(ValueError):
        module.select_action_head_optimizer_state(source, model, opt, decay)


def test_disk_view_keeps_scheduler_and_source_files_untouched(tmp_path):
    model, source, opt, decay = fixture()
    checkpoint = tmp_path / "source"
    checkpoint.mkdir()
    (checkpoint / "config.json").write_text(
        json.dumps(
            dict.fromkeys(
                ("tune_llm", "tune_visual", "tune_projector", "tune_diffusion_model", "tune_vlln"),
                True,
            )
        )
    )
    (checkpoint / "trainer_state.json").write_text(json.dumps(dict(global_step=2)))
    torch.save(source, checkpoint / "optimizer.pt")
    torch.save(dict(last_epoch=2, base_lrs=[2e-5] * 2), checkpoint / "scheduler.pt")
    before = (checkpoint / "optimizer.pt").read_bytes()
    receipt = module.prepare_action_head_optimizer_view(
        checkpoint, tmp_path / "view", model, opt, decay
    )
    target = torch.load(tmp_path / "view/optimizer.pt", weights_only=True)
    opt.load_state_dict(target)
    assert receipt["source_step"] == 2
    assert (tmp_path / "view/scheduler.pt").read_bytes() == (
        checkpoint / "scheduler.pt"
    ).read_bytes()
    assert (checkpoint / "optimizer.pt").read_bytes() == before
    with pytest.raises(FileExistsError):
        module.prepare_action_head_optimizer_view(checkpoint, tmp_path / "view", model, opt, decay)
