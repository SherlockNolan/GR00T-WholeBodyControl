# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections import OrderedDict
from typing import Any

import torch
from torch import nn

from gr00t.model.modules.embodiment_conditioned_mlp import CategorySpecificMLP


def parse_action_groups(groups: dict[str, Any] | None, action_dim: int) -> OrderedDict[str, int]:
    parsed: OrderedDict[str, int] = OrderedDict()
    for name, width in (groups or {}).items():
        width_int = int(width)
        if width_int <= 0:
            continue
        parsed[str(name)] = width_int
    if not parsed:
        parsed["spatial_ref"] = int(action_dim)
    total = sum(parsed.values())
    if total != int(action_dim):
        raise ValueError(f"G1 spatial action groups sum to {total}, but action_dim is {action_dim}")
    return parsed


def build_group_loss_weight(
    groups: OrderedDict[str, int],
    group_weights: dict[str, Any] | None,
    *,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    parts = []
    for name, width in groups.items():
        weight = float((group_weights or {}).get(name, 1.0))
        parts.append(torch.full((width,), weight, dtype=dtype, device=device))
    return torch.cat(parts, dim=0)


class G1SpatialConditioner(nn.Module):
    """Projects explicit state geometry into the diffusion state token."""

    def __init__(
        self,
        condition_dim: int,
        hidden_dim: int,
        output_dim: int,
        *,
        zero_init: bool = True,
    ):
        super().__init__()
        if int(condition_dim) <= 0:
            raise ValueError("condition_dim must be positive for G1SpatialConditioner")
        self.condition_dim = int(condition_dim)
        self.net = nn.Sequential(
            nn.Linear(self.condition_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, output_dim),
        )
        if zero_init:
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)

    def forward(self, condition: torch.Tensor) -> torch.Tensor:
        if condition.shape[-1] != self.condition_dim:
            raise ValueError(
                f"Expected G1 spatial condition dim {self.condition_dim}, got {condition.shape[-1]}"
            )
        return self.net(condition)


class G1SpatialActionDecoder(nn.Module):
    """Embodiment-conditioned structured decoder for named G1 spatial ref slots."""

    def __init__(
        self,
        *,
        num_categories: int,
        input_dim: int,
        hidden_dim: int,
        action_groups: OrderedDict[str, int],
    ):
        super().__init__()
        self.action_groups = OrderedDict((str(k), int(v)) for k, v in action_groups.items())
        self.decoders = nn.ModuleDict(
            {
                name: CategorySpecificMLP(
                    num_categories=num_categories,
                    input_dim=input_dim,
                    hidden_dim=hidden_dim,
                    output_dim=width,
                )
                for name, width in self.action_groups.items()
            }
        )

    @property
    def action_dim(self) -> int:
        return sum(self.action_groups.values())

    def forward(self, x: torch.Tensor, cat_ids: torch.Tensor) -> torch.Tensor:
        return torch.cat([self.decoders[name](x, cat_ids) for name in self.action_groups], dim=-1)
