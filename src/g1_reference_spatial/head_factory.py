"""Identical action-head construction independent of the VLM's RNG usage."""

import torch

from .rtc_shared.reference import ReferenceSpatialActionHead


def create_shared_action_head(config):
    # Construction happens on CPU before device placement. Reset only the CPU
    # generator in this scope, leaving every CUDA generator and caller RNG intact.
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(int(config.g1_shared_action_head_seed))
        return ReferenceSpatialActionHead(config)
