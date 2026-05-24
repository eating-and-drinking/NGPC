"""Shared pytest fixtures for the NGPC test suite."""

from __future__ import annotations

import pytest
import torch

from ngpc import NGPCNetwork, set_seed
from ngpc.baselines import BackpropMLP, VanillaPC


@pytest.fixture(autouse=True)
def _seed_everything() -> None:
    """Seed RNGs before every test for deterministic results."""
    set_seed(0)


@pytest.fixture
def small_ngpc() -> NGPCNetwork:
    """A small NGPC network suitable for fast tests."""
    return NGPCNetwork(
        layer_sizes=[8, 16, 4],
        precision_rank=0,
        seed=0,
    )


@pytest.fixture
def small_ngpc_lowrank() -> NGPCNetwork:
    """A small NGPC network with rank-2 low-rank precision."""
    return NGPCNetwork(
        layer_sizes=[8, 16, 4],
        precision_rank=2,
        seed=0,
    )


@pytest.fixture
def small_vanilla_pc() -> VanillaPC:
    return VanillaPC(layer_sizes=[8, 16, 4], seed=0)


@pytest.fixture
def small_backprop() -> BackpropMLP:
    return BackpropMLP(layer_sizes=[8, 16, 4], seed=0, lr=1e-3)


@pytest.fixture
def sample_xy() -> tuple[torch.Tensor, torch.Tensor]:
    """Single sample (x, y) matching the small networks."""
    x = torch.randn(8)
    y = torch.randn(4)
    return x, y
