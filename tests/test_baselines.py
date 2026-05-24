"""Smoke tests for the baseline implementations."""

from __future__ import annotations

import torch

from ngpc.baselines import BackpropMLP, VanillaPC


class TestBackpropMLP:
    def test_construction(self) -> None:
        net = BackpropMLP(layer_sizes=[10, 20, 5], seed=0)
        assert net.parameter_count() > 0

    def test_forward_shape(self) -> None:
        net = BackpropMLP(layer_sizes=[10, 20, 5], seed=0)
        x = torch.randn(7, 10)
        out = net.forward(x)
        assert out.shape == (7, 5)

    def test_step_reduces_loss(self) -> None:
        torch.manual_seed(0)
        net = BackpropMLP(layer_sizes=[5, 10, 2], seed=0, lr=1e-2)
        x = torch.randn(16, 5)
        y = torch.randn(16, 2)

        losses = []
        for _ in range(20):
            info = net.step(x, y)
            losses.append(info["loss"])
        assert losses[-1] < losses[0], f"loss did not decrease: {losses[0]} → {losses[-1]}"

    def test_predict_no_grad(self) -> None:
        net = BackpropMLP(layer_sizes=[5, 10, 2], seed=0)
        x = torch.randn(3, 5)
        out = net.predict(x)
        assert out.requires_grad is False


class TestVanillaPC:
    def test_inherits_ngpc_api(self) -> None:
        net = VanillaPC(layer_sizes=[5, 10, 2], seed=0)
        x = torch.randn(5)
        y = torch.randn(2)
        info = net.step(x, y, T=50)
        assert "free_energy_final" in info

    def test_precision_remains_identity(self) -> None:
        net = VanillaPC(layer_sizes=[4, 8, 2], seed=0)
        x = torch.randn(4)
        y = torch.randn(2)
        for _ in range(20):
            net.step(x, y, T=30)
        for p in net.pi:
            torch.testing.assert_close(p.D, torch.ones_like(p.D))
