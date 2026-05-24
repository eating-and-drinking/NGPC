"""Tests for the canonical activation functions."""

from __future__ import annotations

import pytest
import torch

from ngpc.core.activations import softplus, softplus_prime


class TestSoftplus:
    def test_non_negative(self) -> None:
        x = torch.linspace(-10, 10, 100)
        assert (softplus(x) >= 0).all()

    def test_monotonic(self) -> None:
        x = torch.linspace(-5, 5, 100)
        y = softplus(x)
        assert (torch.diff(y) > 0).all()

    def test_large_positive_stable(self) -> None:
        """Softplus should not overflow on large positive inputs."""
        x = torch.tensor([50.0, 100.0, 1000.0])
        y = softplus(x)
        assert torch.isfinite(y).all()
        # For large x, softplus(x) ≈ x
        torch.testing.assert_close(y, x, rtol=0, atol=1e-3)

    def test_large_negative_stable(self) -> None:
        """Softplus should not underflow on large negative inputs."""
        x = torch.tensor([-50.0, -100.0, -1000.0])
        y = softplus(x)
        assert torch.isfinite(y).all()
        # For very negative x, softplus(x) ≈ 0
        torch.testing.assert_close(y, torch.zeros_like(y), atol=1e-10, rtol=0)

    def test_zero(self) -> None:
        y = softplus(torch.tensor([0.0]))
        # log(2) ≈ 0.6931
        torch.testing.assert_close(y, torch.tensor([0.6931472]), atol=1e-5, rtol=0)


class TestSoftplusPrime:
    def test_in_unit_interval(self) -> None:
        x = torch.linspace(-10, 10, 100)
        y = softplus_prime(x)
        assert (y > 0).all() and (y < 1).all()

    def test_matches_autograd(self) -> None:
        """softplus_prime should match autograd of softplus."""
        x = torch.randn(20, requires_grad=True)
        y = softplus(x).sum()
        y.backward()
        expected = x.grad
        assert expected is not None
        actual = softplus_prime(x.detach())
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)

    def test_symmetric_around_zero(self) -> None:
        """sigmoid(x) + sigmoid(-x) = 1"""
        x = torch.linspace(-5, 5, 50)
        s = softplus_prime(x) + softplus_prime(-x)
        torch.testing.assert_close(s, torch.ones_like(s), rtol=1e-6, atol=1e-7)

    @pytest.mark.parametrize("x_val", [-100.0, 100.0])
    def test_extreme_stable(self, x_val: float) -> None:
        y = softplus_prime(torch.tensor([x_val]))
        assert torch.isfinite(y).all()
