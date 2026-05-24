"""Tests for the :class:`~ngpc.core.precision.Precision` class."""

from __future__ import annotations

import pytest
import torch

from ngpc.core.precision import Precision, make_precisions


class TestPrecisionConstruction:
    def test_default_is_identity(self) -> None:
        p = Precision(dim=5, rank=0)
        v = torch.randn(5)
        torch.testing.assert_close(p.multiply(v), v)

    def test_dense_shape(self) -> None:
        p = Precision(dim=7, rank=3)
        dense = p.as_dense()
        assert dense.shape == (7, 7)

    def test_dense_is_symmetric(self) -> None:
        p = Precision(dim=6, rank=2)
        dense = p.as_dense()
        torch.testing.assert_close(dense, dense.T)

    @pytest.mark.parametrize("bad_dim", [0, -3])
    def test_rejects_invalid_dim(self, bad_dim: int) -> None:
        with pytest.raises(ValueError):
            Precision(dim=bad_dim)

    def test_rejects_rank_above_dim(self) -> None:
        with pytest.raises(ValueError):
            Precision(dim=5, rank=10)


class TestPrecisionMultiply:
    def test_diagonal_matches_elementwise(self) -> None:
        p = Precision(dim=10, rank=0)
        p.D = torch.linspace(0.5, 5.0, 10)
        v = torch.randn(10)
        result = p.multiply(v)
        expected = p.D * v
        torch.testing.assert_close(result, expected)

    def test_low_rank_matches_dense(self) -> None:
        p = Precision(dim=8, rank=3)
        p.D = torch.linspace(0.1, 0.9, 8)
        p.U = torch.randn(8, 3) * 0.3
        v = torch.randn(8)

        actual = p.multiply(v)
        expected = p.as_dense() @ v
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)

    def test_batched_multiply(self) -> None:
        p = Precision(dim=5, rank=2)
        p.D = torch.linspace(0.5, 1.5, 5)
        p.U = torch.randn(5, 2) * 0.2
        batch = torch.randn(3, 5)
        result = p.multiply(batch)
        assert result.shape == (3, 5)
        # Compare against unbatched
        for i in range(3):
            torch.testing.assert_close(
                result[i], p.multiply(batch[i]), rtol=1e-5, atol=1e-6
            )

    def test_rejects_wrong_dim(self) -> None:
        p = Precision(dim=5)
        with pytest.raises(ValueError):
            p.multiply(torch.randn(7))


class TestPrecisionUpdate:
    def test_diagonal_tracks_inverse_variance(self) -> None:
        """After many updates with errors of known variance σ², D → 1/σ²."""
        p = Precision(dim=4, rank=0, lr_D=0.5, eps=1e-8)
        sigma = 2.0
        torch.manual_seed(123)
        for _ in range(2000):
            err = sigma * torch.randn(4)
            p.update(err, modulation=1.0)
        # D should be approximately 1 / σ² = 0.25
        expected = 1.0 / sigma**2
        # Allow generous tolerance — this is an EMA, not exact.
        assert torch.allclose(p.D, torch.full((4,), expected), rtol=0.5)

    def test_clamps_positive(self) -> None:
        """Even with negative modulation, D should stay positive."""
        p = Precision(dim=3, rank=0, lr_D=0.5)
        err = torch.tensor([1.0, 2.0, 3.0])
        for _ in range(20):
            p.update(err, modulation=-1.0)
        assert (p.D > 0).all()

    def test_reset(self) -> None:
        p = Precision(dim=4, rank=2)
        p.D = torch.full((4,), 10.0)
        p.U = torch.full((4, 2), 5.0)
        p.reset()
        torch.testing.assert_close(p.D, torch.ones(4))
        assert p.U is not None and float(p.U.abs().max()) < 0.5  # small random


class TestMakePrecisions:
    def test_count(self) -> None:
        layer_sizes = [10, 20, 30, 5]
        plist = make_precisions(layer_sizes, rank=1)
        # One precision per error layer; there are len(layer_sizes) - 1 of them.
        assert len(plist) == 3
        assert [p.config.dim for p in plist] == [10, 20, 30]
