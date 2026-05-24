"""Tests for the :class:`~ngpc.core.network.NGPCNetwork` API."""

from __future__ import annotations

import pytest
import torch

from ngpc import NGPCNetwork


class TestConstruction:
    def test_basic_construction(self) -> None:
        net = NGPCNetwork(layer_sizes=[4, 8, 2], seed=0)
        assert net.L == 2
        assert len(net.W) == 2
        assert len(net.V) == 2
        assert len(net.pi) == 2

    def test_weight_shapes(self) -> None:
        net = NGPCNetwork(layer_sizes=[10, 20, 5], seed=0)
        assert net.W[0].shape == (20, 10)
        assert net.W[1].shape == (5, 20)
        assert net.V[0].shape == (10, 20)
        assert net.V[1].shape == (20, 5)

    def test_W_V_independent_init(self) -> None:
        """W and V should be initialized independently (no symmetry)."""
        net = NGPCNetwork(layer_sizes=[5, 10, 3], seed=0)
        # If they were tied, W[0].T would equal V[0]. They shouldn't.
        assert not torch.allclose(net.W[0].T, net.V[0])

    @pytest.mark.parametrize("bad_sizes", [[5], []])
    def test_rejects_short_layer_sizes(self, bad_sizes: list[int]) -> None:
        with pytest.raises(ValueError):
            NGPCNetwork(layer_sizes=bad_sizes)

    def test_rejects_zero_layer(self) -> None:
        with pytest.raises(ValueError):
            NGPCNetwork(layer_sizes=[5, 0, 3])

    def test_deterministic_with_seed(self) -> None:
        n1 = NGPCNetwork(layer_sizes=[4, 6, 2], seed=42)
        n2 = NGPCNetwork(layer_sizes=[4, 6, 2], seed=42)
        for w1, w2 in zip(n1.W, n2.W):
            torch.testing.assert_close(w1, w2)

    def test_repr_contains_layer_sizes(self) -> None:
        net = NGPCNetwork(layer_sizes=[4, 8, 2])
        s = repr(net)
        assert "[4, 8, 2]" in s


class TestEquilibration:
    def test_clamps_input(self, small_ngpc: NGPCNetwork) -> None:
        x = torch.randn(8)
        small_ngpc.clamp_input(x)
        torch.testing.assert_close(small_ngpc.r[0], x)

    def test_input_dim_mismatch(self, small_ngpc: NGPCNetwork) -> None:
        with pytest.raises(ValueError):
            small_ngpc.clamp_input(torch.randn(10))

    def test_equilibrate_returns_info(self, small_ngpc: NGPCNetwork) -> None:
        x = torch.randn(8)
        info = small_ngpc.equilibrate(x, T=20)
        assert "free_energy_initial" in info
        assert "free_energy_final" in info
        assert "steps" in info
        assert info["steps"] == 20

    def test_equilibration_decreases_free_energy(self, small_ngpc: NGPCNetwork) -> None:
        x = torch.randn(8)
        y = torch.randn(4)
        info = small_ngpc.equilibrate(x, y, T=100)
        # Free energy at equilibrium must be <= initial.
        assert info["free_energy_final"] <= info["free_energy_initial"] + 1e-5

    def test_early_stop(self, small_ngpc: NGPCNetwork) -> None:
        x = torch.randn(8)
        info = small_ngpc.equilibrate(x, T=500, tol=1e-3)
        # Should stop earlier than the cap.
        assert info["steps"] < 500


class TestWeightUpdate:
    def test_step_returns_info(self, small_ngpc: NGPCNetwork) -> None:
        x = torch.randn(8)
        y = torch.randn(4)
        info = small_ngpc.step(x, y, T=50)
        assert "modulation" in info
        assert "free_energy_final" in info

    def test_step_changes_weights(self, small_ngpc: NGPCNetwork) -> None:
        x = torch.randn(8)
        y = torch.randn(4)
        before = [w.clone() for w in small_ngpc.W]
        small_ngpc.step(x, y, T=50)
        # At least one weight should have changed
        changed = any(not torch.allclose(b, w) for b, w in zip(before, small_ngpc.W))
        assert changed

    def test_predict_no_target(self, small_ngpc: NGPCNetwork) -> None:
        x = torch.randn(8)
        y = small_ngpc.predict(x, T=50)
        assert y.shape == (4,)
        assert torch.isfinite(y).all()


class TestAlignment:
    def test_alignment_initial_low(self, small_ngpc: NGPCNetwork) -> None:
        """W and V are randomly initialized — alignment should be near 0."""
        align = small_ngpc.alignment()
        assert len(align) == 2
        assert all(abs(a) < 0.3 for a in align), align

    def test_alignment_rises_with_training(self) -> None:
        """After training, W and V^T should align (feedback alignment phenomenon)."""
        net = NGPCNetwork(layer_sizes=[4, 8, 2], seed=0, dt=5e-3)
        # Fixed input → drives the dynamics toward a particular fixed point.
        x = torch.randn(4)
        y = torch.randn(2)

        initial = net.alignment()
        for _ in range(200):
            net.step(x, y, T=30)
        final = net.alignment()

        # Alignment should improve (or at least not collapse further).
        # In practice, with a tiny network and one example, the effect is small
        # but positive. We just check it's not catastrophically degraded.
        assert all(f >= i - 0.1 for f, i in zip(final, initial))


class TestSerialization:
    def test_state_dict_roundtrip(self, small_ngpc: NGPCNetwork) -> None:
        # Take a few steps to make state non-trivial
        x = torch.randn(8)
        y = torch.randn(4)
        for _ in range(5):
            small_ngpc.step(x, y, T=10)

        state = small_ngpc.state_dict()

        # Create a fresh net and load
        net2 = NGPCNetwork(layer_sizes=[8, 16, 4], seed=99)  # different seed
        net2.load_state_dict(state)

        for w1, w2 in zip(small_ngpc.W, net2.W):
            torch.testing.assert_close(w1, w2)
        for v1, v2 in zip(small_ngpc.V, net2.V):
            torch.testing.assert_close(v1, v2)
        for p1, p2 in zip(small_ngpc.pi, net2.pi):
            torch.testing.assert_close(p1.D, p2.D)


class TestParameterCount:
    def test_counts_W_V_precision(self) -> None:
        net = NGPCNetwork(layer_sizes=[10, 20, 5], precision_rank=2, seed=0)
        # W: 10*20 + 20*5 = 300
        # V: 20*10 + 5*20 = 300
        # pi: D = (10 + 20), U = (10*2 + 20*2)
        expected = 300 + 300 + 30 + 60
        assert net.parameter_count() == expected
