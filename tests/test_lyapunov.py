"""Tests for the Lyapunov property of NGPC dynamics.

These are the **most important** correctness tests in the suite. The central
theoretical claim of NGPC is that the free energy ``F`` is a Lyapunov function
for the joint inference + learning dynamics: along any trajectory with a
non-negative modulation signal, ``dF/dt ≤ 0``.

If these tests fail, the algorithm is mis-implemented, and any empirical
findings downstream are suspect.
"""

from __future__ import annotations

import pytest
import torch

from ngpc import NGPCNetwork
from ngpc.utils.metrics import is_monotonically_decreasing, lyapunov_violations


# --------------------------------------------------------------------------- #
# Inner-loop (activity dynamics, fixed weights)
# --------------------------------------------------------------------------- #


class TestEquilibrationLyapunov:
    """With weights held fixed, free energy must monotonically decrease."""

    @pytest.mark.parametrize("seed", [0, 1, 2, 3])
    def test_supervised(self, seed: int) -> None:
        net = NGPCNetwork(layer_sizes=[5, 10, 3], seed=seed, dt=1e-3)
        x = torch.randn(5, generator=torch.Generator().manual_seed(seed + 100))
        y = torch.randn(3, generator=torch.Generator().manual_seed(seed + 200))

        info = net.equilibrate(x, y, T=300, return_history=True)
        history = info["history"]

        # Allow tiny round-off slack: integration error is O(dt²).
        tol = 1e-5 * max(abs(history[0]), 1.0)
        violations = lyapunov_violations(history, tol=tol)
        assert not violations, (
            f"Free energy increased {len(violations)} times during equilibration; "
            f"first violation: {violations[0]}"
        )

    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_unsupervised(self, seed: int) -> None:
        """Unsupervised case: top layer is free — Lyapunov should still hold."""
        net = NGPCNetwork(layer_sizes=[5, 10, 3], seed=seed, dt=1e-3)
        x = torch.randn(5, generator=torch.Generator().manual_seed(seed + 100))

        info = net.equilibrate(x, y_target=None, T=300, return_history=True)
        history = info["history"]

        tol = 1e-5 * max(abs(history[0]), 1.0)
        assert is_monotonically_decreasing(history, tol=tol), (
            f"Lyapunov violation in unsupervised equilibration "
            f"(seed={seed}, violations={lyapunov_violations(history, tol=tol)[:3]})"
        )

    def test_low_rank_precision(self, small_ngpc_lowrank: NGPCNetwork) -> None:
        """Adding rank-2 precision should not break the Lyapunov property."""
        x = torch.randn(8)
        y = torch.randn(4)
        info = small_ngpc_lowrank.equilibrate(x, y, T=200, return_history=True)
        history = info["history"]
        tol = 1e-5 * max(abs(history[0]), 1.0)
        assert is_monotonically_decreasing(history, tol=tol)


# --------------------------------------------------------------------------- #
# Full step (inference + learning)
# --------------------------------------------------------------------------- #


class TestLearningReducesFreeEnergy:
    """After many full steps on the same (x, y), F at equilibrium should fall."""

    def test_fixed_point_fits_target(self) -> None:
        net = NGPCNetwork(layer_sizes=[4, 8, 2], seed=0, dt=5e-3)
        x = torch.randn(4)
        y = torch.randn(2)

        initial = net.equilibrate(x, y, T=200, tol=1e-6)["free_energy_final"]

        for _ in range(300):
            net.step(x, y, T=50, tol=1e-5)

        final = net.equilibrate(x, y, T=200, tol=1e-6)["free_energy_final"]

        # Should have learned: F at equilibrium drops substantially.
        assert final < initial * 0.5, (
            f"Free energy did not decrease enough: initial={initial:.4f}, "
            f"final={final:.4f}"
        )


# --------------------------------------------------------------------------- #
# Degeneracy checks: vanilla PC = NGPC with frozen Π
# --------------------------------------------------------------------------- #


class TestDegenerateLimit:
    def test_vanilla_pc_matches_ngpc_at_init(self) -> None:
        """At step 0, VanillaPC and NGPC(rank=0) compute the same free energy."""
        from ngpc.baselines import VanillaPC

        net_ngpc = NGPCNetwork(layer_sizes=[6, 10, 4], precision_rank=0, seed=42)
        net_vpc = VanillaPC(layer_sizes=[6, 10, 4], seed=42)

        x = torch.randn(6)
        y = torch.randn(4)

        net_ngpc.clamp_input(x)
        net_ngpc.clamp_target(y)
        net_vpc.clamp_input(x)
        net_vpc.clamp_target(y)

        f_ngpc = float(net_ngpc.free_energy())
        f_vpc = float(net_vpc.free_energy())

        torch.testing.assert_close(
            torch.tensor(f_ngpc), torch.tensor(f_vpc), rtol=1e-6, atol=1e-6
        )

    def test_vanilla_pc_freezes_precision(self) -> None:
        from ngpc.baselines import VanillaPC

        net = VanillaPC(layer_sizes=[4, 8, 2], seed=0)
        before = [p.D.clone() for p in net.pi]
        x = torch.randn(4)
        y = torch.randn(2)
        for _ in range(10):
            net.step(x, y, T=20)
        for b, p in zip(before, net.pi):
            torch.testing.assert_close(p.D, b)
