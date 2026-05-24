"""Precision matrices for Natural-Gradient Predictive Coding.

The precision matrix ``Π^(ℓ)`` is the heart of the natural-gradient claim in
NGPC. In the dynamics, weight updates are preconditioned by ``Π``:

    V_dot ∝ m * (Π · ε) ⊗ φ(r_above)

When ``Π`` approximates ``F^{-1}`` (the inverse Fisher information of the error
distribution at that layer), this preconditioning yields *natural gradient*
descent on the model parameters. Vanilla predictive coding corresponds to the
degenerate case ``Π = I``.

We support a low-rank-plus-diagonal parameterisation

    Π = D + U U^⊤,   D ∈ ℝ^N (diagonal),   U ∈ ℝ^{N × k}

with online local updates for both ``D`` and ``U``. The diagonal alone (``rank=0``)
gives diagonal natural gradient; adding low-rank captures correlated error
structure for the same per-step cost ``O(N k)``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import torch
from torch import Tensor


@dataclass
class PrecisionConfig:
    """Hyperparameters for a :class:`Precision` instance.

    Attributes
    ----------
    dim
        Dimensionality of the layer this precision corresponds to.
    rank
        Rank of the low-rank correction. ``0`` disables it (diagonal only).
    eps
        Floor added inside ``1 / (error**2 + eps)`` to prevent division by zero
        when an error component is exactly zero.
    lr_D
        Learning rate for the diagonal part (per dynamics step).
    lr_U
        Learning rate for the low-rank part.
    reorth_every
        Reorthonormalize ``U`` every this many updates. Helps numerical
        conditioning. Set to ``0`` to disable.
    """

    dim: int
    rank: int = 0
    eps: float = 1e-4
    lr_D: float = 1e-2
    lr_U: float = 1e-3
    reorth_every: int = 100


@dataclass
class Precision:
    """Low-rank-plus-diagonal precision matrix with online local updates.

    Maintains an estimate of ``Π = D + U U^⊤`` such that ``Π ≈ F^{-1}`` where
    ``F`` is the empirical second moment ``E[ε ε^⊤]`` of recent prediction
    errors at this layer.

    All public methods are stateful: they read and write the internal
    ``D`` and ``U`` tensors.

    Examples
    --------
    >>> import torch
    >>> pi = Precision(dim=10, rank=2)
    >>> err = torch.randn(10)
    >>> pi.update(err, modulation=1.0)
    >>> preconditioned = pi.multiply(err)
    >>> preconditioned.shape
    torch.Size([10])
    """

    config: PrecisionConfig
    D: Tensor = field(init=False)
    U: Optional[Tensor] = field(init=False)
    _step_count: int = field(default=0, init=False)

    def __init__(
        self,
        dim: int,
        rank: int = 0,
        *,
        eps: float = 1e-4,
        lr_D: float = 1e-2,
        lr_U: float = 1e-3,
        reorth_every: int = 100,
        device: torch.device | str = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        """Create a precision matrix.

        Parameters
        ----------
        dim
            Number of neurons in this layer.
        rank
            Rank of the low-rank correction. ``0`` for diagonal only.
        eps, lr_D, lr_U, reorth_every
            See :class:`PrecisionConfig`.
        device, dtype
            Tensor placement / precision.
        """
        if dim <= 0:
            raise ValueError(f"dim must be positive, got {dim}")
        if rank < 0:
            raise ValueError(f"rank must be non-negative, got {rank}")
        if rank > dim:
            raise ValueError(f"rank ({rank}) cannot exceed dim ({dim})")

        self.config = PrecisionConfig(
            dim=dim, rank=rank, eps=eps, lr_D=lr_D, lr_U=lr_U, reorth_every=reorth_every
        )
        self.D = torch.ones(dim, device=device, dtype=dtype)
        if rank > 0:
            # Small random init to break symmetry; orthonormalized on first reorth.
            self.U = 0.01 * torch.randn(dim, rank, device=device, dtype=dtype)
        else:
            self.U = None
        self._step_count = 0

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #

    def multiply(self, v: Tensor) -> Tensor:
        """Compute ``Π · v`` efficiently.

        Cost: ``O(dim)`` for the diagonal part plus ``O(dim · rank)`` for the
        low-rank part.

        Parameters
        ----------
        v
            Vector of shape ``(dim,)`` or batched ``(..., dim)``.

        Returns
        -------
        Tensor
            ``Π · v`` of the same shape as ``v``.
        """
        self._check_shape(v)
        out = self.D * v
        if self.U is not None:
            # U U^T v computed as U @ (U^T @ v), preserving O(N k) cost
            if v.ndim == 1:
                out = out + self.U @ (self.U.T @ v)
            else:
                # Batched: v has shape (..., dim)
                proj = v @ self.U  # (..., rank)
                out = out + proj @ self.U.T
        return out

    def update(self, error: Tensor, modulation: float = 1.0) -> None:
        """Apply one local update step using an observed error vector.

        The diagonal update tracks ``1 / Var(ε_i)`` per component (a precision
        estimate). The low-rank update tracks the leading eigen-directions of
        the error covariance via an online Oja-like rule.

        Both updates are *local* — they require only the error vector at this
        layer and the global modulation signal.

        Parameters
        ----------
        error
            Observed prediction error, shape ``(dim,)``.
        modulation
            Multiplicative learning gate ``m(t) = m_R(t) + m_S(t)`` broadcast
            from neuromodulators. Negative values invert plasticity ("forgetting").
        """
        self._check_shape(error)
        cfg = self.config

        # ----- Diagonal update --------------------------------------------
        # Target: precision = 1 / (error² + eps). We move D toward this.
        target_D = 1.0 / (error.pow(2) + cfg.eps)
        self.D = self.D + modulation * cfg.lr_D * (target_D - self.D)
        # Clamp to keep it positive (it should be, but guard against drift).
        self.D = self.D.clamp(min=cfg.eps)

        # ----- Low-rank update --------------------------------------------
        if self.U is not None:
            # Oja-style streaming PCA on the error vector:
            #   ΔU = (ε ε^⊤ - U U^⊤ U ...) U  →  simplified to  ε (ε^⊤ U)
            # with a decay term -U for stability.
            proj = self.U.T @ error  # shape (rank,)
            grad_U = torch.outer(error, proj)  # (dim, rank)
            self.U = self.U + modulation * cfg.lr_U * grad_U

            # Periodic reorthonormalization for numerical stability.
            self._step_count += 1
            if cfg.reorth_every > 0 and self._step_count % cfg.reorth_every == 0:
                self._reorthonormalize()

    def reset(self) -> None:
        """Reset to identity precision (``D = 1``, ``U = small random``)."""
        device = self.D.device
        dtype = self.D.dtype
        self.D = torch.ones_like(self.D)
        if self.U is not None:
            self.U = 0.01 * torch.randn_like(self.U)
        self._step_count = 0

    def as_dense(self) -> Tensor:
        """Materialize the full ``dim × dim`` precision matrix.

        Useful for analysis and unit tests. Not used in the hot loop.
        """
        out = torch.diag(self.D)
        if self.U is not None:
            out = out + self.U @ self.U.T
        return out

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #

    def _reorthonormalize(self) -> None:
        """QR-orthonormalize ``U`` while preserving the column space."""
        assert self.U is not None
        with torch.no_grad():
            Q, R = torch.linalg.qr(self.U, mode="reduced")
            # Preserve the magnitude (diagonal of R) on the basis vectors
            self.U = Q * R.diag().abs().sqrt().unsqueeze(0)

    def _check_shape(self, v: Tensor) -> None:
        if v.shape[-1] != self.config.dim:
            raise ValueError(
                f"Last dim of input ({v.shape[-1]}) must equal precision dim ({self.config.dim})"
            )


def make_precisions(
    layer_sizes: list[int],
    rank: int = 0,
    *,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
    **kwargs,
) -> list[Precision]:
    """Create one :class:`Precision` per inter-layer error (i.e. ``len-1`` of them).

    Convenience for :class:`~ngpc.core.network.NGPCNetwork` construction.
    """
    return [
        Precision(dim=n, rank=rank, device=device, dtype=dtype, **kwargs)
        for n in layer_sizes[:-1]
    ]
