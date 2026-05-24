"""Metrics for analysing NGPC dynamics and verifying theoretical properties.

This module collects the measurements that recur in every NGPC experiment:
Lyapunov-property checks (does free energy actually decrease?), weight
alignment (do W and V^⊤ converge?), and standard signal-processing quantities.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
from torch import Tensor


# --------------------------------------------------------------------------- #
# Free-energy monotonicity (Lyapunov check)
# --------------------------------------------------------------------------- #


def is_monotonically_decreasing(
    values: Sequence[float], *, tol: float = 1e-6
) -> bool:
    """Check whether a sequence is (weakly) monotonically decreasing.

    Allows ``tol`` slack to accommodate floating-point round-off in dynamics
    that should provably decrease.

    Parameters
    ----------
    values
        Sequence of free-energy values over time.
    tol
        Absolute tolerance for "decreasing" — a step is permitted to increase
        by at most ``tol`` without counting as a violation.

    Returns
    -------
    bool
        True if every consecutive pair satisfies ``v_{t+1} <= v_t + tol``.
    """
    arr = np.asarray(values, dtype=float)
    if len(arr) < 2:
        return True
    diffs = np.diff(arr)
    return bool((diffs <= tol).all())


def lyapunov_violations(
    values: Sequence[float], *, tol: float = 1e-6
) -> list[tuple[int, float]]:
    """Return a list of ``(index, increase)`` pairs where the sequence increased.

    Useful for diagnosing dynamics that *should* monotonically decrease but
    don't, e.g. because the step size is too large.
    """
    arr = np.asarray(values, dtype=float)
    out: list[tuple[int, float]] = []
    for t in range(len(arr) - 1):
        diff = float(arr[t + 1] - arr[t])
        if diff > tol:
            out.append((t, diff))
    return out


# --------------------------------------------------------------------------- #
# Weight alignment (feedback alignment phenomenon)
# --------------------------------------------------------------------------- #


def cosine_similarity(a: Tensor, b: Tensor) -> float:
    """Cosine similarity between two flattened tensors (CPU scalar).

    Parameters
    ----------
    a, b
        Tensors of the same numel (need not be the same shape — they are
        flattened).

    Returns
    -------
    float
        Value in ``[-1, 1]``, or ``0.0`` if either input has zero norm.
    """
    af = a.flatten()
    bf = b.flatten()
    if af.numel() != bf.numel():
        raise ValueError(f"numel mismatch: {af.numel()} vs {bf.numel()}")
    na = af.norm()
    nb = bf.norm()
    if float(na) == 0.0 or float(nb) == 0.0:
        return 0.0
    return float(torch.dot(af, bf) / (na * nb))


# --------------------------------------------------------------------------- #
# Linear algebra helpers
# --------------------------------------------------------------------------- #


def condition_number(matrix: Tensor) -> float:
    """Numerically-stable condition number ``σ_max / σ_min``.

    Returns ``inf`` if the smallest singular value is zero.
    """
    s = torch.linalg.svdvals(matrix)
    s_max = float(s.max())
    s_min = float(s.min())
    if s_min <= 0:
        return float("inf")
    return s_max / s_min


def make_ill_conditioned_matrix(
    n_rows: int,
    n_cols: int,
    *,
    condition: float,
    seed: int | None = None,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> Tensor:
    """Synthesize a matrix with a specified condition number.

    Used by Experiment 1 to scan the condition-number axis. Achieved by
    drawing two random orthogonal matrices and a diagonal of singular values
    that span the requested range exponentially.

    Parameters
    ----------
    n_rows, n_cols
        Shape of the output matrix.
    condition
        Desired ratio ``σ_max / σ_min``. Must be ``>= 1``.
    seed
        Optional seed for the orthogonal-matrix sampling.
    device, dtype
        Placement / precision for the output tensor.

    Returns
    -------
    Tensor
        Matrix of shape ``(n_rows, n_cols)`` with condition number ≈ ``condition``.
    """
    if condition < 1.0:
        raise ValueError(f"condition must be >= 1, got {condition}")
    rank = min(n_rows, n_cols)

    g = torch.Generator(device=device)
    if seed is not None:
        g.manual_seed(seed)

    # Random orthogonal U, V via QR of Gaussian matrices.
    A = torch.randn(n_rows, rank, generator=g, device=device, dtype=dtype)
    U, _ = torch.linalg.qr(A)
    B = torch.randn(n_cols, rank, generator=g, device=device, dtype=dtype)
    V, _ = torch.linalg.qr(B)

    # Singular values exponentially spaced from 1 down to 1/condition.
    log_max = 0.0
    log_min = -float(np.log(condition))
    log_sv = torch.linspace(log_max, log_min, rank, device=device, dtype=dtype)
    sv = torch.exp(log_sv)

    return U @ torch.diag(sv) @ V.T
