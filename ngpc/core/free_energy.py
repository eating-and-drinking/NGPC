"""Free energy and prediction-error computations.

The NGPC free energy is

    F = Σ_ℓ (1/2) ε^(ℓ)^⊤ Π^(ℓ) ε^(ℓ)

where ``ε^(ℓ) = r^(ℓ) - V^(ℓ) · φ(r^(ℓ+1))`` is the prediction error at layer ℓ
and ``Π^(ℓ)`` is the precision matrix at layer ℓ. The system's dynamics are
constructed so that ``dF/dt ≤ 0`` along trajectories — making ``F`` a Lyapunov
function for the joint inference + learning dynamics.
"""

from __future__ import annotations

from typing import Sequence

import torch
from torch import Tensor

from ngpc.core.activations import softplus
from ngpc.core.precision import Precision


def layer_errors(
    r: Sequence[Tensor],
    V: Sequence[Tensor],
) -> list[Tensor]:
    """Compute the per-layer prediction errors ``ε^(ℓ)`` for an NGPC network.

    Parameters
    ----------
    r
        Activities per layer, ``len(r) == L + 1``. ``r[0]`` is the input layer.
    V
        Feedback (top-down) weights, ``len(V) == L``. ``V[ℓ]`` has shape
        ``(N_ℓ, N_{ℓ+1})`` and produces the prediction
        ``μ^(ℓ) = V[ℓ] @ φ(r[ℓ+1])``.

    Returns
    -------
    list[Tensor]
        ``L`` error vectors, ``errors[ℓ]`` of shape ``(N_ℓ,)``.
    """
    if len(r) != len(V) + 1:
        raise ValueError(
            f"len(r) ({len(r)}) must equal len(V) + 1 ({len(V) + 1})"
        )
    return [r[ell] - V[ell] @ softplus(r[ell + 1]) for ell in range(len(V))]


def free_energy(
    errors: Sequence[Tensor],
    precisions: Sequence[Precision],
    weight_decay: float = 0.0,
    weights: Sequence[Tensor] | None = None,
) -> Tensor:
    """Compute the variational free energy.

    .. math::
        \\mathcal{F} = \\sum_\\ell \\tfrac{1}{2}\\, \\varepsilon^{(\\ell)\\top}
                       \\Pi^{(\\ell)} \\varepsilon^{(\\ell)}
                       + \\tfrac{\\lambda}{2} \\sum_\\ell \\|\\theta^{(\\ell)}\\|_F^2

    Parameters
    ----------
    errors
        Per-layer prediction errors as returned by :func:`layer_errors`.
    precisions
        Per-layer precision matrices.
    weight_decay
        Regularization strength ``λ``. If non-zero, ``weights`` must be supplied.
    weights
        Iterable of weight tensors to include in the regularizer.

    Returns
    -------
    Tensor
        Scalar free energy.
    """
    if len(errors) != len(precisions):
        raise ValueError(
            f"len(errors) ({len(errors)}) must equal len(precisions) ({len(precisions)})"
        )

    f = torch.zeros((), device=errors[0].device, dtype=errors[0].dtype)
    for eps, pi in zip(errors, precisions):
        f = f + 0.5 * torch.dot(eps, pi.multiply(eps))

    if weight_decay > 0:
        if weights is None:
            raise ValueError("weight_decay > 0 requires weights to be supplied")
        for w in weights:
            f = f + 0.5 * weight_decay * (w * w).sum()

    return f
