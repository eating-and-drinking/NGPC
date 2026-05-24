"""Numerically-stable activation functions used by NGPC.

NGPC commits to softplus (``phi(u) = log(1 + e^u)``) as the canonical activation
because:

1. It is non-negative, matching biological firing rates.
2. It is smooth and monotonic, enabling clean gradient analysis.
3. Its derivative is the sigmoid, ``phi'(u) = 1/(1 + e^{-u})``, which a neuron
   can compute *locally* from its own membrane potential — this corresponds to
   the slope of the f-I curve, a quantity biological neurons control via gain
   modulation.

All functions are implemented with clipping for numerical stability under
float32 (overflow occurs around ``exp(89)`` on float32).
"""

from __future__ import annotations

import torch
from torch import Tensor

# Clip threshold — exp(_CLIP) is safely representable in float32 and float64.
_CLIP: float = 30.0


def softplus(u: Tensor) -> Tensor:
    """Numerically-stable softplus: ``phi(u) = log(1 + exp(u))``.

    Implementation uses the identity ``softplus(u) = max(u, 0) + log(1 + exp(-|u|))``
    to avoid overflow for large positive ``u`` and underflow for large negative ``u``.

    Parameters
    ----------
    u
        Input tensor of any shape.

    Returns
    -------
    Tensor
        ``softplus(u)``, same shape as input, always ``>= 0``.
    """
    # PyTorch's built-in is already numerically stable; we wrap it so the
    # function appears as a first-class symbol in our API.
    return torch.nn.functional.softplus(u, beta=1.0, threshold=20.0)


def softplus_prime(u: Tensor) -> Tensor:
    """Derivative of softplus: ``phi'(u) = sigmoid(u) = 1 / (1 + exp(-u))``.

    Each neuron can compute this locally from its own membrane potential.

    Parameters
    ----------
    u
        Input tensor of any shape.

    Returns
    -------
    Tensor
        ``sigmoid(u)``, same shape as input, in ``(0, 1)``.
    """
    return torch.sigmoid(u.clamp(-_CLIP, _CLIP))
