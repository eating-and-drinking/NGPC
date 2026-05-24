"""Vanilla predictive coding baseline (NGPC with degenerate Π = I).

This is exactly :class:`~ngpc.core.network.NGPCNetwork` but with the precision
matrices frozen to the identity. It serves as the ablation that isolates the
contribution of precision-weighted natural gradient: any improvement of full
NGPC over ``VanillaPC`` is attributable to the precision mechanism.
"""

from __future__ import annotations

from typing import Sequence

import torch

from ngpc.core.network import NGPCNetwork


class VanillaPC(NGPCNetwork):
    """Vanilla predictive coding: NGPC with precision frozen at identity.

    All Π updates are no-ops; the network behaves like Rao–Ballard predictive
    coding with separate forward/backward weights (an ablation for isolating
    the natural-gradient effect).
    """

    def __init__(
        self,
        layer_sizes: Sequence[int],
        **kwargs,
    ) -> None:
        # Force rank=0 — only diagonal, frozen to ones.
        kwargs["precision_rank"] = 0
        super().__init__(layer_sizes, **kwargs)
        # Freeze precision at identity.
        for p in self.pi:
            p.D = torch.ones_like(p.D)

    def update_precision(self, modulation: float = 1.0) -> None:  # noqa: ARG002
        """No-op: precision is frozen at identity."""
        # Intentionally do nothing.
        return

    def __repr__(self) -> str:
        return (
            f"VanillaPC(layer_sizes={self.config.layer_sizes}, "
            f"params={self.parameter_count()})"
        )
