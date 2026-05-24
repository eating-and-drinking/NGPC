"""Standard backpropagation baseline.

This module provides a minimal MLP trained by SGD / Adam, with the same
public interface shape as :class:`~ngpc.core.network.NGPCNetwork` so that
benchmarks can swap them out cleanly.

The model is intentionally bare-bones — no batch norm, no dropout, no
schedulers. The point is to give NGPC a fair comparison against the
canonical first-order baseline.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch import Tensor


@dataclass
class BackpropConfig:
    """Hyperparameters for :class:`BackpropMLP`."""

    layer_sizes: list[int]
    activation: Literal["softplus", "relu", "tanh"] = "softplus"
    optimizer: Literal["sgd", "adam"] = "adam"
    lr: float = 1e-3
    weight_decay: float = 1e-4
    momentum: float = 0.0  # used only by SGD


class BackpropMLP(nn.Module):
    """A standard multi-layer perceptron trained by backpropagation.

    Examples
    --------
    >>> import torch
    >>> net = BackpropMLP(layer_sizes=[10, 32, 5], seed=0)
    >>> x = torch.randn(4, 10)
    >>> y = torch.randn(4, 5)
    >>> info = net.step(x, y)
    >>> "loss" in info
    True
    """

    def __init__(
        self,
        layer_sizes: Sequence[int],
        *,
        activation: str = "softplus",
        optimizer: str = "adam",
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        momentum: float = 0.0,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
        seed: int | None = None,
    ) -> None:
        super().__init__()
        self.config = BackpropConfig(
            layer_sizes=list(layer_sizes),
            activation=activation,  # type: ignore[arg-type]
            optimizer=optimizer,    # type: ignore[arg-type]
            lr=lr,
            weight_decay=weight_decay,
            momentum=momentum,
        )
        if seed is not None:
            torch.manual_seed(seed)

        layers: list[nn.Module] = []
        for i in range(len(layer_sizes) - 1):
            layers.append(nn.Linear(layer_sizes[i], layer_sizes[i + 1]))
            if i < len(layer_sizes) - 2:
                layers.append(self._make_activation(activation))
        self.net = nn.Sequential(*layers)

        self.to(device=torch.device(device), dtype=dtype)
        self.optimizer = self._make_optimizer()

    @staticmethod
    def _make_activation(name: str) -> nn.Module:
        name = name.lower()
        if name == "softplus":
            return nn.Softplus(beta=1.0)
        if name == "relu":
            return nn.ReLU()
        if name == "tanh":
            return nn.Tanh()
        raise ValueError(f"unknown activation '{name}'")

    def _make_optimizer(self) -> torch.optim.Optimizer:
        cfg = self.config
        if cfg.optimizer == "sgd":
            return torch.optim.SGD(
                self.parameters(),
                lr=cfg.lr,
                weight_decay=cfg.weight_decay,
                momentum=cfg.momentum,
            )
        if cfg.optimizer == "adam":
            return torch.optim.Adam(
                self.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay
            )
        raise ValueError(f"unknown optimizer '{cfg.optimizer}'")

    # ------------------------------------------------------------------ #
    # Forward / API matching NGPCNetwork
    # ------------------------------------------------------------------ #

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)

    def predict(self, x: Tensor) -> Tensor:
        with torch.no_grad():
            return self.forward(x)

    def step(self, x: Tensor, y: Tensor) -> dict:
        """One SGD/Adam update on MSE loss.

        Parameters
        ----------
        x, y
            Inputs and targets, shape ``(batch, N_in)`` and ``(batch, N_out)``,
            or unbatched 1-D tensors (auto-promoted to batch=1).

        Returns
        -------
        dict
            ``{"loss": float, "grad_norm": float}``.
        """
        if x.ndim == 1:
            x = x.unsqueeze(0)
        if y.ndim == 1:
            y = y.unsqueeze(0)

        self.optimizer.zero_grad(set_to_none=True)
        pred = self.forward(x)
        loss = F.mse_loss(pred, y)
        loss.backward()

        grad_norm = 0.0
        for p in self.parameters():
            if p.grad is not None:
                grad_norm += float(p.grad.pow(2).sum())
        grad_norm = grad_norm ** 0.5

        self.optimizer.step()
        return {"loss": float(loss.item()), "grad_norm": grad_norm}

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def __repr__(self) -> str:
        return (
            f"BackpropMLP(layer_sizes={self.config.layer_sizes}, "
            f"optimizer={self.config.optimizer}, lr={self.config.lr}, "
            f"params={self.parameter_count()})"
        )
