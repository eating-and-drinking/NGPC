"""Quickstart example for NGPC.

Trains a small NGPC network on a toy regression task and prints the
free-energy descent plus the rising W↔V^T alignment (the "feedback alignment"
phenomenon)::

    python examples/quickstart.py

You should see free energy fall by an order of magnitude and the alignment
metric rise from ~0 toward ~1 as training progresses.
"""

from __future__ import annotations

import torch

from ngpc import NGPCNetwork, set_seed


def main() -> None:
    set_seed(0)

    # Tiny problem: 10 → 32 → 5
    net = NGPCNetwork(
        layer_sizes=[10, 32, 5],
        precision_rank=0,
        seed=0,
        dt=5e-3,
    )

    # Fixed teacher mapping
    A_teacher = torch.randn(5, 10) * 0.3
    X = torch.randn(64, 10)
    Y = X @ A_teacher.T

    print(f"NGPC network: {net}")
    print(f"Initial alignment (per layer): {net.alignment()}\n")

    n_epochs = 5
    for epoch in range(n_epochs):
        f_values: list[float] = []
        for i in range(X.shape[0]):
            info = net.step(X[i], Y[i], T=40, tol=1e-5)
            f_values.append(info["free_energy_final"])
        mean_f = sum(f_values) / len(f_values)
        align = net.alignment()
        print(
            f"epoch {epoch:>2d}: mean F = {mean_f: .4f}   "
            f"align = [{align[0]:+.3f}, {align[1]:+.3f}]"
        )

    # Evaluate
    with torch.no_grad():
        preds = torch.stack([net.predict(X[i], T=200, tol=1e-6) for i in range(8)])
    err = ((preds - Y[:8]) ** 2).mean()
    print(f"\nMSE on first 8 samples: {float(err):.4f}")


if __name__ == "__main__":
    main()
