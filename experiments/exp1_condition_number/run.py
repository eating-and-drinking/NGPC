"""Experiment 1 — condition-number scan.

Compare convergence speed of NGPC vs BP (SGD/Adam) vs VanillaPC on linear
regression problems with controlled condition number. The decisive theoretical
prediction is that NGPC's step-count to a fixed target loss is *independent*
of the condition number, while BP scales as O(κ).

This script:

1. Builds a sequence of ill-conditioned regression tasks.
2. Trains each method to a target MSE, recording the step count.
3. Writes a CSV of results for downstream analysis / plotting.

Usage::

    python -m experiments.exp1_condition_number.run \\
        --conditions 1e1 1e2 1e3 1e4 \\
        --seeds 3 \\
        --output-dir results/exp1

The script is fully self-contained and deterministic given a seed.
"""

from __future__ import annotations

import argparse
import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch
from torch import Tensor

from ngpc import NGPCNetwork, set_seed
from ngpc.baselines import BackpropMLP, VanillaPC
from ngpc.utils.logging import get_logger, setup_logging
from ngpc.utils.metrics import make_ill_conditioned_matrix

logger = get_logger(__name__)


# --------------------------------------------------------------------------- #
# Task generation
# --------------------------------------------------------------------------- #


@dataclass
class RegressionTask:
    """A linear regression task with controlled condition number."""

    A: Tensor          # (n_out, n_in)
    X: Tensor          # (n_samples, n_in)
    Y: Tensor          # (n_samples, n_out)
    condition: float   # achieved condition number
    n_in: int
    n_out: int


def make_task(
    *,
    condition: float,
    n_in: int = 20,
    n_out: int = 10,
    n_samples: int = 256,
    noise_sigma: float = 0.0,
    seed: int = 0,
    dtype: torch.dtype = torch.float32,
) -> RegressionTask:
    """Construct a regression task ``Y = X A^T + noise`` with specified κ(A)."""
    A = make_ill_conditioned_matrix(n_out, n_in, condition=condition, seed=seed, dtype=dtype)
    g = torch.Generator().manual_seed(seed + 999)
    X = torch.randn(n_samples, n_in, generator=g, dtype=dtype)
    Y_clean = X @ A.T
    if noise_sigma > 0:
        Y = Y_clean + noise_sigma * torch.randn(n_samples, n_out, generator=g, dtype=dtype)
    else:
        Y = Y_clean
    return RegressionTask(A=A, X=X, Y=Y, condition=condition, n_in=n_in, n_out=n_out)


# --------------------------------------------------------------------------- #
# Trainers (one per method)
# --------------------------------------------------------------------------- #


def _mse(pred: Tensor, target: Tensor) -> float:
    return float(((pred - target) ** 2).mean().item())


def train_backprop(
    task: RegressionTask,
    *,
    optimizer: str,
    lr: float,
    target_loss: float,
    max_steps: int,
    seed: int,
    batch_size: int | None = None,
) -> dict:
    """Train a linear MLP via SGD or Adam until target loss is reached."""
    set_seed(seed)
    net = BackpropMLP(
        layer_sizes=[task.n_in, task.n_out],
        optimizer=optimizer,
        lr=lr,
        weight_decay=0.0,
        seed=seed,
    )
    # Force no nonlinearity: it's a linear regression task.
    net.net = torch.nn.Sequential(torch.nn.Linear(task.n_in, task.n_out))
    net.optimizer = net._make_optimizer()

    X, Y = task.X, task.Y
    if batch_size is None:
        batch_size = X.shape[0]

    losses: list[float] = []
    converged = False
    for step in range(max_steps):
        # Full-batch (matches NGPC which sees all data each step here)
        if batch_size >= X.shape[0]:
            xb, yb = X, Y
        else:
            idx = torch.randint(0, X.shape[0], (batch_size,))
            xb, yb = X[idx], Y[idx]

        info = net.step(xb, yb)
        losses.append(info["loss"])
        if info["loss"] <= target_loss:
            converged = True
            break

    return {
        "steps": step + 1,
        "final_loss": losses[-1] if losses else float("inf"),
        "converged": converged,
        "losses": losses,
    }


def train_ngpc(
    task: RegressionTask,
    *,
    target_loss: float,
    max_steps: int,
    seed: int,
    precision_rank: int = 0,
    inner_T: int = 50,
    tol: float = 1e-5,
    use_vanilla: bool = False,
) -> dict:
    """Train an NGPC (or VanillaPC) network on the regression task."""
    set_seed(seed)
    Net = VanillaPC if use_vanilla else NGPCNetwork
    kwargs: dict = dict(seed=seed)
    if not use_vanilla:
        kwargs["precision_rank"] = precision_rank
    net = Net(
        layer_sizes=[task.n_in, task.n_out],
        **kwargs,
    )

    X, Y = task.X, task.Y
    n_samples = X.shape[0]

    losses: list[float] = []
    converged = False
    for step in range(max_steps):
        # Cycle through one sample at a time — NGPC is naturally online.
        i = step % n_samples
        net.step(X[i], Y[i], T=inner_T, tol=tol)

        # Evaluate on the full set every step (cheap for this size).
        with torch.no_grad():
            preds = torch.stack([net.predict(X[j], T=inner_T, tol=tol) for j in range(n_samples)])
            loss = _mse(preds, Y)
        losses.append(loss)

        if loss <= target_loss:
            converged = True
            break

    return {
        "steps": step + 1,
        "final_loss": losses[-1] if losses else float("inf"),
        "converged": converged,
        "losses": losses,
    }


# --------------------------------------------------------------------------- #
# Driver
# --------------------------------------------------------------------------- #


METHODS: dict[str, Callable[..., dict]] = {
    "ngpc": lambda task, **kw: train_ngpc(task, precision_rank=0, **kw),
    "ngpc_lowrank": lambda task, **kw: train_ngpc(task, precision_rank=2, **kw),
    "vanilla_pc": lambda task, **kw: train_ngpc(task, use_vanilla=True, **kw),
    "bp_sgd": lambda task, **kw: train_backprop(task, optimizer="sgd", lr=1e-2, **kw),
    "bp_adam": lambda task, **kw: train_backprop(task, optimizer="adam", lr=1e-2, **kw),
}


def run_scan(
    conditions: list[float],
    seeds: int,
    *,
    output_dir: Path,
    target_loss: float,
    max_steps: int,
    n_in: int,
    n_out: int,
    n_samples: int,
    methods: list[str],
) -> Path:
    """Run the full method × condition × seed scan and write a CSV."""
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "scan.csv"

    with csv_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["method", "condition", "seed", "steps_to_target", "final_loss", "converged"]
        )

        for kappa in conditions:
            for method_name in methods:
                if method_name not in METHODS:
                    raise ValueError(f"unknown method: {method_name}")
                trainer = METHODS[method_name]
                for seed in range(seeds):
                    task = make_task(
                        condition=kappa,
                        n_in=n_in,
                        n_out=n_out,
                        n_samples=n_samples,
                        seed=seed,
                    )
                    logger.info(
                        "running method=%s kappa=%.0e seed=%d", method_name, kappa, seed
                    )
                    try:
                        result = trainer(
                            task, target_loss=target_loss, max_steps=max_steps, seed=seed
                        )
                    except Exception as exc:  # noqa: BLE001
                        logger.exception("failure: %s", exc)
                        result = {
                            "steps": max_steps,
                            "final_loss": float("inf"),
                            "converged": False,
                        }

                    writer.writerow(
                        [
                            method_name,
                            f"{kappa:.6g}",
                            seed,
                            result["steps"],
                            f"{result['final_loss']:.6g}",
                            int(result["converged"]),
                        ]
                    )
                    f.flush()

    logger.info("wrote %s", csv_path)
    return csv_path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument(
        "--conditions",
        type=float,
        nargs="+",
        default=[1e1, 1e2, 1e3, 1e4, 1e5],
        help="condition numbers κ to scan",
    )
    p.add_argument("--seeds", type=int, default=3, help="seeds per configuration")
    p.add_argument(
        "--methods",
        nargs="+",
        default=["ngpc", "vanilla_pc", "bp_sgd", "bp_adam"],
        choices=list(METHODS.keys()),
    )
    p.add_argument("--target-loss", type=float, default=1e-3)
    p.add_argument("--max-steps", type=int, default=2000)
    p.add_argument("--n-in", type=int, default=20)
    p.add_argument("--n-out", type=int, default=10)
    p.add_argument("--n-samples", type=int, default=64)
    p.add_argument("--output-dir", type=Path, default=Path("results/exp1"))
    p.add_argument("--log-level", default="INFO")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    setup_logging(args.log_level)
    run_scan(
        conditions=args.conditions,
        seeds=args.seeds,
        output_dir=args.output_dir,
        target_loss=args.target_loss,
        max_steps=args.max_steps,
        n_in=args.n_in,
        n_out=args.n_out,
        n_samples=args.n_samples,
        methods=args.methods,
    )


if __name__ == "__main__":
    main()
