"""Analyze and plot results of the condition-number scan.

Reads ``scan.csv`` produced by ``run.py`` and renders the headline figure of
the paper: log-log plot of steps-to-target-loss vs condition number, with
one line per method.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

try:
    import matplotlib.pyplot as plt
except ImportError as e:  # pragma: no cover
    raise SystemExit(
        "matplotlib is required for analysis. Install with: pip install ngpc[viz]"
    ) from e


METHOD_STYLES: dict[str, dict] = {
    "ngpc":        {"label": "NGPC (ours)",     "color": "#1f77b4", "marker": "o", "lw": 2.5},
    "ngpc_lowrank":{"label": "NGPC + low-rank", "color": "#17becf", "marker": "D", "lw": 2.0},
    "vanilla_pc":  {"label": "Vanilla PC",      "color": "#2ca02c", "marker": "s", "lw": 1.8},
    "bp_sgd":      {"label": "BP (SGD)",        "color": "#d62728", "marker": "v", "lw": 1.8},
    "bp_adam":     {"label": "BP (Adam)",       "color": "#ff7f0e", "marker": "^", "lw": 1.8},
}


def load_results(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    # Treat non-converged runs as "max steps" — informative for plot.
    return df


def aggregate(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate over seeds: mean ± std of steps_to_target per (method, κ)."""
    grouped = (
        df.groupby(["method", "condition"])
        .agg(
            mean_steps=("steps_to_target", "mean"),
            std_steps=("steps_to_target", "std"),
            n_converged=("converged", "sum"),
            n_total=("converged", "count"),
        )
        .reset_index()
    )
    grouped["std_steps"] = grouped["std_steps"].fillna(0.0)
    return grouped


def plot_convergence(
    summary: pd.DataFrame,
    *,
    output: Path,
    title: str = "Convergence vs Condition Number",
) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 5.5), dpi=120)

    for method in summary["method"].unique():
        sub = summary[summary["method"] == method].sort_values("condition")
        style = METHOD_STYLES.get(
            method, {"label": method, "color": "gray", "marker": "x", "lw": 1.5}
        )
        ax.errorbar(
            sub["condition"],
            sub["mean_steps"],
            yerr=sub["std_steps"],
            label=style["label"],
            color=style["color"],
            marker=style["marker"],
            linewidth=style["lw"],
            markersize=7,
            capsize=3,
        )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"Condition number $\kappa(A)$", fontsize=12)
    ax.set_ylabel("Steps to target loss", fontsize=12)
    ax.set_title(title, fontsize=13)
    ax.grid(True, which="both", alpha=0.3, linestyle="--")
    ax.legend(loc="upper left", framealpha=0.95)

    fig.tight_layout()
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, bbox_inches="tight")
    print(f"wrote {output}")


def print_summary(summary: pd.DataFrame) -> None:
    """Console-friendly table — useful for CI logs and quick eyeballing."""
    print()
    print("=" * 78)
    print(f"{'method':<16} {'kappa':>10} {'mean_steps':>12} {'std_steps':>12} {'conv':>10}")
    print("-" * 78)
    for _, row in summary.iterrows():
        conv = f"{int(row['n_converged'])}/{int(row['n_total'])}"
        print(
            f"{row['method']:<16} "
            f"{row['condition']:>10.0e} "
            f"{row['mean_steps']:>12.1f} "
            f"{row['std_steps']:>12.1f} "
            f"{conv:>10}"
        )
    print("=" * 78)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument(
        "--results-dir",
        type=Path,
        default=Path("results/exp1"),
        help="directory containing scan.csv",
    )
    p.add_argument(
        "--output",
        type=Path,
        default=Path("figures/exp1_convergence_vs_kappa.pdf"),
        help="output path for the figure",
    )
    p.add_argument("--title", default="NGPC convergence is independent of condition number")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    csv_path = args.results_dir / "scan.csv"
    if not csv_path.exists():
        raise SystemExit(f"results file not found: {csv_path}\nrun run.py first")

    df = load_results(csv_path)
    summary = aggregate(df)
    print_summary(summary)
    plot_convergence(summary, output=args.output, title=args.title)


if __name__ == "__main__":
    main()
