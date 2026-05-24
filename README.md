# NGPC — Natural-Gradient Predictive Coding

[![CI](https://github.com/eating-and-drinking/NGPC/actions/workflows/ci.yml/badge.svg)](https://github.com/eating-and-drinking/NGPC/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch 2.0+](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![Status: Alpha](https://img.shields.io/badge/status-alpha-orange.svg)](#)
[![Code style: ruff](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/ruff/main/assets/badge/v2.json)](https://github.com/astral-sh/ruff)

> **The central claim.** Predictive coding is not a biologically-plausible
> *approximation* to backpropagation. It is a biologically-plausible
> *implementation* of natural gradient descent on a score-matching objective.
> Backpropagation is the degenerate first-order limit. We have been
> measuring the brain against the wrong baseline.

`ngpc` is a reference implementation of **Natural-Gradient Predictive
Coding**: a strictly-local, continuous-time learning algorithm that
*provably* minimises a variational free energy via three coupled
timescales (activity, weights, precision). It is biologically plausible
along all five standard axes (continuous time, no weight symmetry, spike
compatibility, locality, no global activation derivatives) and provides
the natural-gradient flavour of vanilla predictive coding without
sacrificing computational tractability.

---

## Why this matters

Every "biologically plausible" learning algorithm to date — predictive
coding, equilibrium propagation, forward-forward — is positioned in the
literature as an approximation to backprop. This framing implicitly
treats backprop as the upper bound on what's possible.

If our core claim is correct, that hierarchy is upside-down:

| Property | Backprop | Predictive coding | NGPC (this work) |
|----------|:--------:|:-----------------:|:----------------:|
| Local updates | ✗ | ✓ | ✓ |
| Continuous time | ✗ | ✓ | ✓ |
| No symmetric weights | ✗ | partial | ✓ |
| First-order gradient | ✓ | ✓ | – |
| **Natural gradient** | ✗ | implicit (diag only) | **✓ (low-rank)** |
| Score matching | ✗ | ✗ | **✓** |

This unifies four threads that have been developing in parallel:
predictive coding (Rao & Ballard 1999, Friston 2010), natural gradient
(Amari 1998), score matching (Hyvärinen 2005), and the free-energy
principle (Friston 2006). The connection to score matching in particular
puts biological learning into the same mathematical family as modern
diffusion models.

For the full mathematical framework see [`docs/theory.md`](docs/theory.md).

---

## Installation

```bash
# Latest release from source
git clone https://github.com/eating-and-drinking/NGPC.git
cd ngpc
pip install -e ".[experiments]"

# Or just the core
pip install ngpc
```

Requires Python ≥ 3.9 and PyTorch ≥ 2.0.

---

## 60-second tour

```python
import torch
from ngpc import NGPCNetwork, set_seed

set_seed(0)

# A 3-layer network: 10 inputs → 32 hidden → 5 outputs.
net = NGPCNetwork(
    layer_sizes=[10, 32, 5],
    precision_rank=2,     # rank-2 low-rank precision (set 0 for pure diagonal)
    seed=0,
)

# Standard supervised step: input x, target y.
x = torch.randn(10)
y = torch.randn(5)
info = net.step(x, y, T=100)   # T = inner-loop equilibration steps

print(info["free_energy_final"])     # should fall over training
print(net.alignment())               # rises toward 1 as W and V^T align
```

The same network supports inference-only (`predict`), unsupervised
operation (`step(x)` without `y`), and explicit access to fine-grained
operations (`equilibrate`, `update_weights`, `update_precision`).

---

## Project layout

```
ngpc/
├── ngpc/                   # Core package
│   ├── core/               # Algorithm: network, precision, free energy
│   ├── baselines/          # BP / Adam / vanilla-PC reference implementations
│   └── utils/              # Seeds, logging, metrics
├── tests/                  # pytest suite (Lyapunov check is the keystone)
├── experiments/
│   └── exp1_condition_number/   # The decisive convergence-vs-κ experiment
├── examples/               # quickstart.py
└── docs/                   # Theory document, derivations
```

---

## Reproducing the central claim (Experiment 1)

Run the condition-number scan that decides whether the natural-gradient
hypothesis holds in practice:

```bash
python -m experiments.exp1_condition_number.run \
    --conditions 1e1 1e2 1e3 1e4 \
    --seeds 3 \
    --output-dir results/exp1

python -m experiments.exp1_condition_number.analyze \
    --results-dir results/exp1 \
    --output figures/exp1_convergence_vs_kappa.pdf
```

**Theoretical prediction:** the NGPC curve in `figures/exp1_convergence_vs_kappa.pdf`
should be roughly **flat**; BP (SGD) should have slope ≈ 1 in log-log;
Adam should have slope ≈ 0.5.

If you observe the predicted separation, the natural-gradient claim has
empirical support. If you don't, please file an issue — that's the
finding the paper depends on.

---

## Running the test suite

```bash
pip install -e ".[dev]"
pytest                # ~30 seconds on CPU
pytest -m "not slow"  # skip the longer integration tests
```

The most important tests are in `tests/test_lyapunov.py` — they verify
that the free energy actually decreases monotonically along the
dynamics, which is the cornerstone of the theory.

---

## Status and scope

NGPC is **alpha-quality research code**. The API may change in any
release before 1.0. The current scope is:

- ✅ Strictly-local continuous-time dynamics with Lyapunov guarantee
- ✅ Diagonal + low-rank precision matrix with online updates
- ✅ Independent forward / backward weights (no symmetry assumption)
- ✅ Three-timescale plasticity
- ✅ Reference baselines (BP, Adam, vanilla PC)
- ✅ Experiment 1 (condition-number scan)
- ⏳ Experiment 2 (few-shot learning) — planned
- ⏳ Experiment 3 (generative modelling) — planned
- ⏳ Spike-based variant — planned
- ⏳ Neuromorphic backend (Loihi / SpiNNaker) — research

See [`docs/theory.md`](docs/theory.md) for the research proposal and
roadmap.

---

## Citation

If you use this software in research, please cite:

```bibtex
@software{ngpc2026,
  title  = {NGPC: Natural-Gradient Predictive Coding},
  author = {NGPC Contributors},
  year   = {2026},
  url    = {https://github.com/eating-and-drinking/NGPC},
  note   = {Alpha release}
}
```

A paper accompanying this code is in preparation.

---

## Contributing

Contributions are welcome. Please read `CONTRIBUTING.md` first. The most
useful contributions right now are:

1. **Failure modes.** If you find regimes where NGPC misbehaves
   (instability, slow convergence on tasks it should solve), open an issue
   with a minimal reproducer.
2. **Independent verification of Experiment 1.** The decisive plot only
   counts if it reproduces in other people's hands.
3. **Better precision-matrix updates.** The current Oja-style low-rank
   rule is a placeholder; we expect better online estimators to exist.

---

## License

MIT — see [`LICENSE`](LICENSE).
