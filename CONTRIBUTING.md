# Contributing to NGPC

Thanks for your interest in contributing. NGPC is alpha-quality research code,
which means our priorities are:

1. **Theoretical correctness.** The code must faithfully implement the
   mathematics. Any deviation should be intentional, documented, and tested.
2. **Reproducibility.** Every experimental claim must be reproducible from a
   seed and a config.
3. **Readability.** This code is read more often than it's written. Prefer
   clarity over cleverness; document the *why*, not just the *what*.

## Setup

```bash
git clone https://github.com/eating-and-drinking/NGPC.git
cd ngpc
python -m venv .venv && source .venv/bin/activate
pip install -e ".[all]"
pre-commit install
```

## Workflow

1. **Open an issue first** for non-trivial changes. We'd rather discuss
   approach before you spend time on an implementation.
2. **Branch from `main`** with a descriptive name (`feat/low-rank-precision-v2`,
   `fix/lyapunov-tolerance`, etc.).
3. **Write the test first** when fixing bugs or adding features that affect
   correctness — especially the Lyapunov property.
4. **Run the full check** before opening a PR:
   ```bash
   ruff check .
   ruff format --check .
   pytest
   ```
5. **Open a PR** with a clear summary of *what* changed and *why*. Link the
   issue.

## Code style

- We follow `ruff` defaults (line length 100, target Python 3.9).
- Math-flavoured variable names are allowed and encouraged: `W`, `V`, `pi`,
  `eps`, `r`, `mu`. These improve readability of the dynamics equations.
- Type hints are required on public functions and class methods.
- Docstrings: NumPy style, with full parameter and return documentation.

## What we especially want

- **Failure-mode reports.** Tasks where NGPC misbehaves are scientifically
  valuable.
- **Independent reproduction of Experiment 1.** The decisive plot only
  counts if multiple people see it.
- **Better low-rank precision updates.** The current Oja-style update is a
  reasonable starting point but probably not optimal.
- **Documentation of edge cases.** Especially numerical-stability gotchas at
  large condition numbers, deep networks, or extreme `dt` values.

## What we don't (yet) want

- Performance optimizations that obscure the algorithm. Premature.
- New activation functions or architectural variants. Lock the core first.
- Whole new experiment families. Get the planned ones reproducing first.

## Code of conduct

Be kind. Assume good faith. Disagree about ideas, not people. We will follow
the [Contributor Covenant 2.1](https://www.contributor-covenant.org/version/2/1/code_of_conduct/)
if a conduct question arises.
