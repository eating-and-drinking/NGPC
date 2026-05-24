# Experiment 1 — Condition-Number Scan

> **Hypothesis (theoretical claim of the paper):**
> NGPC's convergence rate is **independent of the loss-surface condition number**
> ``κ``, while BP (SGD) scales as ``O(κ)`` and Adam scales as ``O(√κ)``.
>
> **Decisive observation (what we need to see):** when we plot
> ``steps-to-target-loss`` vs ``κ``, the NGPC curve should be flat while BP
> goes up linearly.

## Why this experiment matters

This is the **go/no-go decision point** for the entire research program. If
the NGPC curve doesn't separate from BP on synthetic ill-conditioned problems,
the natural-gradient claim is dead in the water and we need to rethink the
algorithm. Conversely, if the separation is clear, we have an unambiguous
plot for the paper that requires no further argument.

## Setup

- **Task**: linear regression, ``y = A x + noise``, where ``A`` is a
  pre-computed matrix with controlled condition number ``κ``.
- **Scan**: ``κ ∈ {10¹, 10², 10³, 10⁴, 10⁵, 10⁶}``.
- **Methods**: NGPC (with diagonal precision), VanillaPC, BP (SGD), BP (Adam).
- **Measurement**: number of update steps to drive MSE below a fixed target
  ``ε_target``. Capped at ``MAX_STEPS``.
- **Seeds**: 5 seeds per configuration, report mean ± std.

## Reproducing

```bash
# Single run with defaults
python -m experiments.exp1_condition_number.run

# Custom configuration
python -m experiments.exp1_condition_number.run \
    --conditions 1e1 1e2 1e3 1e4 1e5 \
    --seeds 5 \
    --output-dir results/exp1
```

After the run, generate the plot:

```bash
python -m experiments.exp1_condition_number.analyze \
    --results-dir results/exp1 \
    --output figures/exp1_convergence_vs_kappa.pdf
```

## Expected output

`results/exp1/scan.csv` with columns:

| method | condition | seed | steps_to_target | final_loss | converged |
|--------|-----------|------|-----------------|------------|-----------|

`figures/exp1_convergence_vs_kappa.pdf`: log-log plot, x = ``κ``, y = steps.
NGPC line should be nearly flat; BP line should have slope ≈ 1; Adam should
have slope ≈ 0.5.
