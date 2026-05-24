# NGPC — Theoretical Framework

This document is the mathematical reference for the `ngpc` package. It is
intended to be read alongside the code; every equation here has a direct
counterpart in `ngpc/core/`.

For the broader research narrative (why NGPC is positioned the way it is, what
publications it targets, risk analysis), see the project's research proposal
document.

---

## 1. Central thesis

> Predictive coding networks, run continuously with strictly local plasticity,
> implement natural gradient descent on a score-matching objective.
> Backpropagation is the degenerate first-order limit of NGPC obtained as
> precision Π → I.

This is the inverse of the prevailing framing in the biologically-plausible
learning literature, which treats local algorithms as approximations to
backprop.

---

## 2. Notation

| Symbol | Type | Meaning |
|--------|------|---------|
| `L` | int | number of weight layers (so `L+1` neuron layers) |
| `N_ℓ` | int | width of layer `ℓ`, with `ℓ ∈ {0, …, L}` |
| `r^(ℓ) ∈ ℝ^{N_ℓ}` | state | membrane potential of layer ℓ |
| `φ` | function | `softplus(u) = log(1 + e^u)` |
| `W^(ℓ) ∈ ℝ^{N_{ℓ+1} × N_ℓ}` | parameter | forward (bottom-up) weights |
| `V^(ℓ) ∈ ℝ^{N_ℓ × N_{ℓ+1}}` | parameter | backward (top-down) weights |
| `μ^(ℓ) ∈ ℝ^{N_ℓ}` | derived | prediction `V^(ℓ) · φ(r^(ℓ+1))` |
| `ε^(ℓ) ∈ ℝ^{N_ℓ}` | derived | prediction error `r^(ℓ) − μ^(ℓ)` |
| `Π^(ℓ) ∈ ℝ^{N_ℓ × N_ℓ}` | parameter | precision matrix at layer ℓ |
| `m(t) ∈ ℝ` | broadcast | global neuromodulator `m_R + m_S` |

W and V are **independent** parameters — there is no symmetric-weight assumption.

---

## 3. Free energy

The variational free energy is the precision-weighted squared error summed
over layers, with optional weight regularisation:

```
𝓕 = Σ_ℓ (1/2) ε^(ℓ)ᵀ Π^(ℓ) ε^(ℓ)
    + (λ_V/2) Σ ||V^(ℓ)||² + (λ_W/2) Σ ||W^(ℓ)||²
```

The L2 weight-decay terms regularise but do not affect the qualitative
analysis below.

---

## 4. Three-timescale dynamics

All dynamics descend the free energy in the appropriate variable, but at
separated timescales `τ_r ≪ τ_W, τ_V ≪ τ_π`.

### 4.1 Fast — activity dynamics

```
τ_r · dr^(ℓ)/dt
    = − ∂𝓕/∂r^(ℓ)
    = − Π^(ℓ) ε^(ℓ)
      + φ'(r^(ℓ)) · V^(ℓ-1)ᵀ · (Π^(ℓ-1) ε^(ℓ-1))
      − λ_r · r^(ℓ)
```

For the implementation, see `NGPCNetwork.equilibrate`. The trailing `−λ_r r`
is the activity L2 prior — required for numerical stability when middle
layers are not fully constrained by the boundary clamps.

**Important note on W vs V^T.** The activity dynamics uses `V^(ℓ-1)ᵀ`
(the transpose of the top-down weight), not the independent forward weight
`W^(ℓ-1)`. This is the **only** choice that gives strict Lyapunov decrease,
because the gradient `∂𝓕/∂r^(ℓ)` is determined by how `𝓕` depends on
`r^(ℓ)`, and `r^(ℓ)` enters `𝓕` only through `ε^(ℓ-1) = r^(ℓ-1) − V^(ℓ-1) φ(r^(ℓ))`.
The forward weight `W^(ℓ-1)` is a separate parameter that is updated by the
same local Hebbian rule as `V^(ℓ-1)`. In v0.1 it is observational only — its
purpose is to demonstrate the feedback-alignment phenomenon (`W → V^⊤` under
training) without participating in the dynamics. A future "biologically
strict" variant will swap `V^⊤` for `W` in the dynamics, trading the
Lyapunov guarantee for full feedback-alignment-style separation.

**Local-information check.** The update at neuron `i` of layer `ℓ` uses:

- `Π^(ℓ) ε^(ℓ)` — accessible at layer ℓ (precision is local to the layer)
- `φ'(r^(ℓ)_i)` — neuron's own membrane potential
- `V^(ℓ-1)ᵀ · (Π^(ℓ-1) ε^(ℓ-1))` — physically realised by the top-down
  connections from the layer above (in reverse direction)
- `r^(ℓ)` — neuron's own state

No global information required. ✓

### 4.2 Medium — weight learning

```
τ_V · dV^(ℓ)/dt = m(t) · (Π^(ℓ) ε^(ℓ)) ⊗ φ(r^(ℓ+1))  − λ_V V^(ℓ)
τ_W · dW^(ℓ)/dt = m(t) · φ(r^(ℓ+1)) ⊗ (Π^(ℓ) ε^(ℓ))  − λ_W W^(ℓ)
```

The two rules differ only in their tensor-axis convention: both update
proportional to the *same* local outer product. This drives W and V into
alignment (the "feedback alignment" phenomenon) as a *consequence* rather
than an *assumption*.

**Natural-gradient observation.** The factor `Π^(ℓ) ε^(ℓ)` is the
**preconditioned** error. The weight update is therefore proportional to
`Π · ∇𝓕`, not `∇𝓕` itself. When `Π ≈ F^{-1}` (the inverse Fisher information
of the error distribution at this layer), this *is* the natural gradient.
This observation is the seed of Theorem 1.

### 4.3 Slow — precision adaptation

The diagonal of `Π^(ℓ)` tracks the inverse per-component variance of the
error:

```
τ_D · dD^(ℓ)/dt = m(t) · [ 1/(ε^(ℓ)² + ε_floor) − D^(ℓ) ]
```

The low-rank part `U^(ℓ)` follows an Oja-style streaming PCA on the error
covariance:

```
τ_U · dU^(ℓ)/dt = m(t) · ε^(ℓ) (ε^(ℓ)ᵀ U^(ℓ)) − decay
```

Periodic QR re-orthonormalisation maintains numerical conditioning.

---

## 5. The Lyapunov theorem (the cornerstone)

**Theorem (Lyapunov decrease).** Along the joint dynamics of Sections 4.1–4.3,
provided the modulation `m(t) ≥ 0`,

```
d𝓕/dt ≤ 0,    with equality iff at a fixed point.
```

**Proof.** Each variable's equation of motion is `θ̇ = −η ∂𝓕/∂θ` for `η > 0`
(possibly with a positive multiplicative factor like `m(t)` or `1/τ`). Therefore

```
d𝓕/dt = Σ_θ (∂𝓕/∂θ) θ̇
      = − Σ_θ η_θ (∂𝓕/∂θ)²
      ≤ 0
```

with equality iff every partial derivative vanishes, i.e. at a fixed point.
∎

**Consequence.** Inference + learning is guaranteed to converge to a local
minimum of `𝓕`. The local minima of `𝓕` are exactly the configurations in
which the model best explains the inputs — so **learning is the asymptotic
state of the dynamics**, not something computed by an external optimiser.

This theorem is verified empirically by `tests/test_lyapunov.py`. Failure of
those tests means the implementation deviates from the theory.

---

## 6. Reductions to known algorithms

NGPC is a generalisation; specific parameter choices recover existing
methods:

| Reduction | Choice | Recovers |
|-----------|--------|----------|
| `Π = I`, `V = Wᵀ` enforced | trivial precision, symmetric | Rao–Ballard predictive coding |
| `Π = I` only | trivial precision, free V | Whittington–Bogacz predictive coding |
| `Π → ∞`, fixed-point limit | force `ε → 0` | exact backpropagation (Whittington & Bogacz 2017) |
| Energy form, no inner loop | replace `𝓕` with symmetric Hopfield energy | Equilibrium propagation |
| Continuous-time spikes | replace `r` with filtered spike train | three-factor STDP |

NGPC therefore unifies four lineages of biologically-plausible learning under
one dynamical framework. The "natural gradient" interpretation is what makes
NGPC strictly more than just a unification.

---

## 7. Open theoretical questions (research roadmap)

### 7.1 Theorem 1 — Natural-gradient equivalence

*Conjecture.* After precision `Π^(ℓ)` converges, NGPC's effective weight
dynamics satisfy

```
θ̇ = − F(θ)^{-1} ∇𝓛(θ) + O(‖Π − F^{-1}‖)
```

where `F` is the Fisher information matrix of the model. Proof strategy:
combine the variational equivalence of Khan (2018) with the rank-bounded
approximation analysis of Martens (2014).

### 7.2 Theorem 2 — Condition-number-independent convergence

*Conjecture.* On strongly-convex `𝓛`, NGPC converges at rate independent of
the loss-surface condition number `κ`. Empirical verification: Experiment 1.

### 7.3 Theorem 3 — Score-matching equivalence (highest risk, highest reward)

*Conjecture.* With the Hyvärinen (2005) correction term added to `𝓕`, NGPC's
fixed points satisfy

```
r*^(ℓ) = ∇_{r^(ℓ)} log p_θ(r^(ℓ))
```

i.e. the error neurons learn the score function. This connects biological
learning to diffusion models in a precise mathematical sense.

---

## 8. Implementation notes

The current code (`v0.1`) implements Sections 3 and 4 in full, including the
Oja-style low-rank precision update. The score-matching correction term
required for Theorem 3 is *not* yet implemented — it is planned for v0.2.

The implementation uses PyTorch tensors throughout but does **not** rely on
autograd for the main dynamics. The only autograd usage in the package is in
`BackpropMLP` (the baseline) and inside `test_activations.py` (verifying that
the manual `softplus_prime` matches what autograd would compute).

---

## 9. References

- Amari, S. (1998). Natural gradient works efficiently in learning.
  *Neural Computation*, 10(2), 251–276.
- Friston, K. (2010). The free-energy principle: a unified brain theory?
  *Nature Reviews Neuroscience*, 11(2), 127–138.
- Hyvärinen, A. (2005). Estimation of non-normalized statistical models by
  score matching. *JMLR*, 6, 695–709.
- Khan, M. E., et al. (2018). Fast and scalable Bayesian deep learning by
  weight-perturbation in Adam. *ICML*.
- Martens, J. (2014). New insights and perspectives on the natural gradient
  method. *JMLR*, 21, 1–76.
- Millidge, B., Tschantz, A., & Buckley, C. L. (2022). Predictive coding:
  a theoretical and experimental review. *arXiv:2107.12979*.
- Rao, R. P. N., & Ballard, D. H. (1999). Predictive coding in the visual
  cortex. *Nature Neuroscience*, 2(1), 79–87.
- Scellier, B., & Bengio, Y. (2017). Equilibrium propagation. *Frontiers in
  Computational Neuroscience*, 11, 24.
- Whittington, J. C. R., & Bogacz, R. (2017). An approximation of the error
  backpropagation algorithm in a predictive coding network with local Hebbian
  synaptic plasticity. *Neural Computation*, 29(5), 1229–1262.
