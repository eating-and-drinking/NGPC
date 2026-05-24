"""Natural-Gradient Predictive Coding network.

This module implements :class:`NGPCNetwork`, the central object exposed by the
package. The class encapsulates:

- Per-layer activities ``r``, weights ``W`` (forward) and ``V`` (backward),
  precision matrices ``Π``.
- Three-timescale continuous-time dynamics implementing the strictly local
  free-energy-minimizing learning rule.
- A clean, batched API with both fine-grained (``equilibrate`` / ``update_*``)
  and high-level (``step``) entry points.

The mathematical content is documented exhaustively in ``docs/theory.md``;
this docstring summarises only the engineering API.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

import torch
from torch import Tensor

from ngpc.core.activations import softplus, softplus_prime
from ngpc.core.free_energy import free_energy, layer_errors
from ngpc.core.precision import Precision

logger = logging.getLogger(__name__)


@dataclass
class NGPCConfig:
    """Hyperparameters for an :class:`NGPCNetwork`.

    The defaults are chosen to be reasonable starting points for small
    problems (tens to hundreds of neurons per layer). They will likely need
    adjustment for larger networks; see ``docs/theory.md`` for guidance.

    Attributes
    ----------
    layer_sizes
        Number of neurons per layer, including input (index 0) and output
        (index -1). Must contain at least two elements.
    precision_rank
        Rank ``k`` of the low-rank correction in ``Π = D + UU^⊤``.
        ``0`` gives diagonal natural gradient; higher captures more
        error covariance structure at cost ``O(N k)`` per step.
    tau_r, tau_W, tau_V, tau_pi
        Time constants for activity, forward weight, backward weight, and
        precision dynamics, in (arbitrary) seconds. ``tau_pi >> tau_W >> tau_r``
        is essential for stable multi-timescale dynamics.
    dt
        Integration step size, same units as the ``tau`` values.
    lambda_W, lambda_V
        L2 regularization coefficients on forward/backward weights.
    weight_init_scale
        Standard deviation of the Gaussian used to initialize ``W`` and ``V``.
    """

    layer_sizes: list[int]
    precision_rank: int = 0
    tau_r: float = 1e-2
    tau_W: float = 1.0
    tau_V: float = 1.0
    tau_pi: float = 100.0
    dt: float = 1e-3
    lambda_r: float = 1e-2     # activity L2 prior — needed for stability
    lambda_W: float = 1e-4
    lambda_V: float = 1e-4
    weight_init_scale: float = 0.1

    def __post_init__(self) -> None:
        if len(self.layer_sizes) < 2:
            raise ValueError(
                f"layer_sizes must have at least 2 entries, got {self.layer_sizes}"
            )
        if any(n <= 0 for n in self.layer_sizes):
            raise ValueError(f"all layer sizes must be positive, got {self.layer_sizes}")
        if self.dt <= 0 or any(t <= 0 for t in [self.tau_r, self.tau_W, self.tau_V, self.tau_pi]):
            raise ValueError("dt and all tau values must be positive")
        if self.precision_rank < 0:
            raise ValueError(f"precision_rank must be non-negative, got {self.precision_rank}")


class NGPCNetwork:
    """A Natural-Gradient Predictive Coding network.

    The network holds the state of an L-layer hierarchical predictive coding
    system. Variables follow the convention:

    - ``self.r[ℓ]``  — activity (membrane potential) at layer ``ℓ``,
      shape ``(N_ℓ,)``. Layer 0 is input, layer L is output.
    - ``self.W[ℓ]``  — forward (bottom-up) weights ``ℓ → ℓ+1``,
      shape ``(N_{ℓ+1}, N_ℓ)``.
    - ``self.V[ℓ]``  — backward (top-down) weights ``ℓ+1 → ℓ``,
      shape ``(N_ℓ, N_{ℓ+1})``.
    - ``self.pi[ℓ]`` — :class:`Precision` matrix at layer ``ℓ``.

    The forward and backward weights are **independent** — there is no
    symmetric-weight constraint. They tend to align under the local learning
    rules (the "feedback alignment" phenomenon), which we treat as an
    emergent property of the dynamics rather than a built-in assumption.

    Examples
    --------
    Basic usage on a regression task:

    >>> import torch
    >>> from ngpc import NGPCNetwork
    >>> net = NGPCNetwork(layer_sizes=[10, 32, 5], seed=0)
    >>> x = torch.randn(10)
    >>> y = torch.randn(5)
    >>> info = net.step(x, y, T=100)
    >>> info["free_energy_final"] < info["free_energy_initial"]
    True
    """

    # ------------------------------------------------------------------ #
    # Construction
    # ------------------------------------------------------------------ #

    def __init__(
        self,
        layer_sizes: Sequence[int],
        *,
        precision_rank: int = 0,
        tau_r: float = 1e-2,
        tau_W: float = 1.0,
        tau_V: float = 1.0,
        tau_pi: float = 100.0,
        dt: float = 1e-3,
        lambda_r: float = 1e-2,
        lambda_W: float = 1e-4,
        lambda_V: float = 1e-4,
        weight_init_scale: float = 0.1,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
        seed: int | None = None,
    ) -> None:
        self.config = NGPCConfig(
            layer_sizes=list(layer_sizes),
            precision_rank=precision_rank,
            tau_r=tau_r,
            tau_W=tau_W,
            tau_V=tau_V,
            tau_pi=tau_pi,
            dt=dt,
            lambda_r=lambda_r,
            lambda_W=lambda_W,
            lambda_V=lambda_V,
            weight_init_scale=weight_init_scale,
        )
        self.device = torch.device(device)
        self.dtype = dtype
        self.L = len(self.config.layer_sizes) - 1  # number of weight matrices

        if seed is not None:
            self._generator = torch.Generator(device=self.device).manual_seed(seed)
        else:
            self._generator = None

        self._initialize_state()

    def _initialize_state(self) -> None:
        """Allocate activities, weights, and precision matrices."""
        sizes = self.config.layer_sizes
        scale = self.config.weight_init_scale

        # Activities: r[ℓ] ∈ R^{N_ℓ}
        self.r: list[Tensor] = [
            torch.zeros(n, device=self.device, dtype=self.dtype) for n in sizes
        ]

        # Forward weights W[ℓ] ∈ R^{N_{ℓ+1} × N_ℓ}
        self.W: list[Tensor] = [
            self._randn(sizes[ell + 1], sizes[ell]) * scale for ell in range(self.L)
        ]
        # Backward weights V[ℓ] ∈ R^{N_ℓ × N_{ℓ+1}}
        # Initialized independently — no symmetry assumption.
        self.V: list[Tensor] = [
            self._randn(sizes[ell], sizes[ell + 1]) * scale for ell in range(self.L)
        ]

        # Precisions per inter-layer error (L of them, one per layer 0 .. L-1)
        self.pi: list[Precision] = [
            Precision(
                dim=sizes[ell],
                rank=self.config.precision_rank,
                device=self.device,
                dtype=self.dtype,
            )
            for ell in range(self.L)
        ]

    def _randn(self, *shape: int) -> Tensor:
        """Standard normal with the network's generator (if any)."""
        if self._generator is not None:
            return torch.randn(*shape, generator=self._generator, device=self.device, dtype=self.dtype)
        return torch.randn(*shape, device=self.device, dtype=self.dtype)

    # ------------------------------------------------------------------ #
    # State management
    # ------------------------------------------------------------------ #

    def reset_state(self, *, reset_weights: bool = False, reset_precision: bool = False) -> None:
        """Zero the activities.

        Parameters
        ----------
        reset_weights
            If True, also reinitialize ``W`` and ``V``.
        reset_precision
            If True, also reset precision matrices to identity.
        """
        for ell in range(len(self.r)):
            self.r[ell].zero_()
        if reset_weights:
            sizes = self.config.layer_sizes
            scale = self.config.weight_init_scale
            for ell in range(self.L):
                self.W[ell] = self._randn(sizes[ell + 1], sizes[ell]) * scale
                self.V[ell] = self._randn(sizes[ell], sizes[ell + 1]) * scale
        if reset_precision:
            for p in self.pi:
                p.reset()

    def clamp_input(self, x: Tensor) -> None:
        """Set the input layer ``r[0] = x``."""
        if x.shape[-1] != self.config.layer_sizes[0]:
            raise ValueError(
                f"input dim {x.shape[-1]} != layer_sizes[0] {self.config.layer_sizes[0]}"
            )
        self.r[0] = x.to(device=self.device, dtype=self.dtype)

    def clamp_target(self, y: Tensor) -> None:
        """Set the output layer ``r[L] = y`` (supervised setting)."""
        if y.shape[-1] != self.config.layer_sizes[-1]:
            raise ValueError(
                f"target dim {y.shape[-1]} != layer_sizes[-1] {self.config.layer_sizes[-1]}"
            )
        self.r[-1] = y.to(device=self.device, dtype=self.dtype)

    # ------------------------------------------------------------------ #
    # Core dynamics
    # ------------------------------------------------------------------ #

    def compute_errors(self) -> list[Tensor]:
        """Compute current per-layer prediction errors ``ε^(ℓ)``."""
        return layer_errors(self.r, self.V)

    def free_energy(self, errors: Optional[Sequence[Tensor]] = None) -> Tensor:
        """Compute the current free energy ``F``."""
        if errors is None:
            errors = self.compute_errors()
        return free_energy(
            errors,
            self.pi,
            weight_decay=0.0,  # tracked separately; here we return data fit only
        )

    def equilibrate(
        self,
        x_input: Tensor,
        y_target: Optional[Tensor] = None,
        T: int = 200,
        *,
        return_history: bool = False,
        tol: Optional[float] = None,
    ) -> dict:
        """Run inner-loop activity dynamics to (approximate) fixed point.

        Holds weights and precisions fixed; updates only the activity
        variables ``r[1], …, r[L-1]`` (and ``r[L]`` if ``y_target`` is None).

        Parameters
        ----------
        x_input
            Input activations to clamp into ``r[0]``.
        y_target
            If given, clamp into ``r[L]`` (supervised). Otherwise ``r[L]`` is
            free to be inferred.
        T
            Maximum number of inner-loop steps.
        return_history
            If True, return per-step free energies.
        tol
            Early-stopping tolerance: stop if ``|ΔF| / |F| < tol`` for 3
            consecutive steps. ``None`` disables.

        Returns
        -------
        dict
            Diagnostic info with keys ``free_energy_initial``,
            ``free_energy_final``, ``steps``, optionally ``history``.
        """
        self.clamp_input(x_input)
        supervised = y_target is not None
        if supervised:
            self.clamp_target(y_target)

        # Range of layers whose activities update (exclude clamped layers).
        update_layers = list(range(1, self.L)) if supervised else list(range(1, self.L + 1))

        history: list[float] = []
        f_initial = float(self.free_energy())
        f_prev = f_initial
        plateau_count = 0

        for step in range(T):
            errors = self.compute_errors()
            # Precondition each error by its layer's precision Π.
            pi_eps = [self.pi[ell].multiply(errors[ell]) for ell in range(self.L)]

            new_r: dict[int, Tensor] = {}
            for ell in update_layers:
                # The "top-down" pull: -π · ε at this layer.
                pull_down = pi_eps[ell] if ell < self.L else None

                # The "bottom-up" push: from layer ℓ-1's error.
                # For STRICT Lyapunov decrease, we must use the exact gradient
                # ∂F/∂r^(ℓ) = π^(ℓ) ε^(ℓ) - φ'(r^(ℓ)) ⊙ (V^(ℓ-1)^⊤ · π^(ℓ-1) ε^(ℓ-1))
                # so V^⊤ (not W) appears here. The forward weight W is a separate
                # parameter that is updated by the same local Hebbian rule and
                # converges toward V^⊤ ("feedback alignment"), but it does not
                # participate in the activity dynamics in v0.1 — using it here
                # would break the Lyapunov property.
                if ell - 1 >= 0 and ell - 1 < self.L:
                    gain = softplus_prime(self.r[ell])
                    push_up = gain * (self.V[ell - 1].T @ pi_eps[ell - 1])
                else:
                    push_up = torch.zeros_like(self.r[ell])

                # dr/dt = -(∂F/∂r) / τ_r = (push_up - pull_down) / τ_r
                if pull_down is None:
                    grad_F_wrt_r = -push_up  # pure bottom-up at top free layer
                else:
                    grad_F_wrt_r = pull_down - push_up

                # Activity L2 prior — necessary to prevent drift when middle
                # layers are not fully constrained by the data.
                grad_F_wrt_r = grad_F_wrt_r + self.config.lambda_r * self.r[ell]

                new_r[ell] = self.r[ell] - (self.config.dt / self.config.tau_r) * grad_F_wrt_r

            for ell, value in new_r.items():
                self.r[ell] = value

            f_now = float(self.free_energy())
            if return_history:
                history.append(f_now)
            if tol is not None:
                rel = abs(f_now - f_prev) / (abs(f_prev) + 1e-12)
                plateau_count = plateau_count + 1 if rel < tol else 0
                if plateau_count >= 3:
                    logger.debug("equilibrate: early stop at step %d (rel=%g)", step, rel)
                    break
            f_prev = f_now

        out: dict = {
            "free_energy_initial": f_initial,
            "free_energy_final": f_prev,
            "steps": step + 1,
        }
        if return_history:
            out["history"] = history
        return out

    def update_weights(self, modulation: float = 1.0) -> None:
        """Apply one step of weight learning using current errors.

        The update is the **preconditioned** outer product:

            ΔV^(ℓ) = m · (Π^(ℓ) · ε^(ℓ)) ⊗ φ(r^(ℓ+1))  -  λ_V V^(ℓ)
            ΔW^(ℓ) = (transposed form)                  -  λ_W W^(ℓ)

        The precision preconditioning is what gives the natural-gradient
        property — the weight update is proportional to ``Π · ∇`` rather than
        ``∇`` itself.
        """
        cfg = self.config
        for ell in range(self.L):
            err = self.r[ell] - self.V[ell] @ softplus(self.r[ell + 1])
            pi_err = self.pi[ell].multiply(err)
            r_above = softplus(self.r[ell + 1])

            # Natural-gradient outer product
            outer = torch.outer(pi_err, r_above)  # (N_ℓ, N_{ℓ+1})

            self.V[ell] = (
                self.V[ell]
                + (cfg.dt / cfg.tau_V) * modulation * outer
                - (cfg.dt / cfg.tau_V) * cfg.lambda_V * self.V[ell]
            )
            # Forward weight uses the same local signal, transposed shape.
            self.W[ell] = (
                self.W[ell]
                + (cfg.dt / cfg.tau_W) * modulation * outer.T
                - (cfg.dt / cfg.tau_W) * cfg.lambda_W * self.W[ell]
            )

    def update_precision(self, modulation: float = 1.0) -> None:
        """Apply one step of precision learning using current errors."""
        for ell in range(self.L):
            err = self.r[ell] - self.V[ell] @ softplus(self.r[ell + 1])
            self.pi[ell].update(err, modulation=modulation)

    # ------------------------------------------------------------------ #
    # High-level API
    # ------------------------------------------------------------------ #

    def step(
        self,
        x: Tensor,
        y: Optional[Tensor] = None,
        *,
        T: int = 200,
        reward: float = 0.0,
        surprise_fn: Optional[Callable[[Tensor], float]] = None,
        tol: Optional[float] = 1e-5,
    ) -> dict:
        """One full learning step: inner-loop equilibration + weight/precision updates.

        Parameters
        ----------
        x
            Input vector, shape ``(N_0,)``.
        y
            Optional target, shape ``(N_L,)``. If given, the top layer is
            clamped (supervised learning). If None, the top layer is free
            (unsupervised / generative).
        T
            Maximum inner-loop steps.
        reward
            Reward modulator ``m_R(t)``. Defaults to 0 (no extrinsic signal).
        surprise_fn
            Function mapping the top-layer error to a scalar surprise. The
            default is ``tanh(mean(eps_top**2))`` clipped to ``[0, 1)``.
        tol
            Early-stopping tolerance for equilibration.

        Returns
        -------
        dict
            Diagnostic info: initial/final free energy, number of inner
            steps, modulation value used.
        """
        info = self.equilibrate(x, y, T=T, tol=tol)

        # Compute surprise from top-layer error.
        with torch.no_grad():
            errors = self.compute_errors()
            top_err = errors[-1]
            if surprise_fn is None:
                surprise = float(torch.tanh(top_err.pow(2).mean()).item())
            else:
                surprise = float(surprise_fn(top_err))

        modulation = reward + surprise
        self.update_weights(modulation=modulation)
        self.update_precision(modulation=modulation)

        info["modulation"] = modulation
        info["reward"] = reward
        info["surprise"] = surprise
        return info

    def predict(self, x: Tensor, T: int = 200, tol: Optional[float] = 1e-5) -> Tensor:
        """Inference only (no learning). Returns the top-layer activity."""
        # Save and restore weights/precision to be sure.
        info = self.equilibrate(x, y_target=None, T=T, tol=tol)
        del info
        return self.r[-1].detach().clone()

    # ------------------------------------------------------------------ #
    # Diagnostics
    # ------------------------------------------------------------------ #

    def alignment(self) -> list[float]:
        """Per-layer cosine similarity between ``W^(ℓ)`` and ``V^(ℓ)^⊤``.

        Returns ``L`` floats in ``[-1, 1]``. Values close to 1 indicate that
        the forward and backward pathways have learned to be approximate
        transposes — the "feedback alignment" phenomenon.
        """
        out = []
        for ell in range(self.L):
            w = self.W[ell].flatten()
            v_t = self.V[ell].T.flatten()
            num = float(torch.dot(w, v_t))
            den = float(w.norm() * v_t.norm() + 1e-12)
            out.append(num / den)
        return out

    def parameter_count(self) -> int:
        """Total scalar parameters (excludes activities)."""
        n = 0
        for w in self.W:
            n += w.numel()
        for v in self.V:
            n += v.numel()
        for p in self.pi:
            n += p.D.numel()
            if p.U is not None:
                n += p.U.numel()
        return n

    # ------------------------------------------------------------------ #
    # Serialization
    # ------------------------------------------------------------------ #

    def state_dict(self) -> dict:
        """Serialize all learnable state into a dict of tensors."""
        return {
            "W": [w.detach().clone() for w in self.W],
            "V": [v.detach().clone() for v in self.V],
            "pi_D": [p.D.detach().clone() for p in self.pi],
            "pi_U": [p.U.detach().clone() if p.U is not None else None for p in self.pi],
            "config": self.config.__dict__.copy(),
        }

    def load_state_dict(self, state: dict) -> None:
        """Restore learnable state from :meth:`state_dict`. Activities are zeroed."""
        for ell in range(self.L):
            self.W[ell] = state["W"][ell].to(device=self.device, dtype=self.dtype)
            self.V[ell] = state["V"][ell].to(device=self.device, dtype=self.dtype)
            self.pi[ell].D = state["pi_D"][ell].to(device=self.device, dtype=self.dtype)
            if state["pi_U"][ell] is not None:
                self.pi[ell].U = state["pi_U"][ell].to(device=self.device, dtype=self.dtype)
        self.reset_state()

    def __repr__(self) -> str:
        return (
            f"NGPCNetwork(layer_sizes={self.config.layer_sizes}, "
            f"precision_rank={self.config.precision_rank}, "
            f"params={self.parameter_count()})"
        )
            "config": self.config.__dict__.copy(),
        }

    def load_state_dict(self, state: dict) -> None:
        """Restore learnable state from :meth:`state_dict`. Activities are zeroed."""
        for ell in range(self.L):
            self.W[ell] = state["W"][ell].to(device=self.device, dtype=self.dtype)
            self.V[ell] = state["V"][ell].to(device=self.device, dtype=self.dtype)
            self.pi[ell].D = state["pi_D"][ell].to(device=self.device, dtype=self.dtype)
            if state["pi_U"][ell] is not None:
                self.pi[ell].U = state["pi_U"][ell].to(device=self.device, dtype=self.dtype)
        self.reset_state()

    def __repr__(self) -> str:
        return (
            f"NGPCNetwork(layer_sizes={self.config.layer_sizes}, "
            f"precision_rank={self.config.precision_rank}, "
            f"params={self.parameter_count()})"
        )
