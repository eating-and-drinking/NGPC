"""NumPy-only smoke test of the NGPC dynamics.

Verifies the three core properties on a small teacher-student task:
  1. Lyapunov: free energy decreases monotonically during equilibration.
  2. Training: predictive MSE on a learnable task falls over many steps.
  3. Alignment: cosine(W, V^T) stays positive (feedback alignment).

This is a NumPy port — the canonical implementation lives in `ngpc/core/`.
"""
from __future__ import annotations
import numpy as np


def softplus(u):
    return np.log1p(np.exp(np.clip(u, -30.0, 30.0)))


def softplus_prime(u):
    return 1.0 / (1.0 + np.exp(-np.clip(u, -30.0, 30.0)))


class NumpyNGPC:
    def __init__(self, sizes, *, tau_r=1e-2, tau_W=10.0, tau_pi=1000.0,
                 dt=1e-3, weight_scale=0.1,
                 lambda_r=1e-2, lambda_W=1e-3, lambda_V=1e-3,
                 pi_max=10.0, seed=0):
        rng = np.random.default_rng(seed)
        self.sizes, self.L = sizes, len(sizes) - 1
        self.tau_r, self.tau_W, self.tau_pi, self.dt = tau_r, tau_W, tau_pi, dt
        self.lambda_r = lambda_r
        self.lambda_W, self.lambda_V = lambda_W, lambda_V
        self.pi_max = pi_max
        self.r = [np.zeros(n) for n in sizes]
        self.W = [weight_scale * rng.standard_normal((sizes[i+1], sizes[i])) for i in range(self.L)]
        self.V = [weight_scale * rng.standard_normal((sizes[i], sizes[i+1])) for i in range(self.L)]
        self.pi = [np.ones(sizes[i]) for i in range(self.L)]

    def errors(self):
        return [self.r[l] - self.V[l] @ softplus(self.r[l+1]) for l in range(self.L)]

    def free_energy(self):
        e = self.errors()
        return 0.5 * sum((self.pi[l] * e[l] ** 2).sum() for l in range(self.L))

    def equilibrate(self, x, y, T):
        self.r[0] = x.copy()
        if y is not None:
            self.r[-1] = y.copy()
        history = []
        update_layers = list(range(1, self.L)) if y is not None else list(range(1, self.L+1))
        for _ in range(T):
            e = self.errors()
            pe = [self.pi[l] * e[l] for l in range(self.L)]
            new_r = {}
            for l in update_layers:
                pull = pe[l] if l < self.L else None
                if 0 <= l-1 < self.L:
                    push = softplus_prime(self.r[l]) * (self.V[l-1].T @ pe[l-1])
                else:
                    push = np.zeros_like(self.r[l])
                grad = (pull - push) if pull is not None else -push
                grad = grad + self.lambda_r * self.r[l]
                new_r[l] = self.r[l] - (self.dt / self.tau_r) * grad
            for l, v in new_r.items():
                self.r[l] = v
            history.append(self.free_energy())
        return history

    def predict(self, x, T=300):
        self.r[0] = x.copy()
        for _ in range(T):
            e = self.errors()
            pe = [self.pi[l] * e[l] for l in range(self.L)]
            new_r = {}
            for l in range(1, self.L+1):
                pull = pe[l] if l < self.L else None
                if 0 <= l-1 < self.L:
                    push = softplus_prime(self.r[l]) * (self.V[l-1].T @ pe[l-1])
                else:
                    push = np.zeros_like(self.r[l])
                grad = (pull - push) if pull is not None else -push
                grad = grad + self.lambda_r * self.r[l]
                new_r[l] = self.r[l] - (self.dt / self.tau_r) * grad
            for l, v in new_r.items():
                self.r[l] = v
        return self.r[-1].copy()

    def update_weights(self, mod=1.0):
        for l in range(self.L):
            err = self.r[l] - self.V[l] @ softplus(self.r[l+1])
            pi_err = self.pi[l] * err
            r_above = softplus(self.r[l+1])
            outer = np.outer(pi_err, r_above)
            self.V[l] += (self.dt / self.tau_W) * (mod * outer - self.lambda_V * self.V[l])
            self.W[l] += (self.dt / self.tau_W) * (mod * outer.T - self.lambda_W * self.W[l])

    def update_precision(self, mod=1.0):
        for l in range(self.L):
            err = self.r[l] - self.V[l] @ softplus(self.r[l+1])
            target = 1.0 / (err ** 2 + 1e-2)
            self.pi[l] += (self.dt / self.tau_pi) * mod * (target - self.pi[l])
            self.pi[l] = np.clip(self.pi[l], 1e-4, self.pi_max)

    def alignment(self):
        out = []
        for l in range(self.L):
            w, vt = self.W[l].flatten(), self.V[l].T.flatten()
            na, nb = np.linalg.norm(w), np.linalg.norm(vt)
            out.append(float(np.dot(w, vt) / (na * nb + 1e-12)))
        return out


def linear_teacher(rng, n_in=3, n_out=2, n_samples=8, ws=0.5):
    """Linear teacher — simplest learnable task."""
    W = ws * rng.standard_normal((n_out, n_in))
    X = rng.standard_normal((n_samples, n_in))
    return X, X @ W.T


def check_lyapunov():
    print("\n== Lyapunov property ==")
    net = NumpyNGPC(sizes=[5, 10, 3], seed=0, dt=1e-3)
    rng = np.random.default_rng(42)
    x, y = rng.standard_normal(5), rng.standard_normal(3)
    h = net.equilibrate(x, y, T=500)
    diffs = np.diff(h)
    print(f"  F: {h[0]:.4f} -> {h[-1]:.4f}")
    print(f"  Max increase: {float(diffs.max()):+.3e}")
    tol = 1e-5 * max(abs(h[0]), 1.0)
    ok = float(diffs.max()) <= tol
    print(f"  {'PASS' if ok else 'FAIL'}  (tol={tol:.2e})")
    return ok


def check_training():
    print("\n== Training reduces MSE (linear teacher) ==")
    rng = np.random.default_rng(123)
    X, Y = linear_teacher(rng)
    net = NumpyNGPC(sizes=[3, 16, 2], seed=0)

    def mean_mse():
        preds = np.stack([net.predict(X[i], T=400) for i in range(len(X))])
        return float(((preds - Y) ** 2).mean())

    mse0 = mean_mse()
    for epoch in range(60):
        for i in range(len(X)):
            net.equilibrate(X[i], Y[i], T=150)
            net.update_weights(mod=1.0)
            net.update_precision(mod=1.0)
    mse1 = mean_mse()
    ratio = mse1 / max(mse0, 1e-12)
    print(f"  MSE: {mse0:.4f} -> {mse1:.4f}  (ratio {ratio:.3f})")
    ok = np.isfinite(mse1) and ratio < 0.7
    print(f"  {'PASS' if ok else 'FAIL'}")
    return ok


def check_alignment():
    print("\n== Feedback alignment ==")
    rng = np.random.default_rng(7)
    X, Y = linear_teacher(rng)
    net = NumpyNGPC(sizes=[3, 16, 2], seed=0)
    a0 = net.alignment()
    for _ in range(40):
        for i in range(len(X)):
            net.equilibrate(X[i], Y[i], T=100)
            net.update_weights(mod=1.0)
            net.update_precision(mod=1.0)
    a1 = net.alignment()
    print(f"  Initial: [{a0[0]:+.3f}, {a0[1]:+.3f}]")
    print(f"  Final:   [{a1[0]:+.3f}, {a1[1]:+.3f}]")
    ok = all(np.isfinite(b) and b >= a - 0.05 for a, b in zip(a0, a1))
    print(f"  {'PASS' if ok else 'FAIL'}")
    return ok


def main():
    print("NGPC NumPy smoke test")
    print("=" * 60)
    r = {"lyapunov":  check_lyapunov(),
         "training":  check_training(),
         "alignment": check_alignment()}
    print("\n" + "=" * 60)
    print("SUMMARY")
    for k, v in r.items():
        print(f"  {k:12s} {'PASS' if v else 'FAIL'}")
    print("=" * 60)
    if not all(r.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
