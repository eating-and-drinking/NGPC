"""Centralized seed control for reproducible experiments.

NGPC experiments are sensitive to initialization in the way every continuous
dynamical system is. We provide a single :func:`set_seed` entry point that
seeds Python's random, NumPy, and PyTorch (CPU + CUDA), plus configures
deterministic algorithms when possible.
"""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def set_seed(seed: int, *, deterministic: bool = False) -> None:
    """Seed all RNGs in the standard scientific-Python stack.

    Parameters
    ----------
    seed
        The integer seed to apply.
    deterministic
        If True, also configure PyTorch's deterministic algorithms. This
        can slow training but guarantees bit-exact reproducibility on the
        same hardware/CUDA version.
    """
    if seed < 0:
        raise ValueError(f"seed must be non-negative, got {seed}")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        # Required for some PyTorch deterministic kernels.
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
