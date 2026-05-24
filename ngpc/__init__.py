"""NGPC: Natural-Gradient Predictive Coding.

A biologically-plausible learning algorithm that implicitly performs
natural gradient descent on a score-matching objective via strictly
local, continuous-time dynamics.

Public API
----------
NGPCNetwork
    Main learning algorithm.
Precision
    Low-rank-plus-diagonal precision matrix with online updates.
free_energy
    Compute the variational free energy of an NGPC network.
set_seed
    Set all RNG seeds for reproducibility.

References
----------
See ``docs/theory.md`` for the mathematical framework.
"""

from ngpc._version import __version__
from ngpc.core.activations import softplus, softplus_prime
from ngpc.core.free_energy import free_energy
from ngpc.core.network import NGPCNetwork
from ngpc.core.precision import Precision
from ngpc.utils.seeds import set_seed

__all__ = [
    "__version__",
    "NGPCNetwork",
    "Precision",
    "free_energy",
    "set_seed",
    "softplus",
    "softplus_prime",
]
