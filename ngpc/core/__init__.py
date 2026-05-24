"""Core NGPC algorithm: network, precision, free energy, activations."""

from ngpc.core.activations import softplus, softplus_prime
from ngpc.core.free_energy import free_energy, layer_errors
from ngpc.core.network import NGPCNetwork
from ngpc.core.precision import Precision

__all__ = [
    "NGPCNetwork",
    "Precision",
    "free_energy",
    "layer_errors",
    "softplus",
    "softplus_prime",
]
