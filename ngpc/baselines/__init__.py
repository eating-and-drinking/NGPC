"""Baseline learning algorithms for benchmarking NGPC.

Includes:

- :class:`BackpropMLP`: Standard multi-layer perceptron trained with
  backpropagation (the canonical baseline).
- :class:`VanillaPC`: Plain predictive coding with scalar precisions (i.e.
  NGPC in the degenerate ``Π = I`` limit). Useful for ablating the
  natural-gradient effect.
"""

from ngpc.baselines.backprop import BackpropMLP
from ngpc.baselines.predictive_coding import VanillaPC

__all__ = ["BackpropMLP", "VanillaPC"]
