# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Planned
- Experiment 2: few-shot learning (Omniglot, miniImageNet)
- Experiment 3: generative modeling
- Spike-based variant
- Theorem 3 derivation document (score-matching equivalence)

## [0.1.0] — 2026-05-24

### Added
- `NGPCNetwork`: continuous-time three-timescale predictive coding network
  with strictly local updates.
- `Precision`: low-rank-plus-diagonal precision matrix with online updates.
- `BackpropMLP`, `VanillaPC` baselines.
- Free-energy and prediction-error utilities (`ngpc.core.free_energy`).
- Lyapunov-property and weight-alignment metrics (`ngpc.utils.metrics`).
- Experiment 1: condition-number scan (`experiments/exp1_condition_number/`).
- Comprehensive test suite (`tests/`), including Lyapunov property checks
  that verify the cornerstone of the theory.
- Documentation: `README.md`, `CONTRIBUTING.md`, `docs/theory.md`.
- CI: GitHub Actions running tests and lint on every push.
