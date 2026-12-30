"""Immutable compile-time specification for the Hippo/Moto SQP+IPM+projection solver.

Reference:
    Haizhou Zhao, Ludovic Righetti, Majid Khadiv,
    "Hippo: High-Performance Interior-Point and Projection-Based Solver for
    Generic Constrained Trajectory Optimization", arXiv:2603.00871.
"""

from __future__ import annotations

from dataclasses import dataclass

from kCuteDSL.contracts import invariant
from kCuteDSL.core import KernelSpec


@invariant(lambda self: self.batch_size > 0, "batch_size must be positive")
@invariant(lambda self: self.horizon > 0, "horizon must be positive")
@invariant(lambda self: self.state_dim > 0, "state_dim must be positive")
@invariant(lambda self: self.input_dim > 0, "input_dim must be positive")
@invariant(lambda self: self.eq_dim >= 0, "eq_dim must be non-negative")
@invariant(lambda self: self.ineq_dim > 0, "ineq_dim must be positive")
@invariant(lambda self: self.max_sqp_iters > 0, "max_sqp_iters must be positive")
@invariant(lambda self: self.mu_init > 0.0, "mu_init must be positive")
@invariant(
    lambda self: 0.0 < self.mu_min <= self.mu_init,
    "mu_min must satisfy 0 < mu_min <= mu_init",
)
@invariant(
    lambda self: 0.0 < self.mu_shrink < 1.0,
    "mu_shrink must be strictly between 0 and 1",
)
@invariant(
    lambda self: 0.0 < self.barrier_factor < 1.0,
    "barrier_factor must be strictly between 0 and 1",
)
@invariant(lambda self: self.eq_tol > 0.0, "eq_tol must be positive")
@invariant(lambda self: self.ineq_tol > 0.0, "ineq_tol must be positive")
@invariant(lambda self: self.stat_tol > 0.0, "stat_tol must be positive")
@invariant(
    lambda self: 0.0 < self.fraction_to_boundary < 1.0,
    "fraction_to_boundary must be strictly between 0 and 1",
)
@invariant(
    lambda self: 1 <= self.block_size <= 1024,
    "block_size must be in [1, 1024]",
)
@dataclass(frozen=True)
class SqpIpmSpec(KernelSpec):
    """Frozen solver and barrier hyperparameters for batched Hippo/Moto SQP."""

    batch_size: int = 4
    horizon: int = 10
    state_dim: int = 4
    input_dim: int = 2
    eq_dim: int = 48
    ineq_dim: int = 40
    max_sqp_iters: int = 50
    mu_init: float = 1.0
    mu_min: float = 1e-8
    mu_shrink: float = 0.5
    barrier_factor: float = 0.2
    eq_tol: float = 1e-4
    ineq_tol: float = 1e-5
    stat_tol: float = 1e-3
    fraction_to_boundary: float = 0.995
    block_size: int = 128

    def validate(self) -> None:
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self.horizon <= 0:
            raise ValueError("horizon must be positive")
        if self.state_dim <= 0:
            raise ValueError("state_dim must be positive")
        if self.input_dim <= 0:
            raise ValueError("input_dim must be positive")
        if self.eq_dim < 0:
            raise ValueError("eq_dim must be non-negative")
        if self.ineq_dim <= 0:
            raise ValueError("ineq_dim must be positive")
        if self.max_sqp_iters <= 0:
            raise ValueError("max_sqp_iters must be positive")
        if self.mu_init <= 0.0:
            raise ValueError("mu_init must be positive")
        if not (0.0 < self.mu_min <= self.mu_init):
            raise ValueError("mu_min must satisfy 0 < mu_min <= mu_init")
        if not (0.0 < self.mu_shrink < 1.0):
            raise ValueError("mu_shrink must be strictly between 0 and 1")
        if not (0.0 < self.barrier_factor < 1.0):
            raise ValueError("barrier_factor must be strictly between 0 and 1")
        if self.eq_tol <= 0.0:
            raise ValueError("eq_tol must be positive")
        if self.ineq_tol <= 0.0:
            raise ValueError("ineq_tol must be positive")
        if self.stat_tol <= 0.0:
            raise ValueError("stat_tol must be positive")
        if not (0.0 < self.fraction_to_boundary < 1.0):
            raise ValueError("fraction_to_boundary must be strictly between 0 and 1")
        if not (1 <= self.block_size <= 1024):
            raise ValueError("block_size must be in [1, 1024]")
        assert self.batch_size > 0
        assert 0.0 < self.mu_min <= self.mu_init
        assert 0.0 < self.mu_shrink < 1.0
        assert 0.0 < self.barrier_factor < 1.0
        assert 0.0 < self.fraction_to_boundary < 1.0
