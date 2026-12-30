"""Optimizer family packages and unified result accessors for ``cuteOpt``."""

from __future__ import annotations

from cuteOpt.optimizers.results import (
    BatchItemResult,
    ConvergenceMetrics,
    NodeLayoutEntry,
    NodeResult,
    OCPGraphEdgeResult,
    OCPGraphResult,
    OptimizationResult,
)

__all__ = [
    "BatchItemResult",
    "ConvergenceMetrics",
    "NodeLayoutEntry",
    "NodeResult",
    "OCPGraphEdgeResult",
    "OCPGraphResult",
    "OptimizationResult",
]
