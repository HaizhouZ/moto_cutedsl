"""Shared non-assignable component helpers for the fused/persistent CuTe DSL kernels."""

from __future__ import annotations

from kCuteDSL.core import KernelComponent
from kCuteDSL.dsl import cute, cutlass

from moto_cutedsl.optimizers.fused.spec import FusedPipelineSpec


class FusedMathComponent(KernelComponent[FusedPipelineSpec]):
    """Pure device-side barrier/positivity helpers (auto-frozen after ``__init__``)."""

    def __init__(self, spec: FusedPipelineSpec) -> None:
        super().__init__(spec)

    @cute.jit
    def positive_update(
        self,
        val: float,
        alpha: float,
        step: float,
    ) -> float:
        eps = cutlass.Float32(1e-12)
        updated = val + alpha * step
        return eps if updated < eps else updated

    @cute.jit
    def adaptive_barrier_next(
        self,
        mu: float,
        gap: float,
    ) -> float:
        floor_v = cutlass.Float32(self.spec.mu_min)
        shrunk = cutlass.Float32(self.spec.mu_shrink) * mu
        scaled_gap = cutlass.Float32(self.spec.barrier_factor) * (
            gap if gap > cutlass.Float32(0.0) else cutlass.Float32(0.0)
        )
        cand = shrunk if shrunk < scaled_gap else scaled_gap
        return floor_v if cand < floor_v else cand


__all__ = ["FusedMathComponent"]
