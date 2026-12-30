"""Stateless Hippo/Moto interior-point barrier and primal-dual update component."""

from __future__ import annotations

from kCuteDSL.core import KernelComponent
from kCuteDSL.dsl import cute, cutlass

from moto_cutedsl.optimizers.sqp.spec import SqpIpmSpec


class IpmBarrierComponent(KernelComponent[SqpIpmSpec]):
    """Device-side adaptive barrier update, positivity guard, and primal-dual step math.

    Operates purely on scalar values with zero post-construction mutation.
    """

    def __init__(self, spec: SqpIpmSpec) -> None:
        super().__init__(spec)

    @cute.jit
    def adaptive_barrier_next(self, mu: float, gap: float) -> float:
        """Compute ``max(mu_min, min(mu_shrink * mu, barrier_factor * gap))``."""
        mu_min = cutlass.Float32(self.spec.mu_min)
        mu_shrunk = mu * cutlass.Float32(self.spec.mu_shrink)
        gap_scaled = gap * cutlass.Float32(self.spec.barrier_factor)
        best = mu_shrunk if mu_shrunk < gap_scaled else gap_scaled
        return mu_min if best < mu_min else best

    @cute.jit
    def positive_update(
        self,
        val: float,
        alpha: float,
        delta: float,
    ) -> float:
        """Apply damped primal/dual update guarding strict positivity ``> 0``."""
        floor = cutlass.Float32(1e-12)
        nxt = val + alpha * delta
        return floor if nxt < floor else nxt
