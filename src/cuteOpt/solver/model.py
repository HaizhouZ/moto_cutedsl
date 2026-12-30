"""Unified top-level sealed ``LqOptimizer`` composing specs, solvers, and globalization."""

from __future__ import annotations

from kCuteDSL.contracts import ContractBase
from kCuteDSL.types import CuteStreamLike, CuteTensorLike

from cuteOpt.constraint_handling import ConstraintHandlingSpec
from cuteOpt.globalization import MeritBacktrackGlobalization
from cuteOpt.lqoc import SubBlockSolver
from cuteOpt.model import (
    BackwardPassBlockElimination,
    BlockLinalgBackend,
    Globalization,
    LQOCSubBlockSolver,
    Optimizer,
    ProblemFormulation,
)
from cuteOpt.optimizers.results import OptimizationResult
from cuteOpt.optimizers.sqp import SqpIpmKernel, SqpIpmSpec


class LqOptimizer(Optimizer, ContractBase):
    """Unified top-level ``Optimizer`` driven by ``ConstraintHandlingSpec`` + ``Globalization``.

    Hippo, PMM, and ImplicitPDIPM exist purely as ``ConstraintHandlingSpec`` presets
    (no redundant per-algorithm optimizer subclasses).
    """

    def __init__(
        self,
        spec: SqpIpmSpec,
        formulation: ProblemFormulation,
        *,
        backend: BlockLinalgBackend | None = None,
        constraint_handling: ConstraintHandlingSpec | None = None,
        lqoc_solver: LQOCSubBlockSolver | None = None,
        globalization: Globalization | None = None,
        kernel: SqpIpmKernel | None = None,
        backward_pass: BackwardPassBlockElimination | None = None,
    ) -> None:
        super().__init__()
        spec.validate()
        self._spec = spec
        self._formulation = formulation
        self._constraint_handling = (
            constraint_handling
            if constraint_handling is not None
            else ConstraintHandlingSpec.nullspace_ipm()
        )
        self._lqoc: LQOCSubBlockSolver = (
            lqoc_solver
            if lqoc_solver is not None
            else SubBlockSolver(
                spec,
                formulation,
                backend=backend,
                constraint_handling=self._constraint_handling,
                kernel=kernel,
                backward_pass=backward_pass,
            )
        )
        self._backend = backend if backend is not None else getattr(self._lqoc, "backend", None)
        self._globalization: Globalization | None = globalization
        self._last_result: OptimizationResult | None = None
        self._steps = 0
        self._converged = False

    def _stream(self, stream: CuteStreamLike | None) -> CuteStreamLike:
        if self._backend is not None:
            return self._backend.current_stream(stream)
        return 0 if stream is None else stream

    def step(
        self,
        formulation: ProblemFormulation,
        *,
        stream: CuteStreamLike,
    ) -> None:
        if formulation.batch_size != self._formulation.batch_size:
            raise ValueError(
                f"formulation batch_size {formulation.batch_size} != {self._formulation.batch_size}"
            )
        cu_stream = self._stream(stream)
        step = self._lqoc.compute_step(stream=cu_stream)
        self._lqoc.apply_step(step, 1.0, 1.0, stream=cu_stream)
        self._steps += 1
        metrics = self._lqoc.evaluate_current(stream=cu_stream)
        self._converged = self._lqoc.is_converged(metrics)
        res = self._lqoc.build_result(
            iterations=self._steps,
            converged=self._converged,
            metrics=metrics,
        )
        assert isinstance(res, OptimizationResult)
        self._last_result = res

    def solve(self, *, stream: CuteStreamLike | None = None) -> OptimizationResult:
        cu_stream = self._stream(stream)
        glob = (
            self._globalization
            if self._globalization is not None
            else MeritBacktrackGlobalization()
        )
        res = glob.run(
            self._lqoc,
            max_iters=self._spec.max_sqp_iters,
            stream=cu_stream,
        )
        assert isinstance(res, OptimizationResult)
        self._last_result = res
        self._steps = res.metrics.iterations
        self._converged = res.is_converged()
        return res

    def result(self) -> OptimizationResult:
        if self._last_result is not None:
            return self._last_result
        cu_stream = self._stream(None)
        metrics = self._lqoc.evaluate_current(stream=cu_stream)
        res = self._lqoc.build_result(
            iterations=self._steps,
            converged=self._lqoc.is_converged(metrics),
            metrics=metrics,
        )
        assert isinstance(res, OptimizationResult)
        return res

    def best_control(self) -> CuteTensorLike:
        return self.result().primal

    def best_cost(self) -> CuteTensorLike:
        return self.result().cost

    def num_steps(self) -> int:
        return self._steps

    @property
    def gpu_kernel_launches(self) -> int:
        return self._lqoc.gpu_kernel_launches()

    @property
    def inspected_nodes(self) -> tuple[str, ...]:
        return self._lqoc.inspected_nodes()

    @property
    def reduced_nullspace_calls(self) -> int:
        return int(getattr(self._lqoc, "reduced_nullspace_calls", 0))

    @property
    def null_space_projection_calls(self) -> int:
        return int(getattr(self._lqoc, "null_space_projection_calls", 0))

    @property
    def last_proj_res(self) -> float:
        return float(getattr(self._lqoc, "last_proj_res", 0.0))


__all__ = ["LqOptimizer"]
