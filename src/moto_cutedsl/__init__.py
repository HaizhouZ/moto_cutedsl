"""``moto_cutedsl``: Sealed batched trajectory optimization framework on ``kCuteDSL``."""

from __future__ import annotations

from moto_cutedsl.backward_pass import (
    StackedBucketInput,
    StackedChainInput,
)
from moto_cutedsl.constraint_handling import (
    ConstraintHandlingSpec,
)
from moto_cutedsl.globalization import (
    FilterLineSearchGlobalization,
    MeritBacktrackGlobalization,
    TrustRegionGlobalization,
)
from moto_cutedsl.model import (
    ConstraintExpr,
    EdgeEqualityFunc,
    OCPBuilder,
    OCPGraph,
    OCPGraphEdge,
    ProblemEdge,
    ProblemFormulation,
    ProblemNode,
    StateView,
    SymVar,
    VariableSpec,
)
from moto_cutedsl.optimizers.fused import (
    ExecutionDispatchPlan,
    HardwareSpec,
    ScheduleAutotuner,
    ScheduleDefaults,
    ScheduleOptimizer,
)
from moto_cutedsl.optimizers.results import (
    OptimizationResult,
)
from moto_cutedsl.rollout import (
    NonlinearClosedLoopRollout,
    NonlinearOpenLoopRollout,
    PlainLinearRollout,
    ProjectedLinearRollout,
    SimultaneousStepRollout,
)
from moto_cutedsl.solver import (
    CompiledFactorGraph,
    FactorConstraint,
    FactorExpr,
    FactorFieldVar,
    FactorGraph,
    FactorNode,
    FactorSolution,
    FactorVar,
    FactorVarSeq,
    FactorVarSlice,
    LqOptimizer,
    SolverConfig,
)

__all__ = [
    "CompiledFactorGraph",
    "ConstraintExpr",
    "ConstraintHandlingSpec",
    "EdgeEqualityFunc",
    "ExecutionDispatchPlan",
    "FactorConstraint",
    "FactorExpr",
    "FactorFieldVar",
    "FactorGraph",
    "FactorNode",
    "FactorSolution",
    "FactorVar",
    "FactorVarSeq",
    "FactorVarSlice",
    "FilterLineSearchGlobalization",
    "HardwareSpec",
    "LqOptimizer",
    "MeritBacktrackGlobalization",
    "NonlinearClosedLoopRollout",
    "NonlinearOpenLoopRollout",
    "OCPBuilder",
    "OCPGraph",
    "OCPGraphEdge",
    "OptimizationResult",
    "PlainLinearRollout",
    "ProblemEdge",
    "ProblemFormulation",
    "ProblemNode",
    "ProjectedLinearRollout",
    "ScheduleAutotuner",
    "ScheduleDefaults",
    "ScheduleOptimizer",
    "SimultaneousStepRollout",
    "SolverConfig",
    "StackedBucketInput",
    "StackedChainInput",
    "StateView",
    "SymVar",
    "TrustRegionGlobalization",
    "VariableSpec",
]


def __dir__() -> list[str]:
    """Expose strictly the curated public API in ``dir(moto_cutedsl)`` (PEP 562)."""
    return sorted(__all__)
