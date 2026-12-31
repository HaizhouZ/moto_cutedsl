"""``moto_cutedsl``: Sealed batched trajectory optimization framework on ``kCuteDSL``."""

from __future__ import annotations

from moto_cutedsl.backward_pass import (
    StackedBucketInput,
    StackedChainInput,
)
from moto_cutedsl.constraint_handling import (
    AdaptiveLoqoBarrier,
    BarrierUpdate,
    ConstraintHandlingSpec,
    ExplicitIpm,
    GondzioBarrier,
    ImplicitIpm,
    MehrotraBarrier,
    MonotoneBarrier,
    NullSpaceProjection,
    PiqpInequality,
    PiqpParamUpdate,
    PmmEquality,
    PmmInequality,
    PmmParamUpdate,
    SocpConeHandling,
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
    CompiledConstrainedGraph,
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
    "AdaptiveLoqoBarrier",
    "BarrierUpdate",
    "CompiledConstrainedGraph",
    "CompiledFactorGraph",
    "ConstraintExpr",
    "ConstraintHandlingSpec",
    "EdgeEqualityFunc",
    "ExecutionDispatchPlan",
    "ExplicitIpm",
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
    "GondzioBarrier",
    "HardwareSpec",
    "ImplicitIpm",
    "LqOptimizer",
    "MehrotraBarrier",
    "MeritBacktrackGlobalization",
    "MonotoneBarrier",
    "NonlinearClosedLoopRollout",
    "NonlinearOpenLoopRollout",
    "NullSpaceProjection",
    "OCPBuilder",
    "OCPGraph",
    "OCPGraphEdge",
    "OptimizationResult",
    "PiqpInequality",
    "PiqpParamUpdate",
    "PlainLinearRollout",
    "PmmEquality",
    "PmmInequality",
    "PmmParamUpdate",
    "ProblemEdge",
    "ProblemFormulation",
    "ProblemNode",
    "ProjectedLinearRollout",
    "ScheduleAutotuner",
    "ScheduleDefaults",
    "ScheduleOptimizer",
    "SimultaneousStepRollout",
    "SocpConeHandling",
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
