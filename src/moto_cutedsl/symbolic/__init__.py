"""Optional CasADi / CuSADi2 symbolic modeling frontend for ``moto_cutedsl``.

Strictly a pluggable frontend adapter that lowers symbolic expressions into the existing
backend-agnostic ``ProblemFormulation`` / ``OCPGraph`` small-func contracts.
Zero CasADi/CuSADi2 concepts leak into core solver/backward-pass/constraint-handling layers.
"""

from __future__ import annotations

from moto_cutedsl.symbolic.kernel import (
    SUPPORTED_CASADI_OPCODES as SUPPORTED_CASADI_OPCODES,
    Cusadi2BytecodeKernel as Cusadi2BytecodeKernel,
    Cusadi2KernelSpec as Cusadi2KernelSpec,
)
from moto_cutedsl.symbolic.model import (
    Cusadi2PlanExporter as Cusadi2PlanExporter,
    Cusadi2PlanRuntime as Cusadi2PlanRuntime,
    PrecomputePlan,
    SymbolicBoundary as SymbolicBoundary,
    SymbolicConstraint,
    SymbolicCost,
    SymbolicDynamics,
    SymbolicEdgeConstraint,
    SymbolicImplicitDynamics,
    SymbolicOcpBuilder,
    SymbolicTerminalCost as SymbolicTerminalCost,
)

__all__ = [
    "PrecomputePlan",
    "SymbolicConstraint",
    "SymbolicCost",
    "SymbolicDynamics",
    "SymbolicEdgeConstraint",
    "SymbolicImplicitDynamics",
    "SymbolicOcpBuilder",
]
