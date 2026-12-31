"""Sealed Hippo/Moto SQP + Interior-Point + Projection CuTe DSL operator package.

Reference:
    Haizhou Zhao, Ludovic Righetti, Majid Khadiv,
    "Hippo: High-Performance Interior-Point and Projection-Based Solver for
    Generic Constrained Trajectory Optimization", arXiv:2603.00871.
"""

from __future__ import annotations

from moto_cutedsl.optimizers.sqp.components import IpmBarrierComponent
from moto_cutedsl.optimizers.sqp.kernel import AotSqpIpmF64Kernel, SqpIpmKernel
from moto_cutedsl.optimizers.sqp.spec import SqpIpmSpec
from moto_cutedsl.optimizers.sqp.workspace import SqpIpmWorkspace

__all__ = [
    "AotSqpIpmF64Kernel",
    "IpmBarrierComponent",
    "SqpIpmKernel",
    "SqpIpmSpec",
    "SqpIpmWorkspace",
]
