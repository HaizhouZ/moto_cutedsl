"""Sealed orthogonal ``ConstraintHandling`` package for ``cuteOpt``."""

from __future__ import annotations

from cuteOpt.constraint_handling.model import (
    BarrierUpdate,
    ConstraintHandlingSpec,
    EqualityHandling,
    ExplicitIpm,
    FractionToBoundary,
    ImplicitIpm,
    InequalityHandling,
    NullSpaceProjection,
    ParamUpdate,
    PiqpParamUpdate,
    PmmEquality,
    PmmInequality,
    PmmParamUpdate,
    ProximalParamUpdate,
)

__all__ = [
    "BarrierUpdate",
    "ConstraintHandlingSpec",
    "EqualityHandling",
    "ExplicitIpm",
    "FractionToBoundary",
    "ImplicitIpm",
    "InequalityHandling",
    "NullSpaceProjection",
    "ParamUpdate",
    "PiqpParamUpdate",
    "PmmEquality",
    "PmmInequality",
    "PmmParamUpdate",
    "ProximalParamUpdate",
]
