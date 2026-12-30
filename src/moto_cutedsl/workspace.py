"""Batched trajectory optimization workspace ownership and lifetime scopes.

Uses ``kCuteDSL.core.KernelWorkspace``, ``WorkspaceLifetime``, and ``binding_change``
to separate owned private ``self._*`` buffers across:
- ``WORLD``: static formulation/parameter bindings
- ``SOLVER``: trajectory state, control, cost, and constraint buffers
- ``CAPTURE``: CUDA-Graph-capture-scoped scratchpad buffers

Sealed inside ``[tool.kcutedsl].enforced_modules``: imports only stdlib and ``kCuteDSL``.
"""

from __future__ import annotations

from dataclasses import dataclass

from kCuteDSL.contracts import invariant
from kCuteDSL.core import (
    KernelSpec,
    KernelWorkspace,
    WorkspaceLifetime,
    binding_change,
    public_access,
    require_lifetime,
)
from kCuteDSL.types import CuteTensorLike


@invariant(lambda self: self.batch_size > 0, "batch_size must be positive")
@invariant(lambda self: self.horizon > 0, "horizon must be positive")
@invariant(lambda self: self.state_dim > 0, "state_dim must be positive")
@invariant(lambda self: self.input_dim > 0, "input_dim must be positive")
@invariant(lambda self: self.constraint_dim >= 0, "constraint_dim must be non-negative")
@dataclass(frozen=True)
class OptimizationWorkspaceSpec(KernelSpec):
    """Frozen dimensions for a batched ``ProblemFormulation`` workspace."""

    batch_size: int
    horizon: int
    state_dim: int
    input_dim: int
    constraint_dim: int = 0

    def validate(self) -> None:
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self.horizon <= 0:
            raise ValueError("horizon must be positive")
        if self.state_dim <= 0:
            raise ValueError("state_dim must be positive")
        if self.input_dim <= 0:
            raise ValueError("input_dim must be positive")
        if self.constraint_dim < 0:
            raise ValueError("constraint_dim must be non-negative")
        assert self.batch_size > 0
        assert self.horizon > 0
        assert self.state_dim > 0
        assert self.input_dim > 0
        assert self.constraint_dim >= 0


class WorldWorkspace(
    KernelWorkspace[OptimizationWorkspaceSpec],
    lifetime=WorkspaceLifetime.WORLD,
):
    """``WORLD``-lifetime owner of shared batched problem parameter buffers."""

    _params: CuteTensorLike

    def __init__(self, spec: OptimizationWorkspaceSpec, params: CuteTensorLike) -> None:
        super().__init__(spec)
        self._params = params

    @public_access
    def params(self) -> CuteTensorLike:
        """Return the batched problem parameter buffer."""
        return self._params


class SolverWorkspace(
    KernelWorkspace[OptimizationWorkspaceSpec],
    lifetime=WorkspaceLifetime.SOLVER,
):
    """``SOLVER``-lifetime owner of batched trajectory buffers."""

    _states: CuteTensorLike
    _controls: CuteTensorLike
    _costs: CuteTensorLike
    _constraints: CuteTensorLike

    def __init__(
        self,
        spec: OptimizationWorkspaceSpec,
        states: CuteTensorLike,
        controls: CuteTensorLike,
        costs: CuteTensorLike,
        constraints: CuteTensorLike,
    ) -> None:
        super().__init__(spec)
        self._states = states
        self._controls = controls
        self._costs = costs
        self._constraints = constraints

    @public_access
    def states(self) -> CuteTensorLike:
        """Return the batched state trajectory buffer."""
        return self._states

    @public_access
    def controls(self) -> CuteTensorLike:
        """Return the batched control sequence buffer."""
        return self._controls

    @public_access
    def costs(self) -> CuteTensorLike:
        """Return the batched cost buffer."""
        return self._costs

    @public_access
    def constraints(self) -> CuteTensorLike:
        """Return the batched constraint residual buffer."""
        return self._constraints


class CaptureWorkspace(
    KernelWorkspace[OptimizationWorkspaceSpec],
    lifetime=WorkspaceLifetime.CAPTURE,
):
    """``CAPTURE``-lifetime owner of CUDA-Graph-scoped scratchpad buffers."""

    _scratch: CuteTensorLike

    def __init__(self, spec: OptimizationWorkspaceSpec, scratch: CuteTensorLike) -> None:
        super().__init__(spec)
        self._scratch = scratch

    @public_access
    def scratch(self) -> CuteTensorLike:
        """Return the capture-scoped scratchpad buffer."""
        return self._scratch


class OptimizationWorkspace(
    KernelWorkspace[OptimizationWorkspaceSpec],
    lifetime=WorkspaceLifetime.SOLVER,
    conditional="_world_params _capture_scratch",
):
    """Unified batched workspace aggregating private buffers across lifetimes.

    Required ``SOLVER`` buffers are validated on every ``binding_change(...)``
    transaction; optional ``WORLD`` / ``CAPTURE`` bindings may be rebound or
    unbound inside a transaction with automatic reverse-order rollback on error.
    """

    _world_params: CuteTensorLike
    _solver_states: CuteTensorLike
    _solver_controls: CuteTensorLike
    _solver_costs: CuteTensorLike
    _solver_constraints: CuteTensorLike
    _capture_scratch: CuteTensorLike

    def __init__(
        self,
        spec: OptimizationWorkspaceSpec,
        *,
        solver_states: CuteTensorLike,
        solver_controls: CuteTensorLike,
        solver_costs: CuteTensorLike,
        solver_constraints: CuteTensorLike,
        world_params: CuteTensorLike | None = None,
        capture_scratch: CuteTensorLike | None = None,
    ) -> None:
        super().__init__(spec)
        self._solver_states = solver_states
        self._solver_controls = solver_controls
        self._solver_costs = solver_costs
        self._solver_constraints = solver_constraints
        if world_params is not None:
            self._world_params = world_params
        if capture_scratch is not None:
            self._capture_scratch = capture_scratch

    @public_access
    def solver_states(self) -> CuteTensorLike:
        """Return the batched state trajectory buffer."""
        return self._solver_states

    @public_access
    def solver_controls(self) -> CuteTensorLike:
        """Return the batched control sequence buffer."""
        return self._solver_controls

    @public_access
    def solver_costs(self) -> CuteTensorLike:
        """Return the batched cost buffer."""
        return self._solver_costs

    @public_access
    def solver_constraints(self) -> CuteTensorLike:
        """Return the batched constraint residual buffer."""
        return self._solver_constraints

    @public_access
    def world_params(self) -> CuteTensorLike | None:
        """Return the optional ``WORLD``-lifetime parameter buffer if bound."""
        return getattr(self, "_world_params", None)

    @public_access
    def capture_scratch(self) -> CuteTensorLike | None:
        """Return the optional ``CAPTURE``-lifetime scratch buffer if bound."""
        return getattr(self, "_capture_scratch", None)


__all__ = [
    "CaptureWorkspace",
    "OptimizationWorkspace",
    "OptimizationWorkspaceSpec",
    "SolverWorkspace",
    "WorkspaceLifetime",
    "WorldWorkspace",
    "binding_change",
    "require_lifetime",
]
