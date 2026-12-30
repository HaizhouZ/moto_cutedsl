"""Owned buffer workspace for the batched Hippo/Moto SQP+IPM+projection solver."""

from __future__ import annotations

from kCuteDSL.core import (
    GMemRead,
    GMemReadWrite,
    KernelWorkspace,
    WorkspaceLifetime,
    public_access,
)
from kCuteDSL.types import F32, CuteTensorLike

from moto_cutedsl.optimizers.sqp.spec import SqpIpmSpec


class SqpIpmWorkspace(
    KernelWorkspace[SqpIpmSpec],
    lifetime=WorkspaceLifetime.SOLVER,
):
    """Exclusive ``MoveOnly`` owner of batched primal, slack, dual, barrier, and step buffers.

    All underlying tensors are stored strictly in private ``self._*`` attributes and
    exposed solely via ``@public_access`` typed capability views.
    """

    _primal: CuteTensorLike
    _duals_eq: CuteTensorLike
    _slacks: CuteTensorLike
    _duals_ineq: CuteTensorLike
    _barrier_mu: CuteTensorLike
    _step_primal: CuteTensorLike
    _step_duals_eq: CuteTensorLike
    _step_slacks: CuteTensorLike
    _step_duals_ineq: CuteTensorLike
    _alpha_p: CuteTensorLike
    _alpha_d: CuteTensorLike
    _comp_gap: CuteTensorLike
    _cost: CuteTensorLike

    def __init__(
        self,
        spec: SqpIpmSpec,
        *,
        primal: CuteTensorLike,
        duals_eq: CuteTensorLike,
        slacks: CuteTensorLike,
        duals_ineq: CuteTensorLike,
        barrier_mu: CuteTensorLike,
        step_primal: CuteTensorLike,
        step_duals_eq: CuteTensorLike,
        step_slacks: CuteTensorLike,
        step_duals_ineq: CuteTensorLike,
        alpha_p: CuteTensorLike,
        alpha_d: CuteTensorLike,
        comp_gap: CuteTensorLike,
        cost: CuteTensorLike,
    ) -> None:
        super().__init__(spec)
        self._primal = primal
        self._duals_eq = duals_eq
        self._slacks = slacks
        self._duals_ineq = duals_ineq
        self._barrier_mu = barrier_mu
        self._step_primal = step_primal
        self._step_duals_eq = step_duals_eq
        self._step_slacks = step_slacks
        self._step_duals_ineq = step_duals_ineq
        self._alpha_p = alpha_p
        self._alpha_d = alpha_d
        self._comp_gap = comp_gap
        self._cost = cost

    @public_access
    def primal(self) -> GMemReadWrite[F32]:
        """Return read-write capability view of batched primal decision variables."""
        return GMemReadWrite(self._primal)

    @public_access
    def duals_eq(self) -> GMemReadWrite[F32]:
        """Return read-write capability view of batched equality multipliers ``lam``."""
        return GMemReadWrite(self._duals_eq)

    @public_access
    def slacks(self) -> GMemReadWrite[F32]:
        """Return read-write capability view of batched inequality slacks ``s > 0``."""
        return GMemReadWrite(self._slacks)

    @public_access
    def duals_ineq(self) -> GMemReadWrite[F32]:
        """Return read-write capability view of batched inequality duals ``z > 0``."""
        return GMemReadWrite(self._duals_ineq)

    @public_access
    def barrier_mu(self) -> GMemReadWrite[F32]:
        """Return read-write capability view of per-problem adaptive barrier ``mu``."""
        return GMemReadWrite(self._barrier_mu)

    @public_access
    def step_primal(self) -> GMemRead[F32]:
        """Return read-only view of primal Newton direction ``dy``."""
        return GMemRead(self._step_primal)

    @public_access
    def step_duals_eq(self) -> GMemRead[F32]:
        """Return read-only view of equality multiplier direction ``dlam``."""
        return GMemRead(self._step_duals_eq)

    @public_access
    def step_slacks(self) -> GMemRead[F32]:
        """Return read-only view of slack direction ``ds``."""
        return GMemRead(self._step_slacks)

    @public_access
    def step_duals_ineq(self) -> GMemRead[F32]:
        """Return read-only view of inequality dual direction ``dz``."""
        return GMemRead(self._step_duals_ineq)

    @public_access
    def alpha_p(self) -> GMemRead[F32]:
        """Return read-only view of per-problem primal fraction-to-boundary step size."""
        return GMemRead(self._alpha_p)

    @public_access
    def alpha_d(self) -> GMemRead[F32]:
        """Return read-only view of per-problem dual fraction-to-boundary step size."""
        return GMemRead(self._alpha_d)

    @public_access
    def comp_gap(self) -> GMemRead[F32]:
        """Return read-only view of per-problem complementarity gap."""
        return GMemRead(self._comp_gap)

    @public_access
    def cost(self) -> GMemRead[F32]:
        """Return read-only capability view of per-problem objective costs."""
        return GMemRead(self._cost)

    @public_access
    def primal_handle(self) -> CuteTensorLike:
        """Return the raw primal tensor handle for host ``Optimizer`` reporting."""
        return self._primal

    @public_access
    def cost_handle(self) -> CuteTensorLike:
        """Return the raw cost tensor handle for host ``Optimizer`` reporting."""
        return self._cost
