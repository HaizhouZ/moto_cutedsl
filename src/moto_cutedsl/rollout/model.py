"""Sealed ``ForwardRollout`` / primal recovery strategy layer (zero ``torch`` imports).

Provides 5 orthogonal rollout/recovery strategies with explicit fail-closed
compatibility contracts against ``BackwardPassBlockElimination`` and dynamics kind:
1. ``SimultaneousStepRollout``: direct ``x + alpha*dx, u + alpha*du``.
2. ``PlainLinearRollout``: linear forward recurrence ``du = K*dx + k, dx' = A*dx + B*du + d``.
3. ``ProjectedLinearRollout``: Hippo-style **null-space projection + range-space correction**
   (NOT box clipping): ``dy_proj = P_N dy_raw - A^T (A A^T)^{-1} r`` where
   ``P_N = I - A^T (A A^T)^{-1} A``.
4. ``NonlinearOpenLoopRollout``: open-loop integration ``x_{t+1} = f(x_t, u_t + alpha*du_t)``.
5. ``NonlinearClosedLoopRollout``: iLQR/DDP feedback ``u_hat = u + alpha*k + K*(x_hat - x)``.
"""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from kCuteDSL.contracts import ContractBase, ViolationError

from moto_cutedsl.model import ParallelAffineScan


@dataclass(frozen=True)
class RolloutCapabilities(ContractBase):
    """Explicit compatibility declarations for a ``ForwardRollout`` strategy."""

    requires_feedback_gains: bool
    requires_explicit_dynamics: bool
    supports_projection: bool


class ForwardRollout(ContractBase):
    """Abstract forward rollout / primal recovery strategy."""

    @abstractmethod
    def capabilities(self) -> RolloutCapabilities: ...

    def validate_compatibility(
        self,
        *,
        backward_pass_kind: str,
        dynamics_kind: str,
    ) -> None:
        """Fail closed with ``ViolationError`` on incompatible backward-pass or dynamics pairs."""
        caps = self.capabilities()
        valid_bp = {"riccati", "block_cyclic", "dense"}
        valid_dyn = {"explicit", "implicit"}
        if backward_pass_kind not in valid_bp:
            raise ViolationError(
                f"Unknown backward_pass_kind {backward_pass_kind!r}; expected one of {valid_bp}"
            )
        if dynamics_kind not in valid_dyn:
            raise ViolationError(
                f"Unknown dynamics_kind {dynamics_kind!r}; expected one of {valid_dyn}"
            )
        if caps.requires_feedback_gains and backward_pass_kind != "riccati":
            raise ViolationError(
                f"{type(self).__name__} requires feedback gains (K_t, k_t) from "
                f"'riccati' backward pass; incompatible with {backward_pass_kind!r}."
            )
        if caps.requires_explicit_dynamics and dynamics_kind != "explicit":
            raise ViolationError(
                f"{type(self).__name__} requires explicit dynamics f(x_t, u_t); "
                f"incompatible with {dynamics_kind!r} dynamics."
            )

    @abstractmethod
    def recover(
        self,
        *,
        x: Any,
        u: Any,
        dx: Any,
        du: Any,
        alpha: float = 1.0,
        gains_K: Any = None,
        gains_k: Any = None,
        A: Any = None,
        B: Any = None,
        d: Any = None,
        u_bounds: tuple[float, float] | None = None,
        x_bounds: tuple[float, float] | None = None,
        dynamics_fn: Callable[[Any, Any], Any] | None = None,
    ) -> tuple[Any, Any]:
        """Recover trial trajectory ``(x_new, u_new)`` according to this rollout strategy."""


class SimultaneousStepRollout(ForwardRollout, ContractBase):
    """Direct simultaneous update: ``x + alpha * dx, u + alpha * du``."""

    def capabilities(self) -> RolloutCapabilities:
        return RolloutCapabilities(
            requires_feedback_gains=False,
            requires_explicit_dynamics=False,
            supports_projection=False,
        )

    def recover(
        self,
        *,
        x: Any,
        u: Any,
        dx: Any,
        du: Any,
        alpha: float = 1.0,
        gains_K: Any = None,
        gains_k: Any = None,
        A: Any = None,
        B: Any = None,
        d: Any = None,
        u_bounds: tuple[float, float] | None = None,
        x_bounds: tuple[float, float] | None = None,
        dynamics_fn: Callable[[Any, Any], Any] | None = None,
    ) -> tuple[Any, Any]:
        _ = (gains_K, gains_k, A, B, d, u_bounds, x_bounds, dynamics_fn)
        return x + alpha * dx, u + alpha * du


class PlainLinearRollout(ForwardRollout, ContractBase):
    """Linear forward recurrence: ``du = K dx + k, dx' = A dx + B du + d``."""

    def capabilities(self) -> RolloutCapabilities:
        return RolloutCapabilities(
            requires_feedback_gains=False,
            requires_explicit_dynamics=False,
            supports_projection=False,
        )

    def recover(
        self,
        *,
        x: Any,
        u: Any,
        dx: Any,
        du: Any,
        alpha: float = 1.0,
        gains_K: Any = None,
        gains_k: Any = None,
        A: Any = None,
        B: Any = None,
        d: Any = None,
        u_bounds: tuple[float, float] | None = None,
        x_bounds: tuple[float, float] | None = None,
        dynamics_fn: Callable[[Any, Any], Any] | None = None,
    ) -> tuple[Any, Any]:
        _ = (u_bounds, x_bounds, dynamics_fn)
        if A is None or B is None:
            return x + alpha * dx, u + alpha * du
        batch, horizon, nx = int(B.shape[0]), int(B.shape[1]), int(B.shape[2])
        bt = batch * horizon
        nu = int(B.shape[3])
        d_vec = d if d is not None else B.new_zeros((batch, horizon, nx))
        if gains_K is not None and gains_k is not None:
            # Closed-loop affine recurrence: dx_{t+1} = (A + B K) dx_t + (B k + d)
            a_eff = A + (B.reshape(bt, nx, nu) @ gains_K.reshape(bt, nu, nx)).reshape(
                batch, horizon, nx, nx
            )
            b_eff = (B.reshape(bt, nx, nu) @ gains_k.reshape(bt, nu, 1)).squeeze(-1).reshape(
                batch, horizon, nx
            ) + d_vec
            dx_out = ParallelAffineScan.scan_tensors(a_eff, b_eff, dx[:, 0])
            du_out = (gains_K.reshape(bt, nu, nx) @ dx_out[:, :horizon].reshape(bt, nx, 1)).squeeze(
                -1
            ).reshape(batch, horizon, nu) + gains_k
        else:
            # Open-loop affine recurrence: dx_{t+1} = A dx_t + (B du + d)
            b_eff = (B.reshape(bt, nx, nu) @ du.reshape(bt, nu, 1)).squeeze(-1).reshape(
                batch, horizon, nx
            ) + d_vec
            dx_out = ParallelAffineScan.scan_tensors(A, b_eff, dx[:, 0])
            du_out = du
        return x + alpha * dx_out, u + alpha * du_out


class NullSpaceProjector(ContractBase):
    """Single-source-of-truth orthogonal null-space + range-space projection operator.

    Given linearized equality constraints ``A_eq dy + res_eq = 0``, computes:
        ``dy_proj = P_N dy_raw - A_eq^T (A_eq A_eq^T)^{-1} res_eq``
                  = ``dy_raw - A_eq^T (A_eq A_eq^T)^{-1} (A_eq dy_raw + res_eq)``
    where ``P_N = I - A_eq^T (A_eq A_eq^T)^{-1} A_eq``.
    """

    @staticmethod
    def unwrap(handle: Any) -> Any:
        fn = getattr(handle, "unwrap", None)
        return fn() if callable(fn) else handle

    @staticmethod
    def project(
        backend: Any,
        *,
        dy_raw: Any,
        A_eq: Any,
        res_eq: Any,
        reg: float = 0.0,
    ) -> Any:
        if backend is None:
            raise ViolationError("NullSpaceProjector.project requires a BlockLinalgBackend.")
        unwrap = NullSpaceProjector.unwrap
        wrap: Any = type(dy_raw)
        dy_t = unwrap(dy_raw)
        A_t = unwrap(A_eq)
        r_t = unwrap(res_eq)
        ne = int(A_t.shape[1])
        dev = backend.device_of(dy_raw)

        e = unwrap(backend.bmm(wrap(A_t), wrap(dy_t.unsqueeze(-1)))).squeeze(-1) + r_t
        gram = unwrap(backend.bmm(wrap(A_t), wrap(A_t.transpose(-1, -2))))
        if reg != 0.0:
            eye_e = unwrap(backend.eye(ne, dtype="float64", device=dev)).unsqueeze(0)
            gram = gram + reg * eye_e
        w = unwrap(backend.solve(wrap(gram), wrap(e)))
        corr = unwrap(backend.bmm(wrap(A_t.transpose(-1, -2)), wrap(w.unsqueeze(-1)))).squeeze(-1)
        return wrap(dy_t - corr)


class ProjectedLinearRollout(ForwardRollout, ContractBase):
    """Hippo-style linearized constraint **null-space projection** recovery.

    NOT box clipping: delegates to ``NullSpaceProjector.project(...)`` so the
    projection operator is shared with ``SubBlockSolver.null_space_project(...)``.
    """

    def __init__(self, backend: Any = None) -> None:
        super().__init__()
        self._backend = backend

    def capabilities(self) -> RolloutCapabilities:
        return RolloutCapabilities(
            requires_feedback_gains=False,
            requires_explicit_dynamics=False,
            supports_projection=True,
        )

    def project_null_space(
        self,
        *,
        dy_raw: Any,
        A_eq: Any,
        res_eq: Any,
        reg: float = 0.0,
    ) -> Any:
        """Project ``dy_raw`` onto ``A_eq dy + res_eq = 0`` via ``NullSpaceProjector``."""
        return NullSpaceProjector.project(
            self._backend,
            dy_raw=dy_raw,
            A_eq=A_eq,
            res_eq=res_eq,
            reg=reg,
        )

    def recover(
        self,
        *,
        x: Any,
        u: Any,
        dx: Any,
        du: Any,
        alpha: float = 1.0,
        gains_K: Any = None,
        gains_k: Any = None,
        A: Any = None,
        B: Any = None,
        d: Any = None,
        u_bounds: tuple[float, float] | None = None,
        x_bounds: tuple[float, float] | None = None,
        dynamics_fn: Callable[[Any, Any], Any] | None = None,
    ) -> tuple[Any, Any]:
        _ = (gains_K, gains_k, u_bounds, x_bounds, dynamics_fn, B)
        if A is None or d is None or self._backend is None:
            raise ViolationError(
                "ProjectedLinearRollout.recover requires linearized constraint Jacobian (A), "
                "residual (d), and a BlockLinalgBackend for null-space projection."
            )
        unwrap = NullSpaceProjector.unwrap
        wrap: Any = type(x)
        x_shape = x.shape
        u_shape = u.shape
        batch = int(x_shape[0])
        dx_flat = (alpha * unwrap(dx)).reshape(batch, -1)
        du_flat = (alpha * unwrap(du)).reshape(batch, -1)
        n_x = int(dx_flat.shape[1])
        dy_raw = unwrap(self._backend.cat((wrap(dx_flat), wrap(du_flat)), dim=-1))
        dy_proj = unwrap(
            self.project_null_space(dy_raw=wrap(dy_raw), A_eq=A, res_eq=wrap(alpha * unwrap(d)))
        )
        dx_proj = dy_proj[:, :n_x].reshape(x_shape)
        du_proj = dy_proj[:, n_x:].reshape(u_shape)
        return x + dx_proj, u + du_proj


class NonlinearOpenLoopRollout(ForwardRollout, ContractBase):
    """Open-loop nonlinear integration: ``x_{t+1} = f(x_t, u_t + alpha * du_t)``."""

    def capabilities(self) -> RolloutCapabilities:
        return RolloutCapabilities(
            requires_feedback_gains=False,
            requires_explicit_dynamics=True,
            supports_projection=False,
        )

    def recover(
        self,
        *,
        x: Any,
        u: Any,
        dx: Any,
        du: Any,
        alpha: float = 1.0,
        gains_K: Any = None,
        gains_k: Any = None,
        A: Any = None,
        B: Any = None,
        d: Any = None,
        u_bounds: tuple[float, float] | None = None,
        x_bounds: tuple[float, float] | None = None,
        dynamics_fn: Callable[[Any, Any], Any] | None = None,
    ) -> tuple[Any, Any]:
        _ = (dx, gains_K, gains_k, A, B, d, x_bounds)
        if dynamics_fn is None:
            raise ViolationError("NonlinearOpenLoopRollout requires an explicit dynamics_fn.")
        horizon = int(u.shape[1])
        x_hat = x.clone()
        u_hat = u + alpha * du
        if u_bounds is not None:
            u_hat = u_hat.clamp(min=u_bounds[0], max=u_bounds[1])
        for t in range(horizon):
            x_hat[:, t + 1] = dynamics_fn(x_hat[:, t], u_hat[:, t])
        return x_hat, u_hat


class NonlinearClosedLoopRollout(ForwardRollout, ContractBase):
    """iLQR/DDP closed-loop nonlinear rollout: ``u_hat = u + alpha*k + K*(x_hat - x)``."""

    def capabilities(self) -> RolloutCapabilities:
        return RolloutCapabilities(
            requires_feedback_gains=True,
            requires_explicit_dynamics=True,
            supports_projection=False,
        )

    def recover(
        self,
        *,
        x: Any,
        u: Any,
        dx: Any,
        du: Any,
        alpha: float = 1.0,
        gains_K: Any = None,
        gains_k: Any = None,
        A: Any = None,
        B: Any = None,
        d: Any = None,
        u_bounds: tuple[float, float] | None = None,
        x_bounds: tuple[float, float] | None = None,
        dynamics_fn: Callable[[Any, Any], Any] | None = None,
    ) -> tuple[Any, Any]:
        _ = (dx, du, A, B, d, x_bounds)
        if dynamics_fn is None:
            raise ViolationError("NonlinearClosedLoopRollout requires an explicit dynamics_fn.")
        if gains_K is None or gains_k is None:
            raise ViolationError(
                "NonlinearClosedLoopRollout requires feedback gains (gains_K, gains_k)."
            )
        horizon = int(u.shape[1])
        x_hat = x.clone()
        u_hat = u.clone()
        for t in range(horizon):
            delta_x = x_hat[:, t] - x[:, t]
            u_t = (
                u[:, t]
                + alpha * gains_k[:, t]
                + (gains_K[:, t] @ delta_x.unsqueeze(-1)).squeeze(-1)
            )
            if u_bounds is not None:
                u_t = u_t.clamp(min=u_bounds[0], max=u_bounds[1])
            u_hat[:, t] = u_t
            x_hat[:, t + 1] = dynamics_fn(x_hat[:, t], u_t)
        return x_hat, u_hat


__all__ = [
    "ForwardRollout",
    "NonlinearClosedLoopRollout",
    "NonlinearOpenLoopRollout",
    "NullSpaceProjector",
    "PlainLinearRollout",
    "ProjectedLinearRollout",
    "RolloutCapabilities",
    "SimultaneousStepRollout",
]
