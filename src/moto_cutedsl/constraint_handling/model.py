"""Sealed orthogonal ``ConstraintHandling`` abstractions (Equality x Inequality).

Decomposes constraint handling into two orthogonal axes plus shared IPM utilities:
- **Shared IPM**: ``BarrierUpdate`` (adaptive shrink / Mehrotra centering) &
  ``FractionToBoundary`` (strict positivity guard ``s > 0, z > 0``)
- **Equality**: ``NullSpaceProjection`` | ``PmmEquality`` (PMM proximal AL)
- **Inequality**: ``ExplicitIpm`` | ``ImplicitIpm`` (Mehrotra) | ``PmmInequality`` (PMM)
"""

from __future__ import annotations

from abc import abstractmethod
from dataclasses import dataclass, replace
from typing import Any

from kCuteDSL.contracts import ContractBase

from moto_cutedsl.model import ParallelAffineScan, SymmetricLdltSolver
from moto_cutedsl.rollout import NullSpaceProjector


class _TensorOps(ContractBase):
    @staticmethod
    def unwrap(handle: Any) -> Any:
        fn = getattr(handle, "unwrap", None)
        return fn() if callable(fn) else handle


class ParamUpdate(ContractBase):
    """Abstract parameter-update rule unifying IPM barrier ``mu`` and PMM ``(delta, rho)``."""

    @abstractmethod
    def next_param(self, current: Any, metric: Any) -> Any:
        """Compute updated regularization/barrier parameter from ``current`` and ``metric``."""


class PmmParamUpdate(ParamUpdate, ContractBase):
    """Aligator-style tolerance-gated PMM/AL parameter update (peer to ``BarrierUpdate``).

    Maintains penalty parameter ``mu`` (weight ``rho = 1/mu``) and violation tolerance ``eta``:
    - If ``theta <= eta``: keep ``mu``, tighten ``eta <- max(eta_min, eta * mu**beta_eta)``,
      and set ``update_multipliers = True``.
    - If ``theta > eta``: shrink ``mu <- max(mu_min, gamma_mu * mu)``, update
      ``eta <- max(eta_min, eta_init * mu**alpha_eta)``, and set ``update_multipliers = False``.
    """

    def __init__(
        self,
        *,
        mu_init: float = 0.1,
        mu_min: float = 1e-8,
        gamma_mu: float = 0.1,
        eta_init: float = 0.1,
        eta_min: float = 1e-8,
        alpha_eta: float = 0.1,
        beta_eta: float = 0.9,
    ) -> None:
        super().__init__()
        if mu_init <= 0.0 or mu_min <= 0.0:
            raise ValueError("PmmParamUpdate mu parameters must be > 0")
        if not (0.0 < gamma_mu < 1.0):
            raise ValueError(f"gamma_mu must be in (0, 1), got {gamma_mu}")
        if eta_init <= 0.0 or eta_min <= 0.0:
            raise ValueError("PmmParamUpdate eta parameters must be > 0")
        self._mu = float(mu_init)
        self._mu_min = float(mu_min)
        self._gamma_mu = float(gamma_mu)
        self._eta_init = float(eta_init)
        self._eta = float(eta_init)
        self._eta_min = float(eta_min)
        self._alpha_eta = float(alpha_eta)
        self._beta_eta = float(beta_eta)
        self._last_update_multipliers = False

    @property
    def mu(self) -> float:
        return self._mu

    @property
    def rho(self) -> float:
        return 1.0 / self._mu

    @property
    def eta(self) -> float:
        return self._eta

    @property
    def last_update_multipliers(self) -> bool:
        return self._last_update_multipliers

    def step(self, violation: float) -> tuple[float, float, bool]:
        """Execute one Aligator tolerance-gated update returning ``(mu, eta, update_mult)``."""
        theta = max(float(violation), 0.0)
        if theta <= self._eta:
            self._eta = max(self._eta_min, self._eta * (self._mu**self._beta_eta))
            self._last_update_multipliers = True
        else:
            self._mu = max(self._mu_min, self._gamma_mu * self._mu)
            self._eta = max(self._eta_min, self._eta_init * (self._mu**self._alpha_eta))
            self._last_update_multipliers = False
        return self._mu, self._eta, self._last_update_multipliers

    def next_param(self, current: Any, metric: Any) -> Any:
        """Implement ``ParamUpdate.next_param`` returning updated penalty ``mu``."""
        if current is not None:
            self._mu = max(self._mu_min, float(current))
        mu_new, _, _ = self.step(float(metric))
        return mu_new


class ProximalParamUpdate(ParamUpdate, ContractBase):
    """Adaptive proximal/penalty parameter update rule for PMM ``(delta, rho)``."""

    def __init__(self, *, param_min: float = 1e-10, scale: float = 1e-2) -> None:
        super().__init__()
        if param_min <= 0.0:
            raise ValueError(f"param_min must be > 0, got {param_min}")
        if scale <= 0.0:
            raise ValueError(f"scale must be > 0, got {scale}")
        self._param_min = float(param_min)
        self._scale = float(scale)

    @property
    def param_min(self) -> float:
        return self._param_min

    def next_param(self, current: Any, metric: Any) -> Any:
        """Compute ``max(param_min, min(current, scale * max(metric, 0)))``."""
        return max(self._param_min, min(float(current), self._scale * max(float(metric), 0.0)))


class BarrierUpdate(ParamUpdate, ContractBase):
    """Base IPM barrier-update policy (``ParamUpdate`` specialization for IPM).

    Subclasses encode valid algorithm combinations polymorphically so illegal
    combinations (e.g. monotone barrier + Mehrotra centering) are unrepresentable:
    - :class:`MonotoneBarrier`: classic IPOPT Fiacco-McCormick continuation.
    - :class:`AdaptiveLoqoBarrier`: LOQO proportional adaptive shrink.
    - :class:`MehrotraBarrier`: Mehrotra predictor-corrector centering.
    - :class:`GondzioBarrier`: Gondzio Multiple Centrality Corrections (MCC).
    """

    def __init__(
        self,
        *,
        mu_min: float = 1e-8,
        mu_shrink: float = 0.2,
        barrier_factor: float = 0.2,
    ) -> None:
        super().__init__()
        if mu_min <= 0.0:
            raise ValueError(f"mu_min must be > 0, got {mu_min}")
        if not (0.0 < mu_shrink < 1.0):
            raise ValueError(f"mu_shrink must be in (0, 1), got {mu_shrink}")
        if not (0.0 < barrier_factor < 1.0):
            raise ValueError(f"barrier_factor must be in (0, 1), got {barrier_factor}")
        self._mu_min = float(mu_min)
        self._mu_shrink = float(mu_shrink)
        self._barrier_factor = float(barrier_factor)

    @property
    def mu_min(self) -> float:
        return self._mu_min

    @property
    def mu_shrink(self) -> float:
        return self._mu_shrink

    @property
    def barrier_factor(self) -> float:
        return self._barrier_factor

    def uses_mehrotra(self) -> bool:
        """Return ``True`` if this barrier strategy uses Mehrotra predictor-corrector."""
        return False

    def mcc_steps(self) -> int:
        """Return maximum Gondzio Multiple Centrality Corrections (MCC) per iteration."""
        return 0

    def requires_barrier_kkt_err(self) -> bool:
        """Return ``True`` if :meth:`next_mu` requires per-batch ``barrier_kkt_err``."""
        return False

    @classmethod
    def from_spec(cls, spec: Any) -> BarrierUpdate:
        return cls(
            mu_min=spec.mu_min,
            mu_shrink=spec.mu_shrink,
            barrier_factor=spec.barrier_factor,
        )

    def next_mu(self, mu: Any, comp_gap: Any, *, barrier_kkt_err: Any = None) -> Any:
        """Compute next barrier parameter (default: LOQO adaptive proportional shrink)."""
        _ = barrier_kkt_err
        mu_t = _TensorOps.unwrap(mu)
        gap_t = _TensorOps.unwrap(comp_gap)
        mu_floor = mu_t.new_full(mu_t.shape, self._mu_min)
        shrunk = (self._mu_shrink * mu_t).minimum(self._barrier_factor * gap_t.clamp_min(0.0))
        return mu_floor.maximum(shrunk)

    def next_param(self, current: Any, metric: Any) -> Any:
        """Implement ``ParamUpdate.next_param`` via :meth:`next_mu`."""
        return self.next_mu(current, metric)

    def mehrotra_mu(self, gap: Any, gap_aff: Any) -> Any:
        """Compute Mehrotra predictor-corrector barrier target ``mu_corr``."""
        gap_t = _TensorOps.unwrap(gap)
        gap_aff_t = _TensorOps.unwrap(gap_aff)
        cent = ((gap_aff_t / gap_t.clamp_min(1e-12)) ** 3).clamp(0.0, 0.5)
        mu_floor = gap_t.new_full(gap_t.shape, self._mu_min)
        return mu_floor.maximum((cent * gap_t).minimum(self._barrier_factor * gap_t))

    def initial_mu(self, s: Any, z: Any, *, eps: float = 1e-4) -> Any:
        """Estimate initial barrier parameter from strictly positive slacks and duals."""
        s_t = _TensorOps.unwrap(s).clamp_min(eps)
        z_t = _TensorOps.unwrap(z).clamp_min(eps)
        return (s_t * z_t).mean(dim=1).clamp_min(max(self._mu_min, eps * eps))


class MonotoneBarrier(BarrierUpdate, ContractBase):
    """Classic IPOPT / Fiacco-McCormick monotone barrier continuation.

    Holds ``mu`` fixed while ``E_mu > kappa_eps * mu``; otherwise shrinks via
    ``max(mu_min, min(kappa_mu * mu, mu ** theta_mu))``. Has no Mehrotra option.
    """

    def __init__(
        self,
        *,
        mu_min: float = 1e-8,
        kappa_mu: float = 0.2,
        theta_mu: float = 1.5,
        kappa_eps: float = 10.0,
    ) -> None:
        super().__init__(mu_min=mu_min, mu_shrink=kappa_mu, barrier_factor=kappa_mu)
        if not (0.0 < kappa_mu < 1.0):
            raise ValueError(f"kappa_mu must be in (0, 1), got {kappa_mu}")
        if not (1.0 < theta_mu < 2.0):
            raise ValueError(f"theta_mu must be in (1, 2), got {theta_mu}")
        if kappa_eps <= 0.0:
            raise ValueError(f"kappa_eps must be > 0, got {kappa_eps}")
        self._kappa_mu = float(kappa_mu)
        self._theta_mu = float(theta_mu)
        self._kappa_eps = float(kappa_eps)

    @property
    def kappa_mu(self) -> float:
        return self._kappa_mu

    @property
    def theta_mu(self) -> float:
        return self._theta_mu

    @property
    def kappa_eps(self) -> float:
        return self._kappa_eps

    def requires_barrier_kkt_err(self) -> bool:
        return True

    def next_mu(self, mu: Any, comp_gap: Any, *, barrier_kkt_err: Any = None) -> Any:
        _ = comp_gap
        if barrier_kkt_err is None:
            raise ValueError("MonotoneBarrier.next_mu() requires barrier_kkt_err")
        mu_t = _TensorOps.unwrap(mu)
        err_t = _TensorOps.unwrap(barrier_kkt_err)
        mu_floor = mu_t.new_full(mu_t.shape, self._mu_min)
        shrunk = (self._kappa_mu * mu_t).minimum(mu_t.clamp_min(self._mu_min) ** self._theta_mu)
        candidate = mu_floor.maximum(shrunk)
        should_shrink = err_t <= (self._kappa_eps * mu_t)
        return candidate.where(should_shrink, mu_t)


class AdaptiveLoqoBarrier(BarrierUpdate, ContractBase):
    """LOQO-style adaptive proportional barrier shrink without predictor-corrector."""


class MehrotraBarrier(BarrierUpdate, ContractBase):
    """Mehrotra probing predictor-corrector barrier policy (0 extra factorizations)."""

    def uses_mehrotra(self) -> bool:
        return True


class GondzioBarrier(MehrotraBarrier, ContractBase):
    """Gondzio Multiple Centrality Corrections (MCC) built on :class:`MehrotraBarrier`.

    Projects trial complementarity ``s_t * z_t`` into
    ``[beta_min * mu_corr, beta_max * mu_corr]`` using up to ``max_corrections``
    zero-refactorization RHS-only solves, accepting only when ``min(alpha_p, alpha_d)``
    improves by at least ``gamma_mcc``.
    """

    def __init__(
        self,
        *,
        max_corrections: int = 2,
        beta_min: float = 0.1,
        beta_max: float = 10.0,
        gamma_mcc: float = 0.1,
        mu_min: float = 1e-8,
        mu_shrink: float = 0.2,
        barrier_factor: float = 0.2,
    ) -> None:
        super().__init__(mu_min=mu_min, mu_shrink=mu_shrink, barrier_factor=barrier_factor)
        if max_corrections < 1:
            raise ValueError(f"max_corrections must be >= 1, got {max_corrections}")
        if not (0.0 < beta_min < 1.0):
            raise ValueError(f"beta_min must be in (0, 1), got {beta_min}")
        if beta_max <= 1.0:
            raise ValueError(f"beta_max must be > 1, got {beta_max}")
        if gamma_mcc < 0.0:
            raise ValueError(f"gamma_mcc must be >= 0, got {gamma_mcc}")
        self._max_corrections = int(max_corrections)
        self._beta_min = float(beta_min)
        self._beta_max = float(beta_max)
        self._gamma_mcc = float(gamma_mcc)

    @property
    def max_corrections(self) -> int:
        return self._max_corrections

    @property
    def beta_min(self) -> float:
        return self._beta_min

    @property
    def beta_max(self) -> float:
        return self._beta_max

    @property
    def gamma_mcc(self) -> float:
        return self._gamma_mcc

    def mcc_steps(self) -> int:
        return self._max_corrections


class FractionToBoundary(ContractBase):
    """Shared fraction-to-boundary step-size rule preserving ``s > 0`` and ``z > 0``."""

    def __init__(self, *, tau: float = 0.995) -> None:
        super().__init__()
        if not (0.0 < tau < 1.0):
            raise ValueError(f"fraction_to_boundary tau must be in (0, 1), got {tau}")
        self._tau = float(tau)

    @property
    def tau(self) -> float:
        return self._tau

    @classmethod
    def from_spec(cls, spec: Any) -> FractionToBoundary:
        return cls(tau=spec.fraction_to_boundary)

    def step_sizes(self, s: Any, z: Any, ds: Any, dz: Any) -> tuple[Any, Any]:
        """Compute per-batch ``(alpha_p, alpha_d)`` in ``(0, 1]`` keeping ``s, z > 0``."""
        s_t = _TensorOps.unwrap(s)
        z_t = _TensorOps.unwrap(z)
        ds_t = _TensorOps.unwrap(ds)
        dz_t = _TensorOps.unwrap(dz)
        inf_t = s_t.new_full(s_t.shape, float("inf"))
        neg_one = -s_t.new_ones(s_t.shape)
        ds_neg = ds_t.lt(0.0)
        dz_neg = dz_t.lt(0.0)
        ap_cand = ((-self._tau * s_t) / ds_t.where(ds_neg, neg_one)).where(ds_neg, inf_t)
        ad_cand = ((-self._tau * z_t) / dz_t.where(dz_neg, neg_one)).where(dz_neg, inf_t)
        return (
            ap_cand.min(dim=1).values.clamp_max(1.0),
            ad_cand.min(dim=1).values.clamp_max(1.0),
        )


class EqualityHandling(ContractBase):
    """Abstract equality-constraint handling strategy (uniform polymorphic ``solve_step``)."""

    @abstractmethod
    def kind(self) -> str: ...

    @abstractmethod
    def dual_reg(self, kkt_norm: float) -> float: ...

    def supports_stacked_bce(self) -> bool:
        """Whether this equality handler permits the fused stacked-BCE fast path."""
        return False

    def record_stacked_solve(self, proj_res: float = 0.0) -> None:
        """Record metrics for a stacked-BCE solve executed on behalf of this handler."""
        if proj_res < 0.0:
            raise ValueError("proj_res must be non-negative.")

    @abstractmethod
    def solve_step(
        self,
        backend: Any,
        nodes: list[Any],
        edges: list[Any],
        *,
        primal_reg: float = 0.0,
        dual_reg: float = 0.0,
        backward_pass: Any = None,
        record_residuals: bool = True,
    ) -> tuple[list[tuple[Any, Any]], list[Any], Any, Any]:
        """Solve equality-constrained node/edge block KKT system polymorphically."""

    def factor_and_solve_step(
        self,
        backend: Any,
        nodes: list[Any],
        edges: list[Any],
        *,
        primal_reg: float = 0.0,
        dual_reg: float = 0.0,
        backward_pass: Any = None,
        record_residuals: bool = True,
    ) -> tuple[tuple[list[tuple[Any, Any]], list[Any], Any, Any], Any]:
        """Factor once and solve; pair with :meth:`solve_step_with_factors` for Mehrotra/IR."""
        sol = self.solve_step(
            backend,
            nodes,
            edges,
            primal_reg=primal_reg,
            dual_reg=dual_reg,
            backward_pass=backward_pass,
            record_residuals=record_residuals,
        )
        return sol, (backend, primal_reg, dual_reg, backward_pass, record_residuals)

    def solve_step_with_factors(
        self,
        saved_factors: Any,
        nodes: list[Any],
        edges: list[Any],
    ) -> tuple[list[tuple[Any, Any]], list[Any], Any, Any]:
        """Solve a new RHS using factors saved by :meth:`factor_and_solve_step`."""
        backend, primal_reg, dual_reg, backward_pass, record_residuals = saved_factors
        return self.solve_step(
            backend,
            nodes,
            edges,
            primal_reg=primal_reg,
            dual_reg=dual_reg,
            backward_pass=backward_pass,
            record_residuals=record_residuals,
        )


class InequalityHandling(ContractBase):
    """Abstract inequality-constraint handling strategy."""

    @abstractmethod
    def kind(self) -> str: ...

    @abstractmethod
    def uses_mehrotra(self) -> bool: ...

    def mcc_steps(self) -> int:
        return 0

    @abstractmethod
    def primal_reg(self, kkt_norm: float) -> float: ...


class NullSpaceProjection(EqualityHandling, ContractBase):
    """True Range-Space + Null-Space reduced equality solver over ``NodeBlock``/``EdgeBlock``.

    Replaces post-hoc per-edge projection with an exact globally consistent decomposition:
    1. **Range-space particular step** ``dy_p = (dx_p, 0)`` satisfying ``A dy_p + r = 0``
       via forward local block solves ``J_dst dx_{p,t+1} = -(J_src dx_{p,t} + r_t)``.
    2. **Null-space reduced solve** for ``w = du`` on the tangent space ``A Z w = 0``
       with exact terminal-anchor multiplier sensitivity (only local ``(nu, nu)`` &
       ``(nx, nx)`` block solves — zero global dense KKT).
    3. **Recombination & adjoint multiplier recovery**: ``dy = dy_p + Z w`` and backward
       adjoint sweep solving ``H dy + g + A^T dlam = 0``.
    """

    def __init__(self, *, reg: float = 1e-10) -> None:
        super().__init__()
        self._reg = float(reg)
        self._reduced_nullspace_calls = 0
        self._last_particular_res = 0.0
        self._last_nullspace_res = 0.0

    @property
    def reduced_nullspace_calls(self) -> int:
        return self._reduced_nullspace_calls

    @property
    def last_particular_res(self) -> float:
        return self._last_particular_res

    @property
    def last_nullspace_res(self) -> float:
        return self._last_nullspace_res

    def kind(self) -> str:
        return "null_space_projection"

    def supports_stacked_bce(self) -> bool:
        return True

    def record_stacked_solve(self, proj_res: float = 0.0) -> None:
        if proj_res < 0.0:
            raise ValueError("proj_res must be non-negative.")
        self._reduced_nullspace_calls += 1
        self._last_particular_res = float(proj_res)

    def dual_reg(self, kkt_norm: float) -> float:
        _ = kkt_norm
        return self._reg

    def project(
        self,
        backend: Any,
        *,
        dy_raw: Any,
        A_eq: Any,
        res_eq: Any,
        reg: float | None = None,
    ) -> Any:
        """Local orthogonal projection utility (delegates to ``NullSpaceProjector.project``)."""
        return NullSpaceProjector.project(
            backend,
            dy_raw=dy_raw,
            A_eq=A_eq,
            res_eq=res_eq,
            reg=self._reg if reg is None else reg,
        )

    @staticmethod
    def normalize_edges(
        backend: Any,
        edges: list[Any],
        wrap: Any,
        nx: int,
    ) -> tuple[list[Any], list[Any], list[Any], list[Any]]:
        """Normalize explicit/implicit edges locally into ``x_{t+1} = A_t x_t + B_t u_t + d_t``.

        Batches homogeneous edges into a single ``backend.solve`` call (avoiding ``T``
        separate sequential LU factorizations).
        """
        unwrap = _TensorOps.unwrap
        horizon = len(edges)
        if horizon == 0:
            return [], [], [], []
        nu0 = int(unwrap(edges[0].J_u).shape[2])
        homog = all(
            int(unwrap(e.J_src).shape[1]) == nx
            and int(unwrap(e.J_dst).shape[1]) == nx
            and int(unwrap(e.J_u).shape[2]) == nu0
            for e in edges
        )
        if homog:
            jsrc_0 = unwrap(edges[0].J_src)
            batch = int(jsrc_0.shape[0])
            bt = batch * horizon
            jsrc_all = unwrap(
                backend.cat(tuple(wrap(unwrap(e.J_src).unsqueeze(1)) for e in edges), dim=1)
            ).reshape(bt, nx, nx)
            ju_all = unwrap(
                backend.cat(tuple(wrap(unwrap(e.J_u).unsqueeze(1)) for e in edges), dim=1)
            ).reshape(bt, nx, nu0)
            jdst_all = unwrap(
                backend.cat(tuple(wrap(unwrap(e.J_dst).unsqueeze(1)) for e in edges), dim=1)
            ).reshape(bt, nx, nx)
            res_all = unwrap(
                backend.cat(tuple(wrap(unwrap(e.res).unsqueeze(1)) for e in edges), dim=1)
            ).reshape(bt, nx, 1)
            rhs_all = unwrap(backend.cat((wrap(-jsrc_all), wrap(-ju_all), wrap(-res_all)), dim=-1))
            sol_all = unwrap(backend.solve(wrap(jdst_all), wrap(rhs_all)))
            a_t = sol_all[:, :, :nx].reshape(batch, horizon, nx, nx)
            b_t = sol_all[:, :, nx : nx + nu0].reshape(batch, horizon, nx, nu0)
            d_t = sol_all[:, :, nx + nu0].reshape(batch, horizon, nx)
            jdst_t = jdst_all.reshape(batch, horizon, nx, nx)
            return (
                [a_t[:, t] for t in range(horizon)],
                [b_t[:, t] for t in range(horizon)],
                [d_t[:, t] for t in range(horizon)],
                [jdst_t[:, t] for t in range(horizon)],
            )
        a_list: list[Any] = []
        b_list: list[Any] = []
        d_list: list[Any] = []
        jdst_list: list[Any] = []
        for e in edges:
            jsrc = unwrap(e.J_src)
            ju = unwrap(e.J_u)
            jdst = unwrap(e.J_dst)
            res = unwrap(e.res)
            nu = int(ju.shape[2])
            rhs_e = unwrap(backend.cat((wrap(-jsrc), wrap(-ju), wrap(-res.unsqueeze(-1))), dim=-1))
            sol_e = unwrap(backend.solve(wrap(jdst), wrap(rhs_e)))
            a_list.append(sol_e[:, :, :nx])
            b_list.append(sol_e[:, :, nx : nx + nu])
            d_list.append(sol_e[:, :, nx + nu])
            jdst_list.append(jdst)
        return a_list, b_list, d_list, jdst_list

    @staticmethod
    def _parallel_affine_scan(
        backend: Any,
        a_list: list[Any],
        b_list: list[Any],
        x0: Any,
        wrap: Any,
    ) -> list[Any]:
        """Delegate to shared :class:`ParallelAffineScan` (single source of truth)."""
        unwrap = _TensorOps.unwrap
        horizon = len(a_list)
        if horizon == 0:
            return [x0]
        a_seq = unwrap(backend.cat(tuple(wrap(a.unsqueeze(1)) for a in a_list), dim=1))
        b_seq = unwrap(backend.cat(tuple(wrap(b.unsqueeze(1)) for b in b_list), dim=1))
        x_traj = ParallelAffineScan.scan_tensors(a_seq, b_seq, x0)
        return [x_traj[:, t] for t in range(horizon + 1)]

    @staticmethod
    def range_space_particular(
        backend: Any,
        nodes: list[Any],
        a_list: list[Any],
        d_list: list[Any],
        wrap: Any,
    ) -> list[Any]:
        """Compute range-space particular trajectory ``dx_p`` via ``O(log T)`` prefix scan."""
        unwrap = _TensorOps.unwrap
        q0 = unwrap(nodes[0].Q)
        batch, nx = int(q0.shape[0]), int(q0.shape[1])
        dx_p0 = -unwrap(nodes[0].r_init) if nodes[0].has_init_anchor else q0.new_zeros((batch, nx))
        return NullSpaceProjection._parallel_affine_scan(backend, a_list, d_list, dx_p0, wrap)

    @staticmethod
    def apply_null_space_basis(
        backend: Any,
        a_list: list[Any],
        b_list: list[Any],
        w_list: list[Any],
        wrap: Any,
    ) -> list[Any]:
        """Apply null-space basis ``Z w`` via ``O(log T)`` parallel associative prefix scan."""
        unwrap = _TensorOps.unwrap
        horizon = len(a_list)
        batch, nx = int(a_list[0].shape[0]), int(a_list[0].shape[1])
        bt = batch * horizon
        nu = int(b_list[0].shape[2])
        b_all = unwrap(backend.cat(tuple(wrap(b.unsqueeze(1)) for b in b_list), dim=1)).reshape(
            bt, nx, nu
        )
        w_all = unwrap(backend.cat(tuple(wrap(w.unsqueeze(1)) for w in w_list), dim=1)).reshape(
            bt, nu, 1
        )
        bw_all = (
            unwrap(backend.bmm(wrap(b_all), wrap(w_all))).squeeze(-1).reshape(batch, horizon, nx)
        )
        x0 = a_list[0].new_zeros((batch, nx))
        return NullSpaceProjection._parallel_affine_scan(
            backend, a_list, [bw_all[:, t] for t in range(horizon)], x0, wrap
        )

    def solve_reduced_nullspace(
        self,
        backend: Any,
        nodes: list[Any],
        edges: list[Any],
        *,
        primal_reg: float = 0.0,
        dual_reg: float = 0.0,
        backward_pass: Any = None,
        record_residuals: bool = True,
    ) -> tuple[list[tuple[Any, Any]], list[Any], Any, Any]:
        """Exact Range-Space + Null-Space reduced solve over ``NodeBlock``/``EdgeBlock``."""
        unwrap = _TensorOps.unwrap
        horizon = len(edges)
        if len(nodes) != horizon + 1:
            raise ValueError(f"Expected {horizon + 1} nodes for {horizon} edges, got {len(nodes)}")
        wrap: Any = type(nodes[0].Q) if hasattr(nodes[0].Q, "unwrap") else (lambda t: t)
        q0 = unwrap(nodes[0].Q)
        batch, nx = int(q0.shape[0]), int(q0.shape[1])
        dev = q0.device
        eye_x = unwrap(backend.eye(nx, dtype="float64", device=dev)).unsqueeze(0)

        # Polymorphic fast path: if backward_pass natively handles non-zero edge residuals
        # (e.g., BlockCyclicElimination / HybridRiccatiBceBackwardPass), fuse the range-space
        # solve directly into backward_pass.solve_blocks(...) with zero separate prefix scan
        # and zero gradient shift.
        handles_fn = getattr(backward_pass, "handles_nonzero_residuals", None)
        if backward_pass is not None and callable(handles_fn) and handles_fn():
            node_steps_f, edge_dlams_f, dlam_init_f, dlam_term_f = backward_pass.solve_blocks(
                nodes, edges, primal_reg=primal_reg, dual_reg=dual_reg
            )
            self._last_particular_res = 0.0
            self._last_nullspace_res = 0.0
            self._reduced_nullspace_calls += 1
            return node_steps_f, edge_dlams_f, dlam_init_f, dlam_term_f

        a_list, b_list, d_list, jdst_list = NullSpaceProjection.normalize_edges(
            backend, edges, wrap, nx
        )

        # 1. Range-space particular solution dy_p = (dx_p, 0) satisfying A dy_p + r = 0
        dx_p = NullSpaceProjection.range_space_particular(backend, nodes, a_list, d_list, wrap)
        bt_e = batch * horizon
        jsrc_e = unwrap(
            backend.cat(tuple(wrap(unwrap(e.J_src).unsqueeze(1)) for e in edges), dim=1)
        ).reshape(bt_e, nx, nx)
        jdst_e = unwrap(
            backend.cat(tuple(wrap(unwrap(e.J_dst).unsqueeze(1)) for e in edges), dim=1)
        ).reshape(bt_e, nx, nx)
        res_e = unwrap(
            backend.cat(tuple(wrap(unwrap(e.res).unsqueeze(1)) for e in edges), dim=1)
        ).reshape(bt_e, nx)
        dx_p_all = unwrap(backend.cat(tuple(wrap(x.unsqueeze(1)) for x in dx_p), dim=1))
        res_p_all = (
            unwrap(
                backend.bmm(wrap(jsrc_e), wrap(dx_p_all[:, :horizon].reshape(bt_e, nx, 1)))
            ).squeeze(-1)
            + unwrap(backend.bmm(wrap(jdst_e), wrap(dx_p_all[:, 1:].reshape(bt_e, nx, 1)))).squeeze(
                -1
            )
            + res_e
        )
        if record_residuals:
            self._last_particular_res = float(res_p_all.abs().max().item())

        # If a block backward_pass (e.g., BlockCyclicElimination or RiccatiBackwardPass) is
        # supplied, solve the shifted zero-residual tangent/null-space subproblem with it:
        #   H dy_z + (H dy_p + g) + A^T dlam = 0,   A dy_z = 0
        # so dy = dy_p + dy_z and exact multipliers dlam satisfy the original KKT system.
        if backward_pass is not None:
            nu0 = int(unwrap(nodes[0].R).shape[1]) if nodes[0].R is not None else 0
            homog_s = nu0 > 0 and all(
                nd.R is not None
                and int(unwrap(nd.Q).shape[1]) == nx
                and int(unwrap(nd.R).shape[1]) == nu0
                for nd in nodes[:horizon]
            )
            shifted_nodes: list[Any] = []
            if homog_s:
                q_s = (
                    unwrap(
                        backend.cat(
                            tuple(wrap(unwrap(n.Q).unsqueeze(1)) for n in nodes[:horizon]), dim=1
                        )
                    ).reshape(bt_e, nx, nx)
                    + primal_reg * eye_x
                )
                m_s = unwrap(
                    backend.cat(
                        tuple(wrap(unwrap(n.M).unsqueeze(1)) for n in nodes[:horizon]), dim=1
                    )
                ).reshape(bt_e, nx, nu0)
                qv_s = unwrap(
                    backend.cat(
                        tuple(wrap(unwrap(n.q).unsqueeze(1)) for n in nodes[:horizon]), dim=1
                    )
                ).reshape(bt_e, nx)
                rv_s = unwrap(
                    backend.cat(
                        tuple(wrap(unwrap(n.r).unsqueeze(1)) for n in nodes[:horizon]), dim=1
                    )
                ).reshape(bt_e, nu0)
                dx_cur_s = dx_p_all[:, :horizon].reshape(bt_e, nx, 1)
                q_shift_all = (
                    qv_s + unwrap(backend.bmm(wrap(q_s), wrap(dx_cur_s))).squeeze(-1)
                ).reshape(batch, horizon, nx)
                r_shift_all = (
                    rv_s
                    + unwrap(backend.bmm(wrap(m_s.transpose(-1, -2)), wrap(dx_cur_s))).squeeze(-1)
                ).reshape(batch, horizon, nu0)
                for t in range(horizon):
                    nd = nodes[t]
                    r_init_shift = (
                        unwrap(nd.r_init).new_zeros(unwrap(nd.r_init).shape)
                        if nd.has_init_anchor and nd.r_init is not None
                        else nd.r_init
                    )
                    shifted_nodes.append(
                        replace(
                            nd,
                            q=wrap(q_shift_all[:, t]),
                            r=wrap(r_shift_all[:, t]),
                            r_init=wrap(r_init_shift) if r_init_shift is not None else None,
                        )
                    )
            else:
                for t in range(horizon):
                    nd = nodes[t]
                    qt_m = unwrap(nd.Q) + primal_reg * eye_x
                    mt_m = unwrap(nd.M)
                    q_shift = unwrap(nd.q) + unwrap(
                        backend.bmm(wrap(qt_m), wrap(dx_p[t].unsqueeze(-1)))
                    ).squeeze(-1)
                    r_shift = unwrap(nd.r) + unwrap(
                        backend.bmm(wrap(mt_m.transpose(-1, -2)), wrap(dx_p[t].unsqueeze(-1)))
                    ).squeeze(-1)
                    r_init_shift = (
                        unwrap(nd.r_init).new_zeros(unwrap(nd.r_init).shape)
                        if nd.has_init_anchor and nd.r_init is not None
                        else nd.r_init
                    )
                    shifted_nodes.append(
                        replace(
                            nd,
                            q=wrap(q_shift),
                            r=wrap(r_shift),
                            r_init=wrap(r_init_shift) if r_init_shift is not None else None,
                        )
                    )
            nd_t = nodes[horizon]
            qt_raw = unwrap(nd_t.Q)
            q_term = 0.5 * (qt_raw + qt_raw.transpose(-1, -2)) + primal_reg * eye_x
            q_term_shift = unwrap(nd_t.q) + unwrap(
                backend.bmm(wrap(q_term), wrap(dx_p[horizon].unsqueeze(-1)))
            ).squeeze(-1)
            r_term_shift = (
                dx_p[horizon] + unwrap(nd_t.r_term)
                if nd_t.has_term_anchor and nd_t.r_term is not None
                else nd_t.r_term
            )
            shifted_nodes.append(
                replace(
                    nd_t,
                    q=wrap(q_term_shift),
                    r_term=wrap(r_term_shift) if r_term_shift is not None else None,
                )
            )
            shifted_edges = [
                replace(e, res=wrap(unwrap(e.res).new_zeros(unwrap(e.res).shape))) for e in edges
            ]

            z_node_steps, edge_dlams, dlam_init, dlam_term = backward_pass.solve_blocks(
                shifted_nodes, shifted_edges, primal_reg=primal_reg, dual_reg=dual_reg
            )
            if homog_s:
                ju_e = unwrap(
                    backend.cat(tuple(wrap(unwrap(e.J_u).unsqueeze(1)) for e in edges), dim=1)
                ).reshape(bt_e, nx, nu0)
                dx_z_all = unwrap(
                    backend.cat(
                        tuple(wrap(unwrap(dx_z).unsqueeze(1)) for dx_z, _ in z_node_steps), dim=1
                    )
                )
                du_z_all = unwrap(
                    backend.cat(
                        tuple(
                            wrap(unwrap(du_z).unsqueeze(1)) for _, du_z in z_node_steps[:horizon]
                        ),
                        dim=1,
                    )
                ).reshape(bt_e, nu0, 1)
                rz_all = (
                    unwrap(
                        backend.bmm(wrap(jsrc_e), wrap(dx_z_all[:, :horizon].reshape(bt_e, nx, 1)))
                    ).squeeze(-1)
                    + unwrap(backend.bmm(wrap(ju_e), wrap(du_z_all))).squeeze(-1)
                    + unwrap(
                        backend.bmm(wrap(jdst_e), wrap(dx_z_all[:, 1:].reshape(bt_e, nx, 1)))
                    ).squeeze(-1)
                )
                max_z_res = float(rz_all.abs().max().item()) if record_residuals else 0.0
            else:
                max_z_res = 0.0
                for t, e in enumerate(edges):
                    dx_zt, du_zt = z_node_steps[t]
                    dx_znext, _ = z_node_steps[t + 1]
                    rz_t = (
                        unwrap(
                            backend.bmm(wrap(unwrap(e.J_src)), wrap(unwrap(dx_zt).unsqueeze(-1)))
                        ).squeeze(-1)
                        + unwrap(
                            backend.bmm(wrap(unwrap(e.J_u)), wrap(unwrap(du_zt).unsqueeze(-1)))
                        ).squeeze(-1)
                        + unwrap(
                            backend.bmm(wrap(unwrap(e.J_dst)), wrap(unwrap(dx_znext).unsqueeze(-1)))
                        ).squeeze(-1)
                    )
                    max_z_res = max(max_z_res, float(rz_t.abs().max().item()))
            self._last_nullspace_res = max_z_res
            node_steps_bp: list[tuple[Any, Any]] = [
                (dx_p[t] + unwrap(dx_z), unwrap(du_z) if du_z is not None else None)
                for t, (dx_z, du_z) in enumerate(z_node_steps)
            ]
            self._reduced_nullspace_calls += 1
            return node_steps_bp, edge_dlams, dlam_init, dlam_term

        # 2. Shift gradient to the tangent/null space: g_p = H dy_p + g
        gp_x: list[Any] = []
        gp_u: list[Any] = []
        q_reg_list: list[Any] = []
        r_reg_list: list[Any] = []
        m_list: list[Any] = []
        for t in range(horizon):
            nd = nodes[t]
            qt_m = unwrap(nd.Q) + primal_reg * eye_x
            nu = int(b_list[t].shape[2])
            eye_u = unwrap(backend.eye(nu, dtype="float64", device=dev)).unsqueeze(0)
            rt_m = unwrap(nd.R) + primal_reg * eye_u
            mt_m = unwrap(nd.M)
            q_reg_list.append(qt_m)
            r_reg_list.append(rt_m)
            m_list.append(mt_m)
            gp_x.append(
                unwrap(nd.q)
                + unwrap(backend.bmm(wrap(qt_m), wrap(dx_p[t].unsqueeze(-1)))).squeeze(-1)
            )
            gp_u.append(
                unwrap(nd.r)
                + unwrap(
                    backend.bmm(wrap(mt_m.transpose(-1, -2)), wrap(dx_p[t].unsqueeze(-1)))
                ).squeeze(-1)
            )
        qt_raw = unwrap(nodes[horizon].Q)
        q_term = 0.5 * (qt_raw + qt_raw.transpose(-1, -2)) + primal_reg * eye_x
        gp_term = unwrap(nodes[horizon].q) + unwrap(
            backend.bmm(wrap(q_term), wrap(dx_p[horizon].unsqueeze(-1)))
        ).squeeze(-1)

        # 3. Reduced null-space solve for optimal control perturbation w = du (dx_0 = 0, d_t = 0)
        has_init = nodes[0].has_init_anchor
        has_term = nodes[horizon].has_term_anchor
        p_next = q_term
        pv_next = gp_term
        s_next = eye_x.expand(batch, nx, nx).clone() if has_term else q0.new_zeros((batch, nx, nx))
        w_cur = q0.new_zeros((batch, nx, nx))
        wv_cur = (
            dx_p[horizon] + unwrap(nodes[horizon].r_term) if has_term else q0.new_zeros((batch, nx))
        )

        k_list: list[Any] = [None] * horizon
        klam_list: list[Any] = [None] * horizon
        kv_list: list[Any] = [None] * horizon
        for t in range(horizon - 1, -1, -1):
            at, bt = a_list[t], b_list[t]
            pa = unwrap(backend.bmm(wrap(p_next), wrap(at)))
            pb = unwrap(backend.bmm(wrap(p_next), wrap(bt)))
            q_xx = q_reg_list[t] + unwrap(backend.bmm(wrap(at.transpose(-1, -2)), wrap(pa)))
            q_uu = r_reg_list[t] + unwrap(backend.bmm(wrap(bt.transpose(-1, -2)), wrap(pb)))
            q_uu = 0.5 * (q_uu + q_uu.transpose(-1, -2))
            q_ux = m_list[t].transpose(-1, -2) + unwrap(
                backend.bmm(wrap(bt.transpose(-1, -2)), wrap(pa))
            )
            q_xv = gp_x[t] + unwrap(
                backend.bmm(wrap(at.transpose(-1, -2)), wrap(pv_next.unsqueeze(-1)))
            ).squeeze(-1)
            q_uv = gp_u[t] + unwrap(
                backend.bmm(wrap(bt.transpose(-1, -2)), wrap(pv_next.unsqueeze(-1)))
            ).squeeze(-1)

            if has_term:
                q_u_lam = unwrap(backend.bmm(wrap(bt.transpose(-1, -2)), wrap(s_next)))
                q_x_lam = unwrap(backend.bmm(wrap(at.transpose(-1, -2)), wrap(s_next)))
                rhs_g = unwrap(
                    backend.cat((wrap(-q_ux), wrap(-q_u_lam), wrap(-q_uv.unsqueeze(-1))), dim=-1)
                )
                sol_g = SymmetricLdltSolver.solve(q_uu, rhs_g)
                kt = sol_g[:, :, :nx]
                klam_t = sol_g[:, :, nx : 2 * nx]
                kvt = sol_g[:, :, 2 * nx]
                s_cur = q_x_lam + unwrap(backend.bmm(wrap(q_ux.transpose(-1, -2)), wrap(klam_t)))
                w_cur = w_cur + unwrap(backend.bmm(wrap(q_u_lam.transpose(-1, -2)), wrap(klam_t)))
                wv_cur = wv_cur + unwrap(
                    backend.bmm(wrap(q_u_lam.transpose(-1, -2)), wrap(kvt.unsqueeze(-1)))
                ).squeeze(-1)
            else:
                rhs_g = unwrap(backend.cat((wrap(-q_ux), wrap(-q_uv.unsqueeze(-1))), dim=-1))
                sol_g = SymmetricLdltSolver.solve(q_uu, rhs_g)
                kt = sol_g[:, :, :nx]
                klam_t = q0.new_zeros((batch, int(bt.shape[2]), nx))
                kvt = sol_g[:, :, nx]
                s_cur = s_next

            p_cur = q_xx + unwrap(backend.bmm(wrap(q_ux.transpose(-1, -2)), wrap(kt)))
            p_cur = 0.5 * (p_cur + p_cur.transpose(-1, -2))
            pv_cur = q_xv + unwrap(
                backend.bmm(wrap(q_ux.transpose(-1, -2)), wrap(kvt.unsqueeze(-1)))
            ).squeeze(-1)

            k_list[t] = kt
            klam_list[t] = klam_t
            kv_list[t] = kvt
            p_next, pv_next, s_next = p_cur, pv_cur, s_cur

        dlam_term: Any = None
        if has_term:
            dlam_term = SymmetricLdltSolver.solve(w_cur - dual_reg * eye_x, -wv_cur)

        # Forward tangent sweep for optimal control w = du and dx_z
        dz_cur = q0.new_zeros((batch, nx))
        w_sol: list[Any] = []
        dx_z: list[Any] = [dz_cur]
        for t in range(horizon):
            wt = (
                unwrap(backend.bmm(wrap(k_list[t]), wrap(dz_cur.unsqueeze(-1)))).squeeze(-1)
                + kv_list[t]
            )
            if dlam_term is not None:
                wt = wt + unwrap(
                    backend.bmm(wrap(klam_list[t]), wrap(dlam_term.unsqueeze(-1)))
                ).squeeze(-1)
            w_sol.append(wt)
            dz_next = unwrap(backend.bmm(wrap(a_list[t]), wrap(dz_cur.unsqueeze(-1)))).squeeze(
                -1
            ) + unwrap(backend.bmm(wrap(b_list[t]), wrap(wt.unsqueeze(-1)))).squeeze(-1)
            dx_z.append(dz_next)
            dz_cur = dz_next

        # 4. Recombine dy = dy_p + Z w
        dx_full = [xp + xz for xp, xz in zip(dx_p, dx_z, strict=True)]
        node_steps: list[tuple[Any, Any]] = [(dx_full[t], w_sol[t]) for t in range(horizon)] + [
            (dx_full[horizon], None)
        ]

        # 5. Backward adjoint sweep for exact multipliers dlam (H dy + g + A^T dlam = 0)
        g_adj = unwrap(nodes[horizon].q) + unwrap(
            backend.bmm(wrap(q_term), wrap(dx_full[horizon].unsqueeze(-1)))
        ).squeeze(-1)
        if has_term and dlam_term is not None:
            g_adj = g_adj + dlam_term

        # Pre-invert J_dst^T for ALL T edges in 1 single batched solve (avoids T sequential LUs)
        bt_adj = batch * horizon
        jdst_t_all = unwrap(
            backend.cat(tuple(wrap(j.transpose(-1, -2).unsqueeze(1)) for j in jdst_list), dim=1)
        ).reshape(bt_adj, nx, nx)
        eye_adj = eye_x.expand(bt_adj, nx, nx)
        jdst_t_inv = unwrap(backend.solve(wrap(jdst_t_all), wrap(eye_adj))).reshape(
            batch, horizon, nx, nx
        )
        edge_dlams: list[Any] = [None] * horizon
        for t in range(horizon - 1, -1, -1):
            dlam_e = unwrap(
                backend.bmm(wrap(jdst_t_inv[:, t]), wrap(-g_adj.unsqueeze(-1)))
            ).squeeze(-1)
            edge_dlams[t] = dlam_e
            nd = nodes[t]
            g_adj = (
                unwrap(nd.q)
                + unwrap(backend.bmm(wrap(q_reg_list[t]), wrap(dx_full[t].unsqueeze(-1)))).squeeze(
                    -1
                )
                + unwrap(backend.bmm(wrap(m_list[t]), wrap(w_sol[t].unsqueeze(-1)))).squeeze(-1)
                + unwrap(
                    backend.bmm(
                        wrap(unwrap(edges[t].J_src).transpose(-1, -2)), wrap(dlam_e.unsqueeze(-1))
                    )
                ).squeeze(-1)
            )
        dlam_init = -g_adj if has_init else None

        self._reduced_nullspace_calls += 1
        return node_steps, edge_dlams, dlam_init, dlam_term

    def solve_step(
        self,
        backend: Any,
        nodes: list[Any],
        edges: list[Any],
        *,
        primal_reg: float = 0.0,
        dual_reg: float = 0.0,
        backward_pass: Any = None,
        record_residuals: bool = True,
    ) -> tuple[list[tuple[Any, Any]], list[Any], Any, Any]:
        """Polymorphic ``EqualityHandling.solve_step`` always via Range+Null-Space reduction."""
        return self.solve_reduced_nullspace(
            backend,
            nodes,
            edges,
            primal_reg=primal_reg,
            dual_reg=dual_reg,
            backward_pass=backward_pass,
        )

    def factor_and_solve_step(
        self,
        backend: Any,
        nodes: list[Any],
        edges: list[Any],
        *,
        primal_reg: float = 0.0,
        dual_reg: float = 0.0,
        backward_pass: Any = None,
        record_residuals: bool = True,
    ) -> tuple[tuple[list[tuple[Any, Any]], list[Any], Any, Any], Any]:
        if backward_pass is not None and backward_pass.handles_nonzero_residuals():
            sol, saved_bp = backward_pass.factor_and_solve_blocks(
                nodes, edges, primal_reg=primal_reg, dual_reg=dual_reg
            )
            return sol, ("bp", backward_pass, saved_bp)
        return super().factor_and_solve_step(
            backend,
            nodes,
            edges,
            primal_reg=primal_reg,
            dual_reg=dual_reg,
            backward_pass=backward_pass,
            record_residuals=record_residuals,
        )

    def solve_step_with_factors(
        self,
        saved_factors: Any,
        nodes: list[Any],
        edges: list[Any],
    ) -> tuple[list[tuple[Any, Any]], list[Any], Any, Any]:
        if isinstance(saved_factors, tuple) and saved_factors[0] == "bp":
            _, backward_pass, saved_bp = saved_factors
            res_bp: tuple[list[tuple[Any, Any]], list[Any], Any, Any] = (
                backward_pass.solve_blocks_with_factors(saved_bp, nodes, edges)
            )
            return res_bp
        return super().solve_step_with_factors(saved_factors, nodes, edges)


class PiqpParamUpdate(ParamUpdate, ContractBase):
    """Self-contained coupled PIQP heuristic (Schwan et al. 2023) for ``(rho, delta, mu, sigma)``.

    Peer sibling to :class:`BarrierUpdate` and :class:`PmmParamUpdate` (does NOT wrap
    ``BarrierUpdate``):
    - Keeps ``rho >= rho_min``, ``delta >= delta_min``, ``mu >= mu_min``.
    - Computes centering factor ``sigma = ((gap_aff / gap)^3).clamp(sigma_min, sigma_max)``.
    - Contracts ``rho`` and ``delta`` using ``sigma`` when
      ``violation <= tol_scale * max(rho, delta)``.
    - Updates ``mu`` via ``max(mu_min, min(mu_shrink * mu, barrier_factor * comp_gap))``.
    """

    def __init__(
        self,
        *,
        rho_init: float = 1e-4,
        rho_min: float = 1e-10,
        delta_init: float = 1e-4,
        delta_min: float = 1e-10,
        mu_init: float = 0.1,
        mu_min: float = 1e-8,
        sigma_min: float = 0.0,
        sigma_max: float = 0.5,
        shrink_factor: float = 0.2,
        tol_scale: float = 10.0,
        mu_shrink: float = 0.2,
        barrier_factor: float = 0.2,
    ) -> None:
        super().__init__()
        if rho_init <= 0.0 or rho_min <= 0.0:
            raise ValueError("PiqpParamUpdate rho parameters must be > 0")
        if delta_init <= 0.0 or delta_min <= 0.0:
            raise ValueError("PiqpParamUpdate delta parameters must be > 0")
        if mu_init <= 0.0 or mu_min <= 0.0:
            raise ValueError("PiqpParamUpdate mu parameters must be > 0")
        if not (0.0 <= sigma_min < sigma_max <= 1.0):
            raise ValueError(
                f"sigma bounds must satisfy 0 <= sigma_min < sigma_max <= 1, "
                f"got ({sigma_min}, {sigma_max})"
            )
        if not (0.0 < shrink_factor < 1.0):
            raise ValueError(f"shrink_factor must be in (0, 1), got {shrink_factor}")
        if tol_scale <= 0.0:
            raise ValueError(f"tol_scale must be > 0, got {tol_scale}")
        if not (0.0 < mu_shrink < 1.0):
            raise ValueError(f"mu_shrink must be in (0, 1), got {mu_shrink}")
        if not (0.0 < barrier_factor < 1.0):
            raise ValueError(f"barrier_factor must be in (0, 1), got {barrier_factor}")
        self._rho = float(rho_init)
        self._rho_min = float(rho_min)
        self._delta = float(delta_init)
        self._delta_min = float(delta_min)
        self._mu = float(mu_init)
        self._mu_min = float(mu_min)
        self._sigma_min = float(sigma_min)
        self._sigma_max = float(sigma_max)
        self._shrink_factor = float(shrink_factor)
        self._tol_scale = float(tol_scale)
        self._mu_shrink = float(mu_shrink)
        self._barrier_factor = float(barrier_factor)

    @property
    def rho(self) -> float:
        return self._rho

    @property
    def delta(self) -> float:
        return self._delta

    @property
    def mu(self) -> float:
        return self._mu

    @property
    def mu_min(self) -> float:
        return self._mu_min

    @property
    def mu_shrink(self) -> float:
        return self._mu_shrink

    @property
    def barrier_factor(self) -> float:
        return self._barrier_factor

    @property
    def sigma_min(self) -> float:
        return self._sigma_min

    @property
    def sigma_max(self) -> float:
        return self._sigma_max

    def uses_mehrotra(self) -> bool:
        return True

    def mcc_steps(self) -> int:
        return 0

    def requires_barrier_kkt_err(self) -> bool:
        return False

    def compute_sigma(self, gap: Any, gap_aff: Any) -> Any:
        """Compute PIQP centering factor ``((gap_aff / gap)^3).clamp(sigma_min, sigma_max)``."""
        gap_t = _TensorOps.unwrap(gap)
        gap_aff_t = _TensorOps.unwrap(gap_aff)
        return ((gap_aff_t / gap_t.clamp_min(1e-12)) ** 3).clamp(self._sigma_min, self._sigma_max)

    def mehrotra_mu(self, gap: Any, gap_aff: Any) -> Any:
        """Compute coupled PIQP predictor-corrector target ``mu_corr``."""
        gap_t = _TensorOps.unwrap(gap)
        sigma = self.compute_sigma(gap_t, gap_aff)
        mu_floor = gap_t.new_full(gap_t.shape, self._mu_min)
        return mu_floor.maximum((sigma * gap_t).minimum(self._barrier_factor * gap_t))

    def next_mu(self, mu: Any, comp_gap: Any, *, barrier_kkt_err: Any = None) -> Any:
        """Compute next barrier parameter for PIQP."""
        _ = barrier_kkt_err
        mu_t = _TensorOps.unwrap(mu)
        gap_t = _TensorOps.unwrap(comp_gap)
        mu_floor = mu_t.new_full(mu_t.shape, self._mu_min)
        shrunk = (self._mu_shrink * mu_t).minimum(self._barrier_factor * gap_t.clamp_min(0.0))
        return mu_floor.maximum(shrunk)

    def initial_mu(self, s: Any, z: Any, *, eps: float = 1e-4) -> Any:
        """Estimate initial barrier parameter from strictly positive slacks and duals."""
        s_t = _TensorOps.unwrap(s).clamp_min(eps)
        z_t = _TensorOps.unwrap(z).clamp_min(eps)
        return (s_t * z_t).mean(dim=1).clamp_min(max(self._mu_min, eps * eps))

    def step(
        self,
        violation: float,
        comp_gap: float | None = None,
        *,
        sigma: float | None = None,
    ) -> tuple[float, float, float]:
        """Update coupled ``(rho, delta, mu)`` from ``violation``, ``comp_gap``, and ``sigma``."""
        theta = max(float(violation), 0.0)
        if sigma is None:
            scale = self._shrink_factor
        else:
            sig = max(self._sigma_min, min(self._sigma_max, float(sigma)))
            scale = max(self._shrink_factor, min(1.0, sig + self._shrink_factor))
        if theta <= self._tol_scale * max(self._rho, self._delta):
            self._rho = max(self._rho_min, scale * self._rho)
            self._delta = max(self._delta_min, scale * self._delta)
        gap = self._mu if comp_gap is None else max(float(comp_gap), 0.0)
        mu_shrunk = min(self._mu_shrink * self._mu, self._barrier_factor * gap)
        self._mu = max(self._mu_min, mu_shrunk)
        return self._rho, self._delta, self._mu

    def next_param(self, current: Any, metric: Any) -> Any:
        """Implement ``ParamUpdate.next_param`` returning updated ``(rho, delta, mu)``."""
        if current is not None:
            self._mu = max(self._mu_min, float(current))
        return self.step(float(metric))


class PmmEquality(EqualityHandling, ContractBase):
    """PMM augmented-Lagrangian + proximal dual regularization for equalities."""

    def __init__(
        self,
        *,
        delta_init: float = 1e-4,
        delta_min: float = 1e-10,
        param_update: PmmParamUpdate | None = None,
    ) -> None:
        super().__init__()
        if delta_init <= 0.0 or delta_min <= 0.0:
            raise ValueError("PmmEquality delta parameters must be > 0")
        self._delta = float(delta_init)
        self._delta_min = float(delta_min)
        self._param_update = (
            param_update if param_update is not None else PmmParamUpdate(mu_init=delta_init)
        )

    @property
    def delta(self) -> float:
        return self._delta

    @property
    def param_update(self) -> PmmParamUpdate:
        return self._param_update

    def kind(self) -> str:
        return "pmm_equality"

    def supports_stacked_bce(self) -> bool:
        return True

    def set_delta(self, value: float) -> None:
        self._delta = max(self._delta_min, float(value))

    def dual_reg(self, kkt_norm: float) -> float:
        self._delta = max(self._delta_min, min(self._delta, 1e-2 * max(kkt_norm, 0.0)))
        return self._delta

    def solve_step(
        self,
        backend: Any,
        nodes: list[Any],
        edges: list[Any],
        *,
        primal_reg: float = 0.0,
        dual_reg: float = 0.0,
        backward_pass: Any = None,
        record_residuals: bool = True,
    ) -> tuple[list[tuple[Any, Any]], list[Any], Any, Any]:
        """Polymorphic ``EqualityHandling.solve_step`` via PMM proximal dual regularization."""
        _ = backend
        if backward_pass is None:
            raise ValueError("PmmEquality.solve_step requires a block backward_pass solver.")
        eff_dual_reg = max(dual_reg, self._delta)
        out: tuple[list[tuple[Any, Any]], list[Any], Any, Any] = backward_pass.solve_blocks(
            nodes, edges, primal_reg=primal_reg, dual_reg=eff_dual_reg
        )
        return out

    def factor_and_solve_step(
        self,
        backend: Any,
        nodes: list[Any],
        edges: list[Any],
        *,
        primal_reg: float = 0.0,
        dual_reg: float = 0.0,
        backward_pass: Any = None,
        record_residuals: bool = True,
    ) -> tuple[tuple[list[tuple[Any, Any]], list[Any], Any, Any], Any]:
        _ = (backend, record_residuals)
        if backward_pass is None:
            raise ValueError("PmmEquality.factor_and_solve_step requires a backward_pass solver.")
        eff_dual_reg = max(dual_reg, self._delta)
        sol, saved_bp = backward_pass.factor_and_solve_blocks(
            nodes, edges, primal_reg=primal_reg, dual_reg=eff_dual_reg
        )
        return sol, (backward_pass, saved_bp)

    def solve_step_with_factors(
        self,
        saved_factors: Any,
        nodes: list[Any],
        edges: list[Any],
    ) -> tuple[list[tuple[Any, Any]], list[Any], Any, Any]:
        backward_pass, saved_bp = saved_factors
        res_pmm: tuple[list[tuple[Any, Any]], list[Any], Any, Any] = (
            backward_pass.solve_blocks_with_factors(saved_bp, nodes, edges)
        )
        return res_pmm


class ExplicitIpm(InequalityHandling, ContractBase):
    """Explicit slack/dual interior-point handling delegating policy to ``BarrierUpdate``."""

    def __init__(
        self,
        *,
        barrier: BarrierUpdate | None = None,
        barrier_update: BarrierUpdate | None = None,
        fraction_to_boundary: FractionToBoundary | None = None,
        reg: float = 1e-10,
    ) -> None:
        super().__init__()
        chosen = barrier if barrier is not None else barrier_update
        self._barrier = chosen if chosen is not None else AdaptiveLoqoBarrier()
        self._ftb = (
            fraction_to_boundary if fraction_to_boundary is not None else FractionToBoundary()
        )
        self._reg = float(reg)

    @property
    def barrier_update(self) -> BarrierUpdate:
        return self._barrier

    @property
    def fraction_to_boundary(self) -> FractionToBoundary:
        return self._ftb

    def kind(self) -> str:
        return "explicit_ipm"

    def uses_mehrotra(self) -> bool:
        return self._barrier.uses_mehrotra()

    def mcc_steps(self) -> int:
        return self._barrier.mcc_steps()

    def primal_reg(self, kkt_norm: float) -> float:
        _ = kkt_norm
        return self._reg


class ImplicitIpm(InequalityHandling, ContractBase):
    """Implicit interior-point handling delegating policy to ``BarrierUpdate``."""

    def __init__(
        self,
        *,
        barrier: BarrierUpdate | None = None,
        barrier_update: BarrierUpdate | None = None,
        fraction_to_boundary: FractionToBoundary | None = None,
        reg: float = 1e-10,
    ) -> None:
        super().__init__()
        chosen = barrier if barrier is not None else barrier_update
        self._barrier = chosen if chosen is not None else MehrotraBarrier()
        self._ftb = (
            fraction_to_boundary if fraction_to_boundary is not None else FractionToBoundary()
        )
        self._reg = float(reg)

    @property
    def barrier_update(self) -> BarrierUpdate:
        return self._barrier

    @property
    def fraction_to_boundary(self) -> FractionToBoundary:
        return self._ftb

    def kind(self) -> str:
        return "implicit_ipm"

    def uses_mehrotra(self) -> bool:
        return self._barrier.uses_mehrotra()

    def mcc_steps(self) -> int:
        return self._barrier.mcc_steps()

    def primal_reg(self, kkt_norm: float) -> float:
        _ = kkt_norm
        return self._reg


class PmmInequality(InequalityHandling, ContractBase):
    """PMM augmented-Lagrangian + proximal primal regularization for inequalities."""

    def __init__(
        self,
        *,
        rho_init: float = 1e-4,
        rho_min: float = 1e-10,
        param_update: PmmParamUpdate | None = None,
    ) -> None:
        super().__init__()
        if rho_init <= 0.0 or rho_min <= 0.0:
            raise ValueError("PmmInequality rho parameters must be > 0")
        self._rho = float(rho_init)
        self._rho_min = float(rho_min)
        self._param_update = (
            param_update if param_update is not None else PmmParamUpdate(mu_init=rho_init)
        )

    @property
    def rho(self) -> float:
        return self._rho

    @property
    def param_update(self) -> PmmParamUpdate:
        return self._param_update

    def kind(self) -> str:
        return "pmm_inequality"

    def uses_mehrotra(self) -> bool:
        return False

    def mcc_steps(self) -> int:
        return 0

    def primal_reg(self, kkt_norm: float) -> float:
        self._rho = max(self._rho_min, min(self._rho, 1e-2 * max(kkt_norm, 0.0)))
        return self._rho


class PiqpInequality(InequalityHandling, ContractBase):
    """PIQP coupled proximal-IPM inequality strategy backed by :class:`PiqpParamUpdate`."""

    def __init__(
        self,
        *,
        param_update: PiqpParamUpdate | None = None,
        fraction_to_boundary: FractionToBoundary | None = None,
    ) -> None:
        super().__init__()
        self._param_update = param_update if param_update is not None else PiqpParamUpdate()
        self._ftb = (
            fraction_to_boundary if fraction_to_boundary is not None else FractionToBoundary()
        )

    @property
    def param_update(self) -> PiqpParamUpdate:
        return self._param_update

    @property
    def fraction_to_boundary(self) -> FractionToBoundary:
        return self._ftb

    def kind(self) -> str:
        return "piqp_inequality"

    def uses_mehrotra(self) -> bool:
        return self._param_update.uses_mehrotra()

    def mcc_steps(self) -> int:
        return self._param_update.mcc_steps()

    def primal_reg(self, kkt_norm: float, *, sigma: float | None = None) -> float:
        rho, _, _ = self._param_update.step(kkt_norm, sigma=sigma)
        return rho


@dataclass(frozen=True)
class ConstraintHandlingSpec(ContractBase):
    """Orthogonal ``(equality, inequality)`` constraint-handling composition."""

    equality: EqualityHandling
    inequality: InequalityHandling

    @classmethod
    def nullspace_ipm(
        cls,
        *,
        barrier: BarrierUpdate | None = None,
        implicit: bool = False,
    ) -> ConstraintHandlingSpec:
        """Canonical null-space projection + interior-point preset."""
        bu = (
            barrier
            if barrier is not None
            else (MehrotraBarrier() if implicit else AdaptiveLoqoBarrier())
        )
        ineq: InequalityHandling = ImplicitIpm(barrier=bu) if implicit else ExplicitIpm(barrier=bu)
        return cls(equality=NullSpaceProjection(), inequality=ineq)

    @classmethod
    def pmm(cls, *, param_update: PmmParamUpdate | None = None) -> ConstraintHandlingSpec:
        """Canonical PMM preset: ``PmmEquality`` + ``PmmInequality``."""
        return cls(
            equality=PmmEquality(),
            inequality=PmmInequality(param_update=param_update),
        )

    @classmethod
    def implicit_pdipm(
        cls,
        *,
        barrier: BarrierUpdate | None = None,
    ) -> ConstraintHandlingSpec:
        """Canonical ImplicitPDIPM preset: ``NullSpaceProjection`` + ``ImplicitIpm``."""
        bu = barrier if barrier is not None else MehrotraBarrier()
        return cls(equality=NullSpaceProjection(), inequality=ImplicitIpm(barrier=bu))

    @classmethod
    def piqp(
        cls,
        *,
        param_update: PiqpParamUpdate | None = None,
        rho_init: float = 1e-4,
        delta_init: float = 1e-4,
        mu_min: float = 1e-8,
    ) -> ConstraintHandlingSpec:
        """Canonical PIQP preset (Schwan et al. 2023): ``PmmEquality`` + ``PiqpInequality``."""
        pu = (
            param_update
            if param_update is not None
            else PiqpParamUpdate(
                rho_init=rho_init,
                delta_init=delta_init,
                mu_min=mu_min,
            )
        )
        return cls(
            equality=PmmEquality(delta_init=pu.delta), inequality=PiqpInequality(param_update=pu)
        )


class SocpConeHandling(InequalityHandling, ContractBase):
    """Native Second-Order Cone (Lorentz cone ``Q^d``) IPM constraint handler.

    Enforces ``c_cone + s = 0`` with ``s in Q^{d_1} x ... x Q^{d_m}`` and dual
    variables ``z in Q^{d_1} x ... x Q^{d_m}`` via Nesterov-Todd scaling and
    Euclidean Jordan algebra.
    """

    def __init__(
        self,
        *,
        cone_dims: tuple[int, ...] = (3,),
        barrier: BarrierUpdate | None = None,
        fraction_to_boundary: FractionToBoundary | None = None,
        reg: float = 1e-10,
    ) -> None:
        super().__init__()
        if len(cone_dims) < 1:
            raise ValueError("cone_dims must contain at least one cone dimension")
        dims: list[int] = []
        for idx, d in enumerate(cone_dims):
            if d < 2:
                raise ValueError(f"cone_dims[{idx}] must be >= 2, got {d}")
            dims.append(int(d))
        if reg <= 0.0:
            raise ValueError(f"reg must be > 0, got {reg}")
        self._cone_dims = tuple(dims)
        self._total_dim = sum(self._cone_dims)
        self._barrier = barrier if barrier is not None else MehrotraBarrier()
        self._ftb = (
            fraction_to_boundary if fraction_to_boundary is not None else FractionToBoundary()
        )
        self._reg = float(reg)

    @staticmethod
    def _unwrap(handle: Any) -> Any:
        fn = getattr(handle, "unwrap", None)
        return fn() if callable(fn) else handle

    @staticmethod
    def _negate_tail(u: Any) -> Any:
        """Apply Lorentz involution ``J(u) = (u_0, -u_1)`` along the last dimension."""
        out = u.clone()
        out[..., 1:] = -out[..., 1:]
        return out

    @staticmethod
    def _as_scalar_col(value: Any, ref: Any) -> Any:
        """Broadcast a Python float or ``(...,)``/``(..., 1)`` tensor to ``(..., 1)``."""
        if isinstance(value, (int, float)):
            return float(value)
        val_t = SocpConeHandling._unwrap(value)
        if len(val_t.shape) < len(ref.shape):
            return val_t.unsqueeze(-1)
        return val_t

    @staticmethod
    def _subtract_scaled_identity(vec: Any, scale: Any) -> Any:
        """Return ``vec - scale * e_0`` where ``e_0 = (1, 0, ..., 0)``."""
        out = vec.clone()
        out[..., :1] = out[..., :1] - SocpConeHandling._as_scalar_col(scale, vec)
        return out

    @staticmethod
    def _build_nt_matrix(w0: Any, w1: Any, a: Any, d: int, sign: float) -> Any:
        """Construct symmetric NT matrix ``[[w0, sign*w1^T], [sign*w1, I + a*w1*w1^T]]``."""
        batch_shape = w0.shape[:-1]
        mat = w0.new_zeros((*batch_shape, d, d))
        sw1 = w1 if sign >= 0.0 else -w1
        mat[..., 0:1, 0:1] = w0.unsqueeze(-1)
        mat[..., 0:1, 1:] = sw1.unsqueeze(-2)
        mat[..., 1:, 0:1] = sw1.unsqueeze(-1)
        bottom = a.unsqueeze(-1) * (w1.unsqueeze(-1) @ w1.unsqueeze(-2))
        bottom.diagonal(dim1=-2, dim2=-1).add_(1.0)
        mat[..., 1:, 1:] = bottom
        return mat

    @staticmethod
    def _build_reg_inv_matrix(w0: Any, w1: Any, eta: Any, rho_reg: float, d: int) -> Any:
        """Exact singularity-free closed-form inverse ``(W^2 + rho_reg * I)^{-1}``.

        Uses the spectral decomposition of the NT matrix ``W = eta * W_bar`` (whose
        eigenvalues are ``eta * (w0 +- ||w1||)`` and ``eta`` with multiplicity ``d - 2``),
        cancelling all factors of ``||w1||`` analytically so ``w1 = 0`` never divides by zero.
        """
        eta2 = eta * eta
        n2 = (w1 * w1).sum(dim=-1, keepdim=True)
        h0 = eta2 + rho_reg
        denom = h0 * h0 + (4.0 * rho_reg) * eta2 * n2
        denom_safe = denom.clamp_min(1e-30)
        h0_safe = h0.clamp_min(1e-30)

        c_even = (eta2 * (2.0 * w0 * w0 - 1.0) + rho_reg) / denom_safe
        c_odd_coeff = (-2.0 * eta2 * w0) / denom_safe
        c_odd_w1 = c_odd_coeff * w1
        inv_h0 = 1.0 / h0_safe
        c_quad = (2.0 * eta2 * (eta2 - rho_reg)) / (h0_safe * denom_safe)

        batch_shape = w0.shape[:-1]
        h_inv = w0.new_zeros((*batch_shape, d, d))
        h_inv[..., 0:1, 0:1] = c_even.unsqueeze(-1)
        h_inv[..., 0:1, 1:] = c_odd_w1.unsqueeze(-2)
        h_inv[..., 1:, 0:1] = c_odd_w1.unsqueeze(-1)
        bottom = c_quad.unsqueeze(-1) * (w1.unsqueeze(-1) @ w1.unsqueeze(-2))
        bottom.diagonal(dim1=-2, dim2=-1).add_(inv_h0)
        h_inv[..., 1:, 1:] = bottom
        return h_inv

    @staticmethod
    def _build_reg_inv_w_matrix(w0: Any, w1: Any, eta: Any, rho_reg: float, d: int) -> Any:
        """Exact singularity-free closed-form ``(W^2 + rho_reg * I)^{-1} @ W``."""
        eta2 = eta * eta
        n2 = (w1 * w1).sum(dim=-1, keepdim=True)
        h0 = eta2 + rho_reg
        denom = h0 * h0 + (4.0 * rho_reg) * eta2 * n2
        denom_safe = denom.clamp_min(1e-30)
        h0_safe = h0.clamp_min(1e-30)

        g_even = (eta * w0 * h0) / denom_safe
        g_odd_coeff = (eta * (rho_reg - eta2)) / denom_safe
        g_odd_w1 = g_odd_coeff * w1
        g0 = eta / h0_safe
        g_quad = (eta / (h0_safe * denom_safe)) * ((h0 * h0) / (w0 + 1.0) - (4.0 * rho_reg) * eta2)

        batch_shape = w0.shape[:-1]
        g_mat = w0.new_zeros((*batch_shape, d, d))
        g_mat[..., 0:1, 0:1] = g_even.unsqueeze(-1)
        g_mat[..., 0:1, 1:] = g_odd_w1.unsqueeze(-2)
        g_mat[..., 1:, 0:1] = g_odd_w1.unsqueeze(-1)
        bottom = g_quad.unsqueeze(-1) * (w1.unsqueeze(-1) @ w1.unsqueeze(-2))
        bottom.diagonal(dim1=-2, dim2=-1).add_(g0)
        g_mat[..., 1:, 1:] = bottom
        return g_mat

    @staticmethod
    def _apply_h_inv_w(w_t: Any, w_inv_t: Any, h_inv_t: Any, vec: Any) -> Any:
        """Compute ``(W^2 + rho_reg * I)^{-1} W @ vec`` without squaring ``cond(W)``.

        When ``H_inv == W_inv @ W_inv`` (``rho_reg == 0``), uses ``W_inv @ vec`` directly to avoid
        catastrophic cancellation from forming ``W_inv^2 @ (W @ vec)``. Branchless and zero-sync.
        """
        w_inv2 = w_inv_t @ w_inv_t
        diff = (h_inv_t - w_inv2).abs().amax(dim=(-2, -1))
        scale = w_inv2.abs().amax(dim=(-2, -1)).clamp_min(1.0)
        is_unreg = (diff <= 1e-14 * scale).unsqueeze(-1)
        unreg_term = (w_inv_t @ vec.unsqueeze(-1)).squeeze(-1)
        reg_term = (h_inv_t @ (w_t @ vec.unsqueeze(-1))).squeeze(-1)
        return unreg_term.where(is_unreg, reg_term)

    @property
    def cone_dims(self) -> tuple[int, ...]:
        return self._cone_dims

    @property
    def total_dim(self) -> int:
        return self._total_dim

    @property
    def num_cones(self) -> int:
        return len(self._cone_dims)

    @property
    def barrier_update(self) -> BarrierUpdate:
        return self._barrier

    @property
    def fraction_to_boundary(self) -> FractionToBoundary:
        return self._ftb

    def kind(self) -> str:
        return "socp_cone"

    def uses_mehrotra(self) -> bool:
        return self._barrier.uses_mehrotra()

    def mcc_steps(self) -> int:
        return self._barrier.mcc_steps()

    def primal_reg(self, kkt_norm: float) -> float:
        if kkt_norm < 0.0:
            raise ValueError(f"kkt_norm must be >= 0, got {kkt_norm}")
        return self._reg

    @staticmethod
    def lorentz_det(u: Any) -> Any:
        """Compute Lorentz determinant ``u_0^2 - ||u_1||_2^2`` along the last axis."""
        u_t = SocpConeHandling._unwrap(u)
        u0 = u_t[..., 0]
        u1 = u_t[..., 1:]
        return u0 * u0 - (u1 * u1).sum(dim=-1)

    @staticmethod
    def jordan_prod(u: Any, v: Any) -> Any:
        """Euclidean Jordan product ``u o v = (u^T v, u_0 v_1 + v_0 u_1)``."""
        u_t = SocpConeHandling._unwrap(u)
        v_t = SocpConeHandling._unwrap(v)
        u0 = u_t[..., :1]
        u1 = u_t[..., 1:]
        v0 = v_t[..., :1]
        v1 = v_t[..., 1:]
        out = u_t.new_zeros(u_t.shape)
        out[..., :1] = u0 * v0 + (u1 * v1).sum(dim=-1, keepdim=True)
        out[..., 1:] = u0 * v1 + v0 * u1
        return out

    @staticmethod
    def jordan_inv(u: Any) -> Any:
        """Euclidean Jordan inverse ``u^{-1} = J(u) / max(det(u), 1e-24)``."""
        u_t = SocpConeHandling._unwrap(u)
        u0 = u_t[..., :1]
        u1 = u_t[..., 1:]
        det = (u0 * u0 - (u1 * u1).sum(dim=-1, keepdim=True)).clamp_min(1e-24)
        return SocpConeHandling._negate_tail(u_t) / det

    @staticmethod
    def nt_scaling(s: Any, z: Any) -> tuple[Any, Any, Any, Any]:
        """Compute symmetric Nesterov-Todd scaling ``(W, W_inv, W_inv2, lam_nt)``.

        Satisfies ``W @ z == W_inv @ s == lam_nt``, ``W @ W_inv == I``, and
        ``W_inv2 == W_inv @ W_inv`` for strictly interior ``s, z in int(Q^d)``.
        """
        s_t = SocpConeHandling._unwrap(s)
        z_t = SocpConeHandling._unwrap(z)
        d = int(s_t.shape[-1])
        if d < 2:
            raise ValueError(f"cone dimension must be >= 2, got {d}")
        if z_t.shape != s_t.shape:
            raise ValueError(f"s and z shapes must match, got {s_t.shape} vs {z_t.shape}")

        det_s = SocpConeHandling.lorentz_det(s_t).unsqueeze(-1).clamp_min(1e-24)
        det_z = SocpConeHandling.lorentz_det(z_t).unsqueeze(-1).clamp_min(1e-24)
        s_bar = s_t / det_s.sqrt()
        z_bar = z_t / det_z.sqrt()

        sz_bar = (s_bar * z_bar).sum(dim=-1, keepdim=True)
        gamma = (0.5 * (1.0 + sz_bar)).clamp_min(1e-12).sqrt()
        w_bar = (s_bar + SocpConeHandling._negate_tail(z_bar)) / (2.0 * gamma)
        w0 = w_bar[..., :1]
        w1 = w_bar[..., 1:]
        a = 1.0 / (w0 + 1.0)

        w_bar_mat = SocpConeHandling._build_nt_matrix(w0, w1, a, d, 1.0)
        w_bar_inv_mat = SocpConeHandling._build_nt_matrix(w0, w1, a, d, -1.0)

        eta = (det_s / det_z) ** 0.25
        eta_mat = eta.unsqueeze(-1)
        w_mat = eta_mat * w_bar_mat
        w_inv_mat = w_bar_inv_mat / eta_mat
        w_inv2_mat = w_inv_mat @ w_inv_mat
        lam_nt = (w_mat @ z_t.unsqueeze(-1)).squeeze(-1)
        return w_mat, w_inv_mat, w_inv2_mat, lam_nt

    def step_size_cone(self, v: Any, dv: Any, tau: float | None = None) -> Any:
        """Exact branchless eigenvalue fraction-to-boundary step size for ``v + alpha dv in Q^d``.

        Maps ``v_bar = v / sqrt(det(v))`` to ``e_0 = (1, 0)`` via the Lorentz boost
        ``P(v_bar^{-1/2})`` so boundary contact reduces linearly to
        ``alpha * (||u_1||_2 - u_0) <= 1`` with zero quadratic cancellation.
        """
        tau_val = self._ftb.tau if tau is None else float(tau)
        if not (0.0 < tau_val < 1.0):
            raise ValueError(f"tau must be in (0, 1), got {tau_val}")

        v_t = self._unwrap(v)
        dv_t = self._unwrap(dv)
        if dv_t.shape != v_t.shape:
            raise ValueError(f"v and dv shapes must match, got {v_t.shape} vs {dv_t.shape}")

        det_v = self.lorentz_det(v_t).unsqueeze(-1).clamp_min(1e-24)
        inv_sqrt_det = 1.0 / det_v.sqrt()
        v_bar = v_t * inv_sqrt_det
        dv_hat = dv_t * inv_sqrt_det

        v0 = v_bar[..., :1]
        v1 = v_bar[..., 1:]
        dv0 = dv_hat[..., :1]
        dv1 = dv_hat[..., 1:]

        dot_v1_dv1 = (v1 * dv1).sum(dim=-1, keepdim=True)
        u0 = v0 * dv0 - dot_v1_dv1
        u1 = dv1 + (dot_v1_dv1 / (v0 + 1.0) - dv0) * v1
        u1_norm = (u1 * u1).sum(dim=-1, keepdim=True).clamp_min(0.0).sqrt()

        lam_max = (u1_norm - u0).squeeze(-1)
        ones = lam_max.new_ones(lam_max.shape)
        alpha = (tau_val / lam_max.clamp_min(1e-12)).where(lam_max > 0.0, ones)
        return alpha.clamp_max(1.0)

    def _initial_single_cone(self, c_block: Any, eps: float) -> tuple[Any, Any]:
        """Lift one cone block ``c_block`` into strictly interior ``(s, z)``."""
        s1 = -c_block[..., 1:]
        s1_norm = (s1 * s1).sum(dim=-1, keepdim=True).clamp_min(0.0).sqrt()
        s0 = (-c_block[..., :1]).maximum(s1_norm + eps)
        s = c_block.new_zeros(c_block.shape)
        s[..., :1] = s0
        s[..., 1:] = s1
        z = c_block.new_zeros(c_block.shape)
        z[..., :1] = 1.0
        return s, z

    def initial_cone_point(self, c_cone: Any, eps: float = 0.5) -> tuple[Any, Any]:
        """Return strictly interior ``(s, z)`` with positive Lorentz determinants.

        Supports both a single cone tensor ``(..., d)`` and a concatenated multi-cone
        tensor ``(..., total_dim)`` matching ``self.cone_dims``.
        """
        if eps <= 0.0:
            raise ValueError(f"eps must be > 0, got {eps}")
        c_t = self._unwrap(c_cone)
        last_dim = int(c_t.shape[-1])
        if len(self._cone_dims) == 1 or last_dim != self._total_dim:
            return self._initial_single_cone(c_t, float(eps))

        s = c_t.new_zeros(c_t.shape)
        z = c_t.new_zeros(c_t.shape)
        offset = 0
        for d in self._cone_dims:
            s_k, z_k = self._initial_single_cone(c_t[..., offset : offset + d], float(eps))
            s[..., offset : offset + d] = s_k
            z[..., offset : offset + d] = z_k
            offset += d
        return s, z

    def condense_cone_block(
        self,
        s_b: Any,
        z_b: Any,
        c_b: Any,
        cx_b: Any,
        cu_b: Any | None,
        r_c_b: Any,
        rho_reg: float = 0.0,
    ) -> tuple[Any, Any | None, Any | None, Any, Any | None, Any, Any, Any, Any, Any]:
        """Condense one Lorentz cone block into stage Hessian and gradient terms.

        Follows the residual sign convention ``r_p = c_b + s_b`` so
        ``ds = -r_p - C_x dx - C_u du`` and ``dz = H_inv @ (W @ r_nt - ds)`` where
        ``H_inv = (W^2 + rho_reg * I)^{-1}`` (exact ``W_inv2`` when ``rho_reg == 0``).
        """
        if rho_reg < 0.0:
            raise ValueError(f"rho_reg must be >= 0, got {rho_reg}")
        s_t = self._unwrap(s_b)
        z_t = self._unwrap(z_b)
        c_t = self._unwrap(c_b)
        cx_t = self._unwrap(cx_b)
        r_c_t = self._unwrap(r_c_b)

        w_mat, w_inv_mat, w_inv2_mat, lam_nt = self.nt_scaling(s_t, z_t)
        r_nt = -self.jordan_prod(self.jordan_inv(lam_nt), r_c_t)
        r_p = c_t + s_t
        if rho_reg == 0.0:
            h_inv = w_inv2_mat
            r_nt_scaled = (w_inv_mat @ r_nt.unsqueeze(-1)).squeeze(-1)
        else:
            d = int(s_t.shape[-1])
            det_s = self.lorentz_det(s_t).unsqueeze(-1).clamp_min(1e-24)
            det_z = self.lorentz_det(z_t).unsqueeze(-1).clamp_min(1e-24)
            s_bar = s_t / det_s.sqrt()
            z_bar = z_t / det_z.sqrt()
            sz_bar = (s_bar * z_bar).sum(dim=-1, keepdim=True)
            gamma = (0.5 * (1.0 + sz_bar)).clamp_min(1e-12).sqrt()
            w_bar = (s_bar + self._negate_tail(z_bar)) / (2.0 * gamma)
            eta = (det_s / det_z) ** 0.25
            h_inv = self._build_reg_inv_matrix(
                w_bar[..., :1], w_bar[..., 1:], eta, float(rho_reg), d
            )
            g_mat = self._build_reg_inv_w_matrix(
                w_bar[..., :1], w_bar[..., 1:], eta, float(rho_reg), d
            )
            r_nt_scaled = (g_mat @ r_nt.unsqueeze(-1)).squeeze(-1)

        rhs_in = r_nt_scaled + (h_inv @ r_p.unsqueeze(-1)).squeeze(-1)

        cx_t_mat = cx_t.transpose(-1, -2)
        h_cx = h_inv @ cx_t
        d_q = cx_t_mat @ h_cx
        d_q = 0.5 * (d_q + d_q.transpose(-1, -2))
        dq_vec = (cx_t_mat @ rhs_in.unsqueeze(-1)).squeeze(-1)

        if cu_b is not None:
            cu_t = self._unwrap(cu_b)
            cu_t_mat = cu_t.transpose(-1, -2)
            h_cu = h_inv @ cu_t
            d_r_raw = cu_t_mat @ h_cu
            d_r: Any | None = 0.5 * (d_r_raw + d_r_raw.transpose(-1, -2))
            d_m: Any | None = cx_t_mat @ h_cu
            dr_vec: Any | None = (cu_t_mat @ rhs_in.unsqueeze(-1)).squeeze(-1)
        else:
            d_r = None
            d_m = None
            dr_vec = None

        return d_q, d_r, d_m, dq_vec, dr_vec, w_mat, w_inv_mat, h_inv, r_nt, lam_nt

    def condense_cone_rhs_only(
        self,
        c_b: Any,
        s_b: Any,
        cx_b: Any,
        cu_b: Any | None,
        W: Any,
        W_inv: Any,
        H_inv: Any,
        lam_nt: Any,
        r_c_b: Any,
    ) -> tuple[Any, Any | None, Any]:
        """Recompute condensed gradient RHS reusing saved NT scaling factors."""
        c_t = self._unwrap(c_b)
        s_t = self._unwrap(s_b)
        cx_t = self._unwrap(cx_b)
        w_t = self._unwrap(W)
        w_inv_t = self._unwrap(W_inv)
        h_inv_t = self._unwrap(H_inv)
        lam_t = self._unwrap(lam_nt)
        r_c_t = self._unwrap(r_c_b)
        if w_inv_t.shape != w_t.shape:
            raise ValueError(f"W_inv shape {w_inv_t.shape} must match W shape {w_t.shape}")

        r_nt = -self.jordan_prod(self.jordan_inv(lam_t), r_c_t)
        r_p = c_t + s_t
        rhs_in = self._apply_h_inv_w(w_t, w_inv_t, h_inv_t, r_nt) + (
            h_inv_t @ r_p.unsqueeze(-1)
        ).squeeze(-1)

        dq_vec = (cx_t.transpose(-1, -2) @ rhs_in.unsqueeze(-1)).squeeze(-1)
        if cu_b is not None:
            cu_t = self._unwrap(cu_b)
            dr_vec: Any | None = (cu_t.transpose(-1, -2) @ rhs_in.unsqueeze(-1)).squeeze(-1)
        else:
            dr_vec = None
        return dq_vec, dr_vec, r_nt

    def recover_cone_block(
        self,
        c_b: Any,
        s_b: Any,
        cx_b: Any,
        cu_b: Any | None,
        dx: Any,
        du: Any | None,
        W: Any,
        W_inv: Any,
        H_inv: Any,
        r_nt: Any,
    ) -> tuple[Any, Any]:
        """Recover primal slack step ``ds`` and dual step ``dz`` for one cone block."""
        c_t = self._unwrap(c_b)
        s_t = self._unwrap(s_b)
        cx_t = self._unwrap(cx_b)
        dx_t = self._unwrap(dx)
        w_t = self._unwrap(W)
        w_inv_t = self._unwrap(W_inv)
        h_inv_t = self._unwrap(H_inv)
        r_nt_t = self._unwrap(r_nt)
        if w_inv_t.shape != w_t.shape:
            raise ValueError(f"W_inv shape {w_inv_t.shape} must match W shape {w_t.shape}")
        if h_inv_t.shape != w_t.shape:
            raise ValueError(f"H_inv shape {h_inv_t.shape} must match W shape {w_t.shape}")

        ds = -(c_t + s_t) - (cx_t @ dx_t.unsqueeze(-1)).squeeze(-1)
        if cu_b is not None and du is not None:
            cu_t = self._unwrap(cu_b)
            du_t = self._unwrap(du)
            ds = ds - (cu_t @ du_t.unsqueeze(-1)).squeeze(-1)
        dz = self._apply_h_inv_w(w_t, w_inv_t, h_inv_t, r_nt_t) - (
            h_inv_t @ ds.unsqueeze(-1)
        ).squeeze(-1)
        return ds, dz

    def cone_affine_rhs(self, lam_nt: Any) -> Any:
        """Compute affine-scaling complementarity RHS ``lam_nt o lam_nt``."""
        return self.jordan_prod(lam_nt, lam_nt)

    def cone_mehrotra_rhs(
        self,
        lam_nt: Any,
        W: Any,
        W_inv: Any,
        ds_aff: Any,
        dz_aff: Any,
        mu_corr: Any,
    ) -> Any:
        """Compute Mehrotra RHS ``lam_nt o lam_nt + (W^{-1} ds_aff) o (W dz_aff) - mu e``."""
        w_t = self._unwrap(W)
        w_inv_t = self._unwrap(W_inv)
        ds_t = self._unwrap(ds_aff)
        dz_t = self._unwrap(dz_aff)
        lam_sq = self.jordan_prod(lam_nt, lam_nt)
        ds_scaled = (w_inv_t @ ds_t.unsqueeze(-1)).squeeze(-1)
        dz_scaled = (w_t @ dz_t.unsqueeze(-1)).squeeze(-1)
        cross = self.jordan_prod(ds_scaled, dz_scaled)
        return self._subtract_scaled_identity(lam_sq + cross, mu_corr)

    def cone_barrier_rhs(self, lam_nt: Any, mu: Any) -> Any:
        """Compute barrier complementarity RHS ``lam_nt o lam_nt - mu e``."""
        return self._subtract_scaled_identity(self.jordan_prod(lam_nt, lam_nt), mu)

    def cone_step_sizes(
        self,
        s: Any,
        z: Any,
        ds: Any,
        dz: Any,
        tau: float | None = None,
    ) -> tuple[Any, Any]:
        """Compute per-batch ``(alpha_p, alpha_d)`` across all concatenated cone blocks."""
        s_t = self._unwrap(s)
        z_t = self._unwrap(z)
        ds_t = self._unwrap(ds)
        dz_t = self._unwrap(dz)
        if int(s_t.shape[-1]) != self._total_dim:
            raise ValueError(f"Expected last dim {self._total_dim}, got {int(s_t.shape[-1])}")

        alpha_p: Any = None
        alpha_d: Any = None
        offset = 0
        for d in self._cone_dims:
            ap_k = self.step_size_cone(
                s_t[..., offset : offset + d],
                ds_t[..., offset : offset + d],
                tau=tau,
            )
            ad_k = self.step_size_cone(
                z_t[..., offset : offset + d],
                dz_t[..., offset : offset + d],
                tau=tau,
            )
            alpha_p = ap_k if alpha_p is None else alpha_p.minimum(ap_k)
            alpha_d = ad_k if alpha_d is None else alpha_d.minimum(ad_k)
            offset += d
        return alpha_p, alpha_d

    def cone_gap(self, s: Any, z: Any) -> Any:
        """Return total complementarity gap ``sum_k s_k^T z_k`` of shape ``(...,)``."""
        s_t = self._unwrap(s)
        z_t = self._unwrap(z)
        if int(s_t.shape[-1]) != self._total_dim:
            raise ValueError(f"Expected last dim {self._total_dim}, got {int(s_t.shape[-1])}")
        return (s_t * z_t).sum(dim=-1)

    def cone_initial_mu(self, s: Any, z: Any, eps: float = 1e-4) -> Any:
        """Estimate initial per-cone barrier parameter ``mu = (s^T z) / num_cones``.

        Matches the ``lam_nt o lam_nt = mu e`` convention where each Lorentz cone
        ``Q^{d_k}`` has Jordan identity ``e_k = (1, 0, ..., 0)`` of trace 1.
        """
        gap = self.cone_gap(s, z)
        floor = max(self._barrier.mu_min, eps * eps)
        return (gap / float(self.num_cones)).clamp_min(floor)


__all__ = [
    "AdaptiveLoqoBarrier",
    "BarrierUpdate",
    "ConstraintHandlingSpec",
    "EqualityHandling",
    "ExplicitIpm",
    "FractionToBoundary",
    "GondzioBarrier",
    "ImplicitIpm",
    "InequalityHandling",
    "MehrotraBarrier",
    "MonotoneBarrier",
    "NullSpaceProjection",
    "ParamUpdate",
    "PiqpInequality",
    "PiqpParamUpdate",
    "PmmEquality",
    "PmmInequality",
    "PmmParamUpdate",
    "ProximalParamUpdate",
    "SocpConeHandling",
]
