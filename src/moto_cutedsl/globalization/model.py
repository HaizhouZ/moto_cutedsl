"""Outer-loop ``Globalization`` strategies (sealed node/edge-organized ``model.py``).

Includes IPOPT (Wächter & Biegler 2006, Section 3.3) ``FeasibilityRestorationPhase``
operating strictly on per-node / per-edge slack blocks with **zero global dense KKT**.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from kCuteDSL.contracts import ContractBase
from kCuteDSL.types import CuteStreamLike

from moto_cutedsl.backward_pass import BlockCyclicElimination
from moto_cutedsl.constraint_handling import PmmEquality, PmmInequality
from moto_cutedsl.model import Globalization, LqocEval, LQOCSubBlockSolver, NodeBlock
from moto_cutedsl.optimizers.results import OptimizationResult


class _RestoOps(ContractBase):
    """Static tensor-handle helpers for sealed ``FeasibilityRestorationPhase``."""

    @staticmethod
    def unwrap(x: Any) -> Any:
        fn = getattr(x, "unwrap", None)
        return fn() if callable(fn) else x

    @staticmethod
    def frac_to_boundary(val: Any, dval: Any, tau: float = 0.995) -> float:
        neg = dval.lt(0.0)
        if not bool(neg.any().item()):
            return 1.0
        neg_one = -val.new_ones(val.shape)
        inf_t = val.new_full(val.shape, float("inf"))
        cand = ((-tau * val) / dval.where(neg, neg_one)).where(neg, inf_t)
        return float(min(1.0, float(cand.min().item())))


@dataclass(frozen=True)
class RestorationResult(ContractBase):
    """Outcome of an IPOPT Section 3.3 ``FeasibilityRestorationPhase`` run."""

    status: str  # "restored" | "local_infeasibility" | "max_iters"
    iterations: int
    theta_ref: float
    theta_final: float
    objective_final: float
    primal: Any
    p_slack: Any
    n_slack: Any


class FeasibilityRestorationPhase(ContractBase):
    """IPOPT (Wächter & Biegler 2006, Section 3.3) Feasibility Restoration Phase.

    Operates strictly on per-node / per-edge slack blocks ``(p_i, n_i)`` and
    ``(p_e, n_e)`` via ``BlockLinalgBackend`` + ``BlockCyclicElimination`` (zero
    global dense KKT assembly).

    Solves the exact L1 violation minimization problem with proximal regularization
    to the reference point ``y_R``:

        min_{y, p>=0, n>=0}  rho * sum(p + n) + 0.5 * zeta * ||D_R (y - y_R)||^2
                             - mu_R * sum(log(p) + log(n))
        s.t.  c_eq(y)   - p_eq   + n_eq   = 0
              c_ineq(y) - p_ineq + n_ineq <= 0
    """

    def __init__(
        self,
        *,
        rho: float = 1000.0,
        zeta: float = 1.0,
        mu_init: float = 0.1,
        mu_min: float = 1e-8,
        mu_shrink: float = 0.2,
        kappa_resto: float = 0.9,
        infeas_tol: float = 1e-4,
        stat_tol: float = 1e-2,
        max_iters: int = 40,
        tau: float = 0.995,
    ) -> None:
        super().__init__()
        if rho <= 0.0:
            raise ValueError(f"rho must be > 0, got {rho}")
        if zeta <= 0.0:
            raise ValueError(f"zeta must be > 0, got {zeta}")
        if not (0.0 < kappa_resto < 1.0):
            raise ValueError(f"kappa_resto must be in (0, 1), got {kappa_resto}")
        if not (0.0 < tau < 1.0):
            raise ValueError(f"tau must be in (0, 1), got {tau}")
        self._rho = float(rho)
        self._zeta = float(zeta)
        self._mu_init = float(mu_init)
        self._mu_min = float(mu_min)
        self._mu_shrink = float(mu_shrink)
        self._kappa_resto = float(kappa_resto)
        self._infeas_tol = float(infeas_tol)
        self._stat_tol = float(stat_tol)
        self._max_iters = int(max_iters)
        self._tau = float(tau)
        # Reuse PMM orthogonal constraint handlers directly for restoration solves
        self._pmm_eq = PmmEquality(delta_init=1e-4, delta_min=1e-10)
        self._pmm_ineq = PmmInequality(rho_init=1e-4, rho_min=1e-10)

    @property
    def equality_handler(self) -> PmmEquality:
        return self._pmm_eq

    @property
    def inequality_handler(self) -> PmmInequality:
        return self._pmm_ineq

    @property
    def rho(self) -> float:
        return self._rho

    @property
    def zeta(self) -> float:
        return self._zeta

    @property
    def kappa_resto(self) -> float:
        return self._kappa_resto

    @property
    def infeas_tol(self) -> float:
        return self._infeas_tol

    @staticmethod
    def restoration_objective(
        p_slack: Any,
        n_slack: Any,
        y: Any,
        y_ref: Any,
        *,
        rho: float,
        zeta: float,
        d_r: Any = None,
        mu_r: float = 0.0,
    ) -> float:
        """Compute exact IPOPT restoration objective value (averaged across batch)."""
        p_t = _RestoOps.unwrap(p_slack)
        n_t = _RestoOps.unwrap(n_slack)
        y_t = _RestoOps.unwrap(y)
        yr_t = _RestoOps.unwrap(y_ref)
        diff = y_t - yr_t
        scaled = diff if d_r is None else diff * _RestoOps.unwrap(d_r)
        l1_pen = rho * (p_t.sum(dim=1) + n_t.sum(dim=1))
        prox = 0.5 * zeta * (scaled * scaled).sum(dim=1)
        barrier = (
            -(
                mu_r
                * (p_t.clamp_min(1e-30).log().sum(dim=1) + n_t.clamp_min(1e-30).log().sum(dim=1))
            )
            if mu_r > 0.0
            else 0.0
        )
        return float((l1_pen + prox + barrier).mean().item())

    def run(
        self,
        solver: LQOCSubBlockSolver,
        *,
        theta_ref: float,
        stream: CuteStreamLike,
        accept_fn: Any = None,
    ) -> RestorationResult:
        """Run IPOPT Section 3.3 restoration solver strictly over node/edge blocks."""
        bk: Any = getattr(solver, "backend", None)
        cur_primal_fn: Any = getattr(solver, "current_primal", None)
        build_blocks_fn: Any = getattr(solver, "build_blocks", None)
        if bk is None or not callable(cur_primal_fn) or not callable(build_blocks_fn):
            raise TypeError(
                "FeasibilityRestorationPhase requires solver with backend, "
                "current_primal(), and build_blocks()."
            )
        cu_stream = bk.current_stream(stream)
        y_ref_h: Any = cur_primal_fn()
        wrap: Any = type(y_ref_h)
        unwrap = _RestoOps.unwrap
        y_ref = unwrap(y_ref_h)
        y = y_ref.clone()
        b = int(y.shape[0])

        built: Any = build_blocks_fn(wrap(y), None, None, None, stream=cu_stream)
        nodes: list[Any] = list(built[0])
        edges: list[Any] = list(built[1])
        horizon = len(edges)
        dev = y.device
        rho = self._rho
        zeta = self._zeta
        mu_r = self._mu_init
        eps = 1e-4

        # Per-edge equality violation slacks (p_e, n_e) and multipliers v_e
        p_e = [e.res.clamp_min(0.0) + mu_r / rho + eps for e in edges]
        n_e = [(-e.res).clamp_min(0.0) + mu_r / rho + eps for e in edges]
        v_e = [e.res.new_zeros(e.res.shape) for e in edges]

        has_init = nodes[0].has_init_anchor
        has_term = nodes[horizon].has_term_anchor
        p_init = (
            nodes[0].r_init.clamp_min(0.0) + mu_r / rho + eps if has_init else y.new_zeros((b, 0))
        )
        n_init = (
            (-nodes[0].r_init).clamp_min(0.0) + mu_r / rho + eps
            if has_init
            else y.new_zeros((b, 0))
        )
        v_init = (
            nodes[0].r_init.new_zeros(nodes[0].r_init.shape) if has_init else y.new_zeros((b, 0))
        )
        p_term = (
            nodes[horizon].r_term.clamp_min(0.0) + mu_r / rho + eps
            if has_term
            else y.new_zeros((b, 0))
        )
        n_term = (
            (-nodes[horizon].r_term).clamp_min(0.0) + mu_r / rho + eps
            if has_term
            else y.new_zeros((b, 0))
        )
        v_term = (
            nodes[horizon].r_term.new_zeros(nodes[horizon].r_term.shape)
            if has_term
            else y.new_zeros((b, 0))
        )

        # Per-node inequality violation slacks (p_i, n_i, s_i) and duals v_i
        p_in = [n.c_ineq.clamp_min(0.0) + mu_r / rho + eps for n in nodes]
        n_in = [n.c_ineq.new_full(n.c_ineq.shape, mu_r / rho + eps) for n in nodes]
        s_in = [(-n.c_ineq).clamp_min(0.0) + eps for n in nodes]
        v_in = [
            (mu_r / s_i).clamp(1e-6, 0.5 * rho) if int(s_i.shape[1]) > 0 else y.new_zeros((b, 0))
            for s_i in s_in
        ]

        # Snapshot reference per-node (x_ref_i, u_ref_i)
        x_ref_list = [n.x.clone() for n in nodes]
        u_ref_list = [n.u.clone() if n.u is not None else None for n in nodes]

        theta_target = self._kappa_resto * theta_ref
        theta_cur = theta_ref
        theta_prev = theta_ref
        stall_count = 0
        status = "max_iters"
        iters = 0
        bce = BlockCyclicElimination(bk)

        for it in range(1, self._max_iters + 1):
            iters = it
            built = build_blocks_fn(wrap(y), None, None, None, stream=cu_stream)
            nodes = list(built[0])
            edges = list(built[1])

            # Compute theta across nodes/edges in parallel
            eq_l1 = y.new_zeros((b,))
            for e in edges:
                eq_l1 = eq_l1 + e.res.abs().sum(dim=1)
            if has_init:
                eq_l1 = eq_l1 + nodes[0].r_init.abs().sum(dim=1)
            if has_term:
                eq_l1 = eq_l1 + nodes[horizon].r_term.abs().sum(dim=1)
            in_l1 = y.new_zeros((b,))
            for nd in nodes:
                if int(nd.c_ineq.shape[1]) > 0:
                    in_l1 = in_l1 + nd.c_ineq.clamp_min(0.0).sum(dim=1)
            theta_cur = float((eq_l1 + in_l1).mean().item())

            if theta_cur <= theta_target and (accept_fn is None or bool(accept_fn(theta_cur))):
                status = "restored"
                break

            if it > 2:
                if abs(theta_prev - theta_cur) <= 1e-5 * max(1.0, theta_cur):
                    stall_count += 1
                else:
                    stall_count = 0
                if stall_count >= 4 and theta_cur > self._infeas_tol:
                    status = "local_infeasibility"
                    break
            theta_prev = theta_cur

            # Build per-node condensed Hessians & gradients for restoration barrier step
            condensed: list[NodeBlock] = []
            max_ry = 0.0
            max_cres = 0.0
            max_rpn = 0.0
            for i, nd in enumerate(nodes):
                nx = int(nd.x.shape[1])
                eye_x = unwrap(bk.eye(nx, dtype="float64", device=dev)).unsqueeze(0)
                rx = zeta * (nd.x - x_ref_list[i])
                Q_i = zeta * eye_x.expand(b, nx, nx).clone()
                if nd.has_init_anchor:
                    rx = rx + v_init
                if nd.has_term_anchor:
                    rx = rx + v_term
                if i < horizon:
                    rx = rx + unwrap(
                        bk.bmm(wrap(edges[i].J_src.transpose(-1, -2)), wrap(v_e[i].unsqueeze(-1)))
                    ).squeeze(-1)
                if i > 0:
                    rx = rx + unwrap(
                        bk.bmm(
                            wrap(edges[i - 1].J_dst.transpose(-1, -2)),
                            wrap(v_e[i - 1].unsqueeze(-1)),
                        )
                    ).squeeze(-1)

                ru: Any = None
                R_i: Any = None
                M_i: Any = None
                if nd.u is not None and u_ref_list[i] is not None:
                    nu = int(nd.u.shape[1])
                    eye_u = unwrap(bk.eye(nu, dtype="float64", device=dev)).unsqueeze(0)
                    ru = zeta * (nd.u - u_ref_list[i])
                    if i < horizon:
                        ru = ru + unwrap(
                            bk.bmm(wrap(edges[i].J_u.transpose(-1, -2)), wrap(v_e[i].unsqueeze(-1)))
                        ).squeeze(-1)
                    R_i = zeta * eye_u.expand(b, nu, nu).clone()
                    M_i = y.new_zeros((b, nx, nu))

                if int(nd.c_ineq.shape[1]) > 0:
                    pi, ni_, si, vi = p_in[i], n_in[i], s_in[i], v_in[i]
                    c_ri = nd.c_ineq + si - pi + ni_
                    rp_i = rho - vi - mu_r / pi
                    rn_i = rho + vi - mu_r / ni_
                    rs_i = vi - mu_r / si
                    max_cres = max(max_cres, float(c_ri.abs().max().item()))
                    max_rpn = max(
                        max_rpn,
                        float(rp_i.abs().max().item()),
                        float(rn_i.abs().max().item()),
                        float(rs_i.abs().max().item()),
                    )
                    pw = (pi * pi) / mu_r
                    nw = (ni_ * ni_) / mu_r
                    sw = (si * si) / mu_r
                    dv_i = pw + nw + sw
                    rhs_vi = -c_ri - pw * rp_i + nw * rn_i + sw * rs_i
                    sig_i = 1.0 / dv_i.clamp_min(1e-18)
                    rx = rx + unwrap(
                        bk.bmm(wrap(nd.C_x.transpose(-1, -2)), wrap(vi.unsqueeze(-1)))
                    ).squeeze(-1)
                    max_ry = max(max_ry, float(rx.abs().max().item()))
                    rx = rx - unwrap(
                        bk.bmm(wrap(nd.C_x.transpose(-1, -2)), wrap((sig_i * rhs_vi).unsqueeze(-1)))
                    ).squeeze(-1)
                    cx_t = nd.C_x.transpose(-1, -2)
                    Q_i = Q_i + unwrap(bk.bmm(wrap(cx_t * sig_i.unsqueeze(1)), wrap(nd.C_x)))
                    if ru is not None and R_i is not None and M_i is not None:
                        ru = ru + unwrap(
                            bk.bmm(wrap(nd.C_u.transpose(-1, -2)), wrap(vi.unsqueeze(-1)))
                        ).squeeze(-1)
                        max_ry = max(max_ry, float(ru.abs().max().item()))
                        ru = ru - unwrap(
                            bk.bmm(
                                wrap(nd.C_u.transpose(-1, -2)),
                                wrap((sig_i * rhs_vi).unsqueeze(-1)),
                            )
                        ).squeeze(-1)
                        cu_t = nd.C_u.transpose(-1, -2)
                        R_i = R_i + unwrap(bk.bmm(wrap(cu_t * sig_i.unsqueeze(1)), wrap(nd.C_u)))
                        M_i = M_i + unwrap(bk.bmm(wrap(cx_t * sig_i.unsqueeze(1)), wrap(nd.C_u)))
                else:
                    max_ry = max(max_ry, float(rx.abs().max().item()))
                    if ru is not None:
                        max_ry = max(max_ry, float(ru.abs().max().item()))

                condensed.append(
                    NodeBlock(
                        node_name=nd.node_name,
                        x=nd.x,
                        u=nd.u,
                        s=nd.s,
                        z=nd.z,
                        Q=Q_i,
                        R=R_i,
                        M=M_i,
                        q=rx,
                        r=ru,
                        c_ineq=nd.c_ineq,
                        C_x=nd.C_x,
                        C_u=nd.C_u,
                        cost=nd.cost,
                        has_init_anchor=nd.has_init_anchor,
                        r_init=nd.r_init,
                        has_term_anchor=nd.has_term_anchor,
                        r_term=nd.r_term,
                    )
                )

            # Check per-edge residuals and form diagonal Schur weights d_v_e
            edge_dv: list[Any] = []
            edge_rhs_shift: list[Any] = []
            for idx_e, e in enumerate(edges):
                c_re = e.res - p_e[idx_e] + n_e[idx_e]
                rp_e = rho - v_e[idx_e] - mu_r / p_e[idx_e]
                rn_e = rho + v_e[idx_e] - mu_r / n_e[idx_e]
                max_cres = max(max_cres, float(c_re.abs().max().item()))
                max_rpn = max(
                    max_rpn, float(rp_e.abs().max().item()), float(rn_e.abs().max().item())
                )
                pw = (p_e[idx_e] * p_e[idx_e]) / mu_r
                nw = (n_e[idx_e] * n_e[idx_e]) / mu_r
                edge_dv.append(pw + nw)
                edge_rhs_shift.append(c_re + pw * rp_e - nw * rn_e)

            if has_init:
                c_r0 = nodes[0].r_init - p_init + n_init
                rp_0 = rho - v_init - mu_r / p_init
                rn_0 = rho + v_init - mu_r / n_init
                max_cres = max(max_cres, float(c_r0.abs().max().item()))
                max_rpn = max(
                    max_rpn, float(rp_0.abs().max().item()), float(rn_0.abs().max().item())
                )
            if has_term:
                c_rT = nodes[horizon].r_term - p_term + n_term
                rp_T = rho - v_term - mu_r / p_term
                rn_T = rho + v_term - mu_r / n_term
                max_cres = max(max_cres, float(c_rT.abs().max().item()))
                max_rpn = max(
                    max_rpn, float(rp_T.abs().max().item()), float(rn_T.abs().max().item())
                )

            kkt_res = max(max_ry, max_cres, max_rpn)
            if kkt_res <= max(self._stat_tol, 5.0 * mu_r):
                if mu_r <= self._mu_min * 1.01:
                    status = "local_infeasibility" if theta_cur > self._infeas_tol else "restored"
                    break
                mu_r = max(self._mu_min, self._mu_shrink * mu_r)
                continue

            # Solve node/edge block system via BlockCyclicElimination with PMM proximal reg
            primal_reg = self._pmm_ineq.primal_reg(kkt_res)
            dual_reg = max(
                self._pmm_eq.dual_reg(kkt_res),
                float(sum(float(dv.mean().item()) for dv in edge_dv) / max(1, len(edge_dv))),
            )
            node_steps, dlam_edges, dlam_init, dlam_term = bce.solve_blocks(
                condensed,
                edges,
                primal_reg=primal_reg,
                dual_reg=dual_reg,
                stream=cu_stream,
            )

            # Recover (dp, dn, ds) locally per node/edge with fraction-to-boundary
            alpha_p = 1.0
            alpha_d = 1.0
            dp_e_l: list[Any] = []
            dn_e_l: list[Any] = []
            for idx_e in range(horizon):
                dv_e = dlam_edges[idx_e]
                rp_e = rho - v_e[idx_e] - mu_r / p_e[idx_e]
                rn_e = rho + v_e[idx_e] - mu_r / n_e[idx_e]
                dp = ((p_e[idx_e] * p_e[idx_e]) / mu_r) * (dv_e - rp_e)
                dn = ((n_e[idx_e] * n_e[idx_e]) / mu_r) * (-dv_e - rn_e)
                dp_e_l.append(dp)
                dn_e_l.append(dn)
                alpha_p = min(
                    alpha_p,
                    _RestoOps.frac_to_boundary(p_e[idx_e], dp, self._tau),
                    _RestoOps.frac_to_boundary(n_e[idx_e], dn, self._tau),
                )
                alpha_d = min(
                    alpha_d,
                    _RestoOps.frac_to_boundary(
                        (rho - v_e[idx_e]).clamp_min(1e-12), -dv_e, self._tau
                    ),
                    _RestoOps.frac_to_boundary(
                        (rho + v_e[idx_e]).clamp_min(1e-12), dv_e, self._tau
                    ),
                )

            dp_in_l: list[Any] = []
            dn_in_l: list[Any] = []
            ds_in_l: list[Any] = []
            dv_in_l: list[Any] = []
            for i, nd in enumerate(nodes):
                if int(nd.c_ineq.shape[1]) == 0:
                    dp_in_l.append(None)
                    dn_in_l.append(None)
                    ds_in_l.append(None)
                    dv_in_l.append(None)
                    continue
                dx_i, du_i = node_steps[i]
                cdy = unwrap(bk.bmm(wrap(nd.C_x), wrap(dx_i.unsqueeze(-1)))).squeeze(-1)
                if du_i is not None:
                    cdy = cdy + unwrap(bk.bmm(wrap(nd.C_u), wrap(du_i.unsqueeze(-1)))).squeeze(-1)
                pi, ni_, si, vi = p_in[i], n_in[i], s_in[i], v_in[i]
                c_ri = nd.c_ineq + si - pi + ni_
                rp_i = rho - vi - mu_r / pi
                rn_i = rho + vi - mu_r / ni_
                rs_i = vi - mu_r / si
                pw = (pi * pi) / mu_r
                nw = (ni_ * ni_) / mu_r
                sw = (si * si) / mu_r
                dv_i = (cdy + c_ri + pw * rp_i - nw * rn_i - sw * rs_i) / (pw + nw + sw).clamp_min(
                    1e-18
                )
                dp = pw * (dv_i - rp_i)
                dn = nw * (-dv_i - rn_i)
                ds = sw * (-dv_i - rs_i)
                dp_in_l.append(dp)
                dn_in_l.append(dn)
                ds_in_l.append(ds)
                dv_in_l.append(dv_i)
                alpha_p = min(
                    alpha_p,
                    _RestoOps.frac_to_boundary(pi, dp, self._tau),
                    _RestoOps.frac_to_boundary(ni_, dn, self._tau),
                    _RestoOps.frac_to_boundary(si, ds, self._tau),
                )
                alpha_d = min(
                    alpha_d,
                    _RestoOps.frac_to_boundary(vi, dv_i, self._tau),
                    _RestoOps.frac_to_boundary((rho - vi).clamp_min(1e-12), -dv_i, self._tau),
                )

            alpha = min(alpha_p, alpha_d)

            # Update per-node/per-edge primal-dual variables
            dx_parts = [wrap(dx_i) for dx_i, _ in node_steps]
            du_parts = [wrap(du_i) for _, du_i in node_steps[:-1] if du_i is not None]
            dy_flat = unwrap(bk.cat(tuple(dx_parts + du_parts), dim=-1))
            y = y + alpha * dy_flat

            for idx_e in range(horizon):
                v_e[idx_e] = (v_e[idx_e] + alpha * dlam_edges[idx_e]).clamp(
                    -rho + 1e-12, rho - 1e-12
                )
                p_e[idx_e] = (p_e[idx_e] + alpha * dp_e_l[idx_e]).clamp_min(1e-12)
                n_e[idx_e] = (n_e[idx_e] + alpha * dn_e_l[idx_e]).clamp_min(1e-12)
            if has_init and dlam_init is not None:
                v_init = (v_init + alpha * dlam_init).clamp(-rho + 1e-12, rho - 1e-12)
            if has_term and dlam_term is not None:
                v_term = (v_term + alpha * dlam_term).clamp(-rho + 1e-12, rho - 1e-12)
            for i in range(horizon + 1):
                if dv_in_l[i] is not None:
                    v_in[i] = (v_in[i] + alpha * dv_in_l[i]).clamp(1e-12, rho - 1e-12)
                    p_in[i] = (p_in[i] + alpha * dp_in_l[i]).clamp_min(1e-12)
                    n_in[i] = (n_in[i] + alpha * dn_in_l[i]).clamp_min(1e-12)
                    s_in[i] = (s_in[i] + alpha * ds_in_l[i]).clamp_min(1e-12)

            if mu_r <= self._mu_min * 1.01 and alpha < 1e-4:
                status = "local_infeasibility" if theta_cur > self._infeas_tol else "restored"
                break

        # Concatenate final p, n slacks for result inspection
        p_all_parts = [wrap(t) for t in p_e] + [wrap(t) for t in p_in if int(t.shape[1]) > 0]
        n_all_parts = [wrap(t) for t in n_e] + [wrap(t) for t in n_in if int(t.shape[1]) > 0]
        p_flat = unwrap(bk.cat(tuple(p_all_parts), dim=-1))
        n_flat = unwrap(bk.cat(tuple(n_all_parts), dim=-1))
        obj_final = FeasibilityRestorationPhase.restoration_objective(
            p_flat, n_flat, y, y_ref, rho=rho, zeta=zeta, d_r=None, mu_r=mu_r
        )
        return RestorationResult(
            status=status,
            iterations=iters,
            theta_ref=theta_ref,
            theta_final=theta_cur,
            objective_final=obj_final,
            primal=wrap(y),
            p_slack=wrap(p_flat),
            n_slack=wrap(n_flat),
        )


class MeritBacktrackGlobalization(Globalization, ContractBase):
    """Exact L1 merit function ``phi_nu = f + nu * (||r_eq||_1 + ||c_ineq^+||_1)`` backtracking."""

    def __init__(
        self,
        *,
        penalty_init: float = 10.0,
        penalty_margin: float = 1.0,
        armijo_c1: float = 1e-4,
        backtrack_factor: float = 0.5,
        min_alpha: float = 1e-4,
    ) -> None:
        super().__init__()
        self._penalty = penalty_init
        self._margin = penalty_margin
        self._c1 = armijo_c1
        self._beta = backtrack_factor
        self._min_alpha = min_alpha
        self._status = "init"

    @property
    def status(self) -> str:
        return self._status

    def _merit(self, ev: LqocEval, penalty: float) -> float:
        return ev.cost + penalty * ev.violation

    def run(
        self,
        solver: LQOCSubBlockSolver,
        *,
        max_iters: int,
        stream: CuteStreamLike,
    ) -> OptimizationResult:
        penalty = self._penalty
        cur = solver.evaluate_current(stream=stream)
        converged = solver.is_converged(cur)
        self._status = "converged" if converged else "max_iters"
        iters = 0

        for it in range(1, max_iters + 1):
            if converged:
                self._status = "converged"
                break
            step = solver.compute_step(stream=stream)
            if cur.violation > 1e-12:
                needed = (max(0.0, step.directional_deriv) / cur.violation) + self._margin
                penalty = max(penalty, needed)
            cur_merit = self._merit(cur, penalty)
            d_merit = step.directional_deriv - penalty * cur.violation

            alpha = 1.0
            accepted = False
            while alpha >= self._min_alpha:
                trial = solver.evaluate_trial(step, alpha, alpha, stream=stream)
                if self._merit(trial, penalty) <= cur_merit + self._c1 * alpha * min(d_merit, 0.0):
                    accepted = True
                    break
                alpha *= self._beta

            if not accepted:
                converged = False
                self._status = "line_search_failed"
                iters = it
                break
            solver.apply_step(step, alpha, alpha, stream=stream)
            iters = it
            cur = solver.evaluate_current(stream=stream)
            converged = solver.is_converged(cur)

        if converged:
            self._status = "converged"
        elif self._status != "line_search_failed":
            self._status = "max_iters"

        result = solver.build_result(iterations=iters, converged=converged, metrics=cur)
        assert isinstance(result, OptimizationResult)
        return result


class FilterLineSearchGlobalization(Globalization, ContractBase):
    """IPOPT ``(theta, phi)`` Pareto filter line search with Section 3.3 restoration phase."""

    def __init__(
        self,
        *,
        gamma_theta: float = 1e-5,
        gamma_phi: float = 1e-5,
        armijo_c1: float = 1e-4,
        switch_delta: float = 1e-5,
        backtrack_factor: float = 0.5,
        min_alpha: float = 1e-4,
        restoration: FeasibilityRestorationPhase | None = None,
        enable_restoration: bool = True,
    ) -> None:
        super().__init__()
        self._gamma_theta = gamma_theta
        self._gamma_phi = gamma_phi
        self._c1 = armijo_c1
        self._switch_delta = switch_delta
        self._beta = backtrack_factor
        self._min_alpha = min_alpha
        self._restoration = (
            restoration if restoration is not None else FeasibilityRestorationPhase()
        )
        self._enable_restoration = enable_restoration
        self._restoration_entries = 0
        self._restoration_iters = 0
        self._status = "init"
        self._last_restoration: RestorationResult | None = None

    @property
    def restoration_entries(self) -> int:
        return self._restoration_entries

    @property
    def restoration_iters(self) -> int:
        return self._restoration_iters

    @property
    def status(self) -> str:
        return self._status

    @property
    def last_restoration(self) -> RestorationResult | None:
        return self._last_restoration

    def _is_acceptable(self, theta: float, phi: float, filt: list[tuple[float, float]]) -> bool:
        for th_j, ph_j in filt:
            if theta > (1.0 - self._gamma_theta) * th_j and phi > ph_j - self._gamma_phi * th_j:
                return False
        return True

    def run(
        self,
        solver: LQOCSubBlockSolver,
        *,
        max_iters: int,
        stream: CuteStreamLike,
    ) -> OptimizationResult:
        filt: list[tuple[float, float]] = []
        self._restoration_entries = 0
        self._restoration_iters = 0
        self._last_restoration = None
        cur = solver.evaluate_current(stream=stream)
        converged = solver.is_converged(cur)
        self._status = "converged" if converged else "max_iters"
        iters = 0

        for it in range(1, max_iters + 1):
            if converged:
                self._status = "converged"
                break
            step = solver.compute_step(stream=stream)
            cur_theta = cur.violation
            cur_phi = cur.barrier_obj
            d_phi = step.directional_deriv

            alpha = 1.0
            accepted = False
            while alpha >= self._min_alpha:
                trial = solver.evaluate_trial(step, alpha, alpha, stream=stream)
                t_theta = trial.violation
                t_phi = trial.barrier_obj
                if not self._is_acceptable(t_theta, t_phi, filt):
                    alpha *= self._beta
                    continue

                switching = d_phi < 0.0 and alpha * ((-d_phi) ** 2.3) > self._switch_delta * (
                    cur_theta**1.1
                )
                if switching:
                    if t_phi <= cur_phi + self._c1 * alpha * d_phi:
                        accepted = True
                        break
                elif (
                    t_theta <= (1.0 - self._gamma_theta) * cur_theta
                    or t_phi <= cur_phi - self._gamma_phi * cur_theta
                ):
                    accepted = True
                    break
                alpha *= self._beta

            if accepted:
                if d_phi >= 0.0:
                    filt.append((cur_theta, cur_phi))
                solver.apply_step(step, alpha, alpha, stream=stream)
                iters = it
                cur = solver.evaluate_current(stream=stream)
                converged = solver.is_converged(cur)
                continue

            if self._enable_restoration and cur_theta > 1e-12:
                set_primal_fn = getattr(solver, "set_primal", None)
                if callable(set_primal_fn):
                    filt.append(
                        (
                            (1.0 - self._gamma_theta) * cur_theta,
                            cur_phi - self._gamma_phi * cur_theta,
                        )
                    )
                    self._restoration_entries += 1
                    resto = self._restoration.run(
                        solver,
                        theta_ref=cur_theta,
                        stream=stream,
                        accept_fn=lambda th, _f=filt, _ph=cur_phi: self._is_acceptable(th, _ph, _f),
                    )
                    self._restoration_iters += resto.iterations
                    self._last_restoration = resto
                    set_primal_fn(resto.primal)
                    iters = it
                    cur = solver.evaluate_current(stream=stream)
                    if resto.status == "local_infeasibility":
                        converged = False
                        self._status = "local_infeasibility"
                        break
                    converged = solver.is_converged(cur)
                    continue

            converged = False
            self._status = "line_search_failed"
            iters = it
            break

        if converged:
            self._status = "converged"
        elif self._status not in ("local_infeasibility", "line_search_failed"):
            self._status = "max_iters"

        result = solver.build_result(iterations=iters, converged=converged, metrics=cur)
        assert isinstance(result, OptimizationResult)
        return result


class TrustRegionGlobalization(Globalization, ContractBase):
    """Adaptive trust-region globalization over exact L1 merit reduction ratio."""

    def __init__(
        self,
        *,
        radius_init: float = 10.0,
        radius_min: float = 1e-3,
        radius_max: float = 100.0,
        penalty: float = 10.0,
        eta_accept: float = 0.05,
        eta_expand: float = 0.75,
        shrink_factor: float = 0.5,
        expand_factor: float = 2.0,
    ) -> None:
        super().__init__()
        self._radius_init = radius_init
        self._radius_min = radius_min
        self._radius_max = radius_max
        self._penalty = penalty
        self._eta_accept = eta_accept
        self._eta_expand = eta_expand
        self._shrink = shrink_factor
        self._expand = expand_factor

    def _merit(self, ev: LqocEval) -> float:
        return ev.cost + self._penalty * ev.violation

    def run(
        self,
        solver: LQOCSubBlockSolver,
        *,
        max_iters: int,
        stream: CuteStreamLike,
    ) -> OptimizationResult:
        radius = self._radius_init
        cur = solver.evaluate_current(stream=stream)
        converged = solver.is_converged(cur)
        iters = 0

        for it in range(1, max_iters + 1):
            if converged:
                break
            step = solver.compute_step(stream=stream)
            cur_merit = self._merit(cur)

            alpha = 1.0
            norm_fn = getattr(step.dy, "unwrap", None)
            if callable(norm_fn):
                dy_t: Any = norm_fn()
                dy_norm = float(dy_t.abs().max().item())
                if dy_norm > radius and dy_norm > 0.0:
                    alpha = radius / dy_norm

            trial = solver.evaluate_trial(step, alpha, alpha, stream=stream)
            ared = cur_merit - self._merit(trial)
            pred = max(1e-12, self._penalty * max(0.0, cur.violation - trial.violation))
            ratio = ared / pred if cur.violation > 1e-8 else 1.0

            if ratio >= self._eta_accept or radius <= self._radius_min:
                solver.apply_step(step, alpha, alpha, stream=stream)
                iters = it
                cur = solver.evaluate_current(stream=stream)
                converged = solver.is_converged(cur)
                if ratio >= self._eta_expand:
                    radius = min(self._radius_max, radius * self._expand)
            else:
                radius = max(self._radius_min, radius * self._shrink)
                solver.apply_step(step, alpha, alpha, stream=stream)
                iters = it
                cur = solver.evaluate_current(stream=stream)
                converged = solver.is_converged(cur)

        result = solver.build_result(iterations=iters, converged=converged, metrics=cur)
        assert isinstance(result, OptimizationResult)
        return result


__all__ = [
    "FeasibilityRestorationPhase",
    "FilterLineSearchGlobalization",
    "MeritBacktrackGlobalization",
    "RestorationResult",
    "TrustRegionGlobalization",
]
