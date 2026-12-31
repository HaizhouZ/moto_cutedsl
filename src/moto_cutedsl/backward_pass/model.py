"""Sealed node/edge block-level ``BackwardPassBlockElimination`` implementations.

Zero ``torch`` imports and **zero global dense KKT assembly**:
- ``RiccatiBackwardPass`` solves only tiny ``(B, nu, nu)`` / ``(B, nx, nx)`` blocks.
- ``BlockCyclicElimination`` performs odd/even block cyclic Schur reduction directly
  on a block-tridiagonal list of ``(B, nr, nr)`` multiplier blocks.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from kCuteDSL.contracts import ContractBase
from kCuteDSL.types import CuteStreamLike

from moto_cutedsl.model import (
    BackwardPassBlockElimination,
    BlockLinalgBackend,
    BlockTask,
    EdgeBlock,
    ExecutionPlan,
    NodeBlock,
    SparseBlockScheduler,
    SymmetricLdltSolver,
)


@dataclass(frozen=True)
class StackedBucketInput(ContractBase):
    """Pre-stacked contiguous FP32 tensors for one homogeneous-``nu`` stage bucket.

    For ``nu == 0`` (flight/ballistic stages), ``r_b``, ``m_b``, ``g_u_b``, and ``ju_b``
    are ``None`` (or empty views); all active tensors have leading batch dim ``B * cnt``.
    """

    nu: int
    cnt: int
    q_b: Any
    g_x_b: Any
    jsrc_b: Any
    e_in_x_b: Any
    node_t_i32: Any
    r_b: Any | None = None
    m_b: Any | None = None
    g_u_b: Any | None = None
    ju_b: Any | None = None


@dataclass(frozen=True)
class StackedChainInput(ContractBase):
    """Pre-stacked contiguous FP32 heterogeneous-``nu`` OCP chain input (zero ``bk.cat``)."""

    batch: int
    horizon: int
    nx: int
    has_init: bool
    has_term: bool
    buckets: tuple[StackedBucketInput, ...]
    res_e: Any
    r_init: Any | None
    q_term: Any
    g_term: Any
    e_in_term: Any
    r_term: Any | None = None


class _BpOps(ContractBase):
    @staticmethod
    def unwrap(handle: Any) -> Any:
        fn = getattr(handle, "unwrap", None)
        return fn() if callable(fn) else handle


class RiccatiBackwardPass(BackwardPassBlockElimination, ContractBase):
    """Hippo-style Riccati recursion with exact terminal-anchor multiplier sensitivity."""

    def __init__(self, backend: BlockLinalgBackend) -> None:
        super().__init__()
        self._backend = backend
        self._last_plan: ExecutionPlan | None = None

    @property
    def last_plan(self) -> ExecutionPlan | None:
        return self._last_plan

    def solve_blocks(
        self,
        nodes: list[NodeBlock],
        edges: list[EdgeBlock],
        *,
        primal_reg: float = 0.0,
        dual_reg: float = 0.0,
        stream: CuteStreamLike | None = None,
    ) -> tuple[list[tuple[Any, Any]], list[Any], Any, Any]:
        _ = stream
        bk = self._backend
        unwrap = _BpOps.unwrap
        horizon = len(edges)
        if len(nodes) != horizon + 1:
            raise ValueError(f"Expected {horizon + 1} nodes for {horizon} edges, got {len(nodes)}")

        wrap: Any = type(nodes[0].Q) if hasattr(nodes[0].Q, "unwrap") else (lambda t: t)
        Q0 = unwrap(nodes[0].Q)
        batch, nx = int(Q0.shape[0]), int(Q0.shape[1])
        dev = Q0.device
        eye_x = unwrap(bk.eye(nx, dtype="float64", device=dev)).unsqueeze(0)

        # Normalize each edge into explicit-equivalent form using ONLY local (B, nx, nx) solves
        A_list: list[Any] = []
        B_list: list[Any] = []
        d_list: list[Any] = []
        Jdst_list: list[Any] = []
        for e in edges:
            Jsrc = unwrap(e.J_src)
            Ju = unwrap(e.J_u)
            Jdst = unwrap(e.J_dst)
            res = unwrap(e.res)
            nu = int(Ju.shape[2])
            rhs_e = unwrap(bk.cat((wrap(-Jsrc), wrap(-Ju), wrap(-res.unsqueeze(-1))), dim=-1))
            sol_e = unwrap(bk.solve(wrap(Jdst), wrap(rhs_e)))
            A_list.append(sol_e[:, :, :nx])
            B_list.append(sol_e[:, :, nx : nx + nu])
            d_list.append(sol_e[:, :, nx + nu])
            Jdst_list.append(Jdst)

        has_init = nodes[0].has_init_anchor
        has_term = nodes[horizon].has_term_anchor

        Qt_raw = unwrap(nodes[horizon].Q)
        Qt = 0.5 * (Qt_raw + Qt_raw.transpose(-1, -2)) + primal_reg * eye_x
        qt = unwrap(nodes[horizon].q)

        P_list: list[Any] = [None] * (horizon + 1)
        p_list: list[Any] = [None] * (horizon + 1)
        S_list: list[Any] = [None] * (horizon + 1)
        K_list: list[Any] = [None] * horizon
        Klam_list: list[Any] = [None] * horizon
        k_list: list[Any] = [None] * horizon

        P_next = Qt
        p_next = qt
        S_next = eye_x.expand(batch, nx, nx).clone() if has_term else qt.new_zeros((batch, nx, nx))
        W_cur = qt.new_zeros((batch, nx, nx))
        w_cur = unwrap(nodes[horizon].r_term) if has_term else qt.new_zeros((batch, nx))
        P_list[horizon] = P_next
        p_list[horizon] = p_next
        S_list[horizon] = S_next

        # Auto-schedule backward dependency chain (stage t depends on stage t+1)
        tasks = [
            BlockTask(
                task_id=f"riccati_{t}",
                op="solve",
                depends_on=((f"riccati_{t + 1}",) if t + 1 < horizon else ()),
                group_key=f"stage_{t}",
            )
            for t in range(horizon - 1, -1, -1)
        ]
        self._last_plan = SparseBlockScheduler.schedule_dag("riccati", tasks)

        # Backward recursion: solves ONLY tiny (B, nu, nu) blocks
        for t in range(horizon - 1, -1, -1):
            node = nodes[t]
            At, Bt, dt = A_list[t], B_list[t], d_list[t]
            Qst = unwrap(node.Q) + primal_reg * eye_x
            nu = int(Bt.shape[2])
            eye_u = unwrap(bk.eye(nu, dtype="float64", device=dev)).unsqueeze(0)
            Rst = unwrap(node.R) + primal_reg * eye_u
            Mst = unwrap(node.M)
            qst = unwrap(node.q)
            rst = unwrap(node.r)

            PA = unwrap(bk.bmm(wrap(P_next), wrap(At)))
            PB = unwrap(bk.bmm(wrap(P_next), wrap(Bt)))
            v = unwrap(bk.bmm(wrap(P_next), wrap(dt.unsqueeze(-1)))).squeeze(-1) + p_next

            Q_xx = Qst + unwrap(bk.bmm(wrap(At.transpose(-1, -2)), wrap(PA)))
            Q_uu = Rst + unwrap(bk.bmm(wrap(Bt.transpose(-1, -2)), wrap(PB)))
            Q_ux = Mst.transpose(-1, -2) + unwrap(bk.bmm(wrap(Bt.transpose(-1, -2)), wrap(PA)))
            q_x = qst + unwrap(bk.bmm(wrap(At.transpose(-1, -2)), wrap(v.unsqueeze(-1)))).squeeze(
                -1
            )
            q_u = rst + unwrap(bk.bmm(wrap(Bt.transpose(-1, -2)), wrap(v.unsqueeze(-1)))).squeeze(
                -1
            )

            Q_uu = 0.5 * (Q_uu + Q_uu.transpose(-1, -2))
            if has_term:
                Q_u_lam = unwrap(bk.bmm(wrap(Bt.transpose(-1, -2)), wrap(S_next)))
                Q_x_lam = unwrap(bk.bmm(wrap(At.transpose(-1, -2)), wrap(S_next)))
                rhs_gain = unwrap(
                    bk.cat((wrap(-Q_ux), wrap(-Q_u_lam), wrap(-q_u.unsqueeze(-1))), dim=-1)
                )
                sol_gain = SymmetricLdltSolver.solve(Q_uu, rhs_gain)
                Kt = sol_gain[:, :, :nx]
                Klam_t = sol_gain[:, :, nx : 2 * nx]
                kt = sol_gain[:, :, 2 * nx]

                S_cur = Q_x_lam + unwrap(bk.bmm(wrap(Q_ux.transpose(-1, -2)), wrap(Klam_t)))
                W_cur = W_cur + unwrap(bk.bmm(wrap(Q_u_lam.transpose(-1, -2)), wrap(Klam_t)))
                w_cur = (
                    w_cur
                    + unwrap(
                        bk.bmm(wrap(Q_u_lam.transpose(-1, -2)), wrap(kt.unsqueeze(-1)))
                    ).squeeze(-1)
                    + unwrap(
                        bk.bmm(wrap(S_next.transpose(-1, -2)), wrap(dt.unsqueeze(-1)))
                    ).squeeze(-1)
                )
            else:
                rhs_gain = unwrap(bk.cat((wrap(-Q_ux), wrap(-q_u.unsqueeze(-1))), dim=-1))
                sol_gain = SymmetricLdltSolver.solve(Q_uu, rhs_gain)
                Kt = sol_gain[:, :, :nx]
                Klam_t = qt.new_zeros((batch, nu, nx))
                kt = sol_gain[:, :, nx]
                S_cur = S_next

            P_cur = Q_xx + unwrap(bk.bmm(wrap(Q_ux.transpose(-1, -2)), wrap(Kt)))
            P_cur = 0.5 * (P_cur + P_cur.transpose(-1, -2))
            p_cur = q_x + unwrap(
                bk.bmm(wrap(Q_ux.transpose(-1, -2)), wrap(kt.unsqueeze(-1)))
            ).squeeze(-1)

            K_list[t] = Kt
            Klam_list[t] = Klam_t
            k_list[t] = kt
            P_list[t] = P_cur
            p_list[t] = p_cur
            S_list[t] = S_cur
            P_next = P_cur
            p_next = p_cur
            S_next = S_cur

        # Solve initial state dx_0 (fixed by init anchor or unconstrained)
        if has_init:
            dx_cur = -unwrap(nodes[0].r_init)
        else:
            dx_cur = -SymmetricLdltSolver.solve(P_list[0], p_list[0])

        # Solve tiny (B, nx, nx) terminal-multiplier Schur complement if terminal anchor exists
        dlam_term: Any = None
        if has_term:
            rhs_lam_t = -(
                unwrap(
                    bk.bmm(wrap(S_list[0].transpose(-1, -2)), wrap(dx_cur.unsqueeze(-1)))
                ).squeeze(-1)
                + w_cur
            )
            W_reg = W_cur - dual_reg * eye_x
            dlam_term = SymmetricLdltSolver.solve(W_reg, rhs_lam_t)

        # Forward rollout pass to recover (dx_t, du_t, dlam_e)
        node_steps: list[tuple[Any, Any]] = []
        edge_dlams: list[Any] = []
        dx0 = dx_cur
        for t in range(horizon):
            du_t = (
                unwrap(bk.bmm(wrap(K_list[t]), wrap(dx_cur.unsqueeze(-1)))).squeeze(-1) + k_list[t]
            )
            if dlam_term is not None:
                du_t = du_t + unwrap(
                    bk.bmm(wrap(Klam_list[t]), wrap(dlam_term.unsqueeze(-1)))
                ).squeeze(-1)
            node_steps.append((dx_cur, du_t))
            dx_next = (
                unwrap(bk.bmm(wrap(A_list[t]), wrap(dx_cur.unsqueeze(-1)))).squeeze(-1)
                + unwrap(bk.bmm(wrap(B_list[t]), wrap(du_t.unsqueeze(-1)))).squeeze(-1)
                + d_list[t]
            )
            grad_next = (
                unwrap(bk.bmm(wrap(P_list[t + 1]), wrap(dx_next.unsqueeze(-1)))).squeeze(-1)
                + p_list[t + 1]
            )
            if dlam_term is not None:
                grad_next = grad_next + unwrap(
                    bk.bmm(wrap(S_list[t + 1]), wrap(dlam_term.unsqueeze(-1)))
                ).squeeze(-1)
            dlam_e = unwrap(bk.solve(wrap(Jdst_list[t].transpose(-1, -2)), wrap(-grad_next)))
            edge_dlams.append(dlam_e)
            dx_cur = dx_next

        node_steps.append((dx_cur, None))

        dlam_init: Any = None
        if has_init:
            grad0 = unwrap(bk.bmm(wrap(P_list[0]), wrap(dx0.unsqueeze(-1)))).squeeze(-1) + p_list[0]
            if dlam_term is not None:
                grad0 = grad0 + unwrap(
                    bk.bmm(wrap(S_list[0]), wrap(dlam_term.unsqueeze(-1)))
                ).squeeze(-1)
            dlam_init = -grad0

        return node_steps, edge_dlams, dlam_init, dlam_term

    def factor_and_solve_blocks(
        self,
        nodes: list[NodeBlock],
        edges: list[EdgeBlock],
        *,
        primal_reg: float = 0.0,
        dual_reg: float = 0.0,
        stream: CuteStreamLike | None = None,
    ) -> tuple[tuple[list[tuple[Any, Any]], list[Any], Any, Any], Any]:
        """Factor Riccati recursion once and save inverses for zero-refactorization RHS solves."""
        _ = stream
        bk = self._backend
        unwrap = _BpOps.unwrap
        horizon = len(edges)
        if len(nodes) != horizon + 1:
            raise ValueError(f"Expected {horizon + 1} nodes for {horizon} edges, got {len(nodes)}")

        wrap: Any = type(nodes[0].Q) if hasattr(nodes[0].Q, "unwrap") else (lambda t: t)
        q0 = unwrap(nodes[0].Q)
        batch, nx = int(q0.shape[0]), int(q0.shape[1])
        dev = q0.device
        eye_x = unwrap(bk.eye(nx, dtype="float64", device=dev)).unsqueeze(0)
        eye_x_b = eye_x.expand(batch, nx, nx)

        a_list: list[Any] = []
        b_list: list[Any] = []
        d_list: list[Any] = []
        jdst_inv_list: list[Any] = []
        for e in edges:
            jsrc = unwrap(e.J_src)
            ju = unwrap(e.J_u)
            jdst = unwrap(e.J_dst)
            res = unwrap(e.res)
            nu = int(ju.shape[2])
            rhs_e = unwrap(
                bk.cat((wrap(-jsrc), wrap(-ju), wrap(-res.unsqueeze(-1)), wrap(eye_x_b)), dim=-1)
            )
            sol_e = unwrap(bk.solve(wrap(jdst), wrap(rhs_e)))
            a_list.append(sol_e[:, :, :nx])
            b_list.append(sol_e[:, :, nx : nx + nu])
            d_list.append(sol_e[:, :, nx + nu])
            jdst_inv_list.append(sol_e[:, :, nx + nu + 1 : nx + nu + 1 + nx])

        has_init = nodes[0].has_init_anchor
        has_term = nodes[horizon].has_term_anchor
        qt_raw = unwrap(nodes[horizon].Q)
        qt = 0.5 * (qt_raw + qt_raw.transpose(-1, -2)) + primal_reg * eye_x
        p_t = unwrap(nodes[horizon].q)

        p_list: list[Any] = [None] * (horizon + 1)
        pv_list: list[Any] = [None] * (horizon + 1)
        s_list: list[Any] = [None] * (horizon + 1)
        k_mat_list: list[Any] = [None] * horizon
        klam_list: list[Any] = [None] * horizon
        kv_list: list[Any] = [None] * horizon
        quu_inv_list: list[Any] = [None] * horizon
        qux_list: list[Any] = [None] * horizon
        qulam_list: list[Any] = [None] * horizon

        p_next = qt
        pv_next = p_t
        s_next = eye_x_b.clone() if has_term else p_t.new_zeros((batch, nx, nx))
        w_cur = p_t.new_zeros((batch, nx, nx))
        wv_cur = unwrap(nodes[horizon].r_term) if has_term else p_t.new_zeros((batch, nx))
        p_list[horizon] = p_next
        pv_list[horizon] = pv_next
        s_list[horizon] = s_next

        for t in range(horizon - 1, -1, -1):
            node = nodes[t]
            at, bt_m, dt = a_list[t], b_list[t], d_list[t]
            qst = unwrap(node.Q) + primal_reg * eye_x
            nu = int(bt_m.shape[2])
            eye_u = unwrap(bk.eye(nu, dtype="float64", device=dev)).unsqueeze(0)
            eye_u_b = eye_u.expand(batch, nu, nu)
            rst = unwrap(node.R) + primal_reg * eye_u
            mst = unwrap(node.M)
            qsv = unwrap(node.q)
            rsv = unwrap(node.r)

            pa = unwrap(bk.bmm(wrap(p_next), wrap(at)))
            pb = unwrap(bk.bmm(wrap(p_next), wrap(bt_m)))
            v = unwrap(bk.bmm(wrap(p_next), wrap(dt.unsqueeze(-1)))).squeeze(-1) + pv_next
            q_xx = qst + unwrap(bk.bmm(wrap(at.transpose(-1, -2)), wrap(pa)))
            q_uu = rst + unwrap(bk.bmm(wrap(bt_m.transpose(-1, -2)), wrap(pb)))
            q_ux = mst.transpose(-1, -2) + unwrap(bk.bmm(wrap(bt_m.transpose(-1, -2)), wrap(pa)))
            q_x = qsv + unwrap(bk.bmm(wrap(at.transpose(-1, -2)), wrap(v.unsqueeze(-1)))).squeeze(
                -1
            )
            q_u = rsv + unwrap(bk.bmm(wrap(bt_m.transpose(-1, -2)), wrap(v.unsqueeze(-1)))).squeeze(
                -1
            )
            q_uu = 0.5 * (q_uu + q_uu.transpose(-1, -2))

            if has_term:
                q_u_lam = unwrap(bk.bmm(wrap(bt_m.transpose(-1, -2)), wrap(s_next)))
                q_x_lam = unwrap(bk.bmm(wrap(at.transpose(-1, -2)), wrap(s_next)))
                rhs_g = unwrap(
                    bk.cat(
                        (wrap(-q_ux), wrap(-q_u_lam), wrap(-q_u.unsqueeze(-1)), wrap(eye_u_b)),
                        dim=-1,
                    )
                )
                sol_g = SymmetricLdltSolver.solve(q_uu, rhs_g)
                kt = sol_g[:, :, :nx]
                klam_t = sol_g[:, :, nx : 2 * nx]
                kv = sol_g[:, :, 2 * nx]
                quu_inv = sol_g[:, :, 2 * nx + 1 : 2 * nx + 1 + nu]
                s_cur = q_x_lam + unwrap(bk.bmm(wrap(q_ux.transpose(-1, -2)), wrap(klam_t)))
                w_cur = w_cur + unwrap(bk.bmm(wrap(q_u_lam.transpose(-1, -2)), wrap(klam_t)))
                wv_cur = (
                    wv_cur
                    + unwrap(
                        bk.bmm(wrap(q_u_lam.transpose(-1, -2)), wrap(kv.unsqueeze(-1)))
                    ).squeeze(-1)
                    + unwrap(
                        bk.bmm(wrap(s_next.transpose(-1, -2)), wrap(dt.unsqueeze(-1)))
                    ).squeeze(-1)
                )
            else:
                q_u_lam = None
                rhs_g = unwrap(
                    bk.cat((wrap(-q_ux), wrap(-q_u.unsqueeze(-1)), wrap(eye_u_b)), dim=-1)
                )
                sol_g = SymmetricLdltSolver.solve(q_uu, rhs_g)
                kt = sol_g[:, :, :nx]
                klam_t = p_t.new_zeros((batch, nu, nx))
                kv = sol_g[:, :, nx]
                quu_inv = sol_g[:, :, nx + 1 : nx + 1 + nu]
                s_cur = s_next

            p_cur = q_xx + unwrap(bk.bmm(wrap(q_ux.transpose(-1, -2)), wrap(kt)))
            p_cur = 0.5 * (p_cur + p_cur.transpose(-1, -2))
            pv_cur = q_x + unwrap(
                bk.bmm(wrap(q_ux.transpose(-1, -2)), wrap(kv.unsqueeze(-1)))
            ).squeeze(-1)

            k_mat_list[t] = kt
            klam_list[t] = klam_t
            kv_list[t] = kv
            quu_inv_list[t] = quu_inv
            qux_list[t] = q_ux
            qulam_list[t] = q_u_lam
            p_list[t] = p_cur
            pv_list[t] = pv_cur
            s_list[t] = s_cur
            p_next = p_cur
            pv_next = pv_cur
            s_next = s_cur

        p0_inv: Any = None
        if has_init:
            dx_cur = -unwrap(nodes[0].r_init)
        else:
            sol_p0 = SymmetricLdltSolver.solve(
                p_list[0], unwrap(bk.cat((wrap(pv_list[0].unsqueeze(-1)), wrap(eye_x_b)), dim=-1))
            )
            dx_cur = -sol_p0[:, :, 0]
            p0_inv = sol_p0[:, :, 1 : 1 + nx]

        w_inv: Any = None
        dlam_term: Any = None
        if has_term:
            rhs_lt = -(
                unwrap(
                    bk.bmm(wrap(s_list[0].transpose(-1, -2)), wrap(dx_cur.unsqueeze(-1)))
                ).squeeze(-1)
                + wv_cur
            )
            w_reg = w_cur - dual_reg * eye_x
            sol_w = SymmetricLdltSolver.solve(
                w_reg, unwrap(bk.cat((wrap(rhs_lt.unsqueeze(-1)), wrap(eye_x_b)), dim=-1))
            )
            dlam_term = sol_w[:, :, 0]
            w_inv = sol_w[:, :, 1 : 1 + nx]

        node_steps, edge_dlams, dlam_init = self._riccati_forward_rollout(
            a_list,
            b_list,
            d_list,
            jdst_inv_list,
            k_mat_list,
            klam_list,
            kv_list,
            p_list,
            pv_list,
            s_list,
            dx_cur,
            dlam_term,
            has_init,
            horizon,
            wrap,
        )
        saved = {
            "kind": "riccati",
            "a_list": a_list,
            "b_list": b_list,
            "jdst_inv_list": jdst_inv_list,
            "k_mat_list": k_mat_list,
            "klam_list": klam_list,
            "quu_inv_list": quu_inv_list,
            "qux_list": qux_list,
            "qulam_list": qulam_list,
            "p_list": p_list,
            "s_list": s_list,
            "p0_inv": p0_inv,
            "w_inv": w_inv,
            "has_init": has_init,
            "has_term": has_term,
            "horizon": horizon,
            "batch": batch,
            "nx": nx,
            "wrap": wrap,
        }
        return (node_steps, edge_dlams, dlam_init, dlam_term), saved

    def _riccati_forward_rollout(
        self,
        a_list: list[Any],
        b_list: list[Any],
        d_list: list[Any],
        jdst_inv_list: list[Any],
        k_mat_list: list[Any],
        klam_list: list[Any],
        kv_list: list[Any],
        p_list: list[Any],
        pv_list: list[Any],
        s_list: list[Any],
        dx_cur: Any,
        dlam_term: Any,
        has_init: bool,
        horizon: int,
        wrap: Any,
    ) -> tuple[list[tuple[Any, Any]], list[Any], Any]:
        bk = self._backend
        unwrap = _BpOps.unwrap
        node_steps: list[tuple[Any, Any]] = []
        edge_dlams: list[Any] = []
        dx0 = dx_cur
        for t in range(horizon):
            du_t = (
                unwrap(bk.bmm(wrap(k_mat_list[t]), wrap(dx_cur.unsqueeze(-1)))).squeeze(-1)
                + kv_list[t]
            )
            if dlam_term is not None:
                du_t = du_t + unwrap(
                    bk.bmm(wrap(klam_list[t]), wrap(dlam_term.unsqueeze(-1)))
                ).squeeze(-1)
            node_steps.append((dx_cur, du_t))
            dx_next = (
                unwrap(bk.bmm(wrap(a_list[t]), wrap(dx_cur.unsqueeze(-1)))).squeeze(-1)
                + unwrap(bk.bmm(wrap(b_list[t]), wrap(du_t.unsqueeze(-1)))).squeeze(-1)
                + d_list[t]
            )
            grad_next = (
                unwrap(bk.bmm(wrap(p_list[t + 1]), wrap(dx_next.unsqueeze(-1)))).squeeze(-1)
                + pv_list[t + 1]
            )
            if dlam_term is not None:
                grad_next = grad_next + unwrap(
                    bk.bmm(wrap(s_list[t + 1]), wrap(dlam_term.unsqueeze(-1)))
                ).squeeze(-1)
            dlam_e = unwrap(
                bk.bmm(wrap(jdst_inv_list[t].transpose(-1, -2)), wrap(-grad_next.unsqueeze(-1)))
            ).squeeze(-1)
            edge_dlams.append(dlam_e)
            dx_cur = dx_next
        node_steps.append((dx_cur, None))
        dlam_init: Any = None
        if has_init:
            grad0 = (
                unwrap(bk.bmm(wrap(p_list[0]), wrap(dx0.unsqueeze(-1)))).squeeze(-1) + pv_list[0]
            )
            if dlam_term is not None:
                grad0 = grad0 + unwrap(
                    bk.bmm(wrap(s_list[0]), wrap(dlam_term.unsqueeze(-1)))
                ).squeeze(-1)
            dlam_init = -grad0
        return node_steps, edge_dlams, dlam_init

    def solve_blocks_with_factors(
        self,
        saved_factors: Any,
        nodes: list[NodeBlock],
        edges: list[EdgeBlock],
        *,
        stream: CuteStreamLike | None = None,
    ) -> tuple[list[tuple[Any, Any]], list[Any], Any, Any]:
        """RHS-only O(n^2) affine Riccati pass — ZERO matrix factorizations or ``bk.solve``."""
        _ = stream
        bk = self._backend
        unwrap = _BpOps.unwrap
        assert isinstance(saved_factors, dict)
        sf: dict[str, Any] = saved_factors
        wrap = sf["wrap"]
        horizon = sf["horizon"]
        batch = sf["batch"]
        nx = sf["nx"]
        has_init = sf["has_init"]
        has_term = sf["has_term"]
        a_list = sf["a_list"]
        b_list = sf["b_list"]
        jdst_inv_list = sf["jdst_inv_list"]
        p_list = sf["p_list"]
        s_list = sf["s_list"]
        quu_inv_list = sf["quu_inv_list"]
        qux_list = sf["qux_list"]
        qulam_list = sf["qulam_list"]

        d_list = [
            unwrap(
                bk.bmm(wrap(jdst_inv_list[t]), wrap(-unwrap(edges[t].res).unsqueeze(-1)))
            ).squeeze(-1)
            for t in range(horizon)
        ]
        pv_list: list[Any] = [None] * (horizon + 1)
        kv_list: list[Any] = [None] * horizon
        pv_next = unwrap(nodes[horizon].q)
        pv_list[horizon] = pv_next
        wv_cur = unwrap(nodes[horizon].r_term) if has_term else pv_next.new_zeros((batch, nx))

        for t in range(horizon - 1, -1, -1):
            at, bt_m, dt = a_list[t], b_list[t], d_list[t]
            v = unwrap(bk.bmm(wrap(p_list[t + 1]), wrap(dt.unsqueeze(-1)))).squeeze(-1) + pv_next
            q_x = unwrap(nodes[t].q) + unwrap(
                bk.bmm(wrap(at.transpose(-1, -2)), wrap(v.unsqueeze(-1)))
            ).squeeze(-1)
            q_u = unwrap(nodes[t].r) + unwrap(
                bk.bmm(wrap(bt_m.transpose(-1, -2)), wrap(v.unsqueeze(-1)))
            ).squeeze(-1)
            kv = -unwrap(bk.bmm(wrap(quu_inv_list[t]), wrap(q_u.unsqueeze(-1)))).squeeze(-1)
            if has_term:
                wv_cur = (
                    wv_cur
                    + unwrap(
                        bk.bmm(wrap(qulam_list[t].transpose(-1, -2)), wrap(kv.unsqueeze(-1)))
                    ).squeeze(-1)
                    + unwrap(
                        bk.bmm(wrap(s_list[t + 1].transpose(-1, -2)), wrap(dt.unsqueeze(-1)))
                    ).squeeze(-1)
                )
            pv_cur = q_x + unwrap(
                bk.bmm(wrap(qux_list[t].transpose(-1, -2)), wrap(kv.unsqueeze(-1)))
            ).squeeze(-1)
            kv_list[t] = kv
            pv_list[t] = pv_cur
            pv_next = pv_cur

        if has_init:
            dx_cur = -unwrap(nodes[0].r_init)
        else:
            dx_cur = -unwrap(bk.bmm(wrap(sf["p0_inv"]), wrap(pv_list[0].unsqueeze(-1)))).squeeze(-1)

        dlam_term: Any = None
        if has_term:
            rhs_lt = -(
                unwrap(
                    bk.bmm(wrap(s_list[0].transpose(-1, -2)), wrap(dx_cur.unsqueeze(-1)))
                ).squeeze(-1)
                + wv_cur
            )
            dlam_term = unwrap(bk.bmm(wrap(sf["w_inv"]), wrap(rhs_lt.unsqueeze(-1)))).squeeze(-1)

        node_steps, edge_dlams, dlam_init = self._riccati_forward_rollout(
            a_list,
            b_list,
            d_list,
            jdst_inv_list,
            sf["k_mat_list"],
            sf["klam_list"],
            kv_list,
            p_list,
            pv_list,
            s_list,
            dx_cur,
            dlam_term,
            has_init,
            horizon,
            wrap,
        )
        return node_steps, edge_dlams, dlam_init, dlam_term


class BlockCyclicElimination(BackwardPassBlockElimination, ContractBase):
    """Multiplier-sensitivity odd/even Block Cyclic Reduction on node/edge blocks ONLY.

    Forms a block-tridiagonal list of small ``(B, nr, nr)`` Schur complement blocks
    directly from per-node Hessians ``H_i`` and per-edge Jacobians ``(J_src, J_u, J_dst)``
    with **zero global dense KKT matrix**.
    """

    VALID_PRECISION_MODES: frozenset[str] = frozenset({"mixed_fp32_ir", "fp64", "fp32"})
    VALID_BCR_FUSION_MODES: frozenset[str] = frozenset({"fused_schur", "batched_ops"})
    _flat_bcr_runner: Any = None
    _flat_bcr_rhs_runner: Any = None
    _fused_condense_schur: Any = None
    _fused_recovery: Any = None
    _batched_gemm_f32: Any = None
    _smem_narrow_max_n: int = 128
    _smem_wide_max_n: int = 192
    _twisted_bt_min_batch: int = 32

    @classmethod
    def configure_hardware(cls, *, sms: int, max_smem_optin: int) -> None:
        """Update dispatch thresholds from target GPU specs (zero hardcoded 4090 constants)."""
        cls._smem_narrow_max_n = 128 if max_smem_optin >= 44 * 1024 else 64
        cls._smem_wide_max_n = 192 if max_smem_optin >= 99 * 1024 else cls._smem_narrow_max_n
        cls._twisted_bt_min_batch = max(1, sms // 4)

    _flat_bucket_gather_f32: Any = None
    _block_thomas_runner: Any = None
    _persistent_bcr_runner: Any = None
    _smem_ldlt_multi_rhs_runner: Any = None
    _smem_ldlt_f64_runner: Any = None
    _smem_bucket_ldlt_runner: Any = None
    _fused_schur_scatter_runner: Any = None
    _smem_bucket_factor_runner: Any = None
    _smem_ldlt_factor_runner: Any = None
    _smem_ldlt_rhs_f32_runner: Any = None
    _ldlt_factor_f64_runner: Any = None
    _ldlt_rhs_f64_runner: Any = None
    _tbt_factor_f32_runner: Any = None
    _tbt_rhs_f32_runner: Any = None
    _tbt_factor_f64_runner: Any = None
    _tbt_rhs_f64_runner: Any = None
    _kkt_res_f64_runner: Any = None
    _smem_bucket_factor_f64_runner: Any = None
    _fused_schur_scatter_f64_runner: Any = None
    _bce_assemble_rhs_f64_runner: Any = None
    _bce_recover_primal_f64_runner: Any = None
    _bce_assemble_rhs_f32_runner: Any = None
    _bce_recover_primal_f32_runner: Any = None

    @classmethod
    def set_unified_runners(
        cls,
        *,
        smem_bucket_factor: Any = None,
        smem_ldlt_factor: Any = None,
        smem_ldlt_rhs_f32: Any = None,
        ldlt_factor_f64: Any = None,
        ldlt_rhs_f64: Any = None,
        tbt_factor_f32: Any = None,
        tbt_rhs_f32: Any = None,
        tbt_factor_f64: Any = None,
        tbt_rhs_f64: Any = None,
        kkt_res_f64: Any = None,
        smem_bucket_factor_f64: Any = None,
        fss_f64: Any = None,
        bce_assemble_rhs_f64: Any = None,
        bce_recover_primal_f64: Any = None,
        bce_assemble_rhs_f32: Any = None,
        bce_recover_primal_f32: Any = None,
    ) -> None:
        """Register/clear unified factor-reusing & KKT-IR runners shared across all solvers."""
        cls._smem_bucket_factor_runner = smem_bucket_factor
        cls._smem_ldlt_factor_runner = smem_ldlt_factor
        cls._smem_ldlt_rhs_f32_runner = smem_ldlt_rhs_f32
        cls._ldlt_factor_f64_runner = ldlt_factor_f64
        cls._ldlt_rhs_f64_runner = ldlt_rhs_f64
        cls._tbt_factor_f32_runner = tbt_factor_f32
        cls._tbt_rhs_f32_runner = tbt_rhs_f32
        cls._tbt_factor_f64_runner = tbt_factor_f64
        cls._tbt_rhs_f64_runner = tbt_rhs_f64
        cls._kkt_res_f64_runner = kkt_res_f64
        cls._smem_bucket_factor_f64_runner = smem_bucket_factor_f64
        cls._fused_schur_scatter_f64_runner = fss_f64
        cls._bce_assemble_rhs_f64_runner = bce_assemble_rhs_f64
        cls._bce_recover_primal_f64_runner = bce_recover_primal_f64
        cls._bce_assemble_rhs_f32_runner = bce_assemble_rhs_f32
        cls._bce_recover_primal_f32_runner = bce_recover_primal_f32

    @classmethod
    def snapshot_unified_runners(cls) -> dict[str, Any]:
        """Snapshot currently registered unified runners for scoped restore."""
        return {
            "smem_bucket_factor": cls._smem_bucket_factor_runner,
            "smem_ldlt_factor": cls._smem_ldlt_factor_runner,
            "smem_ldlt_rhs_f32": cls._smem_ldlt_rhs_f32_runner,
            "ldlt_factor_f64": cls._ldlt_factor_f64_runner,
            "ldlt_rhs_f64": cls._ldlt_rhs_f64_runner,
            "tbt_factor_f32": cls._tbt_factor_f32_runner,
            "tbt_rhs_f32": cls._tbt_rhs_f32_runner,
            "tbt_factor_f64": cls._tbt_factor_f64_runner,
            "tbt_rhs_f64": cls._tbt_rhs_f64_runner,
            "kkt_res_f64": cls._kkt_res_f64_runner,
            "smem_bucket_factor_f64": cls._smem_bucket_factor_f64_runner,
            "fss_f64": cls._fused_schur_scatter_f64_runner,
            "bce_assemble_rhs_f64": cls._bce_assemble_rhs_f64_runner,
            "bce_recover_primal_f64": cls._bce_recover_primal_f64_runner,
            "bce_assemble_rhs_f32": cls._bce_assemble_rhs_f32_runner,
            "bce_recover_primal_f32": cls._bce_recover_primal_f32_runner,
        }

    @classmethod
    def set_persistent_bcr_runner(cls, fn: Any) -> None:
        """Register 1-launch persistent SMEM ``AotPersistentBcrKernel`` runner (or ``None``)."""
        cls._persistent_bcr_runner = fn

    @classmethod
    def set_smem_ldlt_f64_runner(cls, fn: Any) -> None:
        """Register single-launch FP64 SMEM ``AotSymmetricLdltF64Kernel`` runner (or ``None``)."""
        cls._smem_ldlt_f64_runner = fn

    @classmethod
    def set_fused_schur_scatter_runner(cls, fn: Any) -> None:
        """Register fused Tensor Core ``FusedSchurScatterF32Kernel`` runner (or ``None``)."""
        cls._fused_schur_scatter_runner = fn

    @classmethod
    def set_smem_bucket_ldlt_runner(cls, fn: Any) -> None:
        """Register zero-intermediate ``SmemLdltF32Kernel`` bucket runner (or ``None``)."""
        cls._smem_bucket_ldlt_runner = fn

    @classmethod
    def set_flat_bucket_gather_f32_runner(cls, fn: Any) -> None:
        """Register native CuTe DSL ``FlatBucketGatherF32Kernel`` runner (or ``None``)."""
        cls._flat_bucket_gather_f32 = fn

    @classmethod
    def set_smem_ldlt_multi_rhs_runner(cls, fn: Any) -> None:
        """Register single-launch SMEM ``SmemLdltF32Kernel`` multi-RHS runner (or ``None``)."""
        cls._smem_ldlt_multi_rhs_runner = fn

    @classmethod
    def set_block_thomas_runner(cls, fn: Any) -> None:
        """Register bidirectional SMEM ``TwistedBlockThomasF32Kernel`` runner (or ``None``)."""
        cls._block_thomas_runner = fn

    @classmethod
    def set_batched_gemm_f32_runner(cls, fn: Any) -> None:
        """Register native CuTe DSL ``BatchedGemmF32Kernel`` runner (or ``None``)."""
        cls._batched_gemm_f32 = fn

    def _bmm_f32(self, a: Any, b: Any, wrap: Any, *, negate: bool = False) -> Any:
        """Dispatch FP32 batched GEMM to registered CuTe DSL kernel (zero PyTorch bmm nodes)."""
        runner = BlockCyclicElimination._batched_gemm_f32
        if runner is not None:
            return runner(a, b, negate=negate)
        out = _BpOps.unwrap(self._backend.bmm(wrap(a), wrap(b)))
        return -out if negate else out

    @classmethod
    def set_fused_condense_schur(cls, fn: Any) -> None:
        """Register on-chip fused ``BucketedCondenseSchurKernel`` runner (or ``None``)."""
        cls._fused_condense_schur = fn

    @classmethod
    def set_fused_recovery(cls, fn: Any) -> None:
        """Register fused FP32 ``BucketedRecoveryKernel`` runner (or ``None``)."""
        cls._fused_recovery = fn

    @classmethod
    def set_flat_bcr_runner(cls, fn: Any) -> None:
        """Register flat L2-resident strided BCR runner (or ``None``)."""
        cls._flat_bcr_runner = fn

    @classmethod
    def set_flat_bcr_rhs_runner(cls, fn: Any) -> None:
        """Register RHS-only flat L2-resident BCR IR runner (or ``None``)."""
        cls._flat_bcr_rhs_runner = fn

    def __init__(
        self,
        backend: BlockLinalgBackend,
        *,
        precision_mode: str = "mixed_fp32_ir",
        ir_iters: int = 1,
        bcr_fusion_mode: str = "fused_schur",
    ) -> None:
        super().__init__()
        if precision_mode not in self.VALID_PRECISION_MODES:
            raise ValueError(
                f"Unknown precision_mode={precision_mode!r}; "
                f"expected one of {sorted(self.VALID_PRECISION_MODES)}."
            )
        if bcr_fusion_mode not in self.VALID_BCR_FUSION_MODES:
            raise ValueError(
                f"Unknown bcr_fusion_mode={bcr_fusion_mode!r}; "
                f"expected one of {sorted(self.VALID_BCR_FUSION_MODES)}."
            )
        if ir_iters < 0:
            raise ValueError(f"ir_iters must be non-negative, got {ir_iters}")
        self._backend = backend
        self._precision_mode = precision_mode
        self._bcr_fusion_mode = bcr_fusion_mode
        self._ir_iters = int(ir_iters)
        self._last_plan: ExecutionPlan | None = None
        self._idx_cache: dict[tuple[object, ...], tuple[Any, ...]] = {}

    @property
    def bcr_fusion_mode(self) -> str:
        return self._bcr_fusion_mode

    @property
    def precision_mode(self) -> str:
        return self._precision_mode

    @property
    def ir_iters(self) -> int:
        return self._ir_iters

    def _get_bucket_node_t(self, q0: Any, idxs: list[int]) -> Any:
        """Cache device ``int32`` stage index tensor for direct-scatter fused kernels."""
        key = ("i32", str(q0.device), tuple(idxs))
        cached = self._idx_cache.get(key)
        if cached is not None:
            return cached
        t_i32 = q0.new_tensor(idxs).int().contiguous()
        self._idx_cache[key] = t_i32
        return t_i32

    def _get_bucket_indices(
        self,
        q0: Any,
        idxs: list[int],
        *,
        offset: int,
        has_init: bool,
    ) -> tuple[Any, Any, Any, Any, Any, Any, bool]:
        """Cache device ``int64`` index tensors for zero-copy vectorized scatter/gather."""
        key = (str(q0.device), tuple(idxs), offset, has_init)
        cached = self._idx_cache.get(key)
        if cached is not None:
            return cached  # type: ignore[return-value]
        out_list = [offset + t for t in idxs]
        l_dst_list: list[int] = []
        l_src_sel: list[int] = []
        in_dst_list: list[int] = []
        in_src_sel: list[int] = []
        in_gather_list: list[int] = []
        has_zero_no_init = False
        for pos, t in enumerate(idxs):
            if t == 0:
                if has_init:
                    in_dst_list.append(0)
                    in_src_sel.append(pos)
                    l_dst_list.append(1)
                    l_src_sel.append(pos)
                    in_gather_list.append(0)
                else:
                    in_gather_list.append(0)
                    has_zero_no_init = True
            else:
                in_i = offset + t - 1
                in_dst_list.append(in_i)
                in_src_sel.append(pos)
                l_dst_list.append(offset + t)
                l_src_sel.append(pos)
                in_gather_list.append(in_i)
        out_t = q0.new_tensor(out_list).long()
        l_dst_t = q0.new_tensor(l_dst_list).long() if l_dst_list else None
        l_sel_t = q0.new_tensor(l_src_sel).long() if l_src_sel else None
        in_dst_t = q0.new_tensor(in_dst_list).long() if in_dst_list else None
        in_sel_t = q0.new_tensor(in_src_sel).long() if in_src_sel else None
        in_gather_t = q0.new_tensor(in_gather_list).long()
        res = (out_t, l_dst_t, l_sel_t, in_dst_t, in_sel_t, in_gather_t, has_zero_no_init)
        self._idx_cache[key] = res
        return res

    def _solve_ldlt_with_precision(
        self, a_mat: Any, b_rhs: Any, wrap: Any, *, skip_ir: bool = False
    ) -> Any:
        """Solve ``A X = B`` via ``SymmetricLdltSolver`` respecting ``self._precision_mode``."""
        if self._precision_mode == "fp64":
            return SymmetricLdltSolver.solve(a_mat, b_rhs)
        float_fn = getattr(a_mat, "float", None)
        to_fn = getattr(a_mat, "to", None)
        if not callable(float_fn) or not callable(to_fn):
            return SymmetricLdltSolver.solve(a_mat, b_rhs)
        orig_dtype = a_mat.dtype
        a32 = a_mat.float()
        b32 = b_rhs.float()
        smem_multi = BlockCyclicElimination._smem_ldlt_multi_rhs_runner
        if (
            smem_multi is not None
            and (self._precision_mode == "fp32" or skip_ir)
            and int(a32.shape[1]) <= BlockCyclicElimination._smem_wide_max_n
        ):
            return smem_multi(a32.contiguous(), b32.contiguous()).to(orig_dtype)
        if self._precision_mode == "fp32" or skip_ir:
            return SymmetricLdltSolver.solve(a32, b32).to(orig_dtype)
        # mixed_fp32_ir: factor ONCE in FP32 with implicit inv_a, then pure-bmm FP64 IR
        bk = self._backend
        unwrap = _BpOps.unwrap
        if self._ir_iters <= 0 or self._bcr_fusion_mode == "fused_schur":
            return SymmetricLdltSolver.solve(a32, b32).to(orig_dtype)
        b_sz = int(a32.shape[0])
        n_dim = int(a32.shape[1])
        k_rhs = int(b32.shape[2])
        if n_dim <= 64 and k_rhs >= n_dim:
            eye_a = (
                unwrap(bk.eye(n_dim, dtype="float32", device=a32.device))
                .unsqueeze(0)
                .expand(b_sz, n_dim, n_dim)
            )
            rhs_cat = unwrap(bk.cat((wrap(b32), wrap(eye_a)), dim=-1))
            sol_cat = SymmetricLdltSolver.solve(a32, rhs_cat)
            x = sol_cat[:, :, :k_rhs].to(orig_dtype)
            inv_a32 = sol_cat[:, :, k_rhs : k_rhs + n_dim]
            for _ in range(self._ir_iters):
                res = b_rhs - unwrap(bk.bmm(wrap(a_mat), wrap(x)))
                dx = unwrap(bk.bmm(wrap(inv_a32), wrap(res.float()))).to(orig_dtype)
                x = x + dx
            return x
        x = SymmetricLdltSolver.solve(a32, b32).to(orig_dtype)
        for _ in range(self._ir_iters):
            res = b_rhs - unwrap(bk.bmm(wrap(a_mat), wrap(x)))
            dx = SymmetricLdltSolver.solve(a32, res.float()).to(orig_dtype)
            x = x + dx
        return x

    def _tridiag_matvec(self, D_t: Any, L_t: Any, U_t: Any, x_t: Any, wrap: Any) -> Any:
        """Compute ``(L x_{i-1} + D x_i + U x_{i+1})`` batched across ``(B, n, nr)``."""
        bk = self._backend
        unwrap = _BpOps.unwrap
        b_sz = int(D_t.shape[0])
        n = int(D_t.shape[1])
        nr = int(D_t.shape[2])
        y = unwrap(
            bk.bmm(
                wrap(D_t.reshape(b_sz * n, nr, nr)),
                wrap(x_t.reshape(b_sz * n, nr, 1)),
            )
        ).reshape(b_sz, n, nr)
        if n > 1:
            cnt = n - 1
            y[:, 1:] = y[:, 1:] + unwrap(
                bk.bmm(
                    wrap(L_t[:, 1:].reshape(b_sz * cnt, nr, nr)),
                    wrap(x_t[:, :-1].reshape(b_sz * cnt, nr, 1)),
                )
            ).reshape(b_sz, cnt, nr)
            y[:, :-1] = y[:, :-1] + unwrap(
                bk.bmm(
                    wrap(U_t[:, :-1].reshape(b_sz * cnt, nr, nr)),
                    wrap(x_t[:, 1:].reshape(b_sz * cnt, nr, 1)),
                )
            ).reshape(b_sz, cnt, nr)
        return y

    @property
    def last_plan(self) -> ExecutionPlan | None:
        return self._last_plan

    def handles_nonzero_residuals(self) -> bool:
        return True

    def _build_bcr_plan(self, n_blocks: int) -> ExecutionPlan:
        """Build the DAG of O(log T) parallel odd-block elimination levels."""
        tasks: list[BlockTask] = []
        active = list(range(n_blocks))
        prev_level_ids: tuple[str, ...] = ()
        level = 0
        while len(active) > 1:
            odd_pos = list(range(1, len(active), 2))
            cur_ids: list[str] = []
            for k in odd_pos:
                tid = f"bcr_L{level}_b{active[k]}"
                tasks.append(
                    BlockTask(
                        task_id=tid,
                        op="solve",
                        depends_on=prev_level_ids,
                        group_key=f"L{level}",
                    )
                )
                cur_ids.append(tid)
            prev_level_ids = tuple(cur_ids)
            active = [active[k] for k in range(0, len(active), 2)]
            level += 1
        tasks.append(
            BlockTask(
                task_id=f"bcr_L{level}_root",
                op="solve",
                depends_on=prev_level_ids,
                group_key=f"L{level}",
            )
        )
        return SparseBlockScheduler.schedule_dag("block_cyclic", tasks)

    def reduce_batched(
        self,
        D_t: Any,
        L_t: Any,
        U_t: Any,
        rhs_t: Any,
        wrap: Any,
    ) -> Any:
        """Fully vectorized ``O(log n)`` BCR with default ``mixed_fp32_ir`` precision.

        - ``"fp64"``: full FP64 odd/even BCR.
        - ``"fp32"``: FP32 odd/even BCR.
        - ``"mixed_fp32_ir"`` (default): factorize ``O(log n)`` BCR ONCE in FP32, then apply
          fixed FP64 iterative refinement using pure ``bmm`` solves against saved FP32 factors
          (zero re-factorization, CUDA-Graph-capturable, ``syncs == 0``).
        """
        flat_runner = BlockCyclicElimination._flat_bcr_runner
        flat_rhs_runner = BlockCyclicElimination._flat_bcr_rhs_runner
        if self._bcr_fusion_mode == "fused_schur" and flat_runner is not None:
            d32_c = D_t.float().contiguous()
            l32_c = L_t.float().contiguous()
            u32_c = U_t.float().contiguous()
            r32_c = rhs_t.float().contiguous()
            x32 = flat_runner(d32_c, l32_c, u32_c, r32_c)
            if self._precision_mode == "fp32" or str(D_t.dtype).endswith("float32"):
                return x32.to(D_t.dtype)
            x = x32.to(D_t.dtype)
            if self._ir_iters > 0:
                for _ in range(self._ir_iters):
                    res = rhs_t - self._tridiag_matvec(D_t, L_t, U_t, x, wrap)
                    if flat_rhs_runner is not None:
                        dx32 = flat_rhs_runner(res.float().contiguous())
                    else:
                        dx32 = flat_runner(
                            D_t.float().contiguous(),
                            L_t.float().contiguous(),
                            U_t.float().contiguous(),
                            res.float().contiguous(),
                        )
                    x = x + dx32.to(D_t.dtype)
            return x
        if self._precision_mode == "fp64" or not callable(getattr(D_t, "float", None)):
            return self._reduce_batched_core(D_t, L_t, U_t, rhs_t, wrap)
        orig_dtype = D_t.dtype
        d32 = D_t.float()
        l32 = L_t.float()
        u32 = U_t.float()
        if self._precision_mode == "fp32":
            return self._reduce_batched_core(d32, l32, u32, rhs_t.float(), wrap).to(orig_dtype)
        if str(orig_dtype).endswith("float32"):
            return self._reduce_batched_core(d32, l32, u32, rhs_t.float(), wrap)
        # Factor ONCE in FP32, saving per-level Schur inverses for zero-factorization IR!
        x32, factors = self._factor_solve_batched(d32, l32, u32, rhs_t.float(), wrap)
        x = x32.to(orig_dtype)
        for _ in range(self._ir_iters):
            res = rhs_t - self._tridiag_matvec(D_t, L_t, U_t, x, wrap)
            dx32 = self._solve_with_factors_batched(factors, res.float(), wrap)
            x = x + dx32.to(orig_dtype)
        return x

    def _factor_solve_batched(
        self,
        D_t: Any,
        L_t: Any,
        U_t: Any,
        rhs_t: Any,
        wrap: Any,
    ) -> tuple[Any, list[Any]]:
        """Factorize ``O(log n)`` BCR once in FP32 and solve initial RHS simultaneously."""
        bk = self._backend
        unwrap = _BpOps.unwrap
        b_sz = int(D_t.shape[0])
        n = int(D_t.shape[1])
        nr = int(D_t.shape[2])
        if n == 1:
            eye_1 = (
                unwrap(bk.eye(nr, dtype="float32", device=D_t.device))
                .unsqueeze(0)
                .expand(b_sz, nr, nr)
            )
            rhs_cat = unwrap(bk.cat((wrap(rhs_t[:, 0].unsqueeze(-1)), wrap(eye_1)), dim=-1))
            sol = SymmetricLdltSolver.solve(D_t[:, 0], rhs_cat)
            return sol[:, :, 0].unsqueeze(1), [("leaf", sol[:, :, 1 : 1 + nr])]

        n_o = n // 2
        n_e = (n + 1) // 2
        D_o = D_t[:, 1::2].reshape(b_sz * n_o, nr, nr)
        L_o = L_t[:, 1::2].reshape(b_sz * n_o, nr, nr)
        U_o = U_t[:, 1::2].reshape(b_sz * n_o, nr, nr)
        r_o = rhs_t[:, 1::2].reshape(b_sz * n_o, nr, 1)
        eye_o = (
            unwrap(bk.eye(nr, dtype="float32", device=D_t.device))
            .unsqueeze(0)
            .expand(b_sz * n_o, nr, nr)
        )
        rhs_cat = unwrap(bk.cat((wrap(r_o), wrap(eye_o), wrap(L_o), wrap(U_o)), dim=-1))
        sol_o = SymmetricLdltSolver.solve(D_o, rhs_cat)
        # Slice sol_o directly: [r (1), inv_d (nr), inv_l (nr), inv_u (nr)]
        inv_r = sol_o[:, :, 0].reshape(b_sz, n_o, nr)
        inv_d = sol_o[:, :, 1 : 1 + nr]
        inv_l = sol_o[:, :, 1 + nr : 1 + 2 * nr].reshape(b_sz, n_o, nr, nr)
        inv_u = sol_o[:, :, 1 + 2 * nr : 1 + 3 * nr].reshape(b_sz, n_o, nr, nr)

        D_new = D_t[:, 0::2].clone()
        rhs_new = rhs_t[:, 0::2].clone()
        L_new = D_new.new_zeros(D_new.shape)
        U_new = D_new.new_zeros(D_new.shape)
        L_e = L_t[:, 0::2]
        U_e = U_t[:, 0::2]

        n_left = min(n_e - 1, n_o)
        if n_left > 0:
            le_s = L_e[:, 1 : 1 + n_left].reshape(b_sz * n_left, nr, nr)
            sol_left = sol_o.reshape(b_sz, n_o, nr, 1 + 3 * nr)[:, :n_left]
            # 1 fused bmm: le_s @ [inv_r | inv_l | inv_u] (replaces 3 separate bmms!)
            pack_l = unwrap(
                bk.cat(
                    (
                        wrap(sol_left[:, :, :, :1]),
                        wrap(sol_left[:, :, :, 1 + nr : 1 + 3 * nr]),
                    ),
                    dim=-1,
                )
            ).reshape(b_sz * n_left, nr, 1 + 2 * nr)
            prod_l = self._bmm_f32(le_s, pack_l, wrap)
            rhs_new[:, 1 : 1 + n_left] = rhs_new[:, 1 : 1 + n_left] - prod_l[:, :, 0].reshape(
                b_sz, n_left, nr
            )
            L_new[:, 1 : 1 + n_left] = -prod_l[:, :, 1 : 1 + nr].reshape(b_sz, n_left, nr, nr)
            D_new[:, 1 : 1 + n_left] = D_new[:, 1 : 1 + n_left] - prod_l[
                :, :, 1 + nr : 1 + 2 * nr
            ].reshape(b_sz, n_left, nr, nr)
            sol_left = pack_l = prod_l = None
        else:
            le_s = None

        n_right = n_o
        if n_right > 0:
            ue_s = U_e[:, :n_right].reshape(b_sz * n_right, nr, nr)
            sol_right = sol_o.reshape(b_sz, n_o, nr, 1 + 3 * nr)[:, :n_right]
            # 1 fused bmm: ue_s @ [inv_r | inv_l | inv_u] (replaces 3 separate bmms!)
            pack_r = unwrap(
                bk.cat(
                    (
                        wrap(sol_right[:, :, :, :1]),
                        wrap(sol_right[:, :, :, 1 + nr : 1 + 3 * nr]),
                    ),
                    dim=-1,
                )
            ).reshape(b_sz * n_right, nr, 1 + 2 * nr)
            prod_r = self._bmm_f32(ue_s, pack_r, wrap)
            rhs_new[:, :n_right] = rhs_new[:, :n_right] - prod_r[:, :, 0].reshape(b_sz, n_right, nr)
            D_new[:, :n_right] = D_new[:, :n_right] - prod_r[:, :, 1 : 1 + nr].reshape(
                b_sz, n_right, nr, nr
            )
            U_new[:, :n_right] = -prod_r[:, :, 1 + nr : 1 + 2 * nr].reshape(b_sz, n_right, nr, nr)
            sol_right = pack_r = prod_r = None
        else:
            ue_s = None

        # Release temporary BCR level buffers before recursing (cuts peak VRAM sharply; KA402-clean)
        D_o = L_o = U_o = r_o = eye_o = rhs_cat = L_e = U_e = None

        lam_even, child_factors = self._factor_solve_batched(D_new, L_new, U_new, rhs_new, wrap)
        D_new = L_new = U_new = rhs_new = None

        lam_odd = inv_r - unwrap(
            bk.bmm(
                wrap(inv_l.reshape(b_sz * n_o, nr, nr)),
                wrap(lam_even[:, :n_o].reshape(b_sz * n_o, nr, 1)),
            )
        ).reshape(b_sz, n_o, nr)
        n_u_back = min(n_o, n_e - 1)
        if n_u_back > 0:
            lam_odd[:, :n_u_back] = lam_odd[:, :n_u_back] - unwrap(
                bk.bmm(
                    wrap(inv_u[:, :n_u_back].reshape(b_sz * n_u_back, nr, nr)),
                    wrap(lam_even[:, 1 : 1 + n_u_back].reshape(b_sz * n_u_back, nr, 1)),
                )
            ).reshape(b_sz, n_u_back, nr)

        lam_full = rhs_t.new_zeros((b_sz, n, nr))
        lam_full[:, 0::2] = lam_even
        lam_full[:, 1::2] = lam_odd
        level_rec = (
            "node",
            b_sz,
            n,
            nr,
            n_o,
            n_e,
            n_left,
            n_right,
            n_u_back,
            inv_d,
            inv_l.reshape(b_sz * n_o, nr, nr),
            inv_u.reshape(b_sz * n_o, nr, nr),
            inv_u[:, :n_u_back].reshape(b_sz * n_u_back, nr, nr) if n_u_back > 0 else None,
            le_s,
            ue_s,
        )
        child_factors.append(level_rec)
        return lam_full, child_factors

    def _solve_with_factors_batched(
        self,
        factors: list[Any],
        rhs_t: Any,
        wrap: Any,
    ) -> Any:
        """Pure-``bmm`` IR correction solve reusing saved FP32 BCR Schur inverses."""
        bk = self._backend
        unwrap = _BpOps.unwrap
        top = factors[-1]
        if top[0] == "leaf":
            inv_d0 = top[1]
            return (
                unwrap(bk.bmm(wrap(inv_d0), wrap(rhs_t[:, 0].unsqueeze(-1))))
                .squeeze(-1)
                .unsqueeze(1)
            )
        (
            _,
            b_sz,
            n,
            nr,
            n_o,
            _n_e,
            n_left,
            n_right,
            n_u_back,
            inv_d,
            inv_l_flat,
            _inv_u_flat,
            inv_u_back_flat,
            le_s,
            ue_s,
        ) = top
        r_o = rhs_t[:, 1::2].reshape(b_sz * n_o, nr, 1)
        inv_r = unwrap(bk.bmm(wrap(inv_d), wrap(r_o))).reshape(b_sz, n_o, nr)
        rhs_new = rhs_t[:, 0::2].clone()
        if n_left > 0 and le_s is not None:
            ir_s = inv_r[:, :n_left].reshape(b_sz * n_left, nr, 1)
            rhs_new[:, 1 : 1 + n_left] = rhs_new[:, 1 : 1 + n_left] - unwrap(
                bk.bmm(wrap(le_s), wrap(ir_s))
            ).reshape(b_sz, n_left, nr)
        if n_right > 0 and ue_s is not None:
            ir_r = inv_r[:, :n_right].reshape(b_sz * n_right, nr, 1)
            rhs_new[:, :n_right] = rhs_new[:, :n_right] - unwrap(
                bk.bmm(wrap(ue_s), wrap(ir_r))
            ).reshape(b_sz, n_right, nr)
        lam_even = self._solve_with_factors_batched(factors[:-1], rhs_new, wrap)
        lam_odd = inv_r - unwrap(
            bk.bmm(
                wrap(inv_l_flat),
                wrap(lam_even[:, :n_o].reshape(b_sz * n_o, nr, 1)),
            )
        ).reshape(b_sz, n_o, nr)
        if n_u_back > 0 and inv_u_back_flat is not None:
            lam_odd[:, :n_u_back] = lam_odd[:, :n_u_back] - unwrap(
                bk.bmm(
                    wrap(inv_u_back_flat),
                    wrap(lam_even[:, 1 : 1 + n_u_back].reshape(b_sz * n_u_back, nr, 1)),
                )
            ).reshape(b_sz, n_u_back, nr)
        lam_full = rhs_t.new_zeros((b_sz, n, nr))
        lam_full[:, 0::2] = lam_even
        lam_full[:, 1::2] = lam_odd
        return lam_full

    def _reduce_batched_core(
        self,
        D_t: Any,
        L_t: Any,
        U_t: Any,
        rhs_t: Any,
        wrap: Any,
    ) -> Any:
        """Recursive vectorized ``O(log n)`` BCR over contiguous ``(B, n, nr, nr)`` tensors."""
        bk = self._backend
        unwrap = _BpOps.unwrap
        b_sz = int(D_t.shape[0])
        n = int(D_t.shape[1])
        nr = int(D_t.shape[2])
        if n == 1:
            return SymmetricLdltSolver.solve(D_t[:, 0], rhs_t[:, 0]).unsqueeze(1)

        n_o = n // 2
        n_e = (n + 1) // 2
        D_o = D_t[:, 1::2].reshape(b_sz * n_o, nr, nr)
        L_o = L_t[:, 1::2].reshape(b_sz * n_o, nr, nr)
        U_o = U_t[:, 1::2].reshape(b_sz * n_o, nr, nr)
        r_o = rhs_t[:, 1::2].reshape(b_sz * n_o, nr, 1)

        # 1 single batched symmetric LDL^T solve for ALL odd blocks at this level
        rhs_cat = unwrap(bk.cat((wrap(r_o), wrap(L_o), wrap(U_o)), dim=-1))
        sol_o = SymmetricLdltSolver.solve(D_o, rhs_cat)
        inv_r = sol_o[:, :, 0].reshape(b_sz, n_o, nr)
        inv_l = sol_o[:, :, 1 : 1 + nr].reshape(b_sz, n_o, nr, nr)
        inv_u = sol_o[:, :, 1 + nr : 1 + 2 * nr].reshape(b_sz, n_o, nr, nr)

        D_new = D_t[:, 0::2].clone()
        rhs_new = rhs_t[:, 0::2].clone()
        L_new = D_new.new_zeros(D_new.shape)
        U_new = D_new.new_zeros(D_new.shape)
        L_e = L_t[:, 0::2]
        U_e = U_t[:, 0::2]

        # Vectorized left odd coupling (even e = 2k gets contribution from odd o = 2k-1)
        n_left = min(n_e - 1, n_o)
        if n_left > 0:
            le_s = L_e[:, 1 : 1 + n_left].reshape(b_sz * n_left, nr, nr)
            iu_s = inv_u[:, :n_left].reshape(b_sz * n_left, nr, nr)
            il_s = inv_l[:, :n_left].reshape(b_sz * n_left, nr, nr)
            ir_s = inv_r[:, :n_left].reshape(b_sz * n_left, nr, 1)
            D_new[:, 1 : 1 + n_left] = D_new[:, 1 : 1 + n_left] - unwrap(
                bk.bmm(wrap(le_s), wrap(iu_s))
            ).reshape(b_sz, n_left, nr, nr)
            rhs_new[:, 1 : 1 + n_left] = rhs_new[:, 1 : 1 + n_left] - unwrap(
                bk.bmm(wrap(le_s), wrap(ir_s))
            ).reshape(b_sz, n_left, nr)
            L_new[:, 1 : 1 + n_left] = -unwrap(bk.bmm(wrap(le_s), wrap(il_s))).reshape(
                b_sz, n_left, nr, nr
            )

        # Vectorized right odd coupling (even e = 2k gets contribution from odd o = 2k+1)
        n_right = n_o
        if n_right > 0:
            ue_s = U_e[:, :n_right].reshape(b_sz * n_right, nr, nr)
            il_r = inv_l[:, :n_right].reshape(b_sz * n_right, nr, nr)
            iu_r = inv_u[:, :n_right].reshape(b_sz * n_right, nr, nr)
            ir_r = inv_r[:, :n_right].reshape(b_sz * n_right, nr, 1)
            D_new[:, :n_right] = D_new[:, :n_right] - unwrap(
                bk.bmm(wrap(ue_s), wrap(il_r))
            ).reshape(b_sz, n_right, nr, nr)
            rhs_new[:, :n_right] = rhs_new[:, :n_right] - unwrap(
                bk.bmm(wrap(ue_s), wrap(ir_r))
            ).reshape(b_sz, n_right, nr)
            U_new[:, :n_right] = -unwrap(bk.bmm(wrap(ue_s), wrap(iu_r))).reshape(
                b_sz, n_right, nr, nr
            )

        lam_even = self._reduce_batched_core(D_new, L_new, U_new, rhs_new, wrap)

        # Vectorized back-substitution for ALL odd blocks at this level
        lam_odd = inv_r - unwrap(
            bk.bmm(
                wrap(inv_l.reshape(b_sz * n_o, nr, nr)),
                wrap(lam_even[:, :n_o].reshape(b_sz * n_o, nr, 1)),
            )
        ).reshape(b_sz, n_o, nr)
        n_u_back = min(n_o, n_e - 1)
        if n_u_back > 0:
            lam_odd[:, :n_u_back] = lam_odd[:, :n_u_back] - unwrap(
                bk.bmm(
                    wrap(inv_u[:, :n_u_back].reshape(b_sz * n_u_back, nr, nr)),
                    wrap(lam_even[:, 1 : 1 + n_u_back].reshape(b_sz * n_u_back, nr, 1)),
                )
            ).reshape(b_sz, n_u_back, nr)

        lam_full = rhs_t.new_zeros((b_sz, n, nr))
        lam_full[:, 0::2] = lam_even
        lam_full[:, 1::2] = lam_odd
        return lam_full

    def _reduce_block_tridiagonal(
        self,
        D: list[Any],
        L: list[Any | None],
        U: list[Any | None],
        rhs: list[Any],
        wrap: Any,
    ) -> list[Any]:
        """Solve block-tridiagonal SPD system via vectorized batched odd/even reduction."""
        bk = self._backend
        unwrap = _BpOps.unwrap
        n = len(D)
        if n == 1:
            return [SymmetricLdltSolver.solve(D[0], rhs[0])]

        # Fast vectorized path when all blocks share uniform shape (B, nr, nr)
        b_sz, nr = int(D[0].shape[0]), int(D[0].shape[1])
        uniform = all(int(d.shape[1]) == nr and int(d.shape[2]) == nr for d in D)
        if uniform:
            zero_m = D[0].new_zeros((b_sz, nr, nr))
            D_t = unwrap(bk.cat(tuple(wrap(d.unsqueeze(1)) for d in D), dim=1))
            L_t = unwrap(
                bk.cat(tuple(wrap((m if m is not None else zero_m).unsqueeze(1)) for m in L), dim=1)
            )
            U_t = unwrap(
                bk.cat(tuple(wrap((m if m is not None else zero_m).unsqueeze(1)) for m in U), dim=1)
            )
            rhs_t = unwrap(bk.cat(tuple(wrap(r.unsqueeze(1)) for r in rhs), dim=1))
            lam_t = self.reduce_batched(D_t, L_t, U_t, rhs_t, wrap)
            return [lam_t[:, i] for i in range(n)]

        even_idx = list(range(0, n, 2))
        odd_idx = list(range(1, n, 2))

        # Auto-merge ALL odd blocks in this level into ONE batched GPU solve (padding to max w)
        max_lw = 0
        max_uw = 0
        for o in odd_idx:
            lo_m = L[o]
            if lo_m is not None:
                max_lw = max(max_lw, int(lo_m.shape[2]))
            uo_m = U[o]
            if uo_m is not None:
                max_uw = max(max_uw, int(uo_m.shape[2]))
        odd_mats: list[Any] = []
        odd_rhss: list[Any] = []
        for o in odd_idx:
            Lo = L[o]
            Uo = U[o]
            ro = rhs[o]
            b_sz, nr = int(ro.shape[0]), int(ro.shape[1])
            l_part = Lo if Lo is not None else ro.new_zeros((b_sz, nr, max_lw))
            u_part = Uo if Uo is not None else ro.new_zeros((b_sz, nr, max_uw))
            rhs_cat = unwrap(bk.cat((wrap(ro.unsqueeze(-1)), wrap(l_part), wrap(u_part)), dim=-1))
            odd_mats.append(D[o])
            odd_rhss.append(rhs_cat)

        # Single parallel batched solve for ALL len(odd_idx) odd blocks!
        sols = SparseBlockScheduler.batched_solve_level(bk, odd_mats, odd_rhss, wrap)

        d_inv_l: dict[int, Any] = {}
        d_inv_u: dict[int, Any] = {}
        d_inv_r: dict[int, Any] = {}
        for o, sol in zip(odd_idx, sols, strict=True):
            d_inv_r[o] = sol[:, :, 0]
            if L[o] is not None:
                d_inv_l[o] = sol[:, :, 1 : 1 + max_lw]
            if U[o] is not None:
                d_inv_u[o] = sol[:, :, 1 + max_lw : 1 + max_lw + max_uw]

        n_new = len(even_idx)
        D_new: list[Any] = []
        L_new: list[Any | None] = [None] * n_new
        U_new: list[Any | None] = [None] * n_new
        rhs_new: list[Any] = []
        for k, e in enumerate(even_idx):
            De = D[e]
            re = rhs[e]
            Le = L[e]
            Ue = U[e]
            if Le is not None and (e - 1) in d_inv_r:
                o = e - 1
                De = De - unwrap(bk.bmm(wrap(Le), wrap(d_inv_u[o])))
                re = re - unwrap(bk.bmm(wrap(Le), wrap(d_inv_r[o].unsqueeze(-1)))).squeeze(-1)
                if o in d_inv_l:
                    L_new[k] = -unwrap(bk.bmm(wrap(Le), wrap(d_inv_l[o])))
            if Ue is not None and (e + 1) in d_inv_r:
                o = e + 1
                De = De - unwrap(bk.bmm(wrap(Ue), wrap(d_inv_l[o])))
                re = re - unwrap(bk.bmm(wrap(Ue), wrap(d_inv_r[o].unsqueeze(-1)))).squeeze(-1)
                if o in d_inv_u:
                    U_new[k] = -unwrap(bk.bmm(wrap(Ue), wrap(d_inv_u[o])))
            D_new.append(De)
            rhs_new.append(re)

        lam_even = self._reduce_block_tridiagonal(D_new, L_new, U_new, rhs_new, wrap)
        lam_full: list[Any] = [None] * n
        for k, e in enumerate(even_idx):
            lam_full[e] = lam_even[k]
        for o in odd_idx:
            lo = d_inv_r[o]
            if o in d_inv_l:
                lo = lo - unwrap(
                    bk.bmm(wrap(d_inv_l[o]), wrap(lam_full[o - 1].unsqueeze(-1)))
                ).squeeze(-1)
            if o in d_inv_u:
                lo = lo - unwrap(
                    bk.bmm(wrap(d_inv_u[o]), wrap(lam_full[o + 1].unsqueeze(-1)))
                ).squeeze(-1)
            lam_full[o] = lo
        return lam_full

    def _is_homogeneous_chain(
        self, nodes: list[NodeBlock], edges: list[EdgeBlock]
    ) -> tuple[bool, int, int]:
        horizon = len(edges)
        if horizon == 0:
            return False, 0, 0
        q0 = _BpOps.unwrap(nodes[0].Q)
        nx = int(q0.shape[1])
        if nodes[0].R is None or nodes[horizon].R is not None:
            return False, 0, 0
        nu = int(_BpOps.unwrap(nodes[0].R).shape[1])
        if int(_BpOps.unwrap(nodes[horizon].Q).shape[1]) != nx:
            return False, 0, 0
        for t in range(horizon):
            nd = nodes[t]
            if nd.R is None or int(_BpOps.unwrap(nd.Q).shape[1]) != nx:
                return False, 0, 0
            if int(_BpOps.unwrap(nd.R).shape[1]) != nu:
                return False, 0, 0
            if int(_BpOps.unwrap(edges[t].res).shape[1]) != nx:
                return False, 0, 0
        return True, nx, nu

    def _solve_blocks_vectorized(
        self,
        nodes: list[NodeBlock],
        edges: list[EdgeBlock],
        *,
        nx: int,
        nu: int,
        primal_reg: float,
        dual_reg: float,
    ) -> tuple[list[tuple[Any, Any]], list[Any], Any, Any]:
        """Vectorized ``(B * T, ...)`` Schur assembly + ``O(log T)`` ``reduce_batched``."""
        bk = self._backend
        unwrap = _BpOps.unwrap
        horizon = len(edges)
        wrap: Any = type(nodes[0].Q) if hasattr(nodes[0].Q, "unwrap") else (lambda t: t)
        q0 = unwrap(nodes[0].Q)
        batch = int(q0.shape[0])
        dev = q0.device
        bt = batch * horizon
        has_init = nodes[0].has_init_anchor
        has_term = nodes[horizon].has_term_anchor
        eye_x = unwrap(bk.eye(nx, dtype="float64", device=dev)).unsqueeze(0)
        eye_u = unwrap(bk.eye(nu, dtype="float64", device=dev)).unsqueeze(0)
        eye_x_b = eye_x.expand(batch, nx, nx)

        # Stack all T stage nodes into contiguous (B, T, ...) tensors (1 cat per field)
        q_mat = unwrap(
            bk.cat(tuple(wrap(unwrap(n.Q).unsqueeze(1)) for n in nodes[:horizon]), dim=1)
        )
        r_mat = unwrap(
            bk.cat(tuple(wrap(unwrap(n.R).unsqueeze(1)) for n in nodes[:horizon]), dim=1)
        )
        m_mat = unwrap(
            bk.cat(tuple(wrap(unwrap(n.M).unsqueeze(1)) for n in nodes[:horizon]), dim=1)
        )
        q_vec = unwrap(
            bk.cat(tuple(wrap(unwrap(n.q).unsqueeze(1)) for n in nodes[:horizon]), dim=1)
        )
        r_vec = unwrap(
            bk.cat(tuple(wrap(unwrap(n.r).unsqueeze(1)) for n in nodes[:horizon]), dim=1)
        )
        jsrc = unwrap(bk.cat(tuple(wrap(unwrap(e.J_src).unsqueeze(1)) for e in edges), dim=1))
        ju = unwrap(bk.cat(tuple(wrap(unwrap(e.J_u).unsqueeze(1)) for e in edges), dim=1))
        jdst = unwrap(bk.cat(tuple(wrap(unwrap(e.J_dst).unsqueeze(1)) for e in edges), dim=1))
        res_e = unwrap(bk.cat(tuple(wrap(unwrap(e.res).unsqueeze(1)) for e in edges), dim=1))

        # Batched stage primal Hessian H_s: (B*T, nx+nu, nx+nu)
        qs = q_mat.reshape(bt, nx, nx) + primal_reg * eye_x
        rs = r_mat.reshape(bt, nu, nu) + primal_reg * eye_u
        ms = m_mat.reshape(bt, nx, nu)
        top_s = unwrap(bk.cat((wrap(qs), wrap(ms)), dim=-1))
        bot_s = unwrap(bk.cat((wrap(ms.transpose(-1, -2)), wrap(rs)), dim=-1))
        h_s = unwrap(bk.cat((wrap(top_s), wrap(bot_s)), dim=-2))
        g_s = unwrap(bk.cat((wrap(q_vec.reshape(bt, nx)), wrap(r_vec.reshape(bt, nu))), dim=-1))

        # E_out_s = [J_src, J_u]: (B*T, nx, nx+nu)
        e_out_s = unwrap(
            bk.cat((wrap(jsrc.reshape(bt, nx, nx)), wrap(ju.reshape(bt, nx, nu))), dim=-1)
        )

        # E_in_s = [[I if has_init else 0; J_dst[:-1]], 0]: (B*T, nx, nx+nu)
        e_in_x = q0.new_zeros((batch, horizon, nx, nx))
        if has_init:
            e_in_x[:, 0] = eye_x_b
        if horizon > 1:
            e_in_x[:, 1:] = jdst[:, : horizon - 1]
        z_in_u = q0.new_zeros((bt, nx, nu))
        e_in_s = unwrap(bk.cat((wrap(e_in_x.reshape(bt, nx, nx)), wrap(z_in_u)), dim=-1))

        # 1 single batched solve for ALL T stage nodes
        rhs_s = unwrap(
            bk.cat(
                (
                    wrap(g_s.unsqueeze(-1)),
                    wrap(e_in_s.transpose(-1, -2)),
                    wrap(e_out_s.transpose(-1, -2)),
                ),
                dim=-1,
            )
        )
        sol_s = SymmetricLdltSolver.solve(h_s, rhs_s)
        ny = nx + nu
        hinv_g_s = sol_s[:, :, 0]
        hinv_in_s = sol_s[:, :, 1 : 1 + nx]
        hinv_out_s = sol_s[:, :, 1 + nx : 1 + 2 * nx]

        # Terminal node (single (B, nx, nx) solve)
        q_term = unwrap(nodes[horizon].Q) + primal_reg * eye_x
        g_term = unwrap(nodes[horizon].q)
        e_in_term = jdst[:, horizon - 1]
        rhs_t_parts: list[Any] = [wrap(g_term.unsqueeze(-1)), wrap(e_in_term.transpose(-1, -2))]
        if has_term:
            rhs_t_parts.append(wrap(eye_x_b.transpose(-1, -2)))
        sol_term = self._solve_ldlt_with_precision(
            q_term,
            unwrap(bk.cat(tuple(rhs_t_parts), dim=-1)),
            wrap,
            skip_ir=(self._precision_mode == "mixed_fp32_ir" and int(q_term.shape[1]) > 64),
        )
        hinv_g_term = sol_term[:, :, 0]
        hinv_in_term = sol_term[:, :, 1 : 1 + nx]
        hinv_out_term = sol_term[:, :, 1 + nx : 1 + 2 * nx] if has_term else None

        # Batched Schur complement products across all T stage nodes (6 bmm calls total!)
        d_out_s = unwrap(bk.bmm(wrap(e_out_s), wrap(hinv_out_s))).reshape(batch, horizon, nx, nx)
        r_out_s = (
            unwrap(bk.bmm(wrap(e_out_s), wrap(hinv_g_s.unsqueeze(-1))))
            .squeeze(-1)
            .reshape(batch, horizon, nx)
        )
        l_src_s = unwrap(bk.bmm(wrap(e_out_s), wrap(hinv_in_s))).reshape(batch, horizon, nx, nx)

        d_in_s = unwrap(bk.bmm(wrap(e_in_s), wrap(hinv_in_s))).reshape(batch, horizon, nx, nx)
        r_in_s = (
            unwrap(bk.bmm(wrap(e_in_s), wrap(hinv_g_s.unsqueeze(-1))))
            .squeeze(-1)
            .reshape(batch, horizon, nx)
        )
        u_dst_s = unwrap(bk.bmm(wrap(e_in_s), wrap(hinv_out_s))).reshape(batch, horizon, nx, nx)

        # Assemble contiguous (B, M, nx, nx) block-tridiagonal system
        offset = 1 if has_init else 0
        m_blocks = offset + horizon + (1 if has_term else 0)
        d_all = q0.new_zeros((batch, m_blocks, nx, nx))
        l_all = q0.new_zeros((batch, m_blocks, nx, nx))
        u_all = q0.new_zeros((batch, m_blocks, nx, nx))
        rhs_all = q0.new_zeros((batch, m_blocks, nx))
        if dual_reg != 0.0:
            d_all = d_all + (dual_reg * eye_x).unsqueeze(1)

        # Dynamics edges (offset .. offset + horizon - 1)
        d_all[:, offset : offset + horizon] = d_all[:, offset : offset + horizon] + d_out_s
        rhs_all[:, offset : offset + horizon] = res_e - r_out_s
        if horizon > 1:
            d_all[:, offset : offset + horizon - 1] = (
                d_all[:, offset : offset + horizon - 1] + d_in_s[:, 1:]
            )
            rhs_all[:, offset : offset + horizon - 1] = (
                rhs_all[:, offset : offset + horizon - 1] - r_in_s[:, 1:]
            )
            u_all[:, offset : offset + horizon - 1] = u_dst_s[:, 1:]
            l_all[:, offset + 1 : offset + horizon] = l_src_s[:, 1:]
        if has_init:
            d_all[:, 0] = d_all[:, 0] + d_in_s[:, 0]
            rhs_all[:, 0] = unwrap(nodes[0].r_init) - r_in_s[:, 0]
            u_all[:, 0] = u_dst_s[:, 0]
            l_all[:, 1] = l_src_s[:, 0]

        # Terminal node contribution to last dynamics edge (and optional term anchor)
        last_e = offset + horizon - 1
        d_all[:, last_e] = d_all[:, last_e] + unwrap(bk.bmm(wrap(e_in_term), wrap(hinv_in_term)))
        rhs_all[:, last_e] = rhs_all[:, last_e] - unwrap(
            bk.bmm(wrap(e_in_term), wrap(hinv_g_term.unsqueeze(-1)))
        ).squeeze(-1)
        if has_term:
            assert hinv_out_term is not None
            u_all[:, last_e] = unwrap(bk.bmm(wrap(e_in_term), wrap(hinv_out_term)))
            t_idx = offset + horizon
            d_all[:, t_idx] = d_all[:, t_idx] + hinv_out_term
            rhs_all[:, t_idx] = unwrap(nodes[horizon].r_term) - hinv_g_term
            l_all[:, t_idx] = hinv_in_term

        self._last_plan = self._build_bcr_plan(m_blocks)
        lam_all = self.reduce_batched(d_all, l_all, u_all, rhs_all, wrap)

        # Batched primal recovery for ALL T stage nodes (2 bmm calls total!)
        lam_in_s = q0.new_zeros((batch, horizon, nx))
        if has_init:
            lam_in_s[:, 0] = lam_all[:, 0]
        if horizon > 1:
            lam_in_s[:, 1:] = lam_all[:, offset : offset + horizon - 1]
        lam_out_s = lam_all[:, offset : offset + horizon]

        dy_s = (
            -hinv_g_s
            - unwrap(bk.bmm(wrap(hinv_in_s), wrap(lam_in_s.reshape(bt, nx, 1)))).squeeze(-1)
            - unwrap(bk.bmm(wrap(hinv_out_s), wrap(lam_out_s.reshape(bt, nx, 1)))).squeeze(-1)
        ).reshape(batch, horizon, ny)

        dy_term = -hinv_g_term - unwrap(
            bk.bmm(wrap(hinv_in_term), wrap(lam_all[:, last_e].unsqueeze(-1)))
        ).squeeze(-1)
        if has_term:
            assert hinv_out_term is not None
            dy_term = dy_term - unwrap(
                bk.bmm(wrap(hinv_out_term), wrap(lam_all[:, offset + horizon].unsqueeze(-1)))
            ).squeeze(-1)

        node_steps: list[tuple[Any, Any]] = [
            (dy_s[:, t, :nx], dy_s[:, t, nx:ny]) for t in range(horizon)
        ]
        node_steps.append((dy_term, None))
        dlam_init = lam_all[:, 0] if has_init else None
        edge_dlams = [lam_all[:, offset + t] for t in range(horizon)]
        dlam_term = lam_all[:, offset + horizon] if has_term else None
        return node_steps, edge_dlams, dlam_init, dlam_term

    def factor_and_solve_blocks(
        self,
        nodes: list[NodeBlock],
        edges: list[EdgeBlock],
        *,
        primal_reg: float = 0.0,
        dual_reg: float = 0.0,
        stream: CuteStreamLike | None = None,
    ) -> tuple[tuple[list[tuple[Any, Any]], list[Any], Any, Any], Any]:
        """Factor BCE once (stage H_s^{-1}, Q_T^{-1}, and O(log T) BCR factors) for reuse."""
        is_homog, nx, nu = self._is_homogeneous_chain(nodes, edges)
        if not is_homog:
            sol = self.solve_blocks(
                nodes, edges, primal_reg=primal_reg, dual_reg=dual_reg, stream=stream
            )
            return sol, ("fallback", primal_reg, dual_reg)
        _ = stream
        bk = self._backend
        unwrap = _BpOps.unwrap
        horizon = len(edges)
        wrap: Any = type(nodes[0].Q) if hasattr(nodes[0].Q, "unwrap") else (lambda t: t)
        q0 = unwrap(nodes[0].Q)
        batch = int(q0.shape[0])
        dev = q0.device
        bt = batch * horizon
        ny = nx + nu
        has_init = nodes[0].has_init_anchor
        has_term = nodes[horizon].has_term_anchor
        eye_x = unwrap(bk.eye(nx, dtype="float64", device=dev)).unsqueeze(0)
        eye_u = unwrap(bk.eye(nu, dtype="float64", device=dev)).unsqueeze(0)
        eye_ny = unwrap(bk.eye(ny, dtype="float64", device=dev)).unsqueeze(0)
        eye_x_b = eye_x.expand(batch, nx, nx)

        q_mat = unwrap(
            bk.cat(tuple(wrap(unwrap(n.Q).unsqueeze(1)) for n in nodes[:horizon]), dim=1)
        )
        r_mat = unwrap(
            bk.cat(tuple(wrap(unwrap(n.R).unsqueeze(1)) for n in nodes[:horizon]), dim=1)
        )
        m_mat = unwrap(
            bk.cat(tuple(wrap(unwrap(n.M).unsqueeze(1)) for n in nodes[:horizon]), dim=1)
        )
        q_vec = unwrap(
            bk.cat(tuple(wrap(unwrap(n.q).unsqueeze(1)) for n in nodes[:horizon]), dim=1)
        )
        r_vec = unwrap(
            bk.cat(tuple(wrap(unwrap(n.r).unsqueeze(1)) for n in nodes[:horizon]), dim=1)
        )
        jsrc = unwrap(bk.cat(tuple(wrap(unwrap(e.J_src).unsqueeze(1)) for e in edges), dim=1))
        ju = unwrap(bk.cat(tuple(wrap(unwrap(e.J_u).unsqueeze(1)) for e in edges), dim=1))
        jdst = unwrap(bk.cat(tuple(wrap(unwrap(e.J_dst).unsqueeze(1)) for e in edges), dim=1))
        res_e = unwrap(bk.cat(tuple(wrap(unwrap(e.res).unsqueeze(1)) for e in edges), dim=1))

        qs = q_mat.reshape(bt, nx, nx) + primal_reg * eye_x
        rs = r_mat.reshape(bt, nu, nu) + primal_reg * eye_u
        ms = m_mat.reshape(bt, nx, nu)
        top_s = unwrap(bk.cat((wrap(qs), wrap(ms)), dim=-1))
        bot_s = unwrap(bk.cat((wrap(ms.transpose(-1, -2)), wrap(rs)), dim=-1))
        h_s = unwrap(bk.cat((wrap(top_s), wrap(bot_s)), dim=-2))
        g_s = unwrap(bk.cat((wrap(q_vec.reshape(bt, nx)), wrap(r_vec.reshape(bt, nu))), dim=-1))
        e_out_s = unwrap(
            bk.cat((wrap(jsrc.reshape(bt, nx, nx)), wrap(ju.reshape(bt, nx, nu))), dim=-1)
        )
        e_in_x = q0.new_zeros((batch, horizon, nx, nx))
        if has_init:
            e_in_x[:, 0] = eye_x_b
        if horizon > 1:
            e_in_x[:, 1:] = jdst[:, : horizon - 1]
        z_in_u = q0.new_zeros((bt, nx, nu))
        e_in_s = unwrap(bk.cat((wrap(e_in_x.reshape(bt, nx, nx)), wrap(z_in_u)), dim=-1))

        # 1 single factorization: solve H_s^{-1} [g_s, E_in^T, E_out^T, I_ny]
        rhs_s = unwrap(
            bk.cat(
                (
                    wrap(g_s.unsqueeze(-1)),
                    wrap(e_in_s.transpose(-1, -2)),
                    wrap(e_out_s.transpose(-1, -2)),
                    wrap(eye_ny.expand(bt, ny, ny)),
                ),
                dim=-1,
            )
        )
        ldlt_f64_runner = BlockCyclicElimination._smem_ldlt_f64_runner
        ldlt_runner = BlockCyclicElimination._smem_ldlt_multi_rhs_runner
        if ldlt_f64_runner is not None and ny <= 64:
            sol_s = ldlt_f64_runner(h_s, rhs_s)
            h_s_inv = sol_s[:, :, 1 + 2 * nx : 1 + 2 * nx + ny]
        elif self._precision_mode == "mixed_fp32_ir" and ldlt_runner is not None and 64 < ny <= 128:
            sol_s_32 = ldlt_runner(h_s.float().contiguous(), rhs_s.float().contiguous())
            sol_s = sol_s_32.to(h_s.dtype)
            h_s_inv = sol_s[:, :, 1 + 2 * nx : 1 + 2 * nx + ny]
            for _ in range(self._ir_iters):
                res_s = rhs_s - unwrap(bk.bmm(wrap(h_s), wrap(sol_s)))
                sol_s = sol_s + unwrap(bk.bmm(wrap(h_s_inv), wrap(res_s)))
            h_s_inv = sol_s[:, :, 1 + 2 * nx : 1 + 2 * nx + ny]
        else:
            sol_s = SymmetricLdltSolver.solve(h_s, rhs_s)
            h_s_inv = sol_s[:, :, 1 + 2 * nx : 1 + 2 * nx + ny]
        hinv_g_s = sol_s[:, :, 0]
        hinv_in_s = sol_s[:, :, 1 : 1 + nx]
        hinv_out_s = sol_s[:, :, 1 + nx : 1 + 2 * nx]

        q_term = unwrap(nodes[horizon].Q) + primal_reg * eye_x
        g_term = unwrap(nodes[horizon].q)
        e_in_term = jdst[:, horizon - 1]
        rhs_t_parts: list[Any] = [
            wrap(g_term.unsqueeze(-1)),
            wrap(e_in_term.transpose(-1, -2)),
            wrap(eye_x_b),
        ]
        if has_term:
            rhs_t_parts.append(wrap(eye_x_b.transpose(-1, -2)))
        sol_term = self._solve_ldlt_with_precision(
            q_term, unwrap(bk.cat(tuple(rhs_t_parts), dim=-1)), wrap, skip_ir=False
        )
        hinv_g_term = sol_term[:, :, 0]
        hinv_in_term = sol_term[:, :, 1 : 1 + nx]
        q_term_inv = sol_term[:, :, 1 + nx : 1 + 2 * nx]
        hinv_out_term = sol_term[:, :, 1 + 2 * nx : 1 + 3 * nx] if has_term else None

        d_out_s = unwrap(bk.bmm(wrap(e_out_s), wrap(hinv_out_s))).reshape(batch, horizon, nx, nx)
        r_out_s = (
            unwrap(bk.bmm(wrap(e_out_s), wrap(hinv_g_s.unsqueeze(-1))))
            .squeeze(-1)
            .reshape(batch, horizon, nx)
        )
        l_src_s = unwrap(bk.bmm(wrap(e_out_s), wrap(hinv_in_s))).reshape(batch, horizon, nx, nx)
        d_in_s = unwrap(bk.bmm(wrap(e_in_s), wrap(hinv_in_s))).reshape(batch, horizon, nx, nx)
        r_in_s = (
            unwrap(bk.bmm(wrap(e_in_s), wrap(hinv_g_s.unsqueeze(-1))))
            .squeeze(-1)
            .reshape(batch, horizon, nx)
        )
        u_dst_s = unwrap(bk.bmm(wrap(e_in_s), wrap(hinv_out_s))).reshape(batch, horizon, nx, nx)

        offset = 1 if has_init else 0
        m_blocks = offset + horizon + (1 if has_term else 0)
        d_all = q0.new_zeros((batch, m_blocks, nx, nx))
        l_all = q0.new_zeros((batch, m_blocks, nx, nx))
        u_all = q0.new_zeros((batch, m_blocks, nx, nx))
        rhs_all = q0.new_zeros((batch, m_blocks, nx))
        if dual_reg != 0.0:
            d_all = d_all + (dual_reg * eye_x).unsqueeze(1)
        d_all[:, offset : offset + horizon] = d_all[:, offset : offset + horizon] + d_out_s
        rhs_all[:, offset : offset + horizon] = res_e - r_out_s
        if horizon > 1:
            d_all[:, offset : offset + horizon - 1] = (
                d_all[:, offset : offset + horizon - 1] + d_in_s[:, 1:]
            )
            rhs_all[:, offset : offset + horizon - 1] = (
                rhs_all[:, offset : offset + horizon - 1] - r_in_s[:, 1:]
            )
            u_all[:, offset : offset + horizon - 1] = u_dst_s[:, 1:]
            l_all[:, offset + 1 : offset + horizon] = l_src_s[:, 1:]
        if has_init:
            d_all[:, 0] = d_all[:, 0] + d_in_s[:, 0]
            rhs_all[:, 0] = unwrap(nodes[0].r_init) - r_in_s[:, 0]
            u_all[:, 0] = u_dst_s[:, 0]
            l_all[:, 1] = l_src_s[:, 0]

        last_e = offset + horizon - 1
        d_all[:, last_e] = d_all[:, last_e] + unwrap(bk.bmm(wrap(e_in_term), wrap(hinv_in_term)))
        rhs_all[:, last_e] = rhs_all[:, last_e] - unwrap(
            bk.bmm(wrap(e_in_term), wrap(hinv_g_term.unsqueeze(-1)))
        ).squeeze(-1)
        if has_term:
            assert hinv_out_term is not None
            u_all[:, last_e] = unwrap(bk.bmm(wrap(e_in_term), wrap(hinv_out_term)))
            t_idx = offset + horizon
            d_all[:, t_idx] = d_all[:, t_idx] + hinv_out_term
            rhs_all[:, t_idx] = unwrap(nodes[horizon].r_term) - hinv_g_term
            l_all[:, t_idx] = hinv_in_term

        self._last_plan = self._build_bcr_plan(m_blocks)
        pbcr_runner = BlockCyclicElimination._persistent_bcr_runner
        bt_runner = BlockCyclicElimination._block_thomas_runner
        d_all_f32: Any = None
        l_all_f32: Any = None
        u_all_f32: Any = None
        bcr_factors: Any = None
        if (
            self._precision_mode == "mixed_fp32_ir"
            and pbcr_runner is not None
            and nx <= 8
            and m_blocks <= 32
            and m_blocks * nx * nx <= 2048
        ):
            d_all_f32 = d_all.float().contiguous()
            l_all_f32 = l_all.float().contiguous()
            u_all_f32 = u_all.float().contiguous()
            lam_f32 = pbcr_runner(d_all_f32, l_all_f32, u_all_f32, rhs_all.float().contiguous())
            lam_all = lam_f32.to(d_all.dtype)
            for _ in range(self._ir_iters):
                res_ir = rhs_all - self._tridiag_matvec(d_all, l_all, u_all, lam_all, wrap)
                dx32 = pbcr_runner(d_all_f32, l_all_f32, u_all_f32, res_ir.float().contiguous())
                lam_all = lam_all + dx32.to(d_all.dtype)
            bcr_kind = "pbcr_f32_ir"
        elif self._precision_mode == "mixed_fp32_ir" and bt_runner is not None and nx <= 128:
            d_all_f32 = d_all.float().contiguous()
            l_all_f32 = l_all.float().contiguous()
            u_all_f32 = u_all.float().contiguous()
            lam_f32 = bt_runner(
                d_all_f32, l_all_f32, u_all_f32, rhs_all.float().contiguous(), batch, m_blocks, nx
            )
            lam_all = lam_f32.to(d_all.dtype)
            for _ in range(self._ir_iters):
                res_ir = rhs_all - self._tridiag_matvec(d_all, l_all, u_all, lam_all, wrap)
                dx32 = bt_runner(
                    d_all_f32,
                    l_all_f32,
                    u_all_f32,
                    res_ir.float().contiguous(),
                    batch,
                    m_blocks,
                    nx,
                )
                lam_all = lam_all + dx32.to(d_all.dtype)
            bcr_kind = "tbt_f32_ir"
        elif self._precision_mode == "mixed_fp32_ir":
            lam_f32, bcr_factors = self._factor_solve_batched(
                d_all.float(), l_all.float(), u_all.float(), rhs_all.float(), wrap
            )
            lam_all = lam_f32.to(d_all.dtype)
            for _ in range(self._ir_iters):
                res_ir = rhs_all - self._tridiag_matvec(d_all, l_all, u_all, lam_all, wrap)
                dx32 = self._solve_with_factors_batched(bcr_factors, res_ir.float(), wrap)
                lam_all = lam_all + dx32.to(d_all.dtype)
            bcr_kind = "f32_ir"
        else:
            lam_all, bcr_factors = self._factor_solve_batched(d_all, l_all, u_all, rhs_all, wrap)
            bcr_kind = "exact"

        node_steps, edge_dlams, dlam_init, dlam_term = self._recover_vec_from_lam(
            hinv_g_s,
            hinv_in_s,
            hinv_out_s,
            hinv_g_term,
            hinv_in_term,
            hinv_out_term,
            lam_all,
            batch,
            horizon,
            nx,
            nu,
            offset,
            last_e,
            has_init,
            has_term,
            wrap,
        )
        saved = {
            "kind": "bce_vec",
            "bcr_kind": bcr_kind,
            "nx": nx,
            "nu": nu,
            "horizon": horizon,
            "batch": batch,
            "has_init": has_init,
            "has_term": has_term,
            "offset": offset,
            "m_blocks": m_blocks,
            "last_e": last_e,
            "h_s_inv": h_s_inv,
            "q_term_inv": q_term_inv,
            "e_in_s": e_in_s,
            "e_out_s": e_out_s,
            "e_in_term": e_in_term,
            "hinv_in_s": hinv_in_s,
            "hinv_out_s": hinv_out_s,
            "hinv_in_term": hinv_in_term,
            "hinv_out_term": hinv_out_term,
            "d_all": d_all,
            "l_all": l_all,
            "u_all": u_all,
            "d_all_f32": d_all_f32,
            "l_all_f32": l_all_f32,
            "u_all_f32": u_all_f32,
            "bcr_factors": bcr_factors,
            "wrap": wrap,
        }
        return (node_steps, edge_dlams, dlam_init, dlam_term), saved

    def _recover_vec_from_lam(
        self,
        hinv_g_s: Any,
        hinv_in_s: Any,
        hinv_out_s: Any,
        hinv_g_term: Any,
        hinv_in_term: Any,
        hinv_out_term: Any,
        lam_all: Any,
        batch: int,
        horizon: int,
        nx: int,
        nu: int,
        offset: int,
        last_e: int,
        has_init: bool,
        has_term: bool,
        wrap: Any,
    ) -> tuple[list[tuple[Any, Any]], list[Any], Any, Any]:
        bk = self._backend
        unwrap = _BpOps.unwrap
        bt = batch * horizon
        ny = nx + nu
        lam_in_s = hinv_g_s.new_zeros((batch, horizon, nx))
        if has_init:
            lam_in_s[:, 0] = lam_all[:, 0]
        if horizon > 1:
            lam_in_s[:, 1:] = lam_all[:, offset : offset + horizon - 1]
        lam_out_s = lam_all[:, offset : offset + horizon]
        dy_s = (
            -hinv_g_s
            - unwrap(bk.bmm(wrap(hinv_in_s), wrap(lam_in_s.reshape(bt, nx, 1)))).squeeze(-1)
            - unwrap(bk.bmm(wrap(hinv_out_s), wrap(lam_out_s.reshape(bt, nx, 1)))).squeeze(-1)
        ).reshape(batch, horizon, ny)
        dy_term = -hinv_g_term - unwrap(
            bk.bmm(wrap(hinv_in_term), wrap(lam_all[:, last_e].unsqueeze(-1)))
        ).squeeze(-1)
        if has_term:
            assert hinv_out_term is not None
            dy_term = dy_term - unwrap(
                bk.bmm(wrap(hinv_out_term), wrap(lam_all[:, offset + horizon].unsqueeze(-1)))
            ).squeeze(-1)
        node_steps: list[tuple[Any, Any]] = [
            (dy_s[:, t, :nx], dy_s[:, t, nx:ny]) for t in range(horizon)
        ]
        node_steps.append((dy_term, None))
        dlam_init = lam_all[:, 0] if has_init else None
        edge_dlams = [lam_all[:, offset + t] for t in range(horizon)]
        dlam_term = lam_all[:, offset + horizon] if has_term else None
        return node_steps, edge_dlams, dlam_init, dlam_term

    def solve_blocks_with_factors(
        self,
        saved_factors: Any,
        nodes: list[NodeBlock],
        edges: list[EdgeBlock],
        *,
        stream: CuteStreamLike | None = None,
    ) -> tuple[list[tuple[Any, Any]], list[Any], Any, Any]:
        """RHS-only BCE solve reusing saved ``H_s^{-1}``, ``Q_T^{-1}``, and BCR factors."""
        if isinstance(saved_factors, tuple) and saved_factors[0] == "fallback":
            _, primal_reg, dual_reg = saved_factors
            return self.solve_blocks(
                nodes, edges, primal_reg=primal_reg, dual_reg=dual_reg, stream=stream
            )
        _ = stream
        bk = self._backend
        unwrap = _BpOps.unwrap
        assert isinstance(saved_factors, dict)
        sf: dict[str, Any] = saved_factors
        wrap = sf["wrap"]
        nx = sf["nx"]
        nu = sf["nu"]
        horizon = sf["horizon"]
        batch = sf["batch"]
        bt = batch * horizon
        has_init = sf["has_init"]
        has_term = sf["has_term"]
        offset = sf["offset"]
        m_blocks = sf["m_blocks"]
        last_e = sf["last_e"]

        q_vec = unwrap(
            bk.cat(tuple(wrap(unwrap(n.q).unsqueeze(1)) for n in nodes[:horizon]), dim=1)
        )
        r_vec = unwrap(
            bk.cat(tuple(wrap(unwrap(n.r).unsqueeze(1)) for n in nodes[:horizon]), dim=1)
        )
        res_e = unwrap(bk.cat(tuple(wrap(unwrap(e.res).unsqueeze(1)) for e in edges), dim=1))
        g_s = unwrap(bk.cat((wrap(q_vec.reshape(bt, nx)), wrap(r_vec.reshape(bt, nu))), dim=-1))
        g_term = unwrap(nodes[horizon].q)

        hinv_g_s = unwrap(bk.bmm(wrap(sf["h_s_inv"]), wrap(g_s.unsqueeze(-1)))).squeeze(-1)
        hinv_g_term = unwrap(bk.bmm(wrap(sf["q_term_inv"]), wrap(g_term.unsqueeze(-1)))).squeeze(-1)
        r_out_s = (
            unwrap(bk.bmm(wrap(sf["e_out_s"]), wrap(hinv_g_s.unsqueeze(-1))))
            .squeeze(-1)
            .reshape(batch, horizon, nx)
        )
        r_in_s = (
            unwrap(bk.bmm(wrap(sf["e_in_s"]), wrap(hinv_g_s.unsqueeze(-1))))
            .squeeze(-1)
            .reshape(batch, horizon, nx)
        )

        rhs_all = res_e.new_zeros((batch, m_blocks, nx))
        rhs_all[:, offset : offset + horizon] = res_e - r_out_s
        if horizon > 1:
            rhs_all[:, offset : offset + horizon - 1] = (
                rhs_all[:, offset : offset + horizon - 1] - r_in_s[:, 1:]
            )
        if has_init:
            rhs_all[:, 0] = unwrap(nodes[0].r_init) - r_in_s[:, 0]
        rhs_all[:, last_e] = rhs_all[:, last_e] - unwrap(
            bk.bmm(wrap(sf["e_in_term"]), wrap(hinv_g_term.unsqueeze(-1)))
        ).squeeze(-1)
        if has_term:
            rhs_all[:, offset + horizon] = unwrap(nodes[horizon].r_term) - hinv_g_term

        bcr_factors = sf["bcr_factors"]
        if sf["bcr_kind"] == "pbcr_f32_ir":
            pbcr_runner = BlockCyclicElimination._persistent_bcr_runner
            assert pbcr_runner is not None
            lam_all = pbcr_runner(
                sf["d_all_f32"],
                sf["l_all_f32"],
                sf["u_all_f32"],
                rhs_all.float().contiguous(),
            ).to(rhs_all.dtype)
            for _ in range(self._ir_iters):
                res_ir = rhs_all - self._tridiag_matvec(
                    sf["d_all"], sf["l_all"], sf["u_all"], lam_all, wrap
                )
                dx32 = pbcr_runner(
                    sf["d_all_f32"],
                    sf["l_all_f32"],
                    sf["u_all_f32"],
                    res_ir.float().contiguous(),
                )
                lam_all = lam_all + dx32.to(rhs_all.dtype)
        elif sf["bcr_kind"] == "tbt_f32_ir":
            bt_runner = BlockCyclicElimination._block_thomas_runner
            assert bt_runner is not None
            lam_all = bt_runner(
                sf["d_all_f32"],
                sf["l_all_f32"],
                sf["u_all_f32"],
                rhs_all.float().contiguous(),
                batch,
                m_blocks,
                nx,
            ).to(rhs_all.dtype)
            for _ in range(self._ir_iters):
                res_ir = rhs_all - self._tridiag_matvec(
                    sf["d_all"], sf["l_all"], sf["u_all"], lam_all, wrap
                )
                dx32 = bt_runner(
                    sf["d_all_f32"],
                    sf["l_all_f32"],
                    sf["u_all_f32"],
                    res_ir.float().contiguous(),
                    batch,
                    m_blocks,
                    nx,
                )
                lam_all = lam_all + dx32.to(rhs_all.dtype)
        elif sf["bcr_kind"] == "f32_ir":
            lam_all = self._solve_with_factors_batched(bcr_factors, rhs_all.float(), wrap).to(
                rhs_all.dtype
            )
            for _ in range(self._ir_iters):
                res_ir = rhs_all - self._tridiag_matvec(
                    sf["d_all"], sf["l_all"], sf["u_all"], lam_all, wrap
                )
                dx32 = self._solve_with_factors_batched(bcr_factors, res_ir.float(), wrap)
                lam_all = lam_all + dx32.to(rhs_all.dtype)
        else:
            lam_all = self._solve_with_factors_batched(bcr_factors, rhs_all, wrap)

        return self._recover_vec_from_lam(
            hinv_g_s,
            sf["hinv_in_s"],
            sf["hinv_out_s"],
            hinv_g_term,
            sf["hinv_in_term"],
            sf["hinv_out_term"],
            lam_all,
            batch,
            horizon,
            nx,
            nu,
            offset,
            last_e,
            has_init,
            has_term,
            wrap,
        )

    def factor_and_solve_stacked(
        self,
        q_mat: Any,
        r_mat: Any,
        m_mat: Any,
        q_vec: Any,
        r_vec: Any,
        q_term: Any,
        g_term: Any,
        jsrc: Any,
        ju: Any,
        jdst: Any,
        res_e: Any,
        *,
        r_init: Any = None,
        r_term: Any = None,
        primal_reg: float = 0.0,
        dual_reg: float = 0.0,
        stream: CuteStreamLike | None = None,
    ) -> tuple[tuple[Any, Any, Any, Any], dict[str, Any]]:
        """Zero-``cat`` pre-stacked BCE factorization + solve using AOT LDLT/TBT kernels."""
        _ = stream
        bk = self._backend
        unwrap = _BpOps.unwrap
        wrap: Any = type(q_mat) if hasattr(q_mat, "unwrap") else (lambda t: t)
        qm_t = unwrap(q_mat)
        batch, horizon, nx = int(qm_t.shape[0]), int(qm_t.shape[1]), int(qm_t.shape[2])
        nu = int(unwrap(r_mat).shape[2])
        dev = qm_t.device
        bt = batch * horizon
        ny = nx + nu
        has_init = r_init is not None
        has_term = r_term is not None
        wide_max_n = BlockCyclicElimination._smem_wide_max_n
        bkt_fac = BlockCyclicElimination._smem_bucket_factor_runner
        ldlt_fac32 = BlockCyclicElimination._smem_ldlt_factor_runner
        ldlt_rhs32 = BlockCyclicElimination._smem_ldlt_rhs_f32_runner
        fss_runner = BlockCyclicElimination._fused_schur_scatter_runner
        kkt_res_fn = BlockCyclicElimination._kkt_res_f64_runner
        tbt_fac32 = BlockCyclicElimination._tbt_factor_f32_runner
        pbcr_runner = BlockCyclicElimination._persistent_bcr_runner

        # Unified exact FP64 fast path when ny <= 64 & FP64 factor-reuse runners are installed:
        # avoids FP32 sigma=z/s (~1e10) conditioning loss AND skips IR overhead (faster + 1e-13!).
        ldlt_fac64_g = BlockCyclicElimination._ldlt_factor_f64_runner
        ldlt_rhs64_g = BlockCyclicElimination._ldlt_rhs_f64_runner
        tbt_fac64_g = BlockCyclicElimination._tbt_factor_f64_runner
        tbt_rhs64_g = BlockCyclicElimination._tbt_rhs_f64_runner
        bkt_fac64_g = BlockCyclicElimination._smem_bucket_factor_f64_runner
        fss64_g = BlockCyclicElimination._fused_schur_scatter_f64_runner
        asm_rhs64_g = BlockCyclicElimination._bce_assemble_rhs_f64_runner
        rec_p64_g = BlockCyclicElimination._bce_recover_primal_f64_runner
        prefer_fp64_uni = self._precision_mode == "fp64" or (
            ny <= 64
            and nx > 8
            and ldlt_fac64_g is not None
            and ldlt_rhs64_g is not None
            and tbt_fac64_g is not None
        )

        # Fully fused FP64 Bucket+Schur+TBT+RHS+Recover fast path (ZERO cat, ZERO stage bmm!)
        if (
            prefer_fp64_uni
            and not has_term
            and ny <= 64
            and nx <= 64
            and bkt_fac64_g is not None
            and fss64_g is not None
            and ldlt_fac64_g is not None
            and ldlt_rhs64_g is not None
            and tbt_fac64_g is not None
            and tbt_rhs64_g is not None
            and asm_rhs64_g is not None
            and rec_p64_g is not None
        ):
            return self._factor_and_solve_stacked_unified_f64(
                qm_t,
                unwrap(r_mat),
                unwrap(m_mat),
                unwrap(q_vec),
                unwrap(r_vec),
                unwrap(q_term),
                unwrap(g_term),
                unwrap(jsrc),
                unwrap(ju),
                unwrap(jdst),
                unwrap(res_e),
                unwrap(r_init) if has_init else None,
                primal_reg=primal_reg,
                dual_reg=dual_reg,
                wrap=wrap,
            )

        # Unified mixed_fp32_ir fast path (SAME engine as unconstrained solve_stacked!)
        if (
            not prefer_fp64_uni
            and self._precision_mode == "mixed_fp32_ir"
            and not has_term
            and ny <= wide_max_n
            and nx <= 128
            and nu <= 128
            and bkt_fac is not None
            and ldlt_fac32 is not None
            and ldlt_rhs32 is not None
            and fss_runner is not None
            and kkt_res_fn is not None
            and (tbt_fac32 is not None or pbcr_runner is not None)
        ):
            return self._factor_and_solve_stacked_unified_f32(
                qm_t,
                unwrap(r_mat),
                unwrap(m_mat),
                unwrap(q_vec),
                unwrap(r_vec),
                unwrap(q_term),
                unwrap(g_term),
                unwrap(jsrc),
                unwrap(ju),
                unwrap(jdst),
                unwrap(res_e),
                unwrap(r_init) if has_init else None,
                primal_reg=primal_reg,
                dual_reg=dual_reg,
                wrap=wrap,
            )

        eye_x = unwrap(bk.eye(nx, dtype="float64", device=dev)).unsqueeze(0)
        eye_u = unwrap(bk.eye(nu, dtype="float64", device=dev)).unsqueeze(0)
        eye_ny = unwrap(bk.eye(ny, dtype="float64", device=dev)).unsqueeze(0)
        eye_x_b = eye_x.expand(batch, nx, nx)

        qs = qm_t.reshape(bt, nx, nx) + primal_reg * eye_x
        rs = unwrap(r_mat).reshape(bt, nu, nu) + primal_reg * eye_u
        ms = unwrap(m_mat).reshape(bt, nx, nu)
        top_s = unwrap(bk.cat((wrap(qs), wrap(ms)), dim=-1))
        bot_s = unwrap(bk.cat((wrap(ms.transpose(-1, -2)), wrap(rs)), dim=-1))
        h_s = unwrap(bk.cat((wrap(top_s), wrap(bot_s)), dim=-2))
        g_s = unwrap(
            bk.cat(
                (wrap(unwrap(q_vec).reshape(bt, nx)), wrap(unwrap(r_vec).reshape(bt, nu))), dim=-1
            )
        )
        e_out_s = unwrap(
            bk.cat(
                (wrap(unwrap(jsrc).reshape(bt, nx, nx)), wrap(unwrap(ju).reshape(bt, nx, nu))),
                dim=-1,
            )
        )
        jdst_t = unwrap(jdst)
        e_in_x = qm_t.new_zeros((batch, horizon, nx, nx))
        if has_init:
            e_in_x[:, 0] = eye_x_b
        if horizon > 1:
            e_in_x[:, 1:] = jdst_t[:, : horizon - 1]
        z_in_u = qm_t.new_zeros((bt, nx, nu))
        e_in_s = unwrap(bk.cat((wrap(e_in_x.reshape(bt, nx, nx)), wrap(z_in_u)), dim=-1))

        ldlt_fac64 = BlockCyclicElimination._ldlt_factor_f64_runner
        ldlt_rhs64 = BlockCyclicElimination._ldlt_rhs_f64_runner
        use_fac64 = (
            prefer_fp64_uni and ldlt_fac64 is not None and ldlt_rhs64 is not None and ny <= 64
        )
        ld_h_f64: Any = None
        inv_d_h_f64: Any = None
        ld_qt_f64: Any = None
        inv_d_qt_f64: Any = None
        if use_fac64:
            rhs_s = unwrap(
                bk.cat(
                    (
                        wrap(g_s.unsqueeze(-1)),
                        wrap(e_in_s.transpose(-1, -2)),
                        wrap(e_out_s.transpose(-1, -2)),
                    ),
                    dim=-1,
                )
            )
            assert ldlt_fac64 is not None
            sol_s, ld_h_f64, inv_d_h_f64 = ldlt_fac64(h_s, rhs_s)
            hinv_g_s = sol_s[:, :, 0]
            hinv_in_s = sol_s[:, :, 1 : 1 + nx]
            hinv_out_s = sol_s[:, :, 1 + nx : 1 + 2 * nx]
            h_s_inv: Any = None
        else:
            rhs_s = unwrap(
                bk.cat(
                    (
                        wrap(g_s.unsqueeze(-1)),
                        wrap(e_in_s.transpose(-1, -2)),
                        wrap(e_out_s.transpose(-1, -2)),
                        wrap(eye_ny.expand(bt, ny, ny)),
                    ),
                    dim=-1,
                )
            )
            ldlt_f64_runner = BlockCyclicElimination._smem_ldlt_f64_runner
            smem_ldlt_runner = BlockCyclicElimination._smem_ldlt_multi_rhs_runner
            if ldlt_f64_runner is not None and ny <= 64:
                sol_s = ldlt_f64_runner(h_s, rhs_s)
            elif (
                self._precision_mode == "mixed_fp32_ir"
                and smem_ldlt_runner is not None
                and 64 < ny <= wide_max_n
            ):
                sol_s = smem_ldlt_runner(h_s.float().contiguous(), rhs_s.float().contiguous()).to(
                    h_s.dtype
                )
                h_s_inv_est = sol_s[:, :, 1 + 2 * nx : 1 + 2 * nx + ny]
                ir_s_iters = max(1, self._ir_iters)
                for _ in range(ir_s_iters):
                    res_s = rhs_s - unwrap(bk.bmm(wrap(h_s), wrap(sol_s)))
                    sol_s = sol_s + unwrap(bk.bmm(wrap(h_s_inv_est), wrap(res_s)))
            else:
                sol_s = SymmetricLdltSolver.solve(h_s, rhs_s)
            hinv_g_s = sol_s[:, :, 0]
            hinv_in_s = sol_s[:, :, 1 : 1 + nx]
            hinv_out_s = sol_s[:, :, 1 + nx : 1 + 2 * nx]
            h_s_inv = sol_s[:, :, 1 + 2 * nx : 1 + 2 * nx + ny]

        qt_m = unwrap(q_term) + primal_reg * eye_x
        gt_v = unwrap(g_term)
        e_in_term = jdst_t[:, horizon - 1]
        if use_fac64:
            rhs_t_parts: list[Any] = [
                wrap(gt_v.unsqueeze(-1)),
                wrap(e_in_term.transpose(-1, -2)),
            ]
            if has_term:
                rhs_t_parts.append(wrap(eye_x_b.transpose(-1, -2)))
            rhs_term = unwrap(bk.cat(tuple(rhs_t_parts), dim=-1))
            assert ldlt_fac64 is not None
            sol_term, ld_qt_f64, inv_d_qt_f64 = ldlt_fac64(qt_m, rhs_term)
            hinv_g_term = sol_term[:, :, 0]
            hinv_in_term = sol_term[:, :, 1 : 1 + nx]
            q_term_inv: Any = None
            hinv_out_term = sol_term[:, :, 1 + nx : 1 + 2 * nx] if has_term else None
        else:
            rhs_t_parts = [
                wrap(gt_v.unsqueeze(-1)),
                wrap(e_in_term.transpose(-1, -2)),
                wrap(eye_x_b),
            ]
            if has_term:
                rhs_t_parts.append(wrap(eye_x_b.transpose(-1, -2)))
            rhs_term = unwrap(bk.cat(tuple(rhs_t_parts), dim=-1))
            ldlt_f64_runner = BlockCyclicElimination._smem_ldlt_f64_runner
            smem_ldlt_runner = BlockCyclicElimination._smem_ldlt_multi_rhs_runner
            if ldlt_f64_runner is not None and nx <= 64:
                sol_term = ldlt_f64_runner(qt_m, rhs_term)
            elif (
                self._precision_mode == "mixed_fp32_ir"
                and smem_ldlt_runner is not None
                and 64 < nx <= wide_max_n
            ):
                sol_term = smem_ldlt_runner(
                    qt_m.float().contiguous(), rhs_term.float().contiguous()
                ).to(qt_m.dtype)
                qt_inv_est = sol_term[:, :, 1 + nx : 1 + 2 * nx]
                ir_t_iters = max(1, self._ir_iters)
                for _ in range(ir_t_iters):
                    res_t = rhs_term - unwrap(bk.bmm(wrap(qt_m), wrap(sol_term)))
                    sol_term = sol_term + unwrap(bk.bmm(wrap(qt_inv_est), wrap(res_t)))
            else:
                sol_term = self._solve_ldlt_with_precision(qt_m, rhs_term, wrap, skip_ir=False)
            hinv_g_term = sol_term[:, :, 0]
            hinv_in_term = sol_term[:, :, 1 : 1 + nx]
            q_term_inv = sol_term[:, :, 1 + nx : 1 + 2 * nx]
            hinv_out_term = sol_term[:, :, 1 + 2 * nx : 1 + 3 * nx] if has_term else None

        d_out_s = unwrap(bk.bmm(wrap(e_out_s), wrap(hinv_out_s))).reshape(batch, horizon, nx, nx)
        r_out_s = (
            unwrap(bk.bmm(wrap(e_out_s), wrap(hinv_g_s.unsqueeze(-1))))
            .squeeze(-1)
            .reshape(batch, horizon, nx)
        )
        l_src_s = unwrap(bk.bmm(wrap(e_out_s), wrap(hinv_in_s))).reshape(batch, horizon, nx, nx)
        d_in_s = unwrap(bk.bmm(wrap(e_in_s), wrap(hinv_in_s))).reshape(batch, horizon, nx, nx)
        r_in_s = (
            unwrap(bk.bmm(wrap(e_in_s), wrap(hinv_g_s.unsqueeze(-1))))
            .squeeze(-1)
            .reshape(batch, horizon, nx)
        )
        u_dst_s = unwrap(bk.bmm(wrap(e_in_s), wrap(hinv_out_s))).reshape(batch, horizon, nx, nx)

        offset = 1 if has_init else 0
        m_blocks = offset + horizon + (1 if has_term else 0)
        d_all = qm_t.new_zeros((batch, m_blocks, nx, nx))
        l_all = qm_t.new_zeros((batch, m_blocks, nx, nx))
        u_all = qm_t.new_zeros((batch, m_blocks, nx, nx))
        rhs_all = qm_t.new_zeros((batch, m_blocks, nx))
        if dual_reg != 0.0:
            d_all = d_all + (dual_reg * eye_x).unsqueeze(1)
        d_all[:, offset : offset + horizon] = d_all[:, offset : offset + horizon] + d_out_s
        rhs_all[:, offset : offset + horizon] = unwrap(res_e) - r_out_s
        if horizon > 1:
            d_all[:, offset : offset + horizon - 1] = (
                d_all[:, offset : offset + horizon - 1] + d_in_s[:, 1:]
            )
            rhs_all[:, offset : offset + horizon - 1] = (
                rhs_all[:, offset : offset + horizon - 1] - r_in_s[:, 1:]
            )
            u_all[:, offset : offset + horizon - 1] = u_dst_s[:, 1:]
            l_all[:, offset + 1 : offset + horizon] = l_src_s[:, 1:]
        if has_init:
            d_all[:, 0] = d_all[:, 0] + d_in_s[:, 0]
            rhs_all[:, 0] = unwrap(r_init) - r_in_s[:, 0]
            u_all[:, 0] = u_dst_s[:, 0]
            l_all[:, 1] = l_src_s[:, 0]

        last_e = offset + horizon - 1
        d_all[:, last_e] = d_all[:, last_e] + unwrap(bk.bmm(wrap(e_in_term), wrap(hinv_in_term)))
        rhs_all[:, last_e] = rhs_all[:, last_e] - unwrap(
            bk.bmm(wrap(e_in_term), wrap(hinv_g_term.unsqueeze(-1)))
        ).squeeze(-1)
        if has_term:
            assert hinv_out_term is not None
            u_all[:, last_e] = unwrap(bk.bmm(wrap(e_in_term), wrap(hinv_out_term)))
            t_idx = offset + horizon
            d_all[:, t_idx] = d_all[:, t_idx] + hinv_out_term
            rhs_all[:, t_idx] = unwrap(r_term) - hinv_g_term
            l_all[:, t_idx] = hinv_in_term

        self._last_plan = self._build_bcr_plan(m_blocks)
        pbcr_runner = BlockCyclicElimination._persistent_bcr_runner
        bt_runner = BlockCyclicElimination._block_thomas_runner
        tbt_fac64 = BlockCyclicElimination._tbt_factor_f64_runner
        tbt_rhs64 = BlockCyclicElimination._tbt_rhs_f64_runner
        d_all_f32: Any = None
        l_all_f32: Any = None
        u_all_f32: Any = None
        bcr_factors: Any = None
        tbt_f64_saved: Any = None
        if (
            self._precision_mode == "mixed_fp32_ir"
            and pbcr_runner is not None
            and nx <= 8
            and m_blocks <= 32
            and m_blocks * nx * nx <= 2048
        ):
            d_all_f32 = d_all.float().contiguous()
            l_all_f32 = l_all.float().contiguous()
            u_all_f32 = u_all.float().contiguous()
            lam_f32 = pbcr_runner(d_all_f32, l_all_f32, u_all_f32, rhs_all.float().contiguous())
            lam_all = lam_f32.to(d_all.dtype)
            for _ in range(self._ir_iters):
                res_ir = rhs_all - self._tridiag_matvec(d_all, l_all, u_all, lam_all, wrap)
                dx32 = pbcr_runner(d_all_f32, l_all_f32, u_all_f32, res_ir.float().contiguous())
                lam_all = lam_all + dx32.to(d_all.dtype)
            bcr_kind = "pbcr_f32_ir"
        elif prefer_fp64_uni and tbt_fac64 is not None and nx <= 64:
            lam_all, tbt_f64_saved = tbt_fac64(d_all, l_all, u_all, rhs_all)
            bcr_kind = "tbt_f64"
        elif self._precision_mode == "mixed_fp32_ir" and bt_runner is not None and nx <= 128:
            d_all_f32 = d_all.float().contiguous()
            l_all_f32 = l_all.float().contiguous()
            u_all_f32 = u_all.float().contiguous()
            lam_f32 = bt_runner(
                d_all_f32, l_all_f32, u_all_f32, rhs_all.float().contiguous(), batch, m_blocks, nx
            )
            lam_all = lam_f32.to(d_all.dtype)
            for _ in range(self._ir_iters):
                res_ir = rhs_all - self._tridiag_matvec(d_all, l_all, u_all, lam_all, wrap)
                dx32 = bt_runner(
                    d_all_f32,
                    l_all_f32,
                    u_all_f32,
                    res_ir.float().contiguous(),
                    batch,
                    m_blocks,
                    nx,
                )
                lam_all = lam_all + dx32.to(d_all.dtype)
            bcr_kind = "tbt_f32_ir"
        elif self._precision_mode == "mixed_fp32_ir":
            lam_f32, bcr_factors = self._factor_solve_batched(
                d_all.float(), l_all.float(), u_all.float(), rhs_all.float(), wrap
            )
            lam_all = lam_f32.to(d_all.dtype)
            for _ in range(self._ir_iters):
                res_ir = rhs_all - self._tridiag_matvec(d_all, l_all, u_all, lam_all, wrap)
                dx32 = self._solve_with_factors_batched(bcr_factors, res_ir.float(), wrap)
                lam_all = lam_all + dx32.to(d_all.dtype)
            bcr_kind = "f32_ir"
        else:
            lam_all, bcr_factors = self._factor_solve_batched(d_all, l_all, u_all, rhs_all, wrap)
            bcr_kind = "exact"

        lam_in_s = hinv_g_s.new_zeros((batch, horizon, nx))
        if has_init:
            lam_in_s[:, 0] = lam_all[:, 0]
        if horizon > 1:
            lam_in_s[:, 1:] = lam_all[:, offset : offset + horizon - 1]
        lam_out_s = lam_all[:, offset : offset + horizon]
        dy_s = (
            -hinv_g_s
            - unwrap(bk.bmm(wrap(hinv_in_s), wrap(lam_in_s.reshape(bt, nx, 1)))).squeeze(-1)
            - unwrap(bk.bmm(wrap(hinv_out_s), wrap(lam_out_s.reshape(bt, nx, 1)))).squeeze(-1)
        ).reshape(batch, horizon, ny)
        dx_term = -hinv_g_term - unwrap(
            bk.bmm(wrap(hinv_in_term), wrap(lam_all[:, last_e].unsqueeze(-1)))
        ).squeeze(-1)
        if has_term:
            assert hinv_out_term is not None
            dx_term = dx_term - unwrap(
                bk.bmm(wrap(hinv_out_term), wrap(lam_all[:, offset + horizon].unsqueeze(-1)))
            ).squeeze(-1)

        saved: dict[str, Any] = {
            "kind": "bce_stacked",
            "bcr_kind": bcr_kind,
            "nx": nx,
            "nu": nu,
            "horizon": horizon,
            "batch": batch,
            "has_init": has_init,
            "has_term": has_term,
            "offset": offset,
            "m_blocks": m_blocks,
            "last_e": last_e,
            "h_s_inv": h_s_inv,
            "q_term_inv": q_term_inv,
            "e_in_s": e_in_s,
            "e_out_s": e_out_s,
            "e_in_term": e_in_term,
            "hinv_in_s": hinv_in_s,
            "hinv_out_s": hinv_out_s,
            "hinv_in_term": hinv_in_term,
            "hinv_out_term": hinv_out_term,
            "d_all": d_all,
            "l_all": l_all,
            "u_all": u_all,
            "d_all_f32": d_all_f32,
            "l_all_f32": l_all_f32,
            "u_all_f32": u_all_f32,
            "bcr_factors": bcr_factors,
            "ld_h_f64": ld_h_f64,
            "inv_d_h_f64": inv_d_h_f64,
            "ld_qt_f64": ld_qt_f64,
            "inv_d_qt_f64": inv_d_qt_f64,
            "tbt_f64_saved": tbt_f64_saved,
            "tbt_rhs64_fn": tbt_rhs64,
            "ldlt_rhs64_fn": ldlt_rhs64,
            "wrap": wrap,
        }
        return (dy_s[:, :, :nx], dy_s[:, :, nx:ny], dx_term, lam_all), saved

    def _factor_and_solve_stacked_unified_f64(
        self,
        q_mat: Any,
        r_mat: Any,
        m_mat: Any,
        q_vec: Any,
        r_vec: Any,
        q_term: Any,
        g_term: Any,
        jsrc: Any,
        ju: Any,
        jdst: Any,
        res_e: Any,
        r_init: Any,
        *,
        primal_reg: float,
        dual_reg: float,
        wrap: Any,
    ) -> tuple[tuple[Any, Any, Any, Any], dict[str, Any]]:
        bk = self._backend
        unwrap = _BpOps.unwrap
        batch, horizon, nx = int(q_mat.shape[0]), int(q_mat.shape[1]), int(q_mat.shape[2])
        nu = int(r_mat.shape[2])
        bt = batch * horizon
        ny = nx + nu
        has_init = r_init is not None
        offset = 1 if has_init else 0
        m_blocks = offset + horizon
        last_e = offset + horizon - 1
        dev = q_mat.device
        eye_x = unwrap(bk.eye(nx, dtype="float64", device=dev)).unsqueeze(0)

        if primal_reg != 0.0:
            eye_u = unwrap(bk.eye(nu, dtype="float64", device=dev)).unsqueeze(0)
            q_b = (q_mat.reshape(bt, nx, nx) + primal_reg * eye_x).contiguous()
            r_b = (r_mat.reshape(bt, nu, nu) + primal_reg * eye_u).contiguous()
            qt_m = (q_term + primal_reg * eye_x).contiguous()
        else:
            q_b = q_mat.reshape(bt, nx, nx).contiguous()
            r_b = r_mat.reshape(bt, nu, nu).contiguous()
            qt_m = q_term.contiguous()
        m_b = m_mat.reshape(bt, nx, nu).contiguous()
        g_x_b = q_vec.reshape(bt, nx).contiguous()
        g_u_b = r_vec.reshape(bt, nu).contiguous()
        jsrc_c = jsrc.contiguous()
        ju_c = ju.contiguous()
        jsrc_b = jsrc_c.reshape(bt, nx, nx)
        ju_b = ju_c.reshape(bt, nx, nu)
        e_in_x = q_b.new_zeros((batch, horizon, nx, nx))
        if has_init:
            e_in_x[:, 0] = eye_x.expand(batch, nx, nx)
        if horizon > 1:
            e_in_x[:, 1:] = jdst[:, : horizon - 1]
        e_in_x_c = e_in_x.contiguous()
        e_in_x_b = e_in_x_c.reshape(bt, nx, nx)
        e_in_term = jdst[:, horizon - 1].contiguous()
        gt_v = g_term.contiguous()
        ri_arg = r_init.contiguous() if has_init else q_b.new_zeros((batch, nx))

        bkt_fac64 = BlockCyclicElimination._smem_bucket_factor_f64_runner
        fss64 = BlockCyclicElimination._fused_schur_scatter_f64_runner
        ldlt_fac64 = BlockCyclicElimination._ldlt_factor_f64_runner
        ldlt_rhs64 = BlockCyclicElimination._ldlt_rhs_f64_runner
        tbt_fac64 = BlockCyclicElimination._tbt_factor_f64_runner
        tbt_rhs64 = BlockCyclicElimination._tbt_rhs_f64_runner
        asm_rhs64 = BlockCyclicElimination._bce_assemble_rhs_f64_runner
        rec_p64 = BlockCyclicElimination._bce_recover_primal_f64_runner

        sol_f64, ld_h_f64, inv_d_h_f64 = bkt_fac64(
            q_b, r_b, m_b, g_x_b, g_u_b, e_in_x_b, jsrc_b, ju_b, bt, nx, nu
        )
        hinv_g_s = sol_f64[:, :, 0].reshape(batch, horizon, ny).contiguous()
        hinv_in_s = sol_f64[:, :, 1 : 1 + nx].reshape(batch, horizon, ny, nx).contiguous()
        hinv_out_s = sol_f64[:, :, 1 + nx : 1 + 2 * nx].reshape(batch, horizon, ny, nx).contiguous()
        if hinv_in_s.data_ptr() & 15:
            hinv_in_s = hinv_in_s.clone()
        if hinv_out_s.data_ptr() & 15:
            hinv_out_s = hinv_out_s.clone()

        rhs_term = unwrap(
            bk.cat((wrap(gt_v.unsqueeze(-1)), wrap(e_in_term.transpose(-1, -2))), dim=-1)
        ).contiguous()
        sol_term, ld_qt_f64, inv_d_qt_f64 = ldlt_fac64(qt_m, rhs_term)
        hinv_g_t = sol_term[:, :, 0].contiguous()
        hinv_in_term = sol_term[:, :, 1 : 1 + nx].contiguous()
        if hinv_in_term.data_ptr() & 15:
            hinv_in_term = hinv_in_term.clone()

        d_out_all = q_b.new_zeros((batch, m_blocks, nx, nx))
        d_in_all = q_b.new_zeros((batch, m_blocks, nx, nx))
        l_all = q_b.new_zeros((batch, m_blocks, nx, nx))
        u_all = q_b.new_zeros((batch, m_blocks, nx, nx))
        r_out_all = q_b.new_zeros((batch, m_blocks, nx))
        r_in_all = q_b.new_zeros((batch, m_blocks, nx))
        fss64(
            jsrc_c,
            ju_c,
            e_in_x_c,
            sol_f64.view(batch, horizon, ny, 1 + 2 * nx),
            d_out_all,
            r_out_all,
            l_all,
            d_in_all,
            r_in_all,
            u_all,
        )
        d_all = d_out_all + d_in_all
        if dual_reg != 0.0:
            d_all = d_all + (dual_reg * eye_x).unsqueeze(1)
        d_all[:, last_e] = d_all[:, last_e] + unwrap(bk.bmm(wrap(e_in_term), wrap(hinv_in_term)))
        rhs_all = asm_rhs64(
            jsrc_c,
            ju_c,
            e_in_x_c,
            e_in_term,
            hinv_g_s,
            hinv_g_t,
            res_e.contiguous(),
            ri_arg,
            m_blocks,
        )
        lam_all, tbt_f64_saved = tbt_fac64(
            d_all.contiguous(), l_all.contiguous(), u_all.contiguous(), rhs_all.contiguous()
        )
        dx, du, dx_term = rec_p64(
            hinv_g_s, hinv_in_s, hinv_out_s, hinv_g_t, hinv_in_term, lam_all.contiguous(), nu
        )
        self._last_plan = self._build_bcr_plan(m_blocks)
        saved: dict[str, Any] = {
            "kind": "bce_stacked_unified_f64",
            "nx": nx,
            "nu": nu,
            "horizon": horizon,
            "batch": batch,
            "has_init": has_init,
            "m_blocks": m_blocks,
            "ld_h_f64": ld_h_f64,
            "inv_d_h_f64": inv_d_h_f64,
            "ld_qt_f64": ld_qt_f64,
            "inv_d_qt_f64": inv_d_qt_f64,
            "tbt_f64_saved": tbt_f64_saved,
            "jsrc": jsrc_c,
            "ju": ju_c,
            "e_in_x": e_in_x_c,
            "e_in_term": e_in_term,
            "hinv_in_s": hinv_in_s,
            "hinv_out_s": hinv_out_s,
            "hinv_in_term": hinv_in_term,
            "zero_ri": ri_arg,
            "ldlt_rhs64_fn": ldlt_rhs64,
            "tbt_rhs64_fn": tbt_rhs64,
            "asm_rhs64_fn": asm_rhs64,
            "rec_p64_fn": rec_p64,
        }
        return (dx, du, dx_term, lam_all), saved

    def _solve_unified_rhs_f32(
        self,
        saved: dict[str, Any],
        q_vec: Any,
        r_vec: Any,
        g_term: Any,
        res_e: Any,
        r_init: Any,
    ) -> tuple[Any, Any, Any, Any]:
        bk = self._backend
        unwrap = _BpOps.unwrap
        wrap = saved["wrap"]
        nx = saved["nx"]
        nu = saved["nu"]
        ny = nx + nu
        horizon = saved["horizon"]
        batch = saved["batch"]
        bt = batch * horizon
        has_init = saved["has_init"]
        offset = saved["offset"]
        m_blocks = saved["m_blocks"]
        last_e = saved["last_e"]
        ldlt_rhs32 = saved["ldlt_rhs32"]
        g_s_f32 = unwrap(
            bk.cat(
                (
                    wrap(unwrap(q_vec).float().reshape(bt, nx)),
                    wrap(unwrap(r_vec).float().reshape(bt, nu)),
                ),
                dim=-1,
            )
        ).contiguous()
        hinv_g_s = ldlt_rhs32(saved["ld_h"], saved["inv_d_h"], g_s_f32)
        hinv_g_t = ldlt_rhs32(
            saved["ld_qt"], saved["inv_d_qt"], unwrap(g_term).float().contiguous()
        )
        asm_rhs32 = saved.get("asm_rhs32")
        if asm_rhs32 is not None:
            ri_f32 = (
                unwrap(r_init).float().contiguous()
                if (has_init and r_init is not None)
                else saved["zero_ri_f32"]
            )
            rhs_all = asm_rhs32(
                saved["jsrc_f32"],
                saved["ju_f32"],
                saved["e_in_x_f32"],
                saved["e_in_term_f32"],
                hinv_g_s.view(batch, horizon, ny).contiguous(),
                hinv_g_t.contiguous(),
                unwrap(res_e).float().contiguous(),
                ri_f32,
                m_blocks,
            )
        else:
            r_out_s = self._bmm_f32(saved["e_out_f32"], hinv_g_s.unsqueeze(-1), wrap).reshape(
                batch, horizon, nx
            )
            r_in_s = self._bmm_f32(saved["e_in_f32"], hinv_g_s.unsqueeze(-1), wrap).reshape(
                batch, horizon, nx
            )
            rhs_all = r_out_s.new_zeros((batch, m_blocks, nx))
            rhs_all[:, offset : offset + horizon] = unwrap(res_e).float() - r_out_s
            if horizon > 1:
                rhs_all[:, offset : offset + horizon - 1] = (
                    rhs_all[:, offset : offset + horizon - 1] - r_in_s[:, 1:]
                )
            if has_init and r_init is not None:
                rhs_all[:, 0] = unwrap(r_init).float() - r_in_s[:, 0]
            rhs_all[:, last_e] = rhs_all[:, last_e] - self._bmm_f32(
                saved["e_in_term_f32"], hinv_g_t.unsqueeze(-1), wrap
            ).squeeze(-1)
        bkind = saved["bcr_kind"]
        if bkind == "pbcr_f32":
            lam_f32 = saved["pbcr_runner"](
                saved["d_all_f32"], saved["l_all_f32"], saved["u_all_f32"], rhs_all.contiguous()
            )
        elif bkind == "tbt_factor_f32":
            lam_f32 = saved["tbt_rhs32"](saved["tbt_saved"], rhs_all.contiguous())
        else:
            lam_f32 = self._solve_with_factors_batched(saved["bcr_factors"], rhs_all, wrap)
        rec_p32 = saved.get("rec_p32")
        if rec_p32 is not None:
            dx_f, du_f, dx_t_f = rec_p32(
                hinv_g_s.view(batch, horizon, ny).contiguous(),
                saved["hinv_in_f32"].view(batch, horizon, ny, nx),
                saved["hinv_out_f32"].view(batch, horizon, ny, nx),
                hinv_g_t.contiguous(),
                saved["hinv_in_term_f32"],
                lam_f32.contiguous(),
                nu,
            )
            return dx_f, du_f, dx_t_f, lam_f32
        lam_in_s = lam_f32.new_zeros((batch, horizon, nx))
        if has_init:
            lam_in_s[:, 0] = lam_f32[:, 0]
        if horizon > 1:
            lam_in_s[:, 1:] = lam_f32[:, offset : offset + horizon - 1]
        lam_out_s = lam_f32[:, offset : offset + horizon]
        dy_s = (
            -hinv_g_s
            - self._bmm_f32(saved["hinv_in_f32"], lam_in_s.reshape(bt, nx, 1), wrap).squeeze(-1)
            - self._bmm_f32(saved["hinv_out_f32"], lam_out_s.reshape(bt, nx, 1), wrap).squeeze(-1)
        ).reshape(batch, horizon, ny)
        dx_t = -hinv_g_t - self._bmm_f32(
            saved["hinv_in_term_f32"], lam_f32[:, last_e].unsqueeze(-1), wrap
        ).squeeze(-1)
        return dy_s[:, :, :nx], dy_s[:, :, nx:ny], dx_t, lam_f32

    def _factor_and_solve_stacked_unified_f32(
        self,
        q_mat: Any,
        r_mat: Any,
        m_mat: Any,
        q_vec: Any,
        r_vec: Any,
        q_term: Any,
        g_term: Any,
        jsrc: Any,
        ju: Any,
        jdst: Any,
        res_e: Any,
        r_init: Any,
        *,
        primal_reg: float,
        dual_reg: float,
        wrap: Any,
    ) -> tuple[tuple[Any, Any, Any, Any], dict[str, Any]]:
        bk = self._backend
        unwrap = _BpOps.unwrap
        batch, horizon, nx = int(q_mat.shape[0]), int(q_mat.shape[1]), int(q_mat.shape[2])
        nu = int(r_mat.shape[2])
        bt = batch * horizon
        ny = nx + nu
        has_init = r_init is not None
        offset = 1 if has_init else 0
        m_blocks = offset + horizon
        last_e = offset + horizon - 1
        dev = q_mat.device
        eye_x_f32 = unwrap(bk.eye(nx, dtype="float32", device=dev)).unsqueeze(0)
        if primal_reg != 0.0:
            eye_u_f32 = unwrap(bk.eye(nu, dtype="float32", device=dev)).unsqueeze(0)
            q_b = (q_mat.float().reshape(bt, nx, nx) + primal_reg * eye_x_f32).contiguous()
            r_b = (r_mat.float().reshape(bt, nu, nu) + primal_reg * eye_u_f32).contiguous()
            qt_f32 = (q_term.float() + primal_reg * eye_x_f32).contiguous()
        else:
            q_b = q_mat.float().reshape(bt, nx, nx).contiguous()
            r_b = r_mat.float().reshape(bt, nu, nu).contiguous()
            qt_f32 = q_term.float().contiguous()
        m_b = m_mat.float().reshape(bt, nx, nu).contiguous()
        g_x_b = q_vec.float().reshape(bt, nx).contiguous()
        g_u_b = r_vec.float().reshape(bt, nu).contiguous()
        jsrc_b = jsrc.float().reshape(bt, nx, nx).contiguous()
        ju_b = ju.float().reshape(bt, nx, nu).contiguous()
        jdst_f32 = jdst.float()
        e_in_x = q_b.new_zeros((batch, horizon, nx, nx))
        if has_init:
            e_in_x[:, 0] = eye_x_f32.expand(batch, nx, nx)
        if horizon > 1:
            e_in_x[:, 1:] = jdst_f32[:, : horizon - 1]
        e_in_x_b = e_in_x.reshape(bt, nx, nx).contiguous()

        bkt_fac = BlockCyclicElimination._smem_bucket_factor_runner
        ldlt_fac32 = BlockCyclicElimination._smem_ldlt_factor_runner
        ldlt_rhs32 = BlockCyclicElimination._smem_ldlt_rhs_f32_runner
        fss_runner = BlockCyclicElimination._fused_schur_scatter_runner
        kkt_res_fn = BlockCyclicElimination._kkt_res_f64_runner
        pbcr_runner = BlockCyclicElimination._persistent_bcr_runner
        tbt_fac32 = BlockCyclicElimination._tbt_factor_f32_runner
        tbt_rhs32 = BlockCyclicElimination._tbt_rhs_f32_runner
        asm_rhs32 = BlockCyclicElimination._bce_assemble_rhs_f32_runner
        rec_p32 = BlockCyclicElimination._bce_recover_primal_f32_runner

        sol_f32, ld_h, inv_d_h = bkt_fac(
            q_b, r_b, m_b, g_x_b, g_u_b, e_in_x_b, jsrc_b, ju_b, bt, nx, nu
        )
        hinv_g_s = sol_f32[:, :, 0]
        hinv_in_f32 = sol_f32[:, :, 1 : 1 + nx].contiguous()
        hinv_out_f32 = sol_f32[:, :, 1 + nx : 1 + 2 * nx].contiguous()
        if hinv_in_f32.data_ptr() & 15:
            hinv_in_f32 = hinv_in_f32.clone()
        if hinv_out_f32.data_ptr() & 15:
            hinv_out_f32 = hinv_out_f32.clone()

        gt_f32 = g_term.float().contiguous()
        e_in_term_f32 = jdst_f32[:, horizon - 1].contiguous()
        rhs_t_f32 = unwrap(
            bk.cat((wrap(gt_f32.unsqueeze(-1)), wrap(e_in_term_f32.transpose(-1, -2))), dim=-1)
        ).contiguous()
        sol_t_f32, ld_qt, inv_d_qt = ldlt_fac32(qt_f32, rhs_t_f32)
        hinv_g_t = sol_t_f32[:, :, 0]
        hinv_in_term_f32 = sol_t_f32[:, :, 1 : 1 + nx].contiguous()
        if hinv_in_term_f32.data_ptr() & 15:
            hinv_in_term_f32 = hinv_in_term_f32.clone()

        d_out_all = q_b.new_zeros((batch, m_blocks, nx, nx))
        d_in_all = q_b.new_zeros((batch, m_blocks, nx, nx))
        l_all = q_b.new_zeros((batch, m_blocks, nx, nx))
        u_all = q_b.new_zeros((batch, m_blocks, nx, nx))
        r_out_all = q_b.new_zeros((batch, m_blocks, nx))
        r_in_all = q_b.new_zeros((batch, m_blocks, nx))
        node_t_key = ("node_t", horizon, str(dev))
        node_t_i32 = getattr(self, "_unified_node_t_cache", {}).get(node_t_key)
        if node_t_i32 is None:
            cache = getattr(self, "_unified_node_t_cache", None)
            if cache is None:
                cache = {}
                self._unified_node_t_cache = cache
            node_t_i32 = q_b.new_zeros((horizon,)).int()
            for t_i in range(horizon):
                node_t_i32[t_i] = t_i
            node_t_i32 = node_t_i32.contiguous()
            cache[node_t_key] = node_t_i32
        fss_runner(
            jsrc_b,
            ju_b,
            e_in_x_b,
            sol_f32,
            node_t_i32,
            d_out_all,
            r_out_all,
            l_all,
            d_in_all,
            r_in_all,
            u_all,
            batch,
            horizon,
            m_blocks,
            offset,
            int(has_init),
            nx,
            nu,
        )
        d_all = d_out_all + d_in_all
        if dual_reg != 0.0:
            d_all = d_all + (dual_reg * eye_x_f32).unsqueeze(1)
        rhs_all = r_out_all + r_in_all
        rhs_all[:, offset : offset + horizon] = (
            rhs_all[:, offset : offset + horizon] + res_e.float()
        )
        if has_init:
            rhs_all[:, 0] = rhs_all[:, 0] + r_init.float()
        d_all[:, last_e] = d_all[:, last_e] + self._bmm_f32(e_in_term_f32, hinv_in_term_f32, wrap)
        rhs_all[:, last_e] = rhs_all[:, last_e] - self._bmm_f32(
            e_in_term_f32, hinv_g_t.unsqueeze(-1), wrap
        ).squeeze(-1)

        d_all_c = d_all.contiguous()
        l_all_c = l_all.contiguous()
        u_all_c = u_all.contiguous()
        tbt_saved: Any = None
        bcr_factors: Any = None
        if pbcr_runner is not None and nx <= 8 and m_blocks <= 32 and m_blocks * nx * nx <= 2048:
            lam_f32 = pbcr_runner(d_all_c, l_all_c, u_all_c, rhs_all.contiguous())
            bcr_kind = "pbcr_f32"
        elif tbt_fac32 is not None and nx <= 128:
            lam_f32, tbt_saved = tbt_fac32(d_all_c, l_all_c, u_all_c, rhs_all.contiguous())
            bcr_kind = "tbt_factor_f32"
        else:
            lam_f32, bcr_factors = self._factor_solve_batched(
                d_all_c, l_all_c, u_all_c, rhs_all, wrap
            )
            bcr_kind = "f32_bcr"

        if rec_p32 is not None:
            dx_f, du_f, dx_t = rec_p32(
                hinv_g_s.view(batch, horizon, ny).contiguous(),
                hinv_in_f32.view(batch, horizon, ny, nx),
                hinv_out_f32.view(batch, horizon, ny, nx),
                hinv_g_t.contiguous(),
                hinv_in_term_f32,
                lam_f32.contiguous(),
                nu,
            )
            f64_dt = q_mat.dtype
            dx = dx_f.to(f64_dt).contiguous()
            du = du_f.to(f64_dt).contiguous()
            dx_term = dx_t.to(f64_dt).contiguous()
            lam_all = lam_f32.to(f64_dt).contiguous()
        else:
            lam_in_s = lam_f32.new_zeros((batch, horizon, nx))
            if has_init:
                lam_in_s[:, 0] = lam_f32[:, 0]
            if horizon > 1:
                lam_in_s[:, 1:] = lam_f32[:, offset : offset + horizon - 1]
            lam_out_s = lam_f32[:, offset : offset + horizon]
            dy_s = (
                -hinv_g_s
                - self._bmm_f32(hinv_in_f32, lam_in_s.reshape(bt, nx, 1), wrap).squeeze(-1)
                - self._bmm_f32(hinv_out_f32, lam_out_s.reshape(bt, nx, 1), wrap).squeeze(-1)
            ).reshape(batch, horizon, ny)
            dx_t = -hinv_g_t - self._bmm_f32(
                hinv_in_term_f32, lam_f32[:, last_e].unsqueeze(-1), wrap
            ).squeeze(-1)
            f64_dt = q_mat.dtype
            dx = dy_s[:, :, :nx].to(f64_dt).contiguous()
            du = dy_s[:, :, nx:ny].to(f64_dt).contiguous()
            dx_term = dx_t.to(f64_dt).contiguous()
            lam_all = lam_f32.to(f64_dt).contiguous()

        e_out_f32: Any = None
        e_in_f32: Any = None
        zero_ri_f32 = q_b.new_zeros((batch, nx))
        if asm_rhs32 is None:
            e_out_f32 = unwrap(bk.cat((wrap(jsrc_b), wrap(ju_b)), dim=-1)).contiguous()
            e_in_f32 = unwrap(
                bk.cat((wrap(e_in_x_b), wrap(q_b.new_zeros((bt, nx, nu)))), dim=-1)
            ).contiguous()
        saved: dict[str, Any] = {
            "kind": "bce_stacked_unified_f32",
            "bcr_kind": bcr_kind,
            "nx": nx,
            "nu": nu,
            "horizon": horizon,
            "batch": batch,
            "has_init": has_init,
            "has_term": False,
            "offset": offset,
            "m_blocks": m_blocks,
            "last_e": last_e,
            "ld_h": ld_h,
            "inv_d_h": inv_d_h,
            "ld_qt": ld_qt,
            "inv_d_qt": inv_d_qt,
            "hinv_in_f32": hinv_in_f32,
            "hinv_out_f32": hinv_out_f32,
            "hinv_in_term_f32": hinv_in_term_f32,
            "e_out_f32": e_out_f32,
            "e_in_f32": e_in_f32,
            "jsrc_f32": jsrc_b.view(batch, horizon, nx, nx),
            "ju_f32": ju_b.view(batch, horizon, nx, nu),
            "e_in_x_f32": e_in_x_b.view(batch, horizon, nx, nx),
            "e_in_term_f32": e_in_term_f32,
            "zero_ri_f32": zero_ri_f32,
            "asm_rhs32": asm_rhs32,
            "rec_p32": rec_p32,
            "d_all_f32": d_all_c,
            "l_all_f32": l_all_c,
            "u_all_f32": u_all_c,
            "tbt_saved": tbt_saved,
            "bcr_factors": bcr_factors,
            "ldlt_rhs32": ldlt_rhs32,
            "tbt_rhs32": tbt_rhs32,
            "pbcr_runner": pbcr_runner,
            "kkt_res_fn": kkt_res_fn,
            "q_mat": q_mat.contiguous(),
            "r_mat": r_mat.contiguous(),
            "m_mat": m_mat.contiguous(),
            "q_term": q_term.contiguous(),
            "jsrc": jsrc.contiguous(),
            "ju": ju.contiguous(),
            "jdst": jdst.contiguous(),
            "primal_reg": primal_reg,
            "dual_reg": dual_reg,
            "wrap": wrap,
        }
        if self._ir_iters > 0:
            r_init_arg = r_init.contiguous() if has_init else q_term.new_zeros((batch, nx))
            r_term_arg = q_term.new_zeros((batch, nx))
            for _ in range(self._ir_iters):
                rqx, rru, rqt, rdyn, rri, _ = kkt_res_fn(
                    saved["q_mat"],
                    saved["r_mat"],
                    saved["m_mat"],
                    q_vec.contiguous(),
                    r_vec.contiguous(),
                    saved["q_term"],
                    g_term.contiguous(),
                    saved["jsrc"],
                    saved["ju"],
                    saved["jdst"],
                    res_e.contiguous(),
                    r_init_arg,
                    r_term_arg,
                    primal_reg,
                    dual_reg,
                    int(has_init),
                    0,
                    dx,
                    du,
                    dx_term,
                    lam_all,
                )
                ddx, ddu, ddxt, dlam = self._solve_unified_rhs_f32(
                    saved, rqx, rru, rqt, rdyn, rri if has_init else None
                )
                dx = (dx + ddx.to(f64_dt)).contiguous()
                du = (du + ddu.to(f64_dt)).contiguous()
                dx_term = (dx_term + ddxt.to(f64_dt)).contiguous()
                lam_all = (lam_all + dlam.to(f64_dt)).contiguous()
        return (dx, du, dx_term, lam_all), saved

    def solve_stacked_with_factors(
        self,
        saved: dict[str, Any],
        q_vec: Any,
        r_vec: Any,
        g_term: Any,
        res_e: Any,
        *,
        r_init: Any = None,
        r_term: Any = None,
        stream: CuteStreamLike | None = None,
    ) -> tuple[Any, Any, Any, Any]:
        """Zero-``cat`` RHS-only BCE solve reusing saved FP64 stage inverses & TBT/BCR factors."""
        _ = stream
        if saved.get("kind") == "bce_stacked_unified_f64":
            bk = self._backend
            unwrap = _BpOps.unwrap
            wrap: Any = type(q_vec) if hasattr(q_vec, "unwrap") else (lambda t: t)
            nx = saved["nx"]
            nu = saved["nu"]
            ny = nx + nu
            horizon = saved["horizon"]
            batch = saved["batch"]
            bt = batch * horizon
            q_c = unwrap(q_vec).reshape(bt, nx)
            r_c = unwrap(r_vec).reshape(bt, nu)
            g_s = unwrap(bk.cat((wrap(q_c), wrap(r_c)), dim=-1)).contiguous()
            gt_c = unwrap(g_term).contiguous()
            re_c = unwrap(res_e).contiguous()
            ri_c = (
                unwrap(r_init).contiguous()
                if (saved["has_init"] and r_init is not None)
                else saved["zero_ri"]
            )
            ldlt_rhs64 = saved["ldlt_rhs64_fn"]
            hinv_g_s = (
                ldlt_rhs64(saved["ld_h_f64"], saved["inv_d_h_f64"], g_s)
                .view(batch, horizon, ny)
                .contiguous()
            )
            hinv_g_t = ldlt_rhs64(saved["ld_qt_f64"], saved["inv_d_qt_f64"], gt_c).contiguous()
            rhs_all = saved["asm_rhs64_fn"](
                saved["jsrc"],
                saved["ju"],
                saved["e_in_x"],
                saved["e_in_term"],
                hinv_g_s,
                hinv_g_t,
                re_c,
                ri_c,
                saved["m_blocks"],
            )
            lam_all = saved["tbt_rhs64_fn"](saved["tbt_f64_saved"], rhs_all.contiguous())
            dx, du, dx_term = saved["rec_p64_fn"](
                hinv_g_s,
                saved["hinv_in_s"],
                saved["hinv_out_s"],
                hinv_g_t,
                saved["hinv_in_term"],
                lam_all.contiguous(),
                nu,
            )
            return dx, du, dx_term, lam_all
        if saved.get("kind") == "bce_stacked_unified_f32":
            q_c = _BpOps.unwrap(q_vec).contiguous()
            r_c = _BpOps.unwrap(r_vec).contiguous()
            gt_c = _BpOps.unwrap(g_term).contiguous()
            re_c = _BpOps.unwrap(res_e).contiguous()
            ri_c = _BpOps.unwrap(r_init).contiguous() if r_init is not None else None
            f64_dt = q_c.dtype
            ddx0, ddu0, ddxt0, dlam0 = self._solve_unified_rhs_f32(
                saved, q_c, r_c, gt_c, re_c, ri_c
            )
            dx = ddx0.to(f64_dt).contiguous()
            du = ddu0.to(f64_dt).contiguous()
            dx_term = ddxt0.to(f64_dt).contiguous()
            lam_all = dlam0.to(f64_dt).contiguous()
            if self._ir_iters > 0:
                b_sz = saved["batch"]
                nx_u = saved["nx"]
                r_init_arg = ri_c if ri_c is not None else gt_c.new_zeros((b_sz, nx_u))
                r_term_arg = gt_c.new_zeros((b_sz, nx_u))
                kkt_res_fn = saved["kkt_res_fn"]
                for _ in range(self._ir_iters):
                    rqx, rru, rqt, rdyn, rri, _ = kkt_res_fn(
                        saved["q_mat"],
                        saved["r_mat"],
                        saved["m_mat"],
                        q_c,
                        r_c,
                        saved["q_term"],
                        gt_c,
                        saved["jsrc"],
                        saved["ju"],
                        saved["jdst"],
                        re_c,
                        r_init_arg,
                        r_term_arg,
                        saved["primal_reg"],
                        saved["dual_reg"],
                        int(saved["has_init"]),
                        0,
                        dx,
                        du,
                        dx_term,
                        lam_all,
                    )
                    ddx, ddu, ddxt, dlam = self._solve_unified_rhs_f32(
                        saved, rqx, rru, rqt, rdyn, rri if saved["has_init"] else None
                    )
                    dx = (dx + ddx.to(f64_dt)).contiguous()
                    du = (du + ddu.to(f64_dt)).contiguous()
                    dx_term = (dx_term + ddxt.to(f64_dt)).contiguous()
                    lam_all = (lam_all + dlam.to(f64_dt)).contiguous()
            return dx, du, dx_term, lam_all
        bk = self._backend
        unwrap = _BpOps.unwrap
        wrap = saved["wrap"]
        nx = saved["nx"]
        nu = saved["nu"]
        ny = nx + nu
        horizon = saved["horizon"]
        batch = saved["batch"]
        bt = batch * horizon
        has_init = saved["has_init"]
        has_term = saved["has_term"]
        offset = saved["offset"]
        m_blocks = saved["m_blocks"]
        last_e = saved["last_e"]

        res_e_t = unwrap(res_e)
        g_s = unwrap(
            bk.cat(
                (wrap(unwrap(q_vec).reshape(bt, nx)), wrap(unwrap(r_vec).reshape(bt, nu))), dim=-1
            )
        )
        gt_v = unwrap(g_term)
        if saved.get("ld_h_f64") is not None and saved.get("ldlt_rhs64_fn") is not None:
            ldlt_rhs64 = saved["ldlt_rhs64_fn"]
            hinv_g_s = ldlt_rhs64(saved["ld_h_f64"], saved["inv_d_h_f64"], g_s.contiguous())
            hinv_g_term = ldlt_rhs64(saved["ld_qt_f64"], saved["inv_d_qt_f64"], gt_v.contiguous())
        else:
            hinv_g_s = unwrap(bk.bmm(wrap(saved["h_s_inv"]), wrap(g_s.unsqueeze(-1)))).squeeze(-1)
            hinv_g_term = unwrap(
                bk.bmm(wrap(saved["q_term_inv"]), wrap(gt_v.unsqueeze(-1)))
            ).squeeze(-1)
        r_out_s = (
            unwrap(bk.bmm(wrap(saved["e_out_s"]), wrap(hinv_g_s.unsqueeze(-1))))
            .squeeze(-1)
            .reshape(batch, horizon, nx)
        )
        r_in_s = (
            unwrap(bk.bmm(wrap(saved["e_in_s"]), wrap(hinv_g_s.unsqueeze(-1))))
            .squeeze(-1)
            .reshape(batch, horizon, nx)
        )

        rhs_all = res_e_t.new_zeros((batch, m_blocks, nx))
        rhs_all[:, offset : offset + horizon] = res_e_t - r_out_s
        if horizon > 1:
            rhs_all[:, offset : offset + horizon - 1] = (
                rhs_all[:, offset : offset + horizon - 1] - r_in_s[:, 1:]
            )
        if has_init:
            rhs_all[:, 0] = unwrap(r_init) - r_in_s[:, 0]
        rhs_all[:, last_e] = rhs_all[:, last_e] - unwrap(
            bk.bmm(wrap(saved["e_in_term"]), wrap(hinv_g_term.unsqueeze(-1)))
        ).squeeze(-1)
        if has_term:
            rhs_all[:, offset + horizon] = unwrap(r_term) - hinv_g_term

        if saved["bcr_kind"] == "tbt_f64":
            lam_all = saved["tbt_rhs64_fn"](saved["tbt_f64_saved"], rhs_all.contiguous())
        elif saved["bcr_kind"] == "pbcr_f32_ir":
            pbcr_runner = BlockCyclicElimination._persistent_bcr_runner
            assert pbcr_runner is not None
            lam_all = pbcr_runner(
                saved["d_all_f32"],
                saved["l_all_f32"],
                saved["u_all_f32"],
                rhs_all.float().contiguous(),
            ).to(rhs_all.dtype)
            for _ in range(self._ir_iters):
                res_ir = rhs_all - self._tridiag_matvec(
                    saved["d_all"], saved["l_all"], saved["u_all"], lam_all, wrap
                )
                dx32 = pbcr_runner(
                    saved["d_all_f32"],
                    saved["l_all_f32"],
                    saved["u_all_f32"],
                    res_ir.float().contiguous(),
                )
                lam_all = lam_all + dx32.to(rhs_all.dtype)
        elif saved["bcr_kind"] == "tbt_f32_ir":
            bt_runner = BlockCyclicElimination._block_thomas_runner
            assert bt_runner is not None
            lam_all = bt_runner(
                saved["d_all_f32"],
                saved["l_all_f32"],
                saved["u_all_f32"],
                rhs_all.float().contiguous(),
                batch,
                m_blocks,
                nx,
            ).to(rhs_all.dtype)
            for _ in range(self._ir_iters):
                res_ir = rhs_all - self._tridiag_matvec(
                    saved["d_all"], saved["l_all"], saved["u_all"], lam_all, wrap
                )
                dx32 = bt_runner(
                    saved["d_all_f32"],
                    saved["l_all_f32"],
                    saved["u_all_f32"],
                    res_ir.float().contiguous(),
                    batch,
                    m_blocks,
                    nx,
                )
                lam_all = lam_all + dx32.to(rhs_all.dtype)
        elif saved["bcr_kind"] == "f32_ir":
            bcr_factors = saved["bcr_factors"]
            lam_all = self._solve_with_factors_batched(bcr_factors, rhs_all.float(), wrap).to(
                rhs_all.dtype
            )
            for _ in range(self._ir_iters):
                res_ir = rhs_all - self._tridiag_matvec(
                    saved["d_all"], saved["l_all"], saved["u_all"], lam_all, wrap
                )
                dx32 = self._solve_with_factors_batched(bcr_factors, res_ir.float(), wrap)
                lam_all = lam_all + dx32.to(rhs_all.dtype)
        else:
            lam_all = self._solve_with_factors_batched(saved["bcr_factors"], rhs_all, wrap)

        lam_in_s = hinv_g_s.new_zeros((batch, horizon, nx))
        if has_init:
            lam_in_s[:, 0] = lam_all[:, 0]
        if horizon > 1:
            lam_in_s[:, 1:] = lam_all[:, offset : offset + horizon - 1]
        lam_out_s = lam_all[:, offset : offset + horizon]
        dy_s = (
            -hinv_g_s
            - unwrap(bk.bmm(wrap(saved["hinv_in_s"]), wrap(lam_in_s.reshape(bt, nx, 1)))).squeeze(
                -1
            )
            - unwrap(bk.bmm(wrap(saved["hinv_out_s"]), wrap(lam_out_s.reshape(bt, nx, 1)))).squeeze(
                -1
            )
        ).reshape(batch, horizon, ny)
        dx_term = -hinv_g_term - unwrap(
            bk.bmm(wrap(saved["hinv_in_term"]), wrap(lam_all[:, last_e].unsqueeze(-1)))
        ).squeeze(-1)
        if has_term:
            hinv_out_term = saved["hinv_out_term"]
            assert hinv_out_term is not None
            dx_term = dx_term - unwrap(
                bk.bmm(wrap(hinv_out_term), wrap(lam_all[:, offset + horizon].unsqueeze(-1)))
            ).squeeze(-1)
        return dy_s[:, :, :nx], dy_s[:, :, nx:ny], dx_term, lam_all

    def _is_same_state_dim(self, nodes: list[NodeBlock]) -> tuple[bool, int]:
        nx = int(_BpOps.unwrap(nodes[0].Q).shape[1])
        for nd in nodes[1:]:
            if int(_BpOps.unwrap(nd.Q).shape[1]) != nx:
                return False, 0
        return True, nx

    def _solve_blocks_bucketed(
        self,
        nodes: list[NodeBlock],
        edges: list[EdgeBlock],
        *,
        nx: int,
        primal_reg: float,
        dual_reg: float,
    ) -> tuple[list[tuple[Any, Any]], list[Any], Any, Any]:
        """Heterogeneous-``nu`` parallel BCE: bucketed condensation + unified ``reduce_batched``.

        Groups stage nodes by exact ``nu`` (zero fake padding to ``max_nu``), solves each bucket's
        primal Hessian in one fused ``SymmetricLdltSolver.solve`` call, assembles a single uniform
        ``(B, M, nx, nx)`` SPD block-tridiagonal system across ALL edges, solves it in ``O(log T)``
        parallel levels via ``reduce_batched``, and recovers ``(dx_t, du_t)`` per bucket.
        """
        bk = self._backend
        unwrap = _BpOps.unwrap
        horizon = len(edges)
        q0 = unwrap(nodes[0].Q)
        batch = int(q0.shape[0])
        dev = q0.device
        wrap: Any = type(nodes[0].Q) if hasattr(nodes[0].Q, "unwrap") else (lambda t: t)
        eye_x = unwrap(bk.eye(nx, dtype="float64", device=dev)).unsqueeze(0)
        eye_x_b = eye_x.expand(batch, nx, nx)
        has_init = nodes[0].has_init_anchor
        has_term = nodes[horizon].has_term_anchor
        offset = 1 if has_init else 0
        m_blocks = offset + horizon + (1 if has_term else 0)

        # Group stage node indices by exact control dim `nu` (no padding!)
        buckets: dict[int, list[int]] = {}
        for t in range(horizon):
            nu_t = int(unwrap(nodes[t].R).shape[1])
            buckets.setdefault(nu_t, []).append(t)

        orig_dt = q0.dtype
        f32_dt = q0.float().dtype
        bt_runner = BlockCyclicElimination._block_thomas_runner
        use_f32_mid = (
            self._precision_mode in ("fp32", "mixed_fp32_ir")
            and bt_runner is not None
            and nx <= BlockCyclicElimination._smem_narrow_max_n
            and batch >= BlockCyclicElimination._twisted_bt_min_batch
        )
        mid_dt = f32_dt if use_f32_mid else orig_dt

        d_all = q0.new_zeros((batch, m_blocks, nx, nx), dtype=mid_dt)
        l_all = q0.new_zeros((batch, m_blocks, nx, nx), dtype=mid_dt)
        u_all = q0.new_zeros((batch, m_blocks, nx, nx), dtype=mid_dt)
        rhs_all = q0.new_zeros((batch, m_blocks, nx), dtype=mid_dt)
        if dual_reg != 0.0:
            d_all = d_all + (dual_reg * eye_x.to(mid_dt)).unsqueeze(1)

        res_e = unwrap(bk.cat(tuple(wrap(unwrap(e.res).unsqueeze(1)) for e in edges), dim=1))
        rhs_all[:, offset : offset + horizon] = res_e.to(mid_dt) if use_f32_mid else res_e
        if has_init:
            r0 = unwrap(nodes[0].r_init)
            rhs_all[:, 0] = r0.to(mid_dt) if use_f32_mid else r0

        fused_cs = BlockCyclicElimination._fused_condense_schur
        fused_rec = BlockCyclicElimination._fused_recovery
        use_fused_any = fused_cs is not None and self._precision_mode in ("fp32", "mixed_fp32_ir")
        d_out_all_f32: Any = None
        d_in_all_f32: Any = None
        l_all_f32: Any = None
        u_all_f32: Any = None
        r_out_all_f32: Any = None
        r_in_all_f32: Any = None
        fused_scattered_any = False

        # Cache per-bucket factorized inverses + index tensors for parallel primal recovery
        bucket_cache: list[tuple[int, list[int], Any, Any, Any, tuple[Any, ...], Any]] = []
        for nu_k, idxs in sorted(buckets.items()):
            cnt = len(idxs)
            b_cnt = batch * cnt
            q_b = (
                unwrap(
                    bk.cat(tuple(wrap(unwrap(nodes[t].Q).unsqueeze(1)) for t in idxs), dim=1)
                ).reshape(b_cnt, nx, nx)
                + primal_reg * eye_x
            )
            g_x_b = unwrap(
                bk.cat(tuple(wrap(unwrap(nodes[t].q).unsqueeze(1)) for t in idxs), dim=1)
            ).reshape(b_cnt, nx)
            jsrc_b = unwrap(
                bk.cat(tuple(wrap(unwrap(edges[t].J_src).unsqueeze(1)) for t in idxs), dim=1)
            ).reshape(b_cnt, nx, nx)

            e_in_x_list: list[Any] = []
            for t in idxs:
                if t == 0:
                    e_in_x_list.append(
                        wrap((eye_x_b if has_init else q0.new_zeros((batch, nx, nx))).unsqueeze(1))
                    )
                else:
                    e_in_x_list.append(wrap(unwrap(edges[t - 1].J_dst).unsqueeze(1)))
            e_in_x_b = unwrap(bk.cat(tuple(e_in_x_list), dim=1)).reshape(b_cnt, nx, nx)

            if use_f32_mid:
                q_b = q_b.float()
                g_x_b = g_x_b.float()
                jsrc_b = jsrc_b.float()
                e_in_x_b = e_in_x_b.float()

            fused_bundle: Any = None
            if nu_k > 0:
                eye_u = unwrap(bk.eye(nu_k, dtype="float64", device=dev)).unsqueeze(0)
                r_b = (
                    unwrap(
                        bk.cat(tuple(wrap(unwrap(nodes[t].R).unsqueeze(1)) for t in idxs), dim=1)
                    ).reshape(b_cnt, nu_k, nu_k)
                    + primal_reg * eye_u
                )
                m_b = unwrap(
                    bk.cat(tuple(wrap(unwrap(nodes[t].M).unsqueeze(1)) for t in idxs), dim=1)
                ).reshape(b_cnt, nx, nu_k)
                g_u_b = unwrap(
                    bk.cat(tuple(wrap(unwrap(nodes[t].r).unsqueeze(1)) for t in idxs), dim=1)
                ).reshape(b_cnt, nu_k)
                ju_b = unwrap(
                    bk.cat(tuple(wrap(unwrap(edges[t].J_u).unsqueeze(1)) for t in idxs), dim=1)
                ).reshape(b_cnt, nx, nu_k)
                if use_f32_mid:
                    r_b = r_b.float()
                    m_b = m_b.float()
                    g_u_b = g_u_b.float()
                    ju_b = ju_b.float()

                if fused_cs is not None and use_fused_any and (nx + nu_k) <= 64:
                    if not fused_scattered_any:
                        d_out_all_f32 = q0.new_zeros((batch, m_blocks, nx, nx), dtype=f32_dt)
                        d_in_all_f32 = q0.new_zeros((batch, m_blocks, nx, nx), dtype=f32_dt)
                        l_all_f32 = q0.new_zeros((batch, m_blocks, nx, nx), dtype=f32_dt)
                        u_all_f32 = q0.new_zeros((batch, m_blocks, nx, nx), dtype=f32_dt)
                        r_out_all_f32 = q0.new_zeros((batch, m_blocks, nx), dtype=f32_dt)
                        r_in_all_f32 = q0.new_zeros((batch, m_blocks, nx), dtype=f32_dt)
                        fused_scattered_any = True
                    node_t_i32 = self._get_bucket_node_t(q0, idxs)
                    hg32, hi32, ho32 = fused_cs(
                        q_b.float().contiguous(),
                        r_b.float().contiguous(),
                        m_b.float().contiguous(),
                        g_x_b.float().contiguous(),
                        g_u_b.float().contiguous(),
                        jsrc_b.float().contiguous(),
                        ju_b.float().contiguous(),
                        e_in_x_b.float().contiguous(),
                        node_t_i32,
                        d_out_all_f32,
                        r_out_all_f32,
                        l_all_f32,
                        d_in_all_f32,
                        r_in_all_f32,
                        u_all_f32,
                        b_cnt,
                        cnt,
                        m_blocks,
                        offset,
                        nx,
                        nu_k,
                    )
                    fused_bundle = (hg32, hi32, ho32, node_t_i32)
                    idx_tuple = self._get_bucket_indices(q0, idxs, offset=offset, has_init=has_init)
                    bucket_cache.append((nu_k, idxs, None, None, None, idx_tuple, fused_bundle))
                    continue
                smem_bucket = BlockCyclicElimination._smem_bucket_ldlt_runner
                fused_ss = BlockCyclicElimination._fused_schur_scatter_runner
                if (
                    use_f32_mid
                    and smem_bucket is not None
                    and (nx + nu_k) <= BlockCyclicElimination._smem_wide_max_n
                ):
                    sol_f32 = smem_bucket(
                        q_b.contiguous(),
                        r_b.contiguous(),
                        m_b.contiguous(),
                        g_x_b.contiguous(),
                        g_u_b.contiguous(),
                        e_in_x_b.contiguous(),
                        jsrc_b.contiguous(),
                        ju_b.contiguous(),
                        b_cnt,
                        nx,
                        nu_k,
                    )
                    hinv_g_b = sol_f32[:, :, 0]
                    hinv_in_b = sol_f32[:, :, 1 : 1 + nx]
                    hinv_out_b = sol_f32[:, :, 1 + nx : 1 + 2 * nx]
                    idx_tuple = self._get_bucket_indices(q0, idxs, offset=offset, has_init=has_init)
                    if fused_ss is not None:
                        if not fused_scattered_any:
                            d_out_all_f32 = q0.new_zeros((batch, m_blocks, nx, nx), dtype=mid_dt)
                            d_in_all_f32 = q0.new_zeros((batch, m_blocks, nx, nx), dtype=mid_dt)
                            l_all_f32 = l_all
                            u_all_f32 = u_all
                            r_out_all_f32 = q0.new_zeros((batch, m_blocks, nx), dtype=mid_dt)
                            r_in_all_f32 = q0.new_zeros((batch, m_blocks, nx), dtype=mid_dt)
                            fused_scattered_any = True
                        node_t_i32 = self._get_bucket_node_t(q0, idxs)
                        fused_ss(
                            jsrc_b.contiguous(),
                            ju_b.contiguous(),
                            e_in_x_b.contiguous(),
                            sol_f32,
                            node_t_i32,
                            d_out_all_f32,
                            r_out_all_f32,
                            l_all_f32,
                            d_in_all_f32,
                            r_in_all_f32,
                            u_all_f32,
                            batch,
                            cnt,
                            m_blocks,
                            offset,
                            int(has_init),
                            nx,
                            nu_k,
                        )
                        bucket_cache.append(
                            (nu_k, idxs, hinv_g_b, hinv_in_b, hinv_out_b, idx_tuple, None)
                        )
                        continue
                    e_out_b = unwrap(bk.cat((wrap(jsrc_b), wrap(ju_b)), dim=-1))
                    out_prod = self._bmm_f32(e_out_b, sol_f32, wrap)
                    # E_in = [E_in_x, 0]: skip zero columns completely (kills e_in_b alloc + cat!)
                    in_prod = self._bmm_f32(e_in_x_b, sol_f32[:, :nx, :], wrap)
                else:
                    top_b = unwrap(bk.cat((wrap(q_b), wrap(m_b)), dim=-1))
                    bot_b = unwrap(bk.cat((wrap(m_b.transpose(-1, -2)), wrap(r_b)), dim=-1))
                    h_b = unwrap(bk.cat((wrap(top_b), wrap(bot_b)), dim=-2))
                    g_b = unwrap(bk.cat((wrap(g_x_b), wrap(g_u_b)), dim=-1))
                    e_out_b = unwrap(bk.cat((wrap(jsrc_b), wrap(ju_b)), dim=-1))
                    e_in_b = unwrap(
                        bk.cat(
                            (wrap(e_in_x_b), wrap(q0.new_zeros((b_cnt, nx, nu_k), dtype=mid_dt))),
                            dim=-1,
                        )
                    )
                    rhs_b = unwrap(
                        bk.cat(
                            (
                                wrap(g_b.unsqueeze(-1)),
                                wrap(e_in_b.transpose(-1, -2)),
                                wrap(e_out_b.transpose(-1, -2)),
                            ),
                            dim=-1,
                        )
                    )
                    if (
                        use_f32_mid
                        and BlockCyclicElimination._smem_ldlt_multi_rhs_runner is not None
                        and int(h_b.shape[1]) <= BlockCyclicElimination._smem_wide_max_n
                    ):
                        sol_f32 = BlockCyclicElimination._smem_ldlt_multi_rhs_runner(
                            h_b.contiguous(), rhs_b.contiguous()
                        )
                        out_prod = self._bmm_f32(e_out_b, sol_f32, wrap)
                        in_prod = self._bmm_f32(e_in_x_b, sol_f32[:, :nx, :], wrap)
                        hinv_g_b = sol_f32[:, :, 0]
                        hinv_in_b = sol_f32[:, :, 1 : 1 + nx]
                        hinv_out_b = sol_f32[:, :, 1 + nx : 1 + 2 * nx]
                    else:
                        sol_b = self._solve_ldlt_with_precision(
                            h_b,
                            rhs_b,
                            wrap,
                            skip_ir=(
                                self._precision_mode == "mixed_fp32_ir" and int(h_b.shape[1]) > 64
                            ),
                        )
                        hinv_g_b = sol_b[:, :, 0]
                        hinv_in_b = sol_b[:, :, 1 : 1 + nx]
                        hinv_out_b = sol_b[:, :, 1 + nx : 1 + 2 * nx]
                        if self._precision_mode in ("fp32", "mixed_fp32_ir"):
                            # 2 fused FP32 bmms (only IR stays FP64; 3x less HBM + 64x FP32 rate!)
                            sol_f32 = sol_b.float()
                            out_prod = self._bmm_f32(e_out_b.float(), sol_f32, wrap).to(mid_dt)
                            in_prod = self._bmm_f32(e_in_b.float(), sol_f32, wrap).to(mid_dt)
                        else:
                            out_prod = unwrap(bk.bmm(wrap(e_out_b), wrap(sol_b)))
                            in_prod = unwrap(bk.bmm(wrap(e_in_b), wrap(sol_b)))
                r_out_b = out_prod[:, :, 0].reshape(batch, cnt, nx)
                l_src_b = out_prod[:, :, 1 : 1 + nx].reshape(batch, cnt, nx, nx)
                d_out_b = out_prod[:, :, 1 + nx : 1 + 2 * nx].reshape(batch, cnt, nx, nx)
                r_in_b = in_prod[:, :, 0].reshape(batch, cnt, nx)
                d_in_b = in_prod[:, :, 1 : 1 + nx].reshape(batch, cnt, nx, nx)
                u_dst_b = in_prod[:, :, 1 + nx : 1 + 2 * nx].reshape(batch, cnt, nx, nx)
            else:
                h_b = q_b
                g_b = g_x_b
                e_out_b = jsrc_b
                e_in_b = e_in_x_b
                rhs_b = unwrap(
                    bk.cat(
                        (
                            wrap(g_b.unsqueeze(-1)),
                            wrap(e_in_b.transpose(-1, -2)),
                            wrap(e_out_b.transpose(-1, -2)),
                        ),
                        dim=-1,
                    )
                )
                if (
                    use_f32_mid
                    and BlockCyclicElimination._smem_ldlt_multi_rhs_runner is not None
                    and int(h_b.shape[1]) <= BlockCyclicElimination._smem_wide_max_n
                ):
                    sol_f32 = BlockCyclicElimination._smem_ldlt_multi_rhs_runner(
                        h_b.contiguous(), rhs_b.contiguous()
                    )
                    out_prod = self._bmm_f32(e_out_b, sol_f32, wrap)
                    in_prod = self._bmm_f32(e_in_b, sol_f32, wrap)
                    hinv_g_b = sol_f32[:, :, 0]
                    hinv_in_b = sol_f32[:, :, 1 : 1 + nx]
                    hinv_out_b = sol_f32[:, :, 1 + nx : 1 + 2 * nx]
                else:
                    sol_b = self._solve_ldlt_with_precision(
                        h_b,
                        rhs_b,
                        wrap,
                        skip_ir=(
                            self._precision_mode == "mixed_fp32_ir" and int(h_b.shape[1]) > 64
                        ),
                    )
                    hinv_g_b = sol_b[:, :, 0]
                    hinv_in_b = sol_b[:, :, 1 : 1 + nx]
                    hinv_out_b = sol_b[:, :, 1 + nx : 1 + 2 * nx]
                    if self._precision_mode in ("fp32", "mixed_fp32_ir"):
                        sol_f32 = sol_b.float()
                        out_prod = self._bmm_f32(e_out_b.float(), sol_f32, wrap).to(mid_dt)
                        in_prod = self._bmm_f32(e_in_b.float(), sol_f32, wrap).to(mid_dt)
                    else:
                        out_prod = unwrap(bk.bmm(wrap(e_out_b), wrap(sol_b)))
                        in_prod = unwrap(bk.bmm(wrap(e_in_b), wrap(sol_b)))
                r_out_b = out_prod[:, :, 0].reshape(batch, cnt, nx)
                l_src_b = out_prod[:, :, 1 : 1 + nx].reshape(batch, cnt, nx, nx)
                d_out_b = out_prod[:, :, 1 + nx : 1 + 2 * nx].reshape(batch, cnt, nx, nx)
                r_in_b = in_prod[:, :, 0].reshape(batch, cnt, nx)
                d_in_b = in_prod[:, :, 1 : 1 + nx].reshape(batch, cnt, nx, nx)
                u_dst_b = in_prod[:, :, 1 + nx : 1 + 2 * nx].reshape(batch, cnt, nx, nx)

            idx_tuple = self._get_bucket_indices(q0, idxs, offset=offset, has_init=has_init)
            out_t, l_dst_t, l_sel_t, in_dst_t, in_sel_t, _, _ = idx_tuple
            d_all.index_add_(1, out_t, d_out_b)
            rhs_all.index_add_(1, out_t, -r_out_b)
            if l_dst_t is not None and l_sel_t is not None:
                l_all.index_copy_(1, l_dst_t, l_src_b.index_select(1, l_sel_t))
            if in_dst_t is not None and in_sel_t is not None:
                d_all.index_add_(1, in_dst_t, d_in_b.index_select(1, in_sel_t))
                rhs_all.index_add_(1, in_dst_t, -r_in_b.index_select(1, in_sel_t))
                u_all.index_copy_(1, in_dst_t, u_dst_b.index_select(1, in_sel_t))

            bucket_cache.append((nu_k, idxs, hinv_g_b, hinv_in_b, hinv_out_b, idx_tuple, None))

        if fused_scattered_any:
            d_all = d_all + (d_out_all_f32 + d_in_all_f32).to(mid_dt)
            rhs_all = rhs_all + (r_out_all_f32 + r_in_all_f32).to(mid_dt)
            if l_all_f32 is not l_all:
                l_all = l_all + l_all_f32.to(mid_dt)
                u_all = u_all + u_all_f32.to(mid_dt)

        # Terminal node (single (B, nx, nx) fused LDL^T solve)
        q_term = unwrap(nodes[horizon].Q) + primal_reg * eye_x
        g_term = unwrap(nodes[horizon].q)
        e_in_term = unwrap(edges[horizon - 1].J_dst)
        rhs_t_parts: list[Any] = [wrap(g_term.unsqueeze(-1)), wrap(e_in_term.transpose(-1, -2))]
        if has_term:
            rhs_t_parts.append(wrap(eye_x_b.transpose(-1, -2)))
        sol_term = self._solve_ldlt_with_precision(
            q_term,
            unwrap(bk.cat(tuple(rhs_t_parts), dim=-1)),
            wrap,
            skip_ir=(self._precision_mode == "mixed_fp32_ir" and int(q_term.shape[1]) > 64),
        )
        hinv_g_term = sol_term[:, :, 0]
        hinv_in_term = sol_term[:, :, 1 : 1 + nx]
        hinv_out_term = sol_term[:, :, 1 + nx : 1 + 2 * nx] if has_term else None
        last_e = offset + horizon - 1
        d_term_u = unwrap(bk.bmm(wrap(e_in_term), wrap(hinv_in_term)))
        r_term_u = unwrap(bk.bmm(wrap(e_in_term), wrap(hinv_g_term.unsqueeze(-1)))).squeeze(-1)
        d_all[:, last_e] = d_all[:, last_e] + (d_term_u.to(mid_dt) if use_f32_mid else d_term_u)
        rhs_all[:, last_e] = rhs_all[:, last_e] - (r_term_u.to(mid_dt) if use_f32_mid else r_term_u)
        if has_term:
            assert hinv_out_term is not None
            t_idx = offset + horizon
            d_t2 = unwrap(bk.bmm(wrap(eye_x_b), wrap(hinv_out_term)))
            r_t2 = unwrap(nodes[horizon].r_term) - unwrap(
                bk.bmm(wrap(eye_x_b), wrap(hinv_g_term.unsqueeze(-1)))
            ).squeeze(-1)
            u_t2 = unwrap(bk.bmm(wrap(e_in_term), wrap(hinv_out_term)))
            d_all[:, t_idx] = d_all[:, t_idx] + (d_t2.to(mid_dt) if use_f32_mid else d_t2)
            rhs_all[:, t_idx] = r_t2.to(mid_dt) if use_f32_mid else r_t2
            u_all[:, last_e] = u_t2.to(mid_dt) if use_f32_mid else u_t2
            l_all[:, t_idx] = hinv_in_term.to(mid_dt) if use_f32_mid else hinv_in_term

        # ONE single-launch SMEM Block-Thomas solve (when registered, n<=128, large batch)
        # At B<=32, O(log T) BCE parallelizes over T; at B>=64, Block-Thomas saturates
        # SMs with 1 CUDA Graph node and zero fill-in FLOPs.
        if (
            bt_runner is not None
            and nx <= BlockCyclicElimination._smem_narrow_max_n
            and batch >= BlockCyclicElimination._twisted_bt_min_batch
        ):
            self._last_plan = self._build_bcr_plan(m_blocks)
            lam_f32 = bt_runner(
                d_all if use_f32_mid else d_all.float().contiguous(),
                l_all if use_f32_mid else l_all.float().contiguous(),
                u_all if use_f32_mid else u_all.float().contiguous(),
                rhs_all if use_f32_mid else rhs_all.float().contiguous(),
                batch,
                m_blocks,
                nx,
            )
            lam_all = lam_f32 if use_f32_mid else lam_f32.to(orig_dt)
        else:
            self._last_plan = self._build_bcr_plan(m_blocks)
            lam_all = self.reduce_batched(d_all, l_all, u_all, rhs_all, wrap)

        # Parallel primal recovery per exact `nu` bucket (fused kernel or vectorized gather!)
        lam_all_f32: Any = (
            lam_all.float().contiguous()
            if (fused_rec is not None and fused_scattered_any)
            else None
        )
        node_steps: list[tuple[Any, Any]] = [(None, None)] * (horizon + 1)
        for nu_k, idxs, hinv_g_b, hinv_in_b, hinv_out_b, idx_tuple, fused_bundle in bucket_cache:
            cnt = len(idxs)
            b_cnt = batch * cnt
            ny_k = nx + nu_k
            if fused_bundle is not None:
                hg32, hi32, ho32, node_t_i32 = fused_bundle
                if fused_rec is not None and lam_all_f32 is not None:
                    dy32 = fused_rec(
                        hg32,
                        hi32,
                        ho32,
                        lam_all_f32,
                        node_t_i32,
                        b_cnt,
                        cnt,
                        m_blocks,
                        offset,
                        nx,
                        ny_k,
                    )
                    dy_b = dy32.to(orig_dt).reshape(batch, cnt, ny_k)
                    for pos, t in enumerate(idxs):
                        node_steps[t] = (dy_b[:, pos, :nx], dy_b[:, pos, nx:ny_k])
                    continue
                hinv_g_b = hg32.to(orig_dt)
                hinv_in_b = hi32.to(orig_dt)
                hinv_out_b = ho32.to(orig_dt)
            out_t, _, _, _, _, in_gather_t, has_zero_no_init = idx_tuple
            flat_gather = BlockCyclicElimination._flat_bucket_gather_f32 if use_f32_mid else None
            if flat_gather is not None:
                node_t_i32 = self._get_bucket_node_t(q0, idxs)
                lam_in_b, lam_out_b = flat_gather(
                    lam_all, node_t_i32, batch, cnt, m_blocks, offset, int(has_init), nx
                )
                lam_in_b = lam_in_b.reshape(b_cnt, nx, 1)
                lam_out_b = lam_out_b.reshape(b_cnt, nx, 1)
            else:
                lam_in_sel = lam_all.index_select(1, in_gather_t)
                if has_zero_no_init:
                    zero_pos = idxs.index(0)
                    lam_in_sel = lam_in_sel.clone()
                    lam_in_sel[:, zero_pos] = 0.0
                lam_in_b = lam_in_sel.reshape(b_cnt, nx, 1)
                lam_out_b = lam_all.index_select(1, out_t).reshape(b_cnt, nx, 1)
            if use_f32_mid:
                dy_b = (
                    (
                        -hinv_g_b
                        - self._bmm_f32(hinv_in_b, lam_in_b, wrap).squeeze(-1)
                        - self._bmm_f32(hinv_out_b, lam_out_b, wrap).squeeze(-1)
                    )
                    .to(orig_dt)
                    .reshape(batch, cnt, ny_k)
                )
            else:
                dy_b = (
                    -hinv_g_b
                    - unwrap(bk.bmm(wrap(hinv_in_b), wrap(lam_in_b))).squeeze(-1)
                    - unwrap(bk.bmm(wrap(hinv_out_b), wrap(lam_out_b))).squeeze(-1)
                ).reshape(batch, cnt, ny_k)
            for pos, t in enumerate(idxs):
                node_steps[t] = (dy_b[:, pos, :nx], dy_b[:, pos, nx:ny_k])

        lam_last = lam_all[:, last_e].to(orig_dt) if use_f32_mid else lam_all[:, last_e]
        dy_term = -hinv_g_term - unwrap(
            bk.bmm(wrap(hinv_in_term), wrap(lam_last.unsqueeze(-1)))
        ).squeeze(-1)
        if has_term:
            assert hinv_out_term is not None
            lam_t = (
                lam_all[:, offset + horizon].to(orig_dt)
                if use_f32_mid
                else lam_all[:, offset + horizon]
            )
            dy_term = dy_term - unwrap(
                bk.bmm(wrap(hinv_out_term), wrap(lam_t.unsqueeze(-1)))
            ).squeeze(-1)
        node_steps[horizon] = (dy_term, None)
        lam_out_all = lam_all.to(orig_dt) if use_f32_mid else lam_all
        dlam_init = lam_out_all[:, 0] if has_init else None
        edge_dlams = [lam_out_all[:, offset + t] for t in range(horizon)]
        dlam_term = lam_out_all[:, offset + horizon] if has_term else None
        return node_steps, edge_dlams, dlam_init, dlam_term

    def solve_stacked(
        self,
        chain: StackedChainInput,
        *,
        primal_reg: float = 0.0,
        dual_reg: float = 0.0,
        stream: CuteStreamLike | None = None,
    ) -> tuple[list[tuple[int, Any, Any, Any]], Any, Any, Any]:
        """Zero-``bk.cat`` contiguous FP32 chain solve reusing all fused CuTe DSL kernels.

        Expects pre-stacked FP32 tensors (e.g. straight from a GPU linearization kernel such as
        ``Cusadi2`` ``stage_level``) and performs zero FP64 casts, zero Python stage loops, and
        zero intermediate ``H_b/rhs_b/out_prod/in_prod`` allocations.

        Returns ``(bucket_steps, dy_term, lam_all, d_all)`` where each entry of ``bucket_steps``
        is ``(nu, node_t_i32, dx_b, du_b)`` with shapes ``(B, cnt, nx)`` / ``(B, cnt, nu)``.
        """
        _ = (primal_reg, dual_reg, stream)
        bk = self._backend
        unwrap = _BpOps.unwrap
        smem_bucket = BlockCyclicElimination._smem_bucket_ldlt_runner
        smem_multi = BlockCyclicElimination._smem_ldlt_multi_rhs_runner
        fused_ss = BlockCyclicElimination._fused_schur_scatter_runner
        bt_runner = BlockCyclicElimination._block_thomas_runner
        flat_gather = BlockCyclicElimination._flat_bucket_gather_f32
        if smem_bucket is None or smem_multi is None or fused_ss is None or flat_gather is None:
            raise RuntimeError(
                "solve_stacked requires registered smem_bucket, smem_multi, "
                "fused_schur_scatter, and flat_bucket_gather_f32 runners."
            )

        batch = chain.batch
        horizon = chain.horizon
        nx = chain.nx
        has_init = chain.has_init
        has_term = chain.has_term
        if has_term:
            raise ValueError("solve_stacked does not yet support has_term=True terminal anchors.")
        offset = 1 if has_init else 0
        m_blocks = offset + horizon + (1 if has_term else 0)
        q_ref = unwrap(chain.q_term)
        f32_dt = q_ref.dtype
        wrap: Any = type(chain.q_term) if hasattr(chain.q_term, "unwrap") else (lambda t: t)

        d_out_all = q_ref.new_zeros((batch, m_blocks, nx, nx), dtype=f32_dt)
        d_in_all = q_ref.new_zeros((batch, m_blocks, nx, nx), dtype=f32_dt)
        l_all = q_ref.new_zeros((batch, m_blocks, nx, nx), dtype=f32_dt)
        u_all = q_ref.new_zeros((batch, m_blocks, nx, nx), dtype=f32_dt)
        r_out_all = q_ref.new_zeros((batch, m_blocks, nx), dtype=f32_dt)
        r_in_all = q_ref.new_zeros((batch, m_blocks, nx), dtype=f32_dt)

        rhs_all = q_ref.new_zeros((batch, m_blocks, nx), dtype=f32_dt)
        rhs_all[:, offset : offset + horizon] = unwrap(chain.res_e)
        if has_init and chain.r_init is not None:
            rhs_all[:, 0] = unwrap(chain.r_init)

        bkt_cache: list[tuple[int, int, Any, Any, Any, Any]] = []
        for bkt in chain.buckets:
            nu_k = bkt.nu
            cnt = bkt.cnt
            b_cnt = batch * cnt
            q_b = unwrap(bkt.q_b)
            g_x_b = unwrap(bkt.g_x_b)
            jsrc_b = unwrap(bkt.jsrc_b)
            e_in_x_b = unwrap(bkt.e_in_x_b)
            nt_i32 = unwrap(bkt.node_t_i32)
            if nu_k > 0:
                r_b = unwrap(bkt.r_b)
                m_b = unwrap(bkt.m_b)
                g_u_b = unwrap(bkt.g_u_b)
                ju_b = unwrap(bkt.ju_b)
                sol_f32 = smem_bucket(
                    q_b, r_b, m_b, g_x_b, g_u_b, e_in_x_b, jsrc_b, ju_b, b_cnt, nx, nu_k
                )
            else:
                ju_b = q_ref.new_empty((0,), dtype=f32_dt)
                # Zero-nu stage: [g_x, E_in_x^T, J_src^T]
                rhs_0 = unwrap(
                    bk.cat(
                        (
                            wrap(g_x_b.unsqueeze(-1)),
                            wrap(e_in_x_b.transpose(-1, -2)),
                            wrap(jsrc_b.transpose(-1, -2)),
                        ),
                        dim=-1,
                    )
                )
                sol_f32 = smem_multi(q_b, rhs_0.contiguous())
            fused_ss(
                jsrc_b,
                ju_b,
                e_in_x_b,
                sol_f32,
                nt_i32,
                d_out_all,
                r_out_all,
                l_all,
                d_in_all,
                r_in_all,
                u_all,
                batch,
                cnt,
                m_blocks,
                offset,
                int(has_init),
                nx,
                nu_k,
            )
            bkt_cache.append(
                (
                    nu_k,
                    cnt,
                    nt_i32,
                    sol_f32[:, :, 0],
                    sol_f32[:, :, 1 : 1 + nx],
                    sol_f32[:, :, 1 + nx : 1 + 2 * nx],
                )
            )

        d_all = d_out_all + d_in_all
        rhs_all = rhs_all + r_out_all + r_in_all

        # Terminal node (1 launch in FP32)
        g_term = unwrap(chain.g_term)
        e_in_term = unwrap(chain.e_in_term)
        rhs_t = unwrap(
            bk.cat(
                (wrap(g_term.unsqueeze(-1)), wrap(e_in_term.transpose(-1, -2))),
                dim=-1,
            )
        )
        sol_term = smem_multi(q_ref, rhs_t.contiguous())
        hinv_g_term = sol_term[:, :, 0]
        hinv_in_term = sol_term[:, :, 1 : 1 + nx]
        last_e = offset + horizon - 1
        d_all[:, last_e] = d_all[:, last_e] + self._bmm_f32(e_in_term, hinv_in_term, wrap)
        rhs_all[:, last_e] = rhs_all[:, last_e] - self._bmm_f32(
            e_in_term, hinv_g_term.unsqueeze(-1), wrap
        ).squeeze(-1)

        if (
            bt_runner is not None
            and nx <= BlockCyclicElimination._smem_narrow_max_n
            and batch >= BlockCyclicElimination._twisted_bt_min_batch
        ):
            lam_all = bt_runner(d_all, l_all, u_all, rhs_all, batch, m_blocks, nx)
        else:
            self._last_plan = self._build_bcr_plan(m_blocks)
            lam_all = self.reduce_batched(d_all, l_all, u_all, rhs_all, wrap)

        bucket_steps: list[tuple[int, Any, Any, Any]] = []
        for nu_k, cnt, nt_i32, hg_b, hi_b, ho_b in bkt_cache:
            b_cnt = batch * cnt
            ny_k = nx + nu_k
            lam_in_b, lam_out_b = flat_gather(
                lam_all, nt_i32, batch, cnt, m_blocks, offset, int(has_init), nx
            )
            dy_b = (
                -hg_b
                - self._bmm_f32(hi_b, lam_in_b.reshape(b_cnt, nx, 1), wrap).squeeze(-1)
                - self._bmm_f32(ho_b, lam_out_b.reshape(b_cnt, nx, 1), wrap).squeeze(-1)
            ).reshape(batch, cnt, ny_k)
            dx_b = dy_b[:, :, :nx]
            du_b = dy_b[:, :, nx:ny_k] if nu_k > 0 else None
            bucket_steps.append((nu_k, nt_i32, dx_b, du_b))

        dy_term = -hinv_g_term - self._bmm_f32(
            hinv_in_term, lam_all[:, last_e].unsqueeze(-1), wrap
        ).squeeze(-1)
        return bucket_steps, dy_term, lam_all, d_all

    def solve_blocks(
        self,
        nodes: list[NodeBlock],
        edges: list[EdgeBlock],
        *,
        primal_reg: float = 0.0,
        dual_reg: float = 0.0,
        stream: CuteStreamLike | None = None,
    ) -> tuple[list[tuple[Any, Any]], list[Any], Any, Any]:
        _ = stream
        bk = self._backend
        unwrap = _BpOps.unwrap
        horizon = len(edges)
        if len(nodes) != horizon + 1:
            raise ValueError(f"Expected {horizon + 1} nodes for {horizon} edges, got {len(nodes)}")

        is_homog, nx_h, nu_h = self._is_homogeneous_chain(nodes, edges)
        if is_homog:
            return self._solve_blocks_vectorized(
                nodes,
                edges,
                nx=nx_h,
                nu=nu_h,
                primal_reg=primal_reg,
                dual_reg=dual_reg,
            )
        same_nx, nx_s = self._is_same_state_dim(nodes)
        if same_nx:
            return self._solve_blocks_bucketed(
                nodes,
                edges,
                nx=nx_s,
                primal_reg=primal_reg,
                dual_reg=dual_reg,
            )

        wrap: Any = type(nodes[0].Q) if hasattr(nodes[0].Q, "unwrap") else (lambda t: t)
        Q0 = unwrap(nodes[0].Q)
        batch, nx = int(Q0.shape[0]), int(Q0.shape[1])
        dev = Q0.device
        eye_x = unwrap(bk.eye(nx, dtype="float64", device=dev)).unsqueeze(0)

        has_init = nodes[0].has_init_anchor
        has_term = nodes[horizon].has_term_anchor

        # Build local edge list (optional init anchor + dynamics edges + optional term anchor)
        # Each multiplier block e has (in_node, out_node, E_in_mat, E_out_mat, res)
        mult_specs: list[tuple[int | None, int | None, Any, Any, Any]] = []
        if has_init:
            eye_b = eye_x.expand(batch, nx, nx)
            mult_specs.append((None, 0, None, eye_b, unwrap(nodes[0].r_init)))
        for t, e in enumerate(edges):
            Jsrc = unwrap(e.J_src)
            Ju = unwrap(e.J_u)
            Jdst = unwrap(e.J_dst)
            E_out = unwrap(bk.cat((wrap(Jsrc), wrap(Ju)), dim=-1))
            mult_specs.append((t, t + 1, E_out, Jdst, unwrap(e.res)))
        if has_term:
            eye_b = eye_x.expand(batch, nx, nx)
            mult_specs.append((horizon, None, eye_b, None, unwrap(nodes[horizon].r_term)))

        # Per-node local primal inversion H_i^{-1} (parallel across nodes)
        hinv_g: list[Any] = []
        hinv_in: list[Any | None] = [None] * (horizon + 1)
        hinv_out: list[Any | None] = [None] * (horizon + 1)
        in_e_idx: list[int | None] = [None] * (horizon + 1)
        out_e_idx: list[int | None] = [None] * (horizon + 1)
        in_mat_padded: list[Any | None] = [None] * (horizon + 1)
        out_mat_padded: list[Any | None] = [None] * (horizon + 1)

        for e_idx, (src_n, dst_n, E_src, E_dst, _res) in enumerate(mult_specs):
            if src_n is not None:
                out_e_idx[src_n] = e_idx
                out_mat_padded[src_n] = E_src
            if dst_n is not None:
                in_e_idx[dst_n] = e_idx
                in_mat_padded[dst_n] = E_dst

        nx_list: list[int] = []
        nu_list: list[int] = []
        for i, node in enumerate(nodes):
            Qi = unwrap(node.Q) + primal_reg * eye_x
            qi = unwrap(node.q)
            nxi = int(Qi.shape[1])
            nx_list.append(nxi)
            if node.R is not None:
                Ri = unwrap(node.R)
                nui = int(Ri.shape[1])
                nu_list.append(nui)
                eye_u = unwrap(bk.eye(nui, dtype="float64", device=dev)).unsqueeze(0)
                Ri = Ri + primal_reg * eye_u
                Mi = unwrap(node.M)
                ri = unwrap(node.r)
                top = unwrap(bk.cat((wrap(Qi), wrap(Mi)), dim=-1))
                bot = unwrap(bk.cat((wrap(Mi.transpose(-1, -2)), wrap(Ri)), dim=-1))
                Hi = unwrap(bk.cat((wrap(top), wrap(bot)), dim=-2))
                gi = unwrap(bk.cat((wrap(qi), wrap(ri)), dim=-1))
                pad_u = nui
            else:
                nu_list.append(0)
                Hi = Qi
                gi = qi
                pad_u = 0

            rhs_parts: list[Any] = [wrap(gi.unsqueeze(-1))]
            e_in_m = in_mat_padded[i]
            w_in = 0
            if e_in_m is not None:
                if pad_u > 0:
                    zeros_u = qi.new_zeros((batch, int(e_in_m.shape[1]), pad_u))
                    e_in_m = unwrap(bk.cat((wrap(e_in_m), wrap(zeros_u)), dim=-1))
                in_mat_padded[i] = e_in_m
                w_in = int(e_in_m.shape[1])
                rhs_parts.append(wrap(e_in_m.transpose(-1, -2)))

            e_out_m = out_mat_padded[i]
            w_out = 0
            if e_out_m is not None:
                w_out = int(e_out_m.shape[1])
                rhs_parts.append(wrap(e_out_m.transpose(-1, -2)))

            sol_i = SymmetricLdltSolver.solve(Hi, unwrap(bk.cat(tuple(rhs_parts), dim=-1)))
            hinv_g.append(sol_i[:, :, 0])
            col = 1
            if e_in_m is not None:
                hinv_in[i] = sol_i[:, :, col : col + w_in]
                col += w_in
            if e_out_m is not None:
                hinv_out[i] = sol_i[:, :, col : col + w_out]

        # Assemble block-tridiagonal Schur complement (lists of small (B, nr, nr) blocks)
        m_blocks = len(mult_specs)
        D: list[Any] = []
        L: list[Any | None] = [None] * m_blocks
        U: list[Any | None] = [None] * m_blocks
        rhs: list[Any] = []

        for e_idx, (src_n, dst_n, _es, _ed, res) in enumerate(mult_specs):
            nr = int(res.shape[1])
            eye_r = unwrap(bk.eye(nr, dtype="float64", device=dev)).unsqueeze(0)
            De = dual_reg * eye_r.expand(batch, nr, nr).clone()
            re = res

            if src_n is not None:
                E_s = out_mat_padded[src_n]
                assert E_s is not None
                ho_s = hinv_out[src_n]
                assert ho_s is not None
                De = De + unwrap(bk.bmm(wrap(E_s), wrap(ho_s)))
                re = re - unwrap(bk.bmm(wrap(E_s), wrap(hinv_g[src_n].unsqueeze(-1)))).squeeze(-1)
                if in_e_idx[src_n] is not None:
                    hi_s = hinv_in[src_n]
                    assert hi_s is not None
                    Le = unwrap(bk.bmm(wrap(E_s), wrap(hi_s)))
                    L[e_idx] = Le

            if dst_n is not None:
                E_d = in_mat_padded[dst_n]
                assert E_d is not None
                hi_d = hinv_in[dst_n]
                assert hi_d is not None
                De = De + unwrap(bk.bmm(wrap(E_d), wrap(hi_d)))
                re = re - unwrap(bk.bmm(wrap(E_d), wrap(hinv_g[dst_n].unsqueeze(-1)))).squeeze(-1)
                if out_e_idx[dst_n] is not None:
                    ho_d = hinv_out[dst_n]
                    assert ho_d is not None
                    Ue = unwrap(bk.bmm(wrap(E_d), wrap(ho_d)))
                    U[e_idx] = Ue

            D.append(De)
            rhs.append(re)

        self._last_plan = self._build_bcr_plan(len(D))
        lam_all = self._reduce_block_tridiagonal(D, L, U, rhs, wrap)

        # Recover primal steps locally per node (parallel across nodes)
        node_steps: list[tuple[Any, Any]] = []
        for i in range(horizon + 1):
            dy_i = -hinv_g[i]
            ie = in_e_idx[i]
            if ie is not None:
                hi_i = hinv_in[i]
                assert hi_i is not None
                dy_i = dy_i - unwrap(bk.bmm(wrap(hi_i), wrap(lam_all[ie].unsqueeze(-1)))).squeeze(
                    -1
                )
            oe = out_e_idx[i]
            if oe is not None:
                ho_i = hinv_out[i]
                assert ho_i is not None
                dy_i = dy_i - unwrap(bk.bmm(wrap(ho_i), wrap(lam_all[oe].unsqueeze(-1)))).squeeze(
                    -1
                )
            nxi = nx_list[i]
            nui = nu_list[i]
            node_steps.append((dy_i[:, :nxi], dy_i[:, nxi : nxi + nui] if nui > 0 else None))

        offset = 1 if has_init else 0
        dlam_init = lam_all[0] if has_init else None
        edge_dlams = lam_all[offset : offset + horizon]
        dlam_term = lam_all[offset + horizon] if has_term else None
        return node_steps, edge_dlams, dlam_init, dlam_term


class HybridRiccatiBceBackwardPass(BackwardPassBlockElimination, ContractBase):
    """True 3-stage ``P``-chunk Hybrid backward pass (Riccati + Multiplier-Sensitivity BCR).

    - **Stage 1 (chunk-parallel Riccati)**: Each chunk ``c in [0, P)`` independently runs
      local Riccati recursion with terminal multiplier sensitivity, yielding
      ``(P_c, p_c, S_c, W_c, w_c)`` with zero inter-chunk dependencies.
    - **Stage 2 (interface BCR)**: Assembles ONLY the ``P`` chunk interfaces as a tiny
      block-tridiagonal system ordered ``[lam_0, x_{e_0}, lam_1, x_{e_1}, ...]`` (so all
      odd pivot blocks are strictly SPD ``P_{c+1} > 0``!) and solves via
      ``BlockCyclicElimination.reduce_batched``.
    - **Stage 3 (chunk-parallel recovery)**: Feeds exact ``(x_{s_c}, lam_c)`` back into
      each chunk independently to recover all ``(dx_t, du_t, dlam_e)``.
    """

    def __init__(
        self,
        backend: BlockLinalgBackend,
        *,
        num_chunks: int = 4,
        precision_mode: str = "mixed_fp32_ir",
    ) -> None:
        super().__init__()
        if num_chunks < 1:
            raise ValueError(f"num_chunks must be >= 1, got {num_chunks}")
        self._backend = backend
        self._num_chunks = int(num_chunks)
        self._riccati = RiccatiBackwardPass(backend)
        self._bce = BlockCyclicElimination(backend, precision_mode=precision_mode)
        self._last_plan: ExecutionPlan | None = None
        self._last_stage_levels: tuple[int, int, int] = (0, 0, 0)

    @property
    def num_chunks(self) -> int:
        return self._num_chunks

    @property
    def last_plan(self) -> ExecutionPlan | None:
        return self._last_plan

    @property
    def last_stage_levels(self) -> tuple[int, int, int]:
        """Return ``(stage1_riccati_depth, stage2_bcr_levels, stage3_recovery_depth)``."""
        return self._last_stage_levels

    def kind(self) -> str:
        return f"hybrid_riccati_bce_p{self._num_chunks}"

    def requires_feedback_gains(self) -> bool:
        return True

    def handles_nonzero_residuals(self) -> bool:
        return True

    def solve_blocks(
        self,
        nodes: list[NodeBlock],
        edges: list[EdgeBlock],
        *,
        primal_reg: float = 0.0,
        dual_reg: float = 0.0,
        stream: CuteStreamLike | None = None,
    ) -> tuple[list[tuple[Any, Any]], list[Any], Any, Any]:
        bk = self._backend
        unwrap = _BpOps.unwrap
        horizon = len(edges)
        if len(nodes) != horizon + 1:
            raise ValueError(f"Expected {horizon + 1} nodes for {horizon} edges, got {len(nodes)}")
        p_eff = min(self._num_chunks, max(1, horizon))
        if p_eff == 1:
            out_r = self._riccati.solve_blocks(
                nodes, edges, primal_reg=primal_reg, dual_reg=dual_reg, stream=stream
            )
            self._last_plan = self._riccati.last_plan
            self._last_stage_levels = (horizon, 0, horizon)
            return out_r
        if p_eff >= horizon:
            out_b = self._bce.solve_blocks(
                nodes, edges, primal_reg=primal_reg, dual_reg=dual_reg, stream=stream
            )
            self._last_plan = self._bce.last_plan
            b_lvls = self._bce.last_plan.num_levels if self._bce.last_plan is not None else 0
            self._last_stage_levels = (1, b_lvls, 1)
            return out_b

        wrap: Any = type(nodes[0].Q) if hasattr(nodes[0].Q, "unwrap") else (lambda t: t)
        q0 = unwrap(nodes[0].Q)
        batch, nx = int(q0.shape[0]), int(q0.shape[1])
        nu = int(unwrap(nodes[0].R).shape[1])
        dev = q0.device
        eye_x = unwrap(bk.eye(nx, dtype="float64", device=dev)).unsqueeze(0)
        eye_u = unwrap(bk.eye(nu, dtype="float64", device=dev)).unsqueeze(0)
        has_init = nodes[0].has_init_anchor
        has_term = nodes[horizon].has_term_anchor

        # Partition [0, horizon) into p_eff equal-length (B * P, L_chunk, ...) chunks.
        # Non-divisible tail slots are padded with exact pass-through identity stages
        # (A=I, B=0, d=0, Q=0, R=I, M=0, q=0, r=0) so Stage 1 & 3 execute zero branches.
        l_chunk = math.ceil(horizon / p_eff)
        t_pad = p_eff * l_chunk
        bp = batch * p_eff
        bt = batch * horizon
        bt_pad = batch * t_pad

        # Pack all T stage nodes & edges in 1 cat per field
        q_raw = unwrap(
            bk.cat(tuple(wrap(unwrap(n.Q).unsqueeze(1)) for n in nodes[:horizon]), dim=1)
        )
        r_raw = unwrap(
            bk.cat(tuple(wrap(unwrap(n.R).unsqueeze(1)) for n in nodes[:horizon]), dim=1)
        )
        m_raw = unwrap(
            bk.cat(tuple(wrap(unwrap(n.M).unsqueeze(1)) for n in nodes[:horizon]), dim=1)
        )
        qv_raw = unwrap(
            bk.cat(tuple(wrap(unwrap(n.q).unsqueeze(1)) for n in nodes[:horizon]), dim=1)
        )
        rv_raw = unwrap(
            bk.cat(tuple(wrap(unwrap(n.r).unsqueeze(1)) for n in nodes[:horizon]), dim=1)
        )
        jsrc_raw = unwrap(bk.cat(tuple(wrap(unwrap(e.J_src).unsqueeze(1)) for e in edges), dim=1))
        ju_raw = unwrap(bk.cat(tuple(wrap(unwrap(e.J_u).unsqueeze(1)) for e in edges), dim=1))
        jdst_raw = unwrap(bk.cat(tuple(wrap(unwrap(e.J_dst).unsqueeze(1)) for e in edges), dim=1))
        res_raw = unwrap(bk.cat(tuple(wrap(unwrap(e.res).unsqueeze(1)) for e in edges), dim=1))

        # 1 single batched solve to normalize explicit/implicit edges: dx' = A dx + B du + d
        rhs_e_all = unwrap(
            bk.cat(
                (
                    wrap(-jsrc_raw.reshape(bt, nx, nx)),
                    wrap(-ju_raw.reshape(bt, nx, nu)),
                    wrap(-res_raw.reshape(bt, nx, 1)),
                ),
                dim=-1,
            )
        )
        sol_e_all = unwrap(bk.solve(wrap(jdst_raw.reshape(bt, nx, nx)), wrap(rhs_e_all)))
        a_raw = sol_e_all[:, :, :nx].reshape(batch, horizon, nx, nx)
        b_raw = sol_e_all[:, :, nx : nx + nu].reshape(batch, horizon, nx, nu)
        d_raw = sol_e_all[:, :, nx + nu].reshape(batch, horizon, nx)

        if t_pad == horizon:
            q_p = q_raw
            r_p = r_raw
            m_p = m_raw
            qv_p = qv_raw
            rv_p = rv_raw
            a_p = a_raw
            b_p = b_raw
            d_p = d_raw
            jdst_p = jdst_raw
        else:
            pad_n = t_pad - horizon
            q_p = q0.new_zeros((batch, t_pad, nx, nx))
            r_p = eye_u.unsqueeze(1).expand(batch, t_pad, nu, nu).clone()
            m_p = q0.new_zeros((batch, t_pad, nx, nu))
            qv_p = q0.new_zeros((batch, t_pad, nx))
            rv_p = q0.new_zeros((batch, t_pad, nu))
            a_p = eye_x.unsqueeze(1).expand(batch, t_pad, nx, nx).clone()
            b_p = q0.new_zeros((batch, t_pad, nx, nu))
            d_p = q0.new_zeros((batch, t_pad, nx))
            jdst_p = eye_x.unsqueeze(1).expand(batch, t_pad, nx, nx).clone()
            q_p[:, :horizon] = q_raw
            r_p[:, :horizon] = r_raw
            m_p[:, :horizon] = m_raw
            qv_p[:, :horizon] = qv_raw
            rv_p[:, :horizon] = rv_raw
            a_p[:, :horizon] = a_raw
            b_p[:, :horizon] = b_raw
            d_p[:, :horizon] = d_raw
            jdst_p[:, :horizon] = jdst_raw
            _ = pad_n

        # Add primal regularization once across all (B, P, L_chunk, ...)
        q_bp = (q_p + primal_reg * eye_x.unsqueeze(1)).reshape(bp, l_chunk, nx, nx)
        r_bp = (r_p + primal_reg * eye_u.unsqueeze(1)).reshape(bp, l_chunk, nu, nu)
        m_bp = m_p.reshape(bp, l_chunk, nx, nu)
        qv_bp = qv_p.reshape(bp, l_chunk, nx)
        rv_bp = rv_p.reshape(bp, l_chunk, nu)
        a_bp = a_p.reshape(bp, l_chunk, nx, nx)
        b_bp = b_p.reshape(bp, l_chunk, nx, nu)
        d_bp = d_p.reshape(bp, l_chunk, nx)

        # Stage 1: ONE parallel batched backward loop of length L_chunk over ALL (B * P) chunks!
        p_init = q0.new_zeros((batch, p_eff, nx, nx))
        pv_init = q0.new_zeros((batch, p_eff, nx))
        s_init = eye_x.unsqueeze(1).expand(batch, p_eff, nx, nx).clone()
        wv_init = q0.new_zeros((batch, p_eff, nx))
        qt_raw = unwrap(nodes[horizon].Q)
        p_init[:, p_eff - 1] = 0.5 * (qt_raw + qt_raw.transpose(-1, -2)) + primal_reg * eye_x
        pv_init[:, p_eff - 1] = unwrap(nodes[horizon].q)
        if not has_term:
            s_init[:, p_eff - 1] = q0.new_zeros((batch, nx, nx))
        else:
            wv_init[:, p_eff - 1] = unwrap(nodes[horizon].r_term)

        p_next = p_init.reshape(bp, nx, nx)
        pv_next = pv_init.reshape(bp, nx)
        s_next = s_init.reshape(bp, nx, nx)
        w_cur = q0.new_zeros((bp, nx, nx))
        wv_cur = wv_init.reshape(bp, nx)

        p_store: list[Any] = [None] * (l_chunk + 1)
        pv_store: list[Any] = [None] * (l_chunk + 1)
        s_store: list[Any] = [None] * (l_chunk + 1)
        k_store: list[Any] = [None] * l_chunk
        klam_store: list[Any] = [None] * l_chunk
        kv_store: list[Any] = [None] * l_chunk
        p_store[l_chunk] = p_next
        pv_store[l_chunk] = pv_next
        s_store[l_chunk] = s_next

        for k in range(l_chunk - 1, -1, -1):
            at = a_bp[:, k]
            bt_k = b_bp[:, k]
            dt = d_bp[:, k]
            at_t = at.transpose(-1, -2)
            bt_t = bt_k.transpose(-1, -2)

            pa = unwrap(bk.bmm(wrap(p_next), wrap(at)))
            pb = unwrap(bk.bmm(wrap(p_next), wrap(bt_k)))
            v = unwrap(bk.bmm(wrap(p_next), wrap(dt.unsqueeze(-1)))).squeeze(-1) + pv_next

            q_xx = q_bp[:, k] + unwrap(bk.bmm(wrap(at_t), wrap(pa)))
            q_uu = r_bp[:, k] + unwrap(bk.bmm(wrap(bt_t), wrap(pb)))
            q_uu = 0.5 * (q_uu + q_uu.transpose(-1, -2))
            q_ux = m_bp[:, k].transpose(-1, -2) + unwrap(bk.bmm(wrap(bt_t), wrap(pa)))
            q_xv = qv_bp[:, k] + unwrap(bk.bmm(wrap(at_t), wrap(v.unsqueeze(-1)))).squeeze(-1)
            q_uv = rv_bp[:, k] + unwrap(bk.bmm(wrap(bt_t), wrap(v.unsqueeze(-1)))).squeeze(-1)

            q_u_lam = unwrap(bk.bmm(wrap(bt_t), wrap(s_next)))
            q_x_lam = unwrap(bk.bmm(wrap(at_t), wrap(s_next)))
            rhs_g = unwrap(bk.cat((wrap(-q_ux), wrap(-q_u_lam), wrap(-q_uv.unsqueeze(-1))), dim=-1))
            sol_g = SymmetricLdltSolver.solve(q_uu, rhs_g)
            kt = sol_g[:, :, :nx]
            klam_t = sol_g[:, :, nx : 2 * nx]
            kvt = sol_g[:, :, 2 * nx]

            q_ux_t = q_ux.transpose(-1, -2)
            q_ul_t = q_u_lam.transpose(-1, -2)
            s_cur = q_x_lam + unwrap(bk.bmm(wrap(q_ux_t), wrap(klam_t)))
            w_cur = w_cur + unwrap(bk.bmm(wrap(q_ul_t), wrap(klam_t)))
            wv_cur = (
                wv_cur
                + unwrap(bk.bmm(wrap(q_ul_t), wrap(kvt.unsqueeze(-1)))).squeeze(-1)
                + unwrap(bk.bmm(wrap(s_next.transpose(-1, -2)), wrap(dt.unsqueeze(-1)))).squeeze(-1)
            )
            p_cur = q_xx + unwrap(bk.bmm(wrap(q_ux_t), wrap(kt)))
            p_cur = 0.5 * (p_cur + p_cur.transpose(-1, -2))
            pv_cur = q_xv + unwrap(bk.bmm(wrap(q_ux_t), wrap(kvt.unsqueeze(-1)))).squeeze(-1)

            k_store[k] = kt
            klam_store[k] = klam_t
            kv_store[k] = kvt
            p_store[k] = p_cur
            pv_store[k] = pv_cur
            s_store[k] = s_cur
            p_next, pv_next, s_next = p_cur, pv_cur, s_cur

        p_chunk_t = p_next.reshape(batch, p_eff, nx, nx)
        pv_chunk_t = pv_next.reshape(batch, p_eff, nx)
        s_chunk_t = s_next.reshape(batch, p_eff, nx, nx)
        w_chunk_t = w_cur.reshape(batch, p_eff, nx, nx).clone()
        wv_chunk_t = wv_cur.reshape(batch, p_eff, nx).clone()

        # Stage 2: Tiny interface multiplier-sensitivity block-tridiagonal solve via BCE
        # Unknowns ordered [lam_0, x_{e_0}, lam_1, x_{e_1}, ..., lam_{P-2}, x_{e_{P-2}}
        # (, lam_{P-1} if has_term)] so ALL odd pivots are strictly SPD P_{c+1} > 0!
        p0_inv_s0: Any = None
        if has_init:
            x0_val = -unwrap(nodes[0].r_init)
        else:
            p0 = p_chunk_t[:, 0]
            s0 = s_chunk_t[:, 0]
            pv0 = pv_chunk_t[:, 0]
            p0_inv = SymmetricLdltSolver.solve(
                p0, unwrap(bk.cat((wrap(s0), wrap(pv0.unsqueeze(-1))), dim=-1))
            )
            p0_inv_s0 = p0_inv[:, :, :nx]
            p0_inv_p0 = p0_inv[:, :, nx]
            x0_val = -p0_inv_p0
            w_chunk_t[:, 0] = w_chunk_t[:, 0] - unwrap(
                bk.bmm(wrap(s0.transpose(-1, -2)), wrap(p0_inv_s0))
            )
            wv_chunk_t[:, 0] = wv_chunk_t[:, 0] - unwrap(
                bk.bmm(wrap(s0.transpose(-1, -2)), wrap(p0_inv_p0.unsqueeze(-1)))
            ).squeeze(-1)

        n_iface = 2 * (p_eff - 1) + (1 if has_term else 0)
        z_m = q0.new_zeros((batch, nx, nx))
        neg_eye = -eye_x.expand(batch, nx, nx)
        d_iface: list[Any] = []
        l_iface: list[Any] = []
        u_iface: list[Any] = []
        r_iface: list[Any] = []

        for c in range(p_eff - 1):
            d_iface.append(w_chunk_t[:, c] - dual_reg * eye_x)
            l_iface.append(s_chunk_t[:, c].transpose(-1, -2) if c > 0 else z_m)
            u_iface.append(neg_eye)
            rc = -wv_chunk_t[:, c]
            if c == 0:
                rc = rc - unwrap(
                    bk.bmm(wrap(s_chunk_t[:, 0].transpose(-1, -2)), wrap(x0_val.unsqueeze(-1)))
                ).squeeze(-1)
            r_iface.append(rc)

            d_iface.append(p_chunk_t[:, c + 1])
            l_iface.append(neg_eye)
            u_iface.append(s_chunk_t[:, c + 1] if (c + 1 < p_eff - 1 or has_term) else z_m)
            r_iface.append(-pv_chunk_t[:, c + 1])

        if has_term:
            d_iface.append(w_chunk_t[:, p_eff - 1] - dual_reg * eye_x)
            l_iface.append(s_chunk_t[:, p_eff - 1].transpose(-1, -2))
            u_iface.append(z_m)
            r_iface.append(-wv_chunk_t[:, p_eff - 1])

        d_t = unwrap(bk.cat(tuple(wrap(m.unsqueeze(1)) for m in d_iface), dim=1))
        l_t = unwrap(bk.cat(tuple(wrap(m.unsqueeze(1)) for m in l_iface), dim=1))
        u_t = unwrap(bk.cat(tuple(wrap(m.unsqueeze(1)) for m in u_iface), dim=1))
        rhs_t = unwrap(bk.cat(tuple(wrap(v.unsqueeze(1)) for v in r_iface), dim=1))
        sol_iface = self._bce.reduce_batched(d_t, l_t, u_t, rhs_t, wrap)

        lam_c_t = q0.new_zeros((batch, p_eff, nx))
        lam_c_t[:, : p_eff - 1] = sol_iface[:, 0 : 2 * (p_eff - 1) : 2]
        if has_term:
            lam_c_t[:, p_eff - 1] = sol_iface[:, 2 * (p_eff - 1)]

        x_start_t = q0.new_zeros((batch, p_eff, nx))
        x_start_t[:, 0] = (
            x0_val
            if has_init
            else x0_val
            - unwrap(bk.bmm(wrap(p0_inv_s0), wrap(lam_c_t[:, 0].unsqueeze(-1)))).squeeze(-1)
        )
        x_start_t[:, 1:] = sol_iface[:, 1 : 2 * (p_eff - 1) : 2]

        # Stage 3: ONE parallel batched forward loop of length L_chunk over ALL (B * P) chunks!
        dx_cur = x_start_t.reshape(bp, nx)
        lam_c = lam_c_t.reshape(bp, nx)
        dx_store: list[Any] = [None] * (l_chunk + 1)
        du_store: list[Any] = [None] * l_chunk
        grad_next_store: list[Any] = [None] * l_chunk
        dx_store[0] = dx_cur
        for k in range(l_chunk):
            du_k = (
                unwrap(bk.bmm(wrap(k_store[k]), wrap(dx_cur.unsqueeze(-1)))).squeeze(-1)
                + unwrap(bk.bmm(wrap(klam_store[k]), wrap(lam_c.unsqueeze(-1)))).squeeze(-1)
                + kv_store[k]
            )
            du_store[k] = du_k
            dx_next = (
                unwrap(bk.bmm(wrap(a_bp[:, k]), wrap(dx_cur.unsqueeze(-1)))).squeeze(-1)
                + unwrap(bk.bmm(wrap(b_bp[:, k]), wrap(du_k.unsqueeze(-1)))).squeeze(-1)
                + d_bp[:, k]
            )
            grad_next = (
                unwrap(bk.bmm(wrap(p_store[k + 1]), wrap(dx_next.unsqueeze(-1)))).squeeze(-1)
                + unwrap(bk.bmm(wrap(s_store[k + 1]), wrap(lam_c.unsqueeze(-1)))).squeeze(-1)
                + pv_store[k + 1]
            )
            grad_next_store[k] = grad_next
            dx_store[k + 1] = dx_next
            dx_cur = dx_next

        # 1 single batched solve for ALL T edge multipliers dlam_e = J_dst^{-T} (-grad_next)
        dx_full = unwrap(
            bk.cat(tuple(wrap(t.unsqueeze(1)) for t in dx_store[:l_chunk]), dim=1)
        ).reshape(batch, t_pad, nx)
        du_full = unwrap(bk.cat(tuple(wrap(t.unsqueeze(1)) for t in du_store), dim=1)).reshape(
            batch, t_pad, nu
        )
        grad_full = unwrap(
            bk.cat(tuple(wrap(t.unsqueeze(1)) for t in grad_next_store), dim=1)
        ).reshape(bt_pad, nx, 1)
        dlam_full = unwrap(
            bk.solve(wrap(jdst_p.reshape(bt_pad, nx, nx).transpose(-1, -2)), wrap(-grad_full))
        ).reshape(batch, t_pad, nx)
        dx_term = dx_store[l_chunk].reshape(batch, p_eff, nx)[:, p_eff - 1]

        node_steps: list[tuple[Any, Any]] = [(dx_full[:, t], du_full[:, t]) for t in range(horizon)]
        node_steps.append((dx_term, None))
        edge_dlams: list[Any] = [dlam_full[:, t] for t in range(horizon)]

        dlam_init = None
        if has_init:
            grad0 = (
                unwrap(bk.bmm(wrap(p_chunk_t[:, 0]), wrap(x_start_t[:, 0].unsqueeze(-1)))).squeeze(
                    -1
                )
                + unwrap(bk.bmm(wrap(s_chunk_t[:, 0]), wrap(lam_c_t[:, 0].unsqueeze(-1)))).squeeze(
                    -1
                )
                + pv_chunk_t[:, 0]
            )
            dlam_init = -grad0
        dlam_term = lam_c_t[:, p_eff - 1] if has_term else None

        s2_levels = max(1, math.ceil(math.log2(max(n_iface, 2))))
        self._last_stage_levels = (l_chunk, s2_levels, l_chunk)
        tasks: list[BlockTask] = []
        c_ids = [f"s1_chunk_{c}" for c in range(p_eff)]
        for cid in c_ids:
            tasks.append(BlockTask(task_id=cid, op="solve", depends_on=(), group_key="stage1"))
        s2_ids: list[str] = []
        for lv in range(s2_levels):
            tid = f"s2_iface_L{lv}"
            tasks.append(
                BlockTask(
                    task_id=tid,
                    op="solve",
                    depends_on=tuple(c_ids) if lv == 0 else (s2_ids[-1],),
                    group_key=f"stage2_L{lv}",
                )
            )
            s2_ids.append(tid)
        for c in range(p_eff):
            tasks.append(
                BlockTask(
                    task_id=f"s3_chunk_{c}",
                    op="solve",
                    depends_on=(s2_ids[-1],),
                    group_key="stage3",
                )
            )
        self._last_plan = SparseBlockScheduler.schedule_dag(f"hybrid3_p{p_eff}", tasks)
        return node_steps, edge_dlams, dlam_init, dlam_term

    def factor_and_solve_blocks(
        self,
        nodes: list[NodeBlock],
        edges: list[EdgeBlock],
        *,
        primal_reg: float = 0.0,
        dual_reg: float = 0.0,
        stream: CuteStreamLike | None = None,
    ) -> tuple[tuple[list[tuple[Any, Any]], list[Any], Any, Any], Any]:
        """Factor once and reuse via :meth:`solve_blocks_with_factors`."""
        horizon = len(edges)
        p_eff = min(self._num_chunks, max(1, horizon))
        if p_eff == 1:
            sol, saved = self._riccati.factor_and_solve_blocks(
                nodes, edges, primal_reg=primal_reg, dual_reg=dual_reg, stream=stream
            )
            self._last_plan = self._riccati.last_plan
            self._last_stage_levels = (horizon, 0, horizon)
            return sol, ("riccati", saved)
        sol_b, saved_b = self._bce.factor_and_solve_blocks(
            nodes, edges, primal_reg=primal_reg, dual_reg=dual_reg, stream=stream
        )
        self._last_plan = self._bce.last_plan
        b_lvls = self._bce.last_plan.num_levels if self._bce.last_plan is not None else 0
        self._last_stage_levels = (1, b_lvls, 1)
        return sol_b, ("bce", saved_b)

    def solve_blocks_with_factors(
        self,
        saved_factors: Any,
        nodes: list[NodeBlock],
        edges: list[EdgeBlock],
        *,
        stream: CuteStreamLike | None = None,
    ) -> tuple[list[tuple[Any, Any]], list[Any], Any, Any]:
        """RHS-only solve reusing saved factors (ZERO refactorization)."""
        kind, inner = saved_factors
        if kind == "riccati":
            return self._riccati.solve_blocks_with_factors(inner, nodes, edges, stream=stream)
        return self._bce.solve_blocks_with_factors(inner, nodes, edges, stream=stream)


class BackwardPassFactory(ContractBase):
    """Factory building backward-pass solvers from ``ScheduleOptimizer.plan(...)``."""

    @staticmethod
    def build(
        backend: BlockLinalgBackend,
        plan: Any,
        *,
        precision_mode: str | None = None,
    ) -> BackwardPassBlockElimination:
        """Build the backward-pass solver selected by ``plan.backward_mode`` / ``num_chunks``."""
        mode = getattr(plan, "backward_mode", None)
        num_chunks = int(getattr(plan, "num_chunks", 1))
        pm = (
            precision_mode
            if precision_mode is not None
            else str(getattr(plan, "precision_mode", "mixed_fp32_ir"))
        )
        bfm = str(getattr(plan, "bcr_fusion_mode", "batched_ops"))
        if mode == "riccati":
            return RiccatiBackwardPass(backend)
        if mode in ("bce", "bucketed_runs"):
            return BlockCyclicElimination(backend, precision_mode=pm, bcr_fusion_mode=bfm)
        if mode == "hybrid":
            return HybridRiccatiBceBackwardPass(backend, num_chunks=num_chunks, precision_mode=pm)
        raise ValueError(
            f"Unsupported backward_mode {mode!r}; "
            "expected one of ('riccati', 'hybrid', 'bce', 'bucketed_runs')."
        )


__all__ = [
    "BackwardPassFactory",
    "BlockCyclicElimination",
    "HybridRiccatiBceBackwardPass",
    "RiccatiBackwardPass",
]
