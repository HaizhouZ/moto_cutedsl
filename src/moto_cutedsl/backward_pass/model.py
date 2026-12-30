"""Sealed node/edge block-level ``BackwardPassBlockElimination`` implementations.

Zero ``torch`` imports and **zero global dense KKT assembly**:
- ``RiccatiBackwardPass`` solves only tiny ``(B, nu, nu)`` / ``(B, nx, nx)`` blocks.
- ``BlockCyclicElimination`` performs odd/even block cyclic Schur reduction directly
  on a block-tridiagonal list of ``(B, nr, nr)`` multiplier blocks.
"""

from __future__ import annotations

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
)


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
                sol_gain = unwrap(bk.solve(wrap(Q_uu), wrap(rhs_gain)))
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
                sol_gain = unwrap(bk.solve(wrap(Q_uu), wrap(rhs_gain)))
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
            dx_cur = -unwrap(bk.solve(wrap(P_list[0]), wrap(p_list[0])))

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
            dlam_term = unwrap(bk.solve(wrap(W_reg), wrap(rhs_lam_t)))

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


class BlockCyclicElimination(BackwardPassBlockElimination, ContractBase):
    """Multiplier-sensitivity odd/even Block Cyclic Reduction on node/edge blocks ONLY.

    Forms a block-tridiagonal list of small ``(B, nr, nr)`` Schur complement blocks
    directly from per-node Hessians ``H_i`` and per-edge Jacobians ``(J_src, J_u, J_dst)``
    with **zero global dense KKT matrix**.
    """

    def __init__(self, backend: BlockLinalgBackend) -> None:
        super().__init__()
        self._backend = backend
        self._last_plan: ExecutionPlan | None = None

    @property
    def last_plan(self) -> ExecutionPlan | None:
        return self._last_plan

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

    def _reduce_block_tridiagonal(
        self,
        D: list[Any],
        L: list[Any | None],
        U: list[Any | None],
        rhs: list[Any],
        wrap: Any,
    ) -> list[Any]:
        """Solve block-tridiagonal SPD system via auto-scheduled batched odd/even reduction."""
        bk = self._backend
        unwrap = _BpOps.unwrap
        n = len(D)
        if n == 1:
            return [unwrap(bk.solve(wrap(D[0]), wrap(rhs[0])))]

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

            sol_i = unwrap(bk.solve(wrap(Hi), wrap(unwrap(bk.cat(tuple(rhs_parts), dim=-1)))))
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


__all__ = [
    "BlockCyclicElimination",
    "RiccatiBackwardPass",
]
