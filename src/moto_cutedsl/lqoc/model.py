"""Sealed node/edge-organized ``LQOCSubBlockSolver`` layer.

Zero ``torch``, zero ``cuda.bindings``, zero bare ``cute.compile``, and
**zero global dense KKT assembly**:
- Evaluates ``ProblemFormulation.funcs`` into per-node ``NodeBlock`` and per-edge
  ``EdgeBlock`` lists.
- Condenses inequality slacks/duals locally per node.
- Solves the resulting block-structured LQOC subproblem exclusively via
  ``BackwardPassBlockElimination.solve_blocks(...)`` (``RiccatiBackwardPass`` or
  ``BlockCyclicElimination``) over an injected ``BlockLinalgBackend``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from kCuteDSL.contracts import ContractBase
from kCuteDSL.types import CuteStreamLike, CuteTensorLike

from moto_cutedsl.backward_pass import RiccatiBackwardPass
from moto_cutedsl.constraint_handling import (
    BarrierUpdate,
    FractionToBoundary,
    PiqpInequality,
    PiqpParamUpdate,
    PmmEquality,
)
from moto_cutedsl.model import (
    BackwardPassBlockElimination,
    BlockLinalgBackend,
    BoundaryFunc,
    ConstraintFunc,
    CostFunc,
    DynamicsFunc,
    EdgeBlock,
    ImplicitDynamicsFunc,
    LqocEval,
    LqocStep,
    LQOCSubBlockSolver,
    NodeBlock,
    ProblemFormulation,
    TerminalCostFunc,
)
from moto_cutedsl.optimizers.results import (
    ConvergenceMetrics,
    NodeLayoutEntry,
    OptimizationResult,
)
from moto_cutedsl.optimizers.sqp import SqpIpmKernel, SqpIpmSpec
from moto_cutedsl.rollout import NullSpaceProjector


class _BackendOps(ContractBase):
    """Static helper container (avoids free-standing functions inside sealed modules)."""

    @staticmethod
    def unwrap(handle: CuteTensorLike) -> Any:
        fn = getattr(handle, "unwrap", None)
        return fn() if callable(fn) else handle

    @staticmethod
    def require_backend(backend: BlockLinalgBackend | None) -> BlockLinalgBackend:
        if backend is None:
            raise ValueError(
                "A BlockLinalgBackend implementation must be injected into the sealed LQOC solver."
            )
        return backend


@dataclass(frozen=True)
class LqocBaseState(ContractBase):
    """Shared base primal-dual state migrated between ``LQOCSubBlockSolver`` instances."""

    primal: Any
    duals_eq: Any
    slacks: Any
    duals_ineq: Any
    barrier_mu: Any
    proximal_rho: float = 1e-10
    proximal_delta: float = 1e-10
    penalty_beta: float = 10.0
    ineq_residual: Any = None
    eq_res_max: float = 0.0
    compl_max: float = 0.0


class StateMigrator(ContractBase):
    """Numerical state migration utilities across PMM, Hippo, and ImplicitPDIPM."""

    @staticmethod
    def migrate_pmm_to_ipm(state: LqocBaseState, *, eps: float = 1e-4) -> LqocBaseState:
        if state.ineq_residual is not None:
            s_new = (-state.ineq_residual).clamp_min(eps)
        else:
            s_new = state.slacks.clamp_min(eps)
        z_new = state.duals_ineq.clamp_min(eps)
        mu_new = (s_new * z_new).mean(dim=1).clamp_min(eps * eps)
        compl_max = float((s_new * z_new).abs().max().item())
        return LqocBaseState(
            primal=state.primal.clone(),
            duals_eq=state.duals_eq.clone(),
            slacks=s_new,
            duals_ineq=z_new,
            barrier_mu=mu_new,
            proximal_rho=1e-10,
            proximal_delta=1e-10,
            penalty_beta=state.penalty_beta,
            ineq_residual=state.ineq_residual.clone() if state.ineq_residual is not None else None,
            eq_res_max=state.eq_res_max,
            compl_max=compl_max,
        )

    @staticmethod
    def migrate_ipm_to_pmm(state: LqocBaseState, *, eps: float = 1e-8) -> LqocBaseState:
        mu_mean = float(state.barrier_mu.clamp_min(eps * eps).mean().item())
        sqrt_mu = mu_mean**0.5
        beta = max(1.0, min(1e4, 1.0 / max(sqrt_mu, eps)))
        prox = max(eps, min(1e-2, sqrt_mu))
        s_keep = state.slacks.clamp_min(eps)
        z_keep = state.duals_ineq.clamp_min(0.0)
        compl_max = float((s_keep * z_keep).abs().max().item())
        return LqocBaseState(
            primal=state.primal.clone(),
            duals_eq=state.duals_eq.clone(),
            slacks=s_keep,
            duals_ineq=z_keep,
            barrier_mu=state.barrier_mu.clone(),
            proximal_rho=prox,
            proximal_delta=prox,
            penalty_beta=beta,
            ineq_residual=state.ineq_residual.clone() if state.ineq_residual is not None else None,
            eq_res_max=state.eq_res_max,
            compl_max=compl_max,
        )

    @staticmethod
    def migrate(src_kind: str, dst_kind: str, state: LqocBaseState) -> LqocBaseState:
        valid = {"pmm", "hippo", "implicit_pdipm"}
        if src_kind not in valid or dst_kind not in valid:
            raise ValueError(f"Unsupported migration pair {src_kind!r} -> {dst_kind!r}")
        if src_kind == "pmm" and dst_kind in {"hippo", "implicit_pdipm"}:
            return StateMigrator.migrate_pmm_to_ipm(state)
        if src_kind in {"hippo", "implicit_pdipm"} and dst_kind == "pmm":
            return StateMigrator.migrate_ipm_to_pmm(state)
        s_keep = state.slacks.clamp_min(1e-12)
        z_keep = state.duals_ineq.clamp_min(1e-12)
        mu_keep = state.barrier_mu.clamp_min(1e-12)
        return LqocBaseState(
            primal=state.primal.clone(),
            duals_eq=state.duals_eq.clone(),
            slacks=s_keep,
            duals_ineq=z_keep,
            barrier_mu=mu_keep,
            proximal_rho=state.proximal_rho,
            proximal_delta=state.proximal_delta,
            penalty_beta=state.penalty_beta,
            ineq_residual=state.ineq_residual.clone() if state.ineq_residual is not None else None,
            eq_res_max=state.eq_res_max,
            compl_max=float((s_keep * z_keep).abs().max().item()),
        )


class _BaseFormulationLqocSolver(LQOCSubBlockSolver, ContractBase):
    """Shared node/edge block evaluation + block-elimination GPU updates."""

    def __init__(
        self,
        spec: SqpIpmSpec,
        formulation: ProblemFormulation,
        *,
        backend: BlockLinalgBackend | None = None,
        require_implicit: bool = False,
        kernel: SqpIpmKernel | None = None,
        backward_pass: BackwardPassBlockElimination | None = None,
        barrier_update: BarrierUpdate | PiqpParamUpdate | None = None,
        fraction_to_boundary: FractionToBoundary | None = None,
    ) -> None:
        super().__init__()
        spec.validate()
        self._spec = spec
        self._formulation = formulation
        self._backend = _BackendOps.require_backend(backend)
        self._kernel = kernel if kernel is not None else SqpIpmKernel(spec)
        self._backward_pass: BackwardPassBlockElimination = (
            backward_pass if backward_pass is not None else RiccatiBackwardPass(self._backend)
        )
        self._barrier: BarrierUpdate | PiqpParamUpdate = (
            barrier_update if barrier_update is not None else BarrierUpdate.from_spec(spec)
        )
        self._last_barrier_kkt_err: Any = None
        self._last_sigma_t: Any = None
        self._row_rho_vec: Any = None
        self._row_mehrotra_mask: Any = None
        self._row_mcc_mask: Any = None
        self._ftb = (
            fraction_to_boundary
            if fraction_to_boundary is not None
            else FractionToBoundary.from_spec(spec)
        )

        self._node_names = formulation.node_names()
        self._batch_size = formulation.batch_size
        self._horizon = len(self._node_names)
        b = self._batch_size
        fmap = formulation.funcs

        device: object = None
        nx_list: list[int] = []
        nu_list: list[int] = []
        neq_dyn_list: list[int] = []
        ni_list: list[int] = []
        for name in self._node_names:
            node = formulation.get_node(name)
            dyn = fmap.get(f"{name}.dynamics")
            cost = fmap.get(f"{name}.cost")
            cons = fmap.get(f"{name}.constraints")
            if require_implicit:
                if not isinstance(dyn, ImplicitDynamicsFunc):
                    raise TypeError(
                        f"formulation.funcs['{name}.dynamics'] must be ImplicitDynamicsFunc "
                        f"for {type(self).__name__}"
                    )
            elif not isinstance(dyn, (DynamicsFunc, ImplicitDynamicsFunc)):
                raise TypeError(
                    f"formulation.funcs['{name}.dynamics'] must be DynamicsFunc or "
                    "ImplicitDynamicsFunc"
                )
            if not isinstance(cost, CostFunc):
                raise TypeError(f"formulation.funcs['{name}.cost'] must be CostFunc")
            if not isinstance(cons, ConstraintFunc):
                raise TypeError(f"formulation.funcs['{name}.constraints'] must be ConstraintFunc")
            b_init = fmap.get(f"{name}.boundary_init")
            if b_init is not None:
                if not isinstance(b_init, BoundaryFunc):
                    raise TypeError(
                        f"formulation.funcs['{name}.boundary_init'] must be BoundaryFunc"
                    )
                device = self._backend.device_of(b_init.target())
            b_term = fmap.get(f"{name}.boundary_term")
            if b_term is not None:
                if not isinstance(b_term, BoundaryFunc):
                    raise TypeError(
                        f"formulation.funcs['{name}.boundary_term'] must be BoundaryFunc"
                    )
                device = self._backend.device_of(b_term.target())
            t_cost = fmap.get(f"{name}.terminal_cost")
            if t_cost is not None and not isinstance(t_cost, TerminalCostFunc):
                raise TypeError(
                    f"formulation.funcs['{name}.terminal_cost'] must be TerminalCostFunc"
                )
            nx_list.append(node.state.numel)
            nu_list.append(node.input.numel)
            neq_dyn_list.append(
                dyn.residual_spec().numel
                if isinstance(dyn, ImplicitDynamicsFunc)
                else node.state.numel
            )
            ni_list.append(cons.residual_spec().numel)

        if device is None:
            raise ValueError("ProblemFormulation must anchor at least one boundary tensor")
        self._device = device

        self._nx_term = nx_list[-1]
        self._n_states = sum(nx_list) + self._nx_term
        self._n_inputs = sum(nu_list)
        self._ny = self._n_states + self._n_inputs

        state_offset = 0
        input_offset = self._n_states
        eq_offset = 0
        ineq_offset = 0
        layouts: list[NodeLayoutEntry] = []
        self._init_anchors: dict[int, slice] = {}
        self._term_anchors: dict[int, slice] = {}

        for idx, name in enumerate(self._node_names):
            nx = nx_list[idx]
            nu = nu_list[idx]
            nr = neq_dyn_list[idx]
            ni = ni_list[idx]
            s_slice = slice(state_offset, state_offset + nx)
            u_slice = slice(input_offset, input_offset + nu)
            if f"{name}.boundary_init" in fmap:
                self._init_anchors[idx] = slice(eq_offset, eq_offset + nx)
                eq_offset += nx
            dyn_eq_slice = slice(eq_offset, eq_offset + nr)
            eq_offset += nr
            if f"{name}.boundary_term" in fmap:
                self._term_anchors[idx] = slice(eq_offset, eq_offset + nx)
                eq_offset += nx
            i_slice = slice(ineq_offset, ineq_offset + ni)
            ineq_offset += ni
            layouts.append(
                NodeLayoutEntry(
                    node_name=name,
                    state_slice=s_slice,
                    input_slice=u_slice,
                    eq_slice=dyn_eq_slice,
                    ineq_slice=i_slice,
                )
            )
            state_offset += nx
            input_offset += nu

        self._node_layouts = tuple(layouts)
        self._x_term_slice = slice(state_offset, state_offset + self._nx_term)
        self._ne = eq_offset
        self._ni = ineq_offset

        bk = self._backend
        self._y_f32: Any = bk.zeros((b * self._ny,), dtype="float32", device=device)
        self._lam_f32: Any = bk.zeros((b * self._ne,), dtype="float32", device=device)
        self._s_f32: Any = bk.ones((b * self._ni,), dtype="float32", device=device)
        self._z_f32: Any = bk.ones((b * self._ni,), dtype="float32", device=device)
        self._mu_f32: Any = bk.full((b,), float(spec.mu_init), dtype="float32", device=device)

        self._dy_f32: Any = bk.zeros((b * self._ny,), dtype="float32", device=device)
        self._dlam_f32: Any = bk.zeros((b * self._ne,), dtype="float32", device=device)
        self._ds_f32: Any = bk.zeros((b * self._ni,), dtype="float32", device=device)
        self._dz_f32: Any = bk.zeros((b * self._ni,), dtype="float32", device=device)
        self._alpha_p_f32: Any = bk.ones((b,), dtype="float32", device=device)
        self._alpha_d_f32: Any = bk.ones((b,), dtype="float32", device=device)
        self._gap_f32: Any = bk.ones((b,), dtype="float32", device=device)
        self._cost_f32: Any = bk.zeros((b,), dtype="float32", device=device)

        self._compiled_cache: object = None
        self._gpu_launches = 0
        self._inspected_nodes: tuple[str, ...] = ()

    @property
    def spec(self) -> SqpIpmSpec:
        return self._spec

    @property
    def barrier_update(self) -> BarrierUpdate | PiqpParamUpdate:
        return self._barrier

    @property
    def fraction_to_boundary(self) -> FractionToBoundary:
        return self._ftb

    @property
    def backend(self) -> BlockLinalgBackend:
        return self._backend

    def formulation(self) -> ProblemFormulation:
        return self._formulation

    def initial_state_tuple(
        self,
    ) -> tuple[CuteTensorLike, CuteTensorLike, CuteTensorLike, CuteTensorLike, CuteTensorLike]:
        return (
            self._y_f32.view(self._batch_size, self._ny),
            self._lam_f32.view(self._batch_size, self._ne),
            self._s_f32.view(self._batch_size, self._ni),
            self._z_f32.view(self._batch_size, self._ni),
            self._mu_f32,
        )

    def build_blocks(
        self,
        y_handle: CuteTensorLike,
        lam_handle: CuteTensorLike | None,
        s_handle: CuteTensorLike | None,
        z_handle: CuteTensorLike | None,
        *,
        stream: CuteStreamLike,
    ) -> tuple[list[NodeBlock], list[EdgeBlock], Any, Any]:
        """Evaluate ``formulation.funcs`` in parallel into per-node/per-edge blocks."""
        cu_stream = self._backend.current_stream(stream)
        b = self._batch_size
        dev = self._device
        bk = self._backend
        unwrap = _BackendOps.unwrap
        wrap: Any = type(y_handle)
        fmap = self._formulation.funcs

        y_t = unwrap(y_handle)
        lam_t = unwrap(lam_handle) if lam_handle is not None else y_t.new_zeros((b, self._ne))
        s_t = unwrap(s_handle) if s_handle is not None else y_t.new_ones((b, self._ni))
        z_t = unwrap(z_handle) if z_handle is not None else y_t.new_ones((b, self._ni))

        node_names = self._formulation.node_names()
        for name in node_names:
            _ = self._formulation.neighbors(name)
            _ = self._formulation.predecessors(name)
        _ = self._formulation.has_cycle()
        self._inspected_nodes = node_names

        node_blocks: list[NodeBlock] = []
        edge_blocks: list[EdgeBlock] = []
        lam_init: Any = None
        lam_term: Any = None
        r_term_last: Any = None
        has_term_last = False
        Q_term_last: Any = None
        q_term_last: Any = None
        cost_term_last: Any = None

        for idx, (name, layout) in enumerate(zip(node_names, self._node_layouts, strict=True)):
            xs = layout.state_slice
            us = layout.input_slice
            xs_next = (
                self._node_layouts[idx + 1].state_slice
                if idx + 1 < self._horizon
                else self._x_term_slice
            )

            x_t = y_t[:, xs]
            u_t = y_t[:, us]
            x_next = y_t[:, xs_next]
            nx = int(x_t.shape[1])
            nu = int(u_t.shape[1])
            n_in = layout.ineq_slice.stop - layout.ineq_slice.start
            eye_x = unwrap(bk.eye(nx, dtype="float64", device=dev)).unsqueeze(0)

            has_init = idx in self._init_anchors
            r_init: Any = None
            if has_init:
                b_init = fmap[f"{name}.boundary_init"]
                assert isinstance(b_init, BoundaryFunc)
                x_init = unwrap(b_init.target())
                r_init = x_t - x_init.to(x_t.dtype)
                lam_init = lam_t[:, self._init_anchors[idx]]

            dyn = fmap[f"{name}.dynamics"]
            if isinstance(dyn, ImplicitDynamicsFunc):
                nr = layout.eq_slice.stop - layout.eq_slice.start
                nx_next = int(x_next.shape[1])
                r_dyn: Any = bk.zeros((b, nr), dtype="float64", device=dev)
                jac_x: Any = bk.zeros((b, nr, nx), dtype="float64", device=dev)
                jac_u: Any = bk.zeros((b, nr, nu), dtype="float64", device=dev)
                jac_next: Any = bk.zeros((b, nr, nx_next), dtype="float64", device=dev)
                dyn.eval_and_linearize(
                    wrap(x_t),
                    wrap(u_t),
                    wrap(x_next),
                    dyn.params(),
                    r_dyn,
                    jac_x,
                    jac_u,
                    jac_next,
                    stream=cu_stream,
                )
                e_res = unwrap(r_dyn)
                e_jx = unwrap(jac_x)
                e_ju = unwrap(jac_u)
                e_jn = unwrap(jac_next)
            else:
                assert isinstance(dyn, DynamicsFunc)
                f_next: Any = bk.zeros((b, nx), dtype="float64", device=dev)
                jac_x = bk.zeros((b, nx, nx), dtype="float64", device=dev)
                jac_u = bk.zeros((b, nx, nu), dtype="float64", device=dev)
                dyn.eval_and_linearize(wrap(x_t), wrap(u_t), f_next, jac_x, jac_u, stream=cu_stream)
                e_res = x_next - unwrap(f_next)
                e_jx = -unwrap(jac_x)
                e_ju = -unwrap(jac_u)
                e_jn = eye_x.expand(b, nx, nx).clone()

            dst_name = node_names[idx + 1] if idx + 1 < self._horizon else f"{name}_term"
            edge_blocks.append(
                EdgeBlock(
                    src=name,
                    dst=dst_name,
                    lam=lam_t[:, layout.eq_slice],
                    res=e_res,
                    J_src=e_jx,
                    J_u=e_ju,
                    J_dst=e_jn,
                )
            )

            cons = fmap[f"{name}.constraints"]
            assert isinstance(cons, ConstraintFunc)
            c_i: Any = bk.zeros((b, n_in), dtype="float64", device=dev)
            ji_x: Any = bk.zeros((b, n_in, nx), dtype="float64", device=dev)
            ji_u: Any = bk.zeros((b, n_in, nu), dtype="float64", device=dev)
            cons.eval_and_linearize(wrap(x_t), wrap(u_t), c_i, ji_x, ji_u, stream=cu_stream)

            cost_fn = fmap[f"{name}.cost"]
            assert isinstance(cost_fn, CostFunc)
            cost_t: Any = bk.zeros((b,), dtype="float64", device=dev)
            gx_t: Any = bk.zeros((b, nx), dtype="float64", device=dev)
            gu_t: Any = bk.zeros((b, nu), dtype="float64", device=dev)
            hx_t: Any = bk.zeros((b, nx, nx), dtype="float64", device=dev)
            hu_t: Any = bk.zeros((b, nu, nu), dtype="float64", device=dev)
            cost_fn.eval_quad(
                wrap(x_t), wrap(u_t), cost_t, gx_t, gu_t, hx_t, hu_t, stream=cu_stream
            )

            node_blocks.append(
                NodeBlock(
                    node_name=name,
                    x=x_t,
                    u=u_t,
                    s=s_t[:, layout.ineq_slice],
                    z=z_t[:, layout.ineq_slice],
                    Q=unwrap(hx_t),
                    R=unwrap(hu_t),
                    M=y_t.new_zeros((b, nx, nu)),
                    q=unwrap(gx_t),
                    r=unwrap(gu_t),
                    c_ineq=unwrap(c_i),
                    C_x=unwrap(ji_x),
                    C_u=unwrap(ji_u),
                    cost=unwrap(cost_t),
                    has_init_anchor=has_init,
                    r_init=r_init,
                )
            )

            if idx in self._term_anchors:
                b_term = fmap[f"{name}.boundary_term"]
                assert isinstance(b_term, BoundaryFunc)
                x_goal = unwrap(b_term.target())
                has_term_last = True
                r_term_last = x_next - x_goal.to(x_next.dtype)
                lam_term = lam_t[:, self._term_anchors[idx]]

            t_cost_fn = fmap.get(f"{name}.terminal_cost")
            if t_cost_fn is not None:
                assert isinstance(t_cost_fn, TerminalCostFunc)
                tc: Any = bk.zeros((b,), dtype="float64", device=dev)
                tg: Any = bk.zeros((b, nx), dtype="float64", device=dev)
                th: Any = bk.zeros((b, nx, nx), dtype="float64", device=dev)
                t_cost_fn.eval_quad(wrap(x_next), tc, tg, th, stream=cu_stream)
                cost_term_last = unwrap(tc)
                q_term_last = unwrap(tg)
                Q_term_last = unwrap(th)

        x_term = y_t[:, self._x_term_slice]
        nx_term = int(x_term.shape[1])
        node_blocks.append(
            NodeBlock(
                node_name=f"{node_names[-1]}_term",
                x=x_term,
                u=None,
                s=y_t.new_zeros((b, 0)),
                z=y_t.new_zeros((b, 0)),
                Q=Q_term_last if Q_term_last is not None else y_t.new_zeros((b, nx_term, nx_term)),
                R=None,
                M=None,
                q=q_term_last if q_term_last is not None else y_t.new_zeros((b, nx_term)),
                r=None,
                c_ineq=y_t.new_zeros((b, 0)),
                C_x=y_t.new_zeros((b, 0, nx_term)),
                C_u=y_t.new_zeros((b, 0, 0)),
                cost=cost_term_last if cost_term_last is not None else y_t.new_zeros((b,)),
                has_term_anchor=has_term_last,
                r_term=r_term_last,
            )
        )
        return node_blocks, edge_blocks, lam_init, lam_term

    def _stationarity_per_node(
        self,
        nodes: list[NodeBlock],
        edges: list[EdgeBlock],
        lam_init: Any,
        lam_term: Any,
    ) -> list[tuple[Any, Any]]:
        """Compute local stationarity residuals ``(r_x_i, r_u_i)`` (batched when homogeneous)."""
        bk = self._backend
        unwrap = _BackendOps.unwrap
        wrap: Any = type(self._y_f32)
        horizon = len(edges)
        if horizon > 0:
            nx0 = int(nodes[0].q.shape[1])
            nu0 = int(nodes[0].r.shape[1]) if nodes[0].r is not None else 0
            nc0 = int(nodes[0].z.shape[1])
            homog = (
                nu0 > 0
                and all(
                    nd.r is not None
                    and int(nd.q.shape[1]) == nx0
                    and int(nd.r.shape[1]) == nu0
                    and int(nd.z.shape[1]) == nc0
                    for nd in nodes[:horizon]
                )
                and int(nodes[horizon].q.shape[1]) == nx0
                and all(int(e.lam.shape[1]) == nx0 for e in edges)
            )
            if homog:
                batch = int(nodes[0].q.shape[0])
                bt = batch * horizon
                rx_s = unwrap(
                    bk.cat(tuple(wrap(n.q.unsqueeze(1)) for n in nodes[:horizon]), dim=1)
                ).clone()
                ru_s = unwrap(
                    bk.cat(tuple(wrap(n.r.unsqueeze(1)) for n in nodes[:horizon]), dim=1)
                ).clone()
                if nodes[0].has_init_anchor and lam_init is not None:
                    rx_s[:, 0] = rx_s[:, 0] + lam_init
                lam_all = unwrap(
                    bk.cat(tuple(wrap(e.lam.unsqueeze(1)) for e in edges), dim=1)
                ).reshape(bt, nx0, 1)
                jsrc_t = (
                    unwrap(bk.cat(tuple(wrap(e.J_src.unsqueeze(1)) for e in edges), dim=1))
                    .reshape(bt, nx0, nx0)
                    .transpose(-1, -2)
                )
                ju_t = (
                    unwrap(bk.cat(tuple(wrap(e.J_u.unsqueeze(1)) for e in edges), dim=1))
                    .reshape(bt, nx0, nu0)
                    .transpose(-1, -2)
                )
                rx_s = rx_s + unwrap(bk.bmm(wrap(jsrc_t), wrap(lam_all))).squeeze(-1).reshape(
                    batch, horizon, nx0
                )
                ru_s = ru_s + unwrap(bk.bmm(wrap(ju_t), wrap(lam_all))).squeeze(-1).reshape(
                    batch, horizon, nu0
                )
                jdst_t = (
                    unwrap(bk.cat(tuple(wrap(e.J_dst.unsqueeze(1)) for e in edges), dim=1))
                    .reshape(bt, nx0, nx0)
                    .transpose(-1, -2)
                )
                in_contrib = (
                    unwrap(bk.bmm(wrap(jdst_t), wrap(lam_all)))
                    .squeeze(-1)
                    .reshape(batch, horizon, nx0)
                )
                if horizon > 1:
                    rx_s[:, 1:] = rx_s[:, 1:] + in_contrib[:, : horizon - 1]
                if nc0 > 0:
                    z_s = unwrap(
                        bk.cat(tuple(wrap(n.z.unsqueeze(1)) for n in nodes[:horizon]), dim=1)
                    ).reshape(bt, nc0, 1)
                    cx_t = (
                        unwrap(
                            bk.cat(tuple(wrap(n.C_x.unsqueeze(1)) for n in nodes[:horizon]), dim=1)
                        )
                        .reshape(bt, nc0, nx0)
                        .transpose(-1, -2)
                    )
                    cu_t = (
                        unwrap(
                            bk.cat(tuple(wrap(n.C_u.unsqueeze(1)) for n in nodes[:horizon]), dim=1)
                        )
                        .reshape(bt, nc0, nu0)
                        .transpose(-1, -2)
                    )
                    rx_s = rx_s + unwrap(bk.bmm(wrap(cx_t), wrap(z_s))).squeeze(-1).reshape(
                        batch, horizon, nx0
                    )
                    ru_s = ru_s + unwrap(bk.bmm(wrap(cu_t), wrap(z_s))).squeeze(-1).reshape(
                        batch, horizon, nu0
                    )
                nd_last = nodes[horizon]
                rx_last = nd_last.q.clone() + in_contrib[:, horizon - 1]
                if nd_last.has_term_anchor and lam_term is not None:
                    rx_last = rx_last + lam_term
                if int(nd_last.z.shape[1]) > 0:
                    rx_last = rx_last + unwrap(
                        bk.bmm(wrap(nd_last.C_x.transpose(-1, -2)), wrap(nd_last.z.unsqueeze(-1)))
                    ).squeeze(-1)
                    out_h = [(rx_s[:, t], ru_s[:, t]) for t in range(horizon)]
                    out_h.append((rx_last, None))
                    return out_h
                out_h = [(rx_s[:, t], ru_s[:, t]) for t in range(horizon)]
                out_h.append((rx_last, None))
                return out_h
        out: list[tuple[Any, Any]] = []
        for i, node in enumerate(nodes):
            rx = node.q.clone()
            ru: Any = node.r.clone() if node.r is not None else None
            if node.has_init_anchor and lam_init is not None:
                rx = rx + lam_init
            if node.has_term_anchor and lam_term is not None:
                rx = rx + lam_term
            if i < horizon:
                e_out = edges[i]
                rx = rx + unwrap(
                    bk.bmm(wrap(e_out.J_src.transpose(-1, -2)), wrap(e_out.lam.unsqueeze(-1)))
                ).squeeze(-1)
                if ru is not None:
                    ru = ru + unwrap(
                        bk.bmm(wrap(e_out.J_u.transpose(-1, -2)), wrap(e_out.lam.unsqueeze(-1)))
                    ).squeeze(-1)
            if i > 0:
                e_in = edges[i - 1]
                rx = rx + unwrap(
                    bk.bmm(wrap(e_in.J_dst.transpose(-1, -2)), wrap(e_in.lam.unsqueeze(-1)))
                ).squeeze(-1)
            if int(node.z.shape[1]) > 0:
                rx = rx + unwrap(
                    bk.bmm(wrap(node.C_x.transpose(-1, -2)), wrap(node.z.unsqueeze(-1)))
                ).squeeze(-1)
                if ru is not None:
                    ru = ru + unwrap(
                        bk.bmm(wrap(node.C_u.transpose(-1, -2)), wrap(node.z.unsqueeze(-1)))
                    ).squeeze(-1)
            out.append((rx, ru))
        return out

    def _eval_at(
        self,
        y_t: Any,
        lam_t: Any,
        s_t: Any,
        z_t: Any,
        mu_t: Any,
        stream: CuteStreamLike,
    ) -> tuple[LqocEval, Any]:
        wrap: Any = type(self._y_f32)
        nodes, edges, lam_init, lam_term = self.build_blocks(
            wrap(y_t), wrap(lam_t), wrap(s_t), wrap(z_t), stream=stream
        )
        stat_list = self._stationarity_per_node(nodes, edges, lam_init, lam_term)

        total_cost = nodes[0].cost.clone()
        for node in nodes[1:]:
            total_cost = total_cost + node.cost

        eq_l1_t = y_t.new_zeros((self._batch_size,))
        max_eq = 0.0
        for e in edges:
            eq_l1_t = eq_l1_t + e.res.abs().sum(dim=1)
            max_eq = max(max_eq, float(e.res.abs().max().item()))
        if nodes[0].has_init_anchor:
            eq_l1_t = eq_l1_t + nodes[0].r_init.abs().sum(dim=1)
            max_eq = max(max_eq, float(nodes[0].r_init.abs().max().item()))
        if nodes[-1].has_term_anchor:
            eq_l1_t = eq_l1_t + nodes[-1].r_term.abs().sum(dim=1)
            max_eq = max(max_eq, float(nodes[-1].r_term.abs().max().item()))

        ineq_l1_t = y_t.new_zeros((self._batch_size,))
        max_ineq = float("-inf")
        max_stat = 0.0
        for (rx, ru), node in zip(stat_list, nodes, strict=True):
            max_stat = max(max_stat, float(rx.abs().max().item()))
            if ru is not None:
                max_stat = max(max_stat, float(ru.abs().max().item()))
            if int(node.c_ineq.shape[1]) > 0:
                ineq_l1_t = ineq_l1_t + node.c_ineq.clamp_min(0.0).sum(dim=1)
                max_ineq = max(max_ineq, float(node.c_ineq.max().item()))
        if max_ineq == float("-inf"):
            max_ineq = 0.0

        s_pos = s_t.clamp_min(1e-12)
        compl = s_t * z_t
        barrier_term = -(mu_t.unsqueeze(-1) * s_pos.log()).sum(dim=1)
        barrier_obj = float((total_cost + barrier_term).mean().item())
        metrics = LqocEval(
            cost=float(total_cost.mean().item()),
            barrier_obj=barrier_obj,
            eq_l1=float(eq_l1_t.mean().item()),
            ineq_l1=float(ineq_l1_t.mean().item()),
            max_eq_res=max_eq,
            max_ineq_viol=max_ineq,
            min_slack=float(s_t.min().item()),
            min_dual_ineq=float(z_t.min().item()),
            max_compl=float(compl.abs().max().item()),
            max_stat_res=max_stat,
        )
        return metrics, total_cost

    def evaluate_current(self, *, stream: CuteStreamLike) -> LqocEval:
        cu_stream = self._backend.current_stream(stream)
        b, ny, ne, ni = self._batch_size, self._ny, self._ne, self._ni
        metrics, total_cost = self._eval_at(
            self._y_f32.unwrap().view(b, ny).double(),
            self._lam_f32.unwrap().view(b, ne).double(),
            self._s_f32.unwrap().view(b, ni).double(),
            self._z_f32.unwrap().view(b, ni).double(),
            self._mu_f32.unwrap().double(),
            cu_stream,
        )
        self._cost_f32.unwrap().copy_(total_cost.float())
        return metrics

    def evaluate_trial(
        self,
        step: LqocStep,
        alpha_p: float,
        alpha_d: float,
        *,
        stream: CuteStreamLike,
    ) -> LqocEval:
        cu_stream = self._backend.current_stream(stream)
        b, ny, ne, ni = self._batch_size, self._ny, self._ne, self._ni
        y = self._y_f32.unwrap().view(b, ny).double() + alpha_p * _BackendOps.unwrap(step.dy)
        lam = self._lam_f32.unwrap().view(b, ne).double() + alpha_d * _BackendOps.unwrap(step.dlam)
        s = (
            self._s_f32.unwrap().view(b, ni).double() + alpha_p * _BackendOps.unwrap(step.ds)
        ).clamp_min(1e-12)
        z = (
            self._z_f32.unwrap().view(b, ni).double() + alpha_d * _BackendOps.unwrap(step.dz)
        ).clamp_min(1e-12)
        mu = self._mu_f32.unwrap().double()
        metrics, _ = self._eval_at(y, lam, s, z, mu, cu_stream)
        return metrics

    def _condense_nodes(
        self,
        nodes: list[NodeBlock],
        stat_list: list[tuple[Any, Any]],
        r_c_list: list[Any],
    ) -> list[NodeBlock]:
        """Condense inequality slacks/duals locally (batched ``(B*T)`` when homogeneous)."""
        bk = self._backend
        unwrap = _BackendOps.unwrap
        wrap: Any = type(self._y_f32)
        horizon = len(nodes) - 1
        if horizon > 0:
            nx0 = int(nodes[0].Q.shape[1])
            nu0 = int(nodes[0].R.shape[1]) if nodes[0].R is not None else 0
            nc0 = int(nodes[0].s.shape[1])
            homog = (
                nu0 > 0
                and nc0 > 0
                and all(
                    n.R is not None
                    and n.M is not None
                    and stat_list[i][1] is not None
                    and int(n.Q.shape[1]) == nx0
                    and int(n.R.shape[1]) == nu0
                    and int(n.s.shape[1]) == nc0
                    for i, n in enumerate(nodes[:horizon])
                )
            )
            if homog:
                batch = int(nodes[0].Q.shape[0])
                bt = batch * horizon
                q_s = unwrap(
                    bk.cat(tuple(wrap(n.Q.unsqueeze(1)) for n in nodes[:horizon]), dim=1)
                ).reshape(bt, nx0, nx0)
                r_s = unwrap(
                    bk.cat(tuple(wrap(n.R.unsqueeze(1)) for n in nodes[:horizon]), dim=1)
                ).reshape(bt, nu0, nu0)
                m_s = unwrap(
                    bk.cat(tuple(wrap(n.M.unsqueeze(1)) for n in nodes[:horizon]), dim=1)
                ).reshape(bt, nx0, nu0)
                rx_s = unwrap(
                    bk.cat(tuple(wrap(stat_list[i][0].unsqueeze(1)) for i in range(horizon)), dim=1)
                ).reshape(bt, nx0)
                ru_s = unwrap(
                    bk.cat(tuple(wrap(stat_list[i][1].unsqueeze(1)) for i in range(horizon)), dim=1)
                ).reshape(bt, nu0)
                s_s = unwrap(
                    bk.cat(tuple(wrap(n.s.unsqueeze(1)) for n in nodes[:horizon]), dim=1)
                ).reshape(bt, nc0)
                z_s = unwrap(
                    bk.cat(tuple(wrap(n.z.unsqueeze(1)) for n in nodes[:horizon]), dim=1)
                ).reshape(bt, nc0)
                c_s = unwrap(
                    bk.cat(tuple(wrap(n.c_ineq.unsqueeze(1)) for n in nodes[:horizon]), dim=1)
                ).reshape(bt, nc0)
                rc_s = unwrap(
                    bk.cat(tuple(wrap(r_c_list[i].unsqueeze(1)) for i in range(horizon)), dim=1)
                ).reshape(bt, nc0)
                cx_s = unwrap(
                    bk.cat(tuple(wrap(n.C_x.unsqueeze(1)) for n in nodes[:horizon]), dim=1)
                ).reshape(bt, nc0, nx0)
                cu_s = unwrap(
                    bk.cat(tuple(wrap(n.C_u.unsqueeze(1)) for n in nodes[:horizon]), dim=1)
                ).reshape(bt, nc0, nu0)
                if self._row_rho_vec is not None:
                    rho_row = self._row_rho_vec.to(device=s_s.device, dtype=s_s.dtype).unsqueeze(0)
                    denom = s_s + rho_row * z_s
                else:
                    denom = s_s
                sigma = (z_s / denom).unsqueeze(1)
                rhs_in = ((z_s * (c_s + s_s) - rc_s) / denom).unsqueeze(-1)
                cx_t = cx_s.transpose(-1, -2)
                cu_t = cu_s.transpose(-1, -2)
                q_eff = (q_s + unwrap(bk.bmm(wrap(cx_t * sigma), wrap(cx_s)))).reshape(
                    batch, horizon, nx0, nx0
                )
                r_eff = (r_s + unwrap(bk.bmm(wrap(cu_t * sigma), wrap(cu_s)))).reshape(
                    batch, horizon, nu0, nu0
                )
                m_eff = (m_s + unwrap(bk.bmm(wrap(cx_t * sigma), wrap(cu_s)))).reshape(
                    batch, horizon, nx0, nu0
                )
                qv_eff = (rx_s + unwrap(bk.bmm(wrap(cx_t), wrap(rhs_in))).squeeze(-1)).reshape(
                    batch, horizon, nx0
                )
                rv_eff = (ru_s + unwrap(bk.bmm(wrap(cu_t), wrap(rhs_in))).squeeze(-1)).reshape(
                    batch, horizon, nu0
                )
                condensed_b: list[NodeBlock] = [
                    NodeBlock(
                        node_name=nodes[i].node_name,
                        x=nodes[i].x,
                        u=nodes[i].u,
                        s=nodes[i].s,
                        z=nodes[i].z,
                        Q=q_eff[:, i],
                        R=r_eff[:, i],
                        M=m_eff[:, i],
                        q=qv_eff[:, i],
                        r=rv_eff[:, i],
                        c_ineq=nodes[i].c_ineq,
                        C_x=nodes[i].C_x,
                        C_u=nodes[i].C_u,
                        cost=nodes[i].cost,
                        has_init_anchor=nodes[i].has_init_anchor,
                        r_init=nodes[i].r_init,
                        has_term_anchor=nodes[i].has_term_anchor,
                        r_term=nodes[i].r_term,
                    )
                    for i in range(horizon)
                ]
                # Terminal node (1 block)
                nt = nodes[horizon]
                qt_e, qvt_e = nt.Q, stat_list[horizon][0]
                if int(nt.s.shape[1]) > 0:
                    sig_t = (nt.z / nt.s).unsqueeze(1)
                    rh_t = ((nt.z * (nt.c_ineq + nt.s) - r_c_list[horizon]) / nt.s).unsqueeze(-1)
                    cxt_t = nt.C_x.transpose(-1, -2)
                    qt_e = qt_e + unwrap(bk.bmm(wrap(cxt_t * sig_t), wrap(nt.C_x)))
                    qvt_e = qvt_e + unwrap(bk.bmm(wrap(cxt_t), wrap(rh_t))).squeeze(-1)
                condensed_b.append(
                    NodeBlock(
                        node_name=nt.node_name,
                        x=nt.x,
                        u=nt.u,
                        s=nt.s,
                        z=nt.z,
                        Q=qt_e,
                        R=nt.R,
                        M=nt.M,
                        q=qvt_e,
                        r=stat_list[horizon][1],
                        c_ineq=nt.c_ineq,
                        C_x=nt.C_x,
                        C_u=nt.C_u,
                        cost=nt.cost,
                        has_init_anchor=nt.has_init_anchor,
                        r_init=nt.r_init,
                        has_term_anchor=nt.has_term_anchor,
                        r_term=nt.r_term,
                    )
                )
                return condensed_b
        condensed: list[NodeBlock] = []
        for node, (rx, ru), r_c in zip(nodes, stat_list, r_c_list, strict=True):
            Q_eff = node.Q
            R_eff = node.R
            M_eff = node.M
            q_eff = rx
            r_eff = ru
            if int(node.s.shape[1]) > 0:
                if self._row_rho_vec is not None and int(self._row_rho_vec.shape[0]) == int(
                    node.s.shape[1]
                ):
                    rho_row = self._row_rho_vec.to(
                        device=node.s.device, dtype=node.s.dtype
                    ).unsqueeze(0)
                    denom = node.s + rho_row * node.z
                else:
                    denom = node.s
                sigma = node.z / denom
                r_p = node.c_ineq + node.s
                rhs_in = (node.z * r_p - r_c) / denom
                cx_t = node.C_x.transpose(-1, -2)
                cu_t = node.C_u.transpose(-1, -2)
                Q_eff = Q_eff + unwrap(bk.bmm(wrap(cx_t * sigma.unsqueeze(1)), wrap(node.C_x)))
                q_eff = q_eff + unwrap(bk.bmm(wrap(cx_t), wrap(rhs_in.unsqueeze(-1)))).squeeze(-1)
                if R_eff is not None and r_eff is not None and M_eff is not None:
                    R_eff = R_eff + unwrap(bk.bmm(wrap(cu_t * sigma.unsqueeze(1)), wrap(node.C_u)))
                    M_eff = M_eff + unwrap(bk.bmm(wrap(cx_t * sigma.unsqueeze(1)), wrap(node.C_u)))
                    r_eff = r_eff + unwrap(bk.bmm(wrap(cu_t), wrap(rhs_in.unsqueeze(-1)))).squeeze(
                        -1
                    )
            condensed.append(
                NodeBlock(
                    node_name=node.node_name,
                    x=node.x,
                    u=node.u,
                    s=node.s,
                    z=node.z,
                    Q=Q_eff,
                    R=R_eff,
                    M=M_eff,
                    q=q_eff,
                    r=r_eff,
                    c_ineq=node.c_ineq,
                    C_x=node.C_x,
                    C_u=node.C_u,
                    cost=node.cost,
                    has_init_anchor=node.has_init_anchor,
                    r_init=node.r_init,
                    has_term_anchor=node.has_term_anchor,
                    r_term=node.r_term,
                )
            )
        return condensed

    def _recover_ineq_steps(
        self,
        nodes: list[NodeBlock],
        node_steps: list[tuple[Any, Any]],
        r_c_list: list[Any],
    ) -> tuple[list[Any], list[Any]]:
        """Recover ``(ds_i, dz_i)`` locally (batched ``(B*T)`` when homogeneous)."""
        bk = self._backend
        unwrap = _BackendOps.unwrap
        wrap: Any = type(self._y_f32)
        horizon = len(nodes) - 1
        if horizon > 0:
            nx0 = int(nodes[0].x.shape[1])
            nc0 = int(nodes[0].s.shape[1])
            nu0 = int(node_steps[0][1].shape[1]) if node_steps[0][1] is not None else 0
            homog = (
                nc0 > 0
                and nu0 > 0
                and all(
                    node_steps[i][1] is not None
                    and int(n.s.shape[1]) == nc0
                    and int(n.x.shape[1]) == nx0
                    and int(node_steps[i][1].shape[1]) == nu0
                    for i, n in enumerate(nodes[:horizon])
                )
            )
            if homog:
                batch = int(nodes[0].x.shape[0])
                bt = batch * horizon
                s_s = unwrap(
                    bk.cat(tuple(wrap(n.s.unsqueeze(1)) for n in nodes[:horizon]), dim=1)
                ).reshape(bt, nc0)
                z_s = unwrap(
                    bk.cat(tuple(wrap(n.z.unsqueeze(1)) for n in nodes[:horizon]), dim=1)
                ).reshape(bt, nc0)
                c_s = unwrap(
                    bk.cat(tuple(wrap(n.c_ineq.unsqueeze(1)) for n in nodes[:horizon]), dim=1)
                ).reshape(bt, nc0)
                rc_s = unwrap(
                    bk.cat(tuple(wrap(r_c_list[i].unsqueeze(1)) for i in range(horizon)), dim=1)
                ).reshape(bt, nc0)
                cx_s = unwrap(
                    bk.cat(tuple(wrap(n.C_x.unsqueeze(1)) for n in nodes[:horizon]), dim=1)
                ).reshape(bt, nc0, nx0)
                cu_s = unwrap(
                    bk.cat(tuple(wrap(n.C_u.unsqueeze(1)) for n in nodes[:horizon]), dim=1)
                ).reshape(bt, nc0, nu0)
                dx_s = unwrap(
                    bk.cat(
                        tuple(wrap(node_steps[i][0].unsqueeze(1)) for i in range(horizon)), dim=1
                    )
                ).reshape(bt, nx0, 1)
                du_s = unwrap(
                    bk.cat(
                        tuple(wrap(node_steps[i][1].unsqueeze(1)) for i in range(horizon)), dim=1
                    )
                ).reshape(bt, nu0, 1)
                cdy = unwrap(bk.bmm(wrap(cx_s), wrap(dx_s))).squeeze(-1) + unwrap(
                    bk.bmm(wrap(cu_s), wrap(du_s))
                ).squeeze(-1)
                ds_all = (-(c_s + s_s) - cdy).reshape(batch, horizon, nc0)
                dz_all = ((-rc_s - z_s * ds_all.reshape(bt, nc0)) / s_s).reshape(
                    batch, horizon, nc0
                )
                ds_out = [ds_all[:, i] for i in range(horizon)]
                dz_out = [dz_all[:, i] for i in range(horizon)]
                nt = nodes[horizon]
                if int(nt.s.shape[1]) > 0:
                    cdy_t = unwrap(
                        bk.bmm(wrap(nt.C_x), wrap(node_steps[horizon][0].unsqueeze(-1)))
                    ).squeeze(-1)
                    ds_t = -(nt.c_ineq + nt.s) - cdy_t
                    dz_t = (-r_c_list[horizon] - nt.z * ds_t) / nt.s
                    ds_out.append(ds_t)
                    dz_out.append(dz_t)
                return ds_out, dz_out
        ds_list: list[Any] = []
        dz_list: list[Any] = []
        for node, (dx, du), r_c in zip(nodes, node_steps, r_c_list, strict=True):
            if int(node.s.shape[1]) == 0:
                continue
            r_p = node.c_ineq + node.s
            cdy = unwrap(bk.bmm(wrap(node.C_x), wrap(dx.unsqueeze(-1)))).squeeze(-1)
            if du is not None:
                cdy = cdy + unwrap(bk.bmm(wrap(node.C_u), wrap(du.unsqueeze(-1)))).squeeze(-1)
            ds_i = -r_p - cdy
            dz_i = (-r_c - node.z * ds_i) / node.s
            ds_list.append(ds_i)
            dz_list.append(dz_i)
        return ds_list, dz_list

    def _pack_step(
        self,
        nodes: list[NodeBlock],
        node_steps: list[tuple[Any, Any]],
        edge_dlams: list[Any],
        dlam_init: Any,
        dlam_term: Any,
        ds_list: list[Any],
        dz_list: list[Any],
        s_flat: Any,
        z_flat: Any,
    ) -> LqocStep:
        wrap: Any = type(self._y_f32)
        unwrap = _BackendOps.unwrap
        b = self._batch_size
        dy = s_flat.new_zeros((b, self._ny))
        dlam = s_flat.new_zeros((b, self._ne))
        ds = unwrap(self._backend.cat(tuple(wrap(t) for t in ds_list), dim=-1))
        dz = unwrap(self._backend.cat(tuple(wrap(t) for t in dz_list), dim=-1))

        d_dir = s_flat.new_zeros((b,))
        for idx, layout in enumerate(self._node_layouts):
            dx_i, du_i = node_steps[idx]
            node = nodes[idx]
            dy[:, layout.state_slice] = dx_i
            dy[:, layout.input_slice] = du_i
            d_dir = d_dir + (node.q * dx_i).sum(dim=1) + (node.r * du_i).sum(dim=1)
            dlam[:, layout.eq_slice] = edge_dlams[idx]
            if idx in self._init_anchors and dlam_init is not None:
                dlam[:, self._init_anchors[idx]] = dlam_init
            if idx in self._term_anchors and dlam_term is not None:
                dlam[:, self._term_anchors[idx]] = dlam_term
        dx_term, _ = node_steps[-1]
        dy[:, self._x_term_slice] = dx_term
        d_dir = d_dir + (nodes[-1].q * dx_term).sum(dim=1)

        ap, ad = self._ftb.step_sizes(s_flat, z_flat, ds, dz)
        s_pred = (s_flat + ap.unsqueeze(-1) * ds).clamp_min(1e-12)
        z_pred = (z_flat + ad.unsqueeze(-1) * dz).clamp_min(1e-12)
        comp_gap = (s_pred * z_pred).sum(dim=1) / float(self._ni)
        return LqocStep(
            dy=wrap(dy),
            dlam=wrap(dlam),
            ds=wrap(ds),
            dz=wrap(dz),
            alpha_p_max=wrap(ap),
            alpha_d_max=wrap(ad),
            comp_gap=wrap(comp_gap),
            directional_deriv=float(d_dir.mean().item()),
        )

    def _compute_barrier_kkt_err(
        self,
        nodes: list[NodeBlock],
        edges: list[EdgeBlock],
        stat_list: list[tuple[Any, Any]],
        mu: Any,
    ) -> Any:
        """Compute per-batch barrier KKT error ``E_mu`` on GPU without host syncs."""
        err = mu.new_zeros((self._batch_size,))
        for n, (gx, gu) in zip(nodes, stat_list, strict=True):
            err = err.maximum(gx.abs().amax(dim=1))
            if gu is not None:
                err = err.maximum(gu.abs().amax(dim=1))
            if n.r_init is not None:
                err = err.maximum(n.r_init.abs().amax(dim=1))
            if n.r_term is not None:
                err = err.maximum(n.r_term.abs().amax(dim=1))
            if int(n.c_ineq.shape[1]) > 0:
                ineq_res = (n.c_ineq + n.s).abs().amax(dim=1)
                compl_res = (n.s * n.z - mu.unsqueeze(-1)).abs().amax(dim=1)
                err = err.maximum(ineq_res).maximum(compl_res)
        for e in edges:
            if int(e.res.shape[1]) > 0:
                err = err.maximum(e.res.abs().amax(dim=1))
        return err

    def _mcc_steps(self) -> int:
        return int(self._barrier.mcc_steps())

    def _run_gondzio_mcc(
        self,
        nodes: list[NodeBlock],
        edges: list[EdgeBlock],
        stat_list: list[tuple[Any, Any]],
        s: Any,
        z: Any,
        mu_corr: Any,
        r_c_list: list[Any],
        step_tuple: tuple[list[tuple[Any, Any]], list[Any], Any, Any],
        saved_factors: Any,
        eq_handler: Any,
        cu_stream: CuteStreamLike,
    ) -> tuple[tuple[list[tuple[Any, Any]], list[Any], Any, Any], list[Any]]:
        """Run up to ``mcc_steps()`` branchless, zero-sync Gondzio MCC corrections.

        100% ``SYNCS=0`` / CUDA-Graph capture safe: zero ``.item()``, zero early ``break``,
        independent per-batch acceptance via ``Tensor.where``.
        """
        max_corr = self._mcc_steps()
        if max_corr <= 0:
            return step_tuple, r_c_list
        wrap: Any = type(self._y_f32)
        unwrap = _BackendOps.unwrap
        beta_min = float(getattr(self._barrier, "beta_min", 0.1))
        beta_max = float(getattr(self._barrier, "beta_max", 10.0))
        gamma_mcc = float(getattr(self._barrier, "gamma_mcc", 0.1))
        lo = (beta_min * mu_corr).unsqueeze(-1)
        hi = (beta_max * mu_corr).unsqueeze(-1)

        cur_step = step_tuple
        cur_rc = r_c_list
        ds_l, dz_l = self._recover_ineq_steps(nodes, cur_step[0], cur_rc)
        ds = unwrap(self._backend.cat(tuple(wrap(t) for t in ds_l), dim=-1))
        dz = unwrap(self._backend.cat(tuple(wrap(t) for t in dz_l), dim=-1))
        ap, ad = self._ftb.step_sizes(s, z, ds, dz)
        alpha_cur = ap.minimum(ad)  # (B,) GPU tensor

        for _ in range(max_corr):
            a_trial = (alpha_cur + 0.2).clamp_max(1.0).unsqueeze(-1)
            s_t = (s + a_trial * ds).clamp_min(1e-12)
            z_t = (z + a_trial * dz).clamp_min(1e-12)
            prod_t = s_t * z_t
            v_mcc = prod_t.clamp(lo, hi) - prod_t
            offset = 0
            cand_rc: list[Any] = []
            for n, rc_i in zip(nodes, cur_rc, strict=True):
                ni_n = int(n.s.shape[1])
                if ni_n > 0:
                    v_slice = v_mcc[:, offset : offset + ni_n]
                    if self._row_mcc_mask is not None and int(self._row_mcc_mask.shape[0]) == ni_n:
                        m_row = self._row_mcc_mask.to(device=v_slice.device).unsqueeze(0)
                        v_slice = v_slice.where(m_row, v_slice.new_zeros(v_slice.shape))
                    cand_rc.append(rc_i - v_slice)
                    offset += ni_n
                else:
                    cand_rc.append(rc_i)
            cand_cond = self._condense_nodes(nodes, stat_list, cand_rc)
            if eq_handler is not None:
                cand_step = eq_handler.solve_step_with_factors(saved_factors, cand_cond, edges)
            else:
                cand_step = self._backward_pass.solve_blocks_with_factors(
                    saved_factors, cand_cond, edges, stream=cu_stream
                )
            cds_l, cdz_l = self._recover_ineq_steps(nodes, cand_step[0], cand_rc)
            cds = unwrap(self._backend.cat(tuple(wrap(t) for t in cds_l), dim=-1))
            cdz = unwrap(self._backend.cat(tuple(wrap(t) for t in cdz_l), dim=-1))
            cap, cad = self._ftb.step_sizes(s, z, cds, cdz)
            alpha_cand = cap.minimum(cad)  # (B,) GPU tensor
            accept = alpha_cand >= (alpha_cur + gamma_mcc * (1.0 - alpha_cur).clamp_min(1e-6))
            acc_2d = accept.unsqueeze(-1)

            cur_rc = [
                c_i.where(acc_2d, o_i) if int(n.s.shape[1]) > 0 else o_i
                for n, c_i, o_i in zip(nodes, cand_rc, cur_rc, strict=True)
            ]
            new_ns = [
                (
                    cdx.where(acc_2d, odx),
                    cdu.where(acc_2d, odu) if (cdu is not None and odu is not None) else odu,
                )
                for (cdx, cdu), (odx, odu) in zip(cand_step[0], cur_step[0], strict=True)
            ]
            new_ed = [
                ce.where(acc_2d, oe) for ce, oe in zip(cand_step[1], cur_step[1], strict=True)
            ]
            new_li = (
                cand_step[2].where(acc_2d, cur_step[2])
                if (cand_step[2] is not None and cur_step[2] is not None)
                else cur_step[2]
            )
            new_lt = (
                cand_step[3].where(acc_2d, cur_step[3])
                if (cand_step[3] is not None and cur_step[3] is not None)
                else cur_step[3]
            )
            cur_step = (new_ns, new_ed, new_li, new_lt)
            ds = cds.where(acc_2d, ds)
            dz = cdz.where(acc_2d, dz)
            alpha_cur = alpha_cand.where(accept, alpha_cur)
        return cur_step, cur_rc

    def _solve_block_step(
        self,
        *,
        primal_reg: float,
        dual_reg: float,
        mehrotra: bool = False,
        stream: CuteStreamLike,
    ) -> LqocStep:
        cu_stream = self._backend.current_stream(stream)
        b, ny, ne, ni = self._batch_size, self._ny, self._ne, self._ni
        wrap: Any = type(self._y_f32)
        unwrap = _BackendOps.unwrap
        y = self._y_f32.unwrap().view(b, ny).double()
        lam = self._lam_f32.unwrap().view(b, ne).double()
        s = self._s_f32.unwrap().view(b, ni).double().clamp_min(1e-12)
        z = self._z_f32.unwrap().view(b, ni).double().clamp_min(1e-12)
        mu = self._mu_f32.unwrap().double()

        nodes, edges, lam_init, lam_term = self.build_blocks(
            wrap(y), wrap(lam), wrap(s), wrap(z), stream=cu_stream
        )
        stat_list = self._stationarity_per_node(nodes, edges, lam_init, lam_term)
        if self._barrier.requires_barrier_kkt_err():
            self._last_barrier_kkt_err = self._compute_barrier_kkt_err(nodes, edges, stat_list, mu)

        if mehrotra:
            rc_aff = [n.s * n.z for n in nodes]
            cond_aff = self._condense_nodes(nodes, stat_list, rc_aff)
            (ns_aff, _, _, _), saved_factors = self._backward_pass.factor_and_solve_blocks(
                cond_aff, edges, primal_reg=primal_reg, dual_reg=dual_reg, stream=cu_stream
            )
            ds_aff_l, dz_aff_l = self._recover_ineq_steps(nodes, ns_aff, rc_aff)
            ds_aff = unwrap(self._backend.cat(tuple(wrap(t) for t in ds_aff_l), dim=-1))
            dz_aff = unwrap(self._backend.cat(tuple(wrap(t) for t in dz_aff_l), dim=-1))
            ap_aff, ad_aff = self._ftb.step_sizes(s, z, ds_aff, dz_aff)
            gap = (s * z).sum(dim=1) / float(ni)
            s_aff = (s + ap_aff.unsqueeze(-1) * ds_aff).clamp_min(1e-12)
            z_aff = (z + ad_aff.unsqueeze(-1) * dz_aff).clamp_min(1e-12)
            gap_aff = (s_aff * z_aff).sum(dim=1) / float(ni)
            self._last_sigma_t = ((gap_aff / gap.clamp_min(1e-12)) ** 3).clamp(0.0, 0.5)
            mu_corr = self._barrier.mehrotra_mu(gap, gap_aff)
            r_c_list = []
            for n, ds_i, dz_i in zip(nodes[:-1], ds_aff_l, dz_aff_l, strict=True):
                rc_meh = n.s * n.z + ds_i * dz_i - mu_corr.unsqueeze(-1)
                if self._row_mehrotra_mask is not None and int(
                    self._row_mehrotra_mask.shape[0]
                ) == int(n.s.shape[1]):
                    m_row = self._row_mehrotra_mask.to(device=n.s.device).unsqueeze(0)
                    rc_nom = n.s * n.z - mu.unsqueeze(-1)
                    r_c_list.append(rc_meh.where(m_row, rc_nom))
                else:
                    r_c_list.append(rc_meh)
            r_c_list.append(nodes[-1].s * nodes[-1].z)
            condensed = self._condense_nodes(nodes, stat_list, r_c_list)
            step_tuple = self._backward_pass.solve_blocks_with_factors(
                saved_factors, condensed, edges, stream=cu_stream
            )
            step_tuple, r_c_list = self._run_gondzio_mcc(
                nodes,
                edges,
                stat_list,
                s,
                z,
                mu_corr,
                r_c_list,
                step_tuple,
                saved_factors,
                None,
                cu_stream,
            )
            node_steps, edge_dlams, dlam_init, dlam_term = step_tuple
        else:
            r_c_list = [
                (n.s * n.z - mu.unsqueeze(-1)) if int(n.s.shape[1]) > 0 else n.s * n.z
                for n in nodes
            ]
            condensed = self._condense_nodes(nodes, stat_list, r_c_list)
            node_steps, edge_dlams, dlam_init, dlam_term = self._backward_pass.solve_blocks(
                condensed, edges, primal_reg=primal_reg, dual_reg=dual_reg, stream=cu_stream
            )
        ds_list, dz_list = self._recover_ineq_steps(nodes, node_steps, r_c_list)
        return self._pack_step(
            nodes, node_steps, edge_dlams, dlam_init, dlam_term, ds_list, dz_list, s, z
        )

    def apply_step(
        self,
        step: LqocStep,
        alpha_p: float,
        alpha_d: float,
        *,
        stream: CuteStreamLike,
    ) -> None:
        cu_stream = self._backend.current_stream(stream)
        mu_prev = (
            self._mu_f32.unwrap().double().clone()
            if self._barrier.requires_barrier_kkt_err()
            else None
        )
        self._dy_f32.unwrap().copy_(_BackendOps.unwrap(step.dy).reshape(-1).float())
        self._dlam_f32.unwrap().copy_(_BackendOps.unwrap(step.dlam).reshape(-1).float())
        self._ds_f32.unwrap().copy_(_BackendOps.unwrap(step.ds).reshape(-1).float())
        self._dz_f32.unwrap().copy_(_BackendOps.unwrap(step.dz).reshape(-1).float())
        self._alpha_p_f32.unwrap().copy_((_BackendOps.unwrap(step.alpha_p_max) * alpha_p).float())
        self._alpha_d_f32.unwrap().copy_((_BackendOps.unwrap(step.alpha_d_max) * alpha_d).float())
        self._gap_f32.unwrap().copy_(_BackendOps.unwrap(step.comp_gap).float())

        self._compiled_cache = self._backend.launch_hippo_update(
            self._kernel,
            self._compiled_cache,
            self._y_f32,
            self._lam_f32,
            self._s_f32,
            self._z_f32,
            self._mu_f32,
            self._dy_f32,
            self._dlam_f32,
            self._ds_f32,
            self._dz_f32,
            self._alpha_p_f32,
            self._alpha_d_f32,
            self._gap_f32,
            self._batch_size,
            self._ny,
            self._ne,
            self._ni,
            cu_stream,
        )
        if mu_prev is not None:
            if self._last_barrier_kkt_err is None:
                raise ValueError(
                    "BarrierUpdate(strategy='monotone') requires compute_step() "
                    "to populate barrier_kkt_err before apply_step()"
                )
            mu_next = self._barrier.next_mu(
                mu_prev,
                self._gap_f32.unwrap().double(),
                barrier_kkt_err=self._last_barrier_kkt_err,
            )
            self._mu_f32.unwrap().copy_(mu_next.float())
        self._gpu_launches += 1

    def is_converged(self, metrics: LqocEval) -> bool:
        return (
            metrics.max_eq_res < self._spec.eq_tol
            and metrics.max_ineq_viol <= self._spec.ineq_tol
            and metrics.max_compl < 1e-5
            and metrics.max_stat_res < self._spec.stat_tol
        )

    def gpu_kernel_launches(self) -> int:
        return self._gpu_launches

    def inspected_nodes(self) -> tuple[str, ...]:
        return self._inspected_nodes

    def current_primal(self) -> CuteTensorLike:
        wrap: Any = type(self._y_f32)
        return wrap(self._y_f32.unwrap().view(self._batch_size, self._ny).double().clone())

    def set_primal(self, y_new: CuteTensorLike) -> None:
        self._y_f32.unwrap().copy_(_BackendOps.unwrap(y_new).reshape(-1).float())

    def build_result(
        self,
        *,
        iterations: int,
        converged: bool,
        metrics: LqocEval,
    ) -> OptimizationResult:
        wrap: Any = type(self._y_f32)
        b = self._batch_size
        return OptimizationResult(
            formulation_name=self._formulation.name,
            batch_size=b,
            primal=wrap(self._y_f32.unwrap().view(b, self._ny).clone()),
            duals_eq=wrap(self._lam_f32.unwrap().view(b, self._ne).clone()),
            slacks=wrap(self._s_f32.unwrap().view(b, self._ni).clone()),
            duals_ineq=wrap(self._z_f32.unwrap().view(b, self._ni).clone()),
            barrier_mu=wrap(self._mu_f32.unwrap().clone()),
            cost=wrap(self._cost_f32.unwrap().clone()),
            metrics=ConvergenceMetrics(
                iterations=iterations,
                gpu_kernel_launches=self._gpu_launches,
                converged=converged,
                max_eq_res=metrics.max_eq_res,
                max_ineq_viol=metrics.max_ineq_viol,
                min_slack=metrics.min_slack,
                min_dual_ineq=metrics.min_dual_ineq,
                max_compl=metrics.max_compl,
                max_stat_res=metrics.max_stat_res,
            ),
            node_layouts=self._node_layouts,
        )


class SubBlockSolver(_BaseFormulationLqocSolver, ContractBase):
    """Generic node/edge LQOC sub-block solver driven by ``ConstraintHandlingSpec``.

    Replaces redundant per-algorithm subclasses (such as the deleted ``HippoSubBlockSolver``):
    - ``ConstraintHandlingSpec.nullspace_ipm()`` executes ``NullSpaceProjection`` + ``ExplicitIpm``.
    - ``ConstraintHandlingSpec.nullspace_ipm(implicit=True)`` executes ``NullSpaceProjection`` +
      ``ImplicitIpm`` (Mehrotra).
    - ``ConstraintHandlingSpec.pmm()`` executes ``PmmEquality`` + ``PmmInequality``.
    """

    def __init__(
        self,
        spec: SqpIpmSpec,
        formulation: ProblemFormulation,
        *,
        backend: BlockLinalgBackend | None = None,
        constraint_handling: Any = None,
        require_implicit: bool = False,
        kernel: SqpIpmKernel | None = None,
        backward_pass: BackwardPassBlockElimination | None = None,
        barrier_update: BarrierUpdate | PiqpParamUpdate | None = None,
        fraction_to_boundary: FractionToBoundary | None = None,
    ) -> None:
        resolved_bu: BarrierUpdate | PiqpParamUpdate | None = barrier_update
        if resolved_bu is None and constraint_handling is not None:
            in_h = getattr(constraint_handling, "inequality", None)
            if isinstance(in_h, PiqpInequality):
                resolved_bu = in_h.param_update
            else:
                in_bu = getattr(in_h, "barrier_update", None)
                if isinstance(in_bu, (BarrierUpdate, PiqpParamUpdate)):
                    resolved_bu = in_bu
        super().__init__(
            spec,
            formulation,
            backend=backend,
            require_implicit=require_implicit,
            kernel=kernel,
            backward_pass=backward_pass,
            barrier_update=resolved_bu,
            fraction_to_boundary=fraction_to_boundary,
        )
        self._constraint_handling = constraint_handling
        self._using_custom_bp = backward_pass is not None
        self._null_space_projection_calls = 0
        self._last_proj_res = 0.0

    @property
    def constraint_handling(self) -> Any:
        return self._constraint_handling

    def set_backward_pass(self, backward_pass: BackwardPassBlockElimination) -> None:
        """Replace the active backward-pass elimination solver (used by ``LqOptimizer``)."""
        self._backward_pass = backward_pass

    @property
    def reduced_nullspace_calls(self) -> int:
        eq_h = (
            getattr(self._constraint_handling, "equality", None)
            if self._constraint_handling is not None
            else None
        )
        return int(getattr(eq_h, "reduced_nullspace_calls", self._null_space_projection_calls))

    @property
    def null_space_projection_calls(self) -> int:
        return self.reduced_nullspace_calls

    @property
    def last_proj_res(self) -> float:
        eq_h = (
            getattr(self._constraint_handling, "equality", None)
            if self._constraint_handling is not None
            else None
        )
        return float(getattr(eq_h, "last_particular_res", self._last_proj_res))

    def null_space_project(
        self,
        dy_raw: CuteTensorLike,
        A_eq: CuteTensorLike,
        r_eq: CuteTensorLike,
        *,
        reg: float = 0.0,
    ) -> CuteTensorLike:
        """Project ``dy_raw`` onto ``A_eq dy + r_eq = 0`` via ``NullSpaceProjector``."""
        self._null_space_projection_calls += 1
        eq_handler = (
            getattr(self._constraint_handling, "equality", None)
            if self._constraint_handling is not None
            else None
        )
        project_fn: Any = getattr(eq_handler, "project", None)
        if callable(project_fn):
            out_h: Any = project_fn(self._backend, dy_raw=dy_raw, A_eq=A_eq, res_eq=r_eq, reg=reg)
            return out_h
        return NullSpaceProjector.project(
            self._backend,
            dy_raw=dy_raw,
            A_eq=A_eq,
            res_eq=r_eq,
            reg=reg,
        )

    def _uses_null_space(self) -> bool:
        if self._constraint_handling is None:
            return True
        eq_h = getattr(self._constraint_handling, "equality", None)
        kind_fn = getattr(eq_h, "kind", None)
        return bool(callable(kind_fn) and kind_fn() == "null_space_projection")

    def _uses_mehrotra(self) -> bool:
        if self._constraint_handling is None:
            return False
        in_h = getattr(self._constraint_handling, "inequality", None)
        fn = getattr(in_h, "uses_mehrotra", None)
        return bool(callable(fn) and fn())

    def _solve_polymorphic_step(
        self,
        eq_handler: Any,
        *,
        primal_reg: float,
        dual_reg: float,
        mehrotra: bool,
        stream: CuteStreamLike,
    ) -> LqocStep:
        """Dispatch purely polymorphically via ``EqualityHandling.solve_step``."""
        cu_stream = self._backend.current_stream(stream)
        b, ny, ne, ni = self._batch_size, self._ny, self._ne, self._ni
        wrap: Any = type(self._y_f32)
        unwrap = _BackendOps.unwrap
        bp = self._backward_pass

        y = self._y_f32.unwrap().view(b, ny).double()
        lam = self._lam_f32.unwrap().view(b, ne).double()
        s = self._s_f32.unwrap().view(b, ni).double().clamp_min(1e-12)
        z = self._z_f32.unwrap().view(b, ni).double().clamp_min(1e-12)
        mu = self._mu_f32.unwrap().double()

        nodes, edges, lam_init, lam_term = self.build_blocks(
            wrap(y), wrap(lam), wrap(s), wrap(z), stream=cu_stream
        )
        stat_list = self._stationarity_per_node(nodes, edges, lam_init, lam_term)
        if self._barrier.requires_barrier_kkt_err():
            self._last_barrier_kkt_err = self._compute_barrier_kkt_err(nodes, edges, stat_list, mu)

        if mehrotra:
            rc_aff = [n.s * n.z for n in nodes]
            cond_aff = self._condense_nodes(nodes, stat_list, rc_aff)
            (ns_aff, _, _, _), saved_eq = eq_handler.factor_and_solve_step(
                self._backend,
                cond_aff,
                edges,
                primal_reg=primal_reg,
                dual_reg=dual_reg,
                backward_pass=bp,
            )
            ds_aff_l, dz_aff_l = self._recover_ineq_steps(nodes, ns_aff, rc_aff)
            ds_aff = unwrap(self._backend.cat(tuple(wrap(t) for t in ds_aff_l), dim=-1))
            dz_aff = unwrap(self._backend.cat(tuple(wrap(t) for t in dz_aff_l), dim=-1))
            ap_aff, ad_aff = self._ftb.step_sizes(s, z, ds_aff, dz_aff)
            gap = (s * z).sum(dim=1) / float(ni)
            s_aff = (s + ap_aff.unsqueeze(-1) * ds_aff).clamp_min(1e-12)
            z_aff = (z + ad_aff.unsqueeze(-1) * dz_aff).clamp_min(1e-12)
            gap_aff = (s_aff * z_aff).sum(dim=1) / float(ni)
            self._last_sigma_t = ((gap_aff / gap.clamp_min(1e-12)) ** 3).clamp(0.0, 0.5)
            mu_corr = self._barrier.mehrotra_mu(gap, gap_aff)
            r_c_list = []
            for n, ds_i, dz_i in zip(nodes[:-1], ds_aff_l, dz_aff_l, strict=True):
                rc_meh = n.s * n.z + ds_i * dz_i - mu_corr.unsqueeze(-1)
                if self._row_mehrotra_mask is not None and int(
                    self._row_mehrotra_mask.shape[0]
                ) == int(n.s.shape[1]):
                    m_row = self._row_mehrotra_mask.to(device=n.s.device).unsqueeze(0)
                    rc_nom = n.s * n.z - mu.unsqueeze(-1)
                    r_c_list.append(rc_meh.where(m_row, rc_nom))
                else:
                    r_c_list.append(rc_meh)
            r_c_list.append(nodes[-1].s * nodes[-1].z)
            condensed = self._condense_nodes(nodes, stat_list, r_c_list)
            step_tuple = eq_handler.solve_step_with_factors(saved_eq, condensed, edges)
            step_tuple, r_c_list = self._run_gondzio_mcc(
                nodes,
                edges,
                stat_list,
                s,
                z,
                mu_corr,
                r_c_list,
                step_tuple,
                saved_eq,
                eq_handler,
                cu_stream,
            )
            node_steps, edge_dlams, dlam_init, dlam_term = step_tuple
        else:
            r_c_list = [
                (n.s * n.z - mu.unsqueeze(-1)) if int(n.s.shape[1]) > 0 else n.s * n.z
                for n in nodes
            ]
            condensed = self._condense_nodes(nodes, stat_list, r_c_list)
            node_steps, edge_dlams, dlam_init, dlam_term = eq_handler.solve_step(
                self._backend,
                condensed,
                edges,
                primal_reg=primal_reg,
                dual_reg=dual_reg,
                backward_pass=bp,
            )
        ds_list, dz_list = self._recover_ineq_steps(nodes, node_steps, r_c_list)
        return self._pack_step(
            nodes, node_steps, edge_dlams, dlam_init, dlam_term, ds_list, dz_list, s, z
        )

    def compute_step(self, *, stream: CuteStreamLike) -> LqocStep:
        if self._constraint_handling is not None:
            ev = self.evaluate_current(stream=stream)
            kkt_norm = max(ev.max_eq_res, max(0.0, ev.max_ineq_viol), ev.max_compl)
            in_h = self._constraint_handling.inequality
            eq_h = self._constraint_handling.equality
            if isinstance(in_h, PiqpInequality):
                sigma_val = (
                    float(self._last_sigma_t.mean().item())
                    if self._last_sigma_t is not None
                    else None
                )
                primal_reg = float(in_h.primal_reg(kkt_norm, sigma=sigma_val))
                if isinstance(eq_h, PmmEquality):
                    eq_h.set_delta(in_h.param_update.delta)
                    dual_reg = float(in_h.param_update.delta)
                else:
                    dual_reg = float(eq_h.dual_reg(kkt_norm))
            else:
                primal_reg = float(in_h.primal_reg(kkt_norm))
                dual_reg = float(eq_h.dual_reg(kkt_norm))
            return self._solve_polymorphic_step(
                eq_h,
                primal_reg=primal_reg,
                dual_reg=dual_reg,
                mehrotra=self._uses_mehrotra(),
                stream=stream,
            )

        return self._solve_block_step(
            primal_reg=1e-10,
            dual_reg=1e-10,
            mehrotra=self._uses_mehrotra(),
            stream=stream,
        )


class CompositeSubBlockSolver(_BaseFormulationLqocSolver, ContractBase):
    """Multi-block coordinator dispatching ``formulation.funcs`` by declared ``solver_kind()``."""

    def __init__(
        self,
        spec: SqpIpmSpec,
        formulation: ProblemFormulation,
        *,
        backend: BlockLinalgBackend | None = None,
        default_kind: str = "hippo",
        kernel: SqpIpmKernel | None = None,
        backward_pass: BackwardPassBlockElimination | None = None,
        constraint_handlers: dict[str, Any] | None = None,
        constraint_slices: dict[str, slice] | None = None,
    ) -> None:
        self._constraint_handlers: dict[str, Any] = dict(constraint_handlers or {})
        self._constraint_slices: dict[str, slice] = dict(constraint_slices or {})
        self._eq_handlers: list[Any] = []
        self._ineq_handlers: list[tuple[str, Any]] = []
        resolved_bu: BarrierUpdate | PiqpParamUpdate | None = None
        for name, h in self._constraint_handlers.items():
            if hasattr(h, "dual_reg"):
                self._eq_handlers.append(h)
            if hasattr(h, "primal_reg"):
                self._ineq_handlers.append((name, h))
                in_bu = (
                    h.param_update
                    if isinstance(h, PiqpInequality)
                    else getattr(h, "barrier_update", None)
                )
                if isinstance(in_bu, (BarrierUpdate, PiqpParamUpdate)) and (
                    resolved_bu is None or in_bu.mcc_steps() >= resolved_bu.mcc_steps()
                ):
                    resolved_bu = in_bu
        super().__init__(
            spec,
            formulation,
            backend=backend,
            require_implicit=False,
            kernel=kernel,
            backward_pass=backward_pass,
            barrier_update=resolved_bu,
        )
        self._default_kind = default_kind
        self._assigned: dict[str, str] = {}
        for key, fn in formulation.funcs.items():
            if isinstance(fn, (DynamicsFunc, ImplicitDynamicsFunc, ConstraintFunc)):
                declared = fn.solver_kind()
                if declared is not None:
                    self._assigned[key] = declared
                elif isinstance(fn, ImplicitDynamicsFunc):
                    self._assigned[key] = "implicit_pdipm"
                else:
                    self._assigned[key] = default_kind
        self._has_implicit = any(v == "implicit_pdipm" for v in self._assigned.values()) or any(
            bool(h.uses_mehrotra()) for _, h in self._ineq_handlers
        )
        self._has_pmm = any(v == "pmm" for v in self._assigned.values())
        self._rho = 1e-4 if self._has_pmm else 1e-10
        self._delta = 1e-4 if self._has_pmm else 1e-10

    def assigned_kinds(self) -> dict[str, str]:
        return dict(self._assigned)

    def constraint_handlers(self) -> dict[str, Any]:
        return dict(self._constraint_handlers)

    def constraint_slices(self) -> dict[str, slice]:
        return dict(self._constraint_slices)

    def rho_vector(self) -> Any:
        return self._row_rho_vec

    def mehrotra_mask(self) -> Any:
        return self._row_mehrotra_mask

    def mcc_mask(self) -> Any:
        return self._row_mcc_mask

    def _update_slice_vectors(self, kkt_norm: float) -> tuple[float, float]:
        """Update per-row ``rho_vec``, ``mehrotra_mask``, and ``mcc_mask`` from slices."""
        primal_reg = self._rho
        dual_reg = self._delta
        if self._has_pmm:
            self._rho = max(1e-10, min(self._rho, 1e-2 * kkt_norm))
            self._delta = max(1e-10, min(self._delta, 1e-2 * kkt_norm))
            primal_reg = self._rho
            dual_reg = self._delta
        for eh in self._eq_handlers:
            dual_reg = max(dual_reg, float(eh.dual_reg(kkt_norm)))

        # Compute per-handler primal regularization.
        per_reg: list[tuple[str, Any, float]] = []
        for name, ih in self._ineq_handlers:
            r_val = float(ih.primal_reg(kkt_norm))
            per_reg.append((name, ih, r_val))
            primal_reg = max(primal_reg, r_val)

        if not self._constraint_slices or self._ni <= 0 or self._horizon <= 0:
            return primal_reg, dual_reg

        ni_stage = self._ni // max(1, self._horizon)
        if ni_stage <= 0:
            return primal_reg, dual_reg
        ref_t = self._s_f32.unwrap()
        rho_vec = ref_t.new_full((ni_stage,), 1e-10, dtype=ref_t.dtype)
        meh_mask = ref_t.new_zeros((ni_stage,), dtype=bool)
        mcc_mask = ref_t.new_zeros((ni_stage,), dtype=bool)
        for name, ih, r_val in per_reg:
            sl = self._constraint_slices.get(name)
            if sl is None:
                continue
            rho_vec[sl] = r_val
            if bool(ih.uses_mehrotra()):
                meh_mask[sl] = True
            if int(ih.mcc_steps()) > 0:
                mcc_mask[sl] = True
        self._row_rho_vec = rho_vec
        self._row_mehrotra_mask = meh_mask
        self._row_mcc_mask = mcc_mask
        return 1e-10, dual_reg

    def compute_step(self, *, stream: CuteStreamLike) -> LqocStep:
        primal_reg = self._rho
        dual_reg = self._delta
        if self._has_pmm or self._eq_handlers or self._ineq_handlers:
            ev = self.evaluate_current(stream=stream)
            kkt_norm = max(ev.max_eq_res, max(0.0, ev.max_ineq_viol), ev.max_compl)
            primal_reg, dual_reg = self._update_slice_vectors(kkt_norm)
        return self._solve_block_step(
            primal_reg=primal_reg,
            dual_reg=dual_reg,
            mehrotra=self._has_implicit,
            stream=stream,
        )


__all__ = [
    "CompositeSubBlockSolver",
    "LqocBaseState",
    "StateMigrator",
    "SubBlockSolver",
]
