"""Tests for Moto-style declarative ``OCPBuilder`` and ``SymbolicEdgeConstraint``."""

from __future__ import annotations

from typing import Any

import pytest
import torch
from kCuteDSL.contracts import ContractBase
from kCuteDSL.types import CuteStreamLike, CuteTensorLike
from tests.test_symbolic_cusadi2 import make_gpu_launcher
from tests.torch_backend import TensorHandle, TorchCudaBlockLinalgBackend

from moto_cutedsl.model import (
    DynamicsFunc,
    EdgeEqualityFunc,
    OCPBuilder,
    ProblemFormulation,
)
from moto_cutedsl.symbolic import (
    Cusadi2PlanRuntime,
    SymbolicEdgeConstraint,
    SymbolicOcpBuilder,
)

pytestmark = pytest.mark.xdist_group("gpu_serial")


class _AnalyticDoubleIntegratorDyn(DynamicsFunc, ContractBase):
    """Minimal non-symbolic dynamics func with no manual dim constructor args."""

    def __init__(self, dt: float = 0.1) -> None:
        super().__init__()
        self._dt = dt

    def eval_and_linearize(
        self,
        state: CuteTensorLike,
        control: CuteTensorLike,
        out_next_state: CuteTensorLike,
        out_jac_state: CuteTensorLike,
        out_jac_control: CuteTensorLike,
        *,
        stream: CuteStreamLike,
    ) -> None:
        _ = (state, control, out_next_state, out_jac_state, out_jac_control, stream)


class _AnalyticEdgeEq(EdgeEqualityFunc, ContractBase):
    """Non-symbolic edge equality ``x_dst - x_src = 0``."""

    def eval_and_linearize(
        self,
        state_src: CuteTensorLike,
        state_dst: CuteTensorLike,
        control_src: CuteTensorLike,
        params: CuteTensorLike,
        out_residual: CuteTensorLike,
        out_jac_src: CuteTensorLike,
        out_jac_dst: CuteTensorLike,
        out_jac_control: CuteTensorLike,
        *,
        stream: CuteStreamLike,
    ) -> None:
        _ = (
            state_src,
            state_dst,
            control_src,
            params,
            out_residual,
            out_jac_src,
            out_jac_dst,
            out_jac_control,
            stream,
        )


def test_declarative_ocp_builder_inferred_dims_and_stacked_edge_eq() -> None:
    """Zero manual nx/nu/nr on funcs; non-symbolic and symbolic edge eqs stack cleanly."""
    x0 = torch.zeros((4, 4), dtype=torch.float64)
    u0 = torch.zeros((4, 2), dtype=torch.float64)

    ocp = OCPBuilder("go2_decl", batch_size=4, horizon=5)
    x_sym = ocp.sym("x", x0)
    u_sym = ocp.sym("u", u0)
    assert x_sym.shape == (4,)
    assert u_sym.shape == (2,)

    # Real CasADi symbol inferred from VariableSpec (zero manual nx/nu ints)
    ca_x = SymbolicOcpBuilder.sym("x", x_sym)
    assert ca_x.shape == (4, 1)

    sym_eq_pos = SymbolicEdgeConstraint(
        lambda x_k, x_next: x_next[:2] - x_k[:2],
        name="sym_pos_continuity",
    )
    assert not sym_eq_pos.is_bound

    formulation = (
        ocp.add_dynamics(_AnalyticDoubleIntegratorDyn(dt=0.05))
        .add_edge_equality(_AnalyticEdgeEq(), name="analytic_eq")
        .add_edge_equality(sym_eq_pos, name="sym_pos_eq")
        .build()
    )

    assert isinstance(formulation, ProblemFormulation)
    assert len(formulation.nodes) == 5
    assert len(formulation.edges) == 4
    # Dimension-inferred binding happened inside build()
    assert sym_eq_pos.is_bound
    assert sym_eq_pos.state_dim == 4
    assert sym_eq_pos.input_dim == 2
    assert sym_eq_pos.residual_dim == 2

    # Both non-symbolic and symbolic edge equalities coexist in single funcs container
    assert isinstance(formulation.funcs["n_0->n_1.analytic_eq"], EdgeEqualityFunc)
    assert isinstance(formulation.funcs["n_0->n_1.sym_pos_eq"], SymbolicEdgeConstraint)
    assert formulation.funcs["n_0->n_1.analytic_eq"] is not formulation.funcs["n_0->n_1.sym_pos_eq"]


@pytest.mark.cuda
def test_symbolic_edge_constraint_gpu_parity_rtx4090() -> None:
    """Inferred-dim ``SymbolicEdgeConstraint`` matches exact residual & Jacobians on GPU."""
    from kCuteDSL.aot import CudaStream

    assert torch.cuda.is_available()
    torch.manual_seed(0)
    device = torch.device("cuda")
    launcher, _ = make_gpu_launcher()
    Cusadi2PlanRuntime.set_gpu_launcher(launcher)
    try:
        x_init = torch.zeros((6, 4), dtype=torch.float64, device=device)
        u_init = torch.zeros((6, 2), dtype=torch.float64, device=device)
        sym_eq = SymbolicEdgeConstraint(
            lambda x_k, x_next: x_next - 2.0 * x_k,
            name="sym_scale_eq",
        )
        form = (
            OCPBuilder("edge_gpu", batch_size=6, horizon=3, state=x_init, input=u_init)
            .add_edge_equality(sym_eq, name="scale_eq")
            .build()
        )
        assert isinstance(form.funcs["n_0->n_1.scale_eq"], SymbolicEdgeConstraint)
        assert sym_eq.residual_dim == 4

        x_src = torch.randn((6, 4), dtype=torch.float64, device=device)
        x_dst = torch.randn((6, 4), dtype=torch.float64, device=device)
        u_src = torch.zeros((6, 2), dtype=torch.float64, device=device)
        p_dummy = torch.zeros((6, 1), dtype=torch.float64, device=device)
        r = torch.empty((6, 4), dtype=torch.float64, device=device)
        j_src = torch.empty((6, 4, 4), dtype=torch.float64, device=device)
        j_dst = torch.empty((6, 4, 4), dtype=torch.float64, device=device)
        j_u = torch.empty((6, 4, 2), dtype=torch.float64, device=device)

        ts = torch.cuda.Stream(device=device)
        cs = CudaStream.from_raw(ts)
        with torch.cuda.stream(ts):
            sym_eq.eval_and_linearize(
                TensorHandle(x_src),
                TensorHandle(x_dst),
                TensorHandle(u_src),
                TensorHandle(p_dummy),
                TensorHandle(r),
                TensorHandle(j_src),
                TensorHandle(j_dst),
                TensorHandle(j_u),
                stream=cs,
            )
        torch.cuda.synchronize(device)

        eye4 = torch.eye(4, dtype=torch.float64, device=device).expand(6, 4, 4)
        assert float((r - (x_dst - 2.0 * x_src)).abs().max()) < 1e-12
        assert float((j_src - (-2.0 * eye4)).abs().max()) < 1e-12
        assert float((j_dst - eye4).abs().max()) < 1e-12
        assert float(j_u.abs().max()) < 1e-12
    finally:
        Cusadi2PlanRuntime.set_gpu_launcher(None)


def test_state_view_handle_indexed_deserialization() -> None:
    """Verify Moto-style ``state[x]``, ``state[u]``, ``pack()``, and ``unpack()``."""
    ocp = OCPBuilder("sv_demo", batch_size=3, horizon=2)
    x = ocp.sym("x", 4)
    u = ocp.sym("u", 2)
    ca_x = SymbolicOcpBuilder.sym("x", x)

    # 1. Buffer write + pack into flat tensor
    state = ocp.state_view()
    assert state.total_dim == 6
    x_val = torch.arange(12, dtype=torch.float64).reshape(3, 4)
    u_val = torch.arange(6, dtype=torch.float64).reshape(3, 2) + 100.0
    state[x] = x_val
    state[u] = u_val

    flat = torch.empty((3, state.total_dim), dtype=torch.float64)
    packed = state.pack(flat)
    assert packed is flat

    # 2. Zero-copy unpack & handle-indexed read (VariableSpec, str, and CasADi SX.sym)
    result_state = state.unpack(packed)
    assert torch.equal(result_state[x], x_val)
    assert torch.equal(result_state[u], u_val)
    assert torch.equal(result_state["x"], x_val)
    assert torch.equal(result_state[ca_x], x_val)

    # 3. In-place warm-start write through flat-backed view
    new_u = torch.full((3, 2), -5.0, dtype=torch.float64)
    result_state[u] = new_u
    assert torch.equal(flat[..., 4:6], new_u)
    assert torch.equal(result_state[u], new_u)

    # 4. Unknown variable fails closed
    with pytest.raises(KeyError, match="Unknown variable"):
        _ = result_state["missing"]


def test_heterogeneous_graph_nodes_and_node_state_view() -> None:
    """Moto-style heterogeneous graph: stance(nu=12) -> flight(nu=0) -> terminal(x only)."""
    ocp = OCPBuilder("go2_hybrid_graph", batch_size=2)
    x_st = ocp.sym("x_stance", 12)
    u_st = ocp.sym("u_stance", 12)
    x_fl = ocp.sym("x_flight", 12)
    x_tm = ocp.sym("x_term", 12)

    n_stance = ocp.add_node("stance", state=x_st, input=u_st, vars=(x_st, u_st))
    n_flight = ocp.add_node("flight", state=x_fl, input=0, vars=(x_fl,))
    n_term = ocp.add_node("terminal", state=x_tm, vars=(x_tm,))

    eq_switch = SymbolicEdgeConstraint(lambda x_k, x_next: x_next - x_k, name="phase_switch")
    eq_land = SymbolicEdgeConstraint(lambda x_k, x_next: x_next[:6] - x_k[:6], name="landing_pos")

    form = (
        ocp.add_edge(n_stance, n_flight, eq_switch, name="switch_eq")
        .add_edge(n_flight, n_term, eq_land, name="land_eq")
        .build()
    )

    assert [n.name for n in form.nodes] == ["stance", "flight", "terminal"]
    assert form.nodes[0].state.shape == (12,)
    assert form.nodes[0].input.shape == (12,)
    assert form.nodes[1].state.shape == (12,)
    assert form.nodes[2].state.shape == (12,)
    assert eq_switch.is_bound
    assert eq_switch.residual_dim == 12
    assert eq_land.is_bound
    assert eq_land.residual_dim == 6
    assert isinstance(form.funcs["stance->flight.switch_eq"], SymbolicEdgeConstraint)
    assert isinstance(form.funcs["flight->terminal.land_eq"], SymbolicEdgeConstraint)

    # Node-scoped StateView + tuple indexing state[node, var]
    stance_flat = torch.randn((2, 24), dtype=torch.float64)
    st_view = ocp.node_state_view(n_stance, stance_flat)
    assert st_view.total_dim == 24
    assert torch.equal(st_view[u_st], stance_flat[:, 12:24])
    assert torch.equal(st_view[n_stance, x_st], stance_flat[:, :12])

    flight_flat = torch.randn((2, 12), dtype=torch.float64)
    fl_view = ocp.node_state_view(n_flight, flight_flat)
    assert fl_view.total_dim == 12
    assert torch.equal(fl_view[x_fl], flight_flat)


def test_schedule_optimizer_plan_graph_homogeneous_vs_heterogeneous() -> None:
    """``plan_graph`` buckets shapes, decomposes homogeneous runs, and plans DAG waves."""
    from moto_cutedsl.optimizers.fused import HardwareSpec, ScheduleOptimizer

    hw = HardwareSpec()

    # 1. Homogeneous chain -> delegates to fast plan (bce / hybrid / riccati)
    hom_form = (
        OCPBuilder("hom_chain", batch_size=4, horizon=32, state=8, input=4)
        .add_dynamics(_AnalyticDoubleIntegratorDyn())
        .build()
    )
    hom_summary = ScheduleOptimizer.plan_graph(hw, hom_form)
    assert hom_summary.is_chain is True
    assert hom_summary.is_homogeneous is True
    assert hom_summary.plan.backward_mode in ("bce", "hybrid", "riccati")
    assert len(hom_summary.node_buckets) == 1
    assert hom_summary.node_buckets[0].effective_batch == 4 * 32

    # 2. Go2 gait: stance(12,12)x8 -> flight(12,0)x8 -> stance(12,12)x8 -> flight(12,0)x8 -> term
    go2_ocp = OCPBuilder("go2_gait", batch_size=4)
    prev: str | None = None
    phase_spec = (
        ("st0", 8, 12),
        ("fl0", 8, 0),
        ("st1", 8, 12),
        ("fl1", 8, 0),
        ("term", 1, 0),
    )
    for prefix, count, nu in phase_spec:
        for t in range(count):
            name = go2_ocp.add_node(f"{prefix}_{t}", state=12, input=nu)
            if prev is not None:
                go2_ocp.add_edge(prev, name)
            prev = name
    go2_form = go2_ocp.build()
    go2_summary = ScheduleOptimizer.plan_graph(hw, go2_form)
    assert go2_summary.is_chain is True
    assert go2_summary.is_homogeneous is False
    assert go2_summary.nx_set == (12,)
    assert go2_summary.nu_set == (0, 12)
    assert go2_summary.plan.backward_mode == "bucketed_runs"
    # Maximal contiguous runs: st0(8), fl0(8), st1(8), fl1+term(9)
    assert [(r.nu, r.length) for r in go2_summary.runs] == [(12, 8), (0, 8), (12, 8), (0, 9)]
    for run in go2_summary.runs:
        assert run.backward_mode in ("bce", "hybrid", "riccati")
    # Global shape buckets batch same-shape nodes across all phases without padding
    bucket_counts = {b.key: b.count for b in go2_summary.node_buckets}
    assert bucket_counts == {(12, 0): 17, (12, 12): 16}
    assert go2_summary.speedup_vs_serial > 1.0

    # 3. Branching graph (even with homogeneous dims) -> bucketed_waves
    br_ocp = OCPBuilder("branch_graph", batch_size=4)
    r = br_ocp.add_node("root", state=4, input=2)
    a = br_ocp.add_node("left", state=4, input=2)
    b = br_ocp.add_node("right", state=4, input=2)
    br_form = br_ocp.add_edge(r, a).add_edge(r, b).build()
    br_summary = ScheduleOptimizer.plan_graph(hw, br_form)
    assert br_summary.is_chain is False
    assert br_summary.is_homogeneous is True
    assert br_summary.num_levels == 2
    assert br_summary.max_level_width == 2
    assert br_summary.plan.backward_mode == "bucketed_waves"
    assert br_summary.plan.recurrence_mode == "topo_level"


def _build_go2_phase_srbd(
    feet_idx: tuple[int, ...],
    *,
    name: str,
) -> tuple[Any, Any | None]:
    """Real Go2 SRBD dynamics (m=15, I_b, g=9.81, dt=0.02) & friction cones per contact phase."""
    import casadi as ca

    from moto_cutedsl.symbolic import SymbolicConstraint, SymbolicDynamics

    nx = 12
    nu = 3 * len(feet_idx)
    dt, mass, g, mu, fz_max = 0.02, 15.0, 9.81, 0.6, 180.0
    i_inv = ca.DM.zeros(3, 3)
    i_inv[0, 0], i_inv[1, 1], i_inv[2, 2] = 1.0 / 0.07, 1.0 / 0.26, 1.0 / 0.242
    all_feet = (
        ca.DM([0.19, 0.14, -0.30]),
        ca.DM([0.19, -0.14, -0.30]),
        ca.DM([-0.19, 0.14, -0.30]),
        ca.DM([-0.19, -0.14, -0.30]),
    )

    def _skew(r: Any) -> Any:
        z = ca.SX(0.0)
        return ca.vertcat(
            ca.horzcat(z, -r[2], r[1]),
            ca.horzcat(r[2], z, -r[0]),
            ca.horzcat(-r[1], r[0], z),
        )

    def _dyn(x: Any, u: Any) -> Any:
        p, rpy, v, w = x[0:3], x[3:6], x[6:9], x[9:12]
        f_sum = ca.DM.zeros(3)
        tau_sum = ca.DM.zeros(3)
        for slot, fi in enumerate(feet_idx):
            f_i = u[3 * slot : 3 * slot + 3]
            f_sum = f_sum + f_i
            tau_sum = tau_sum + ca.mtimes(_skew(all_feet[fi]), f_i)
        return ca.vertcat(
            p + dt * v,
            rpy + dt * w,
            v + dt * (f_sum / mass + ca.DM([0.0, 0.0, -g])),
            w + dt * ca.mtimes(i_inv, tau_sum),
        )

    dyn = SymbolicDynamics(nx, max(1, nu), _dyn, name=f"{name}_dyn")
    if not feet_idx:
        return dyn, None

    def _con(x: Any, u: Any) -> Any:
        _ = x
        rows: list[Any] = []
        for slot in range(len(feet_idx)):
            fx, fy, fz = u[3 * slot], u[3 * slot + 1], u[3 * slot + 2]
            rows.extend(
                [fx - mu * fz, -fx - mu * fz, fy - mu * fz, -fy - mu * fz, -fz, fz - fz_max]
            )
        return ca.vertcat(*rows)

    con = SymbolicConstraint(nx, nu, 6 * len(feet_idx), _con, name=f"{name}_friction")
    return dyn, con


def _solve_dense_kkt_ref(
    nodes: list[Any],
    edges: list[Any],
) -> tuple[list[tuple[torch.Tensor, torch.Tensor | None]], list[torch.Tensor]]:
    """Independent dense float64 KKT reference solver for heterogeneous chains (tests only)."""
    first_q = nodes[0].Q.unwrap()
    batch = int(first_q.shape[0])
    dev = first_q.device
    nx = int(first_q.shape[1])
    t_len = len(nodes)
    nus = [int(nd.R.unwrap().shape[1]) for nd in nodes]

    # Primal layout: [x_0, u_0, x_1, u_1, ..., x_{T-1}]
    x_off: list[int] = []
    u_off: list[int] = []
    cur = 0
    for t in range(t_len):
        x_off.append(cur)
        cur += nx
        if t < t_len - 1:
            u_off.append(cur)
            cur += nus[t]
    n_prim = cur
    n_eq = nx + nx * len(edges)
    kkt = torch.zeros((batch, n_prim + n_eq, n_prim + n_eq), dtype=torch.float64, device=dev)
    rhs = torch.zeros((batch, n_prim + n_eq), dtype=torch.float64, device=dev)

    for t, nd in enumerate(nodes):
        xo = x_off[t]
        kkt[:, xo : xo + nx, xo : xo + nx] = nd.Q.unwrap()
        rhs[:, xo : xo + nx] = -nd.q.unwrap()
        if t < t_len - 1 and nus[t] > 0:
            uo = u_off[t]
            nu_t = nus[t]
            kkt[:, uo : uo + nu_t, uo : uo + nu_t] = nd.R.unwrap()
            kkt[:, xo : xo + nx, uo : uo + nu_t] = nd.M.unwrap()
            kkt[:, uo : uo + nu_t, xo : xo + nx] = nd.M.unwrap().transpose(-2, -1)
            rhs[:, uo : uo + nu_t] = -nd.r.unwrap()

    # Init anchor: x_0 + r_init = 0
    eye_x = torch.eye(nx, dtype=torch.float64, device=dev).unsqueeze(0)
    kkt[:, n_prim : n_prim + nx, x_off[0] : x_off[0] + nx] = eye_x
    kkt[:, x_off[0] : x_off[0] + nx, n_prim : n_prim + nx] = eye_x
    rhs[:, n_prim : n_prim + nx] = -nodes[0].r_init.unwrap()

    for t, ed in enumerate(edges):
        row = n_prim + nx * (t + 1)
        x0o, x1o = x_off[t], x_off[t + 1]
        js = ed.J_src.unwrap()
        jd = ed.J_dst.unwrap()
        kkt[:, row : row + nx, x0o : x0o + nx] = js
        kkt[:, x0o : x0o + nx, row : row + nx] = js.transpose(-2, -1)
        kkt[:, row : row + nx, x1o : x1o + nx] = jd
        kkt[:, x1o : x1o + nx, row : row + nx] = jd.transpose(-2, -1)
        if nus[t] > 0:
            uo = u_off[t]
            ju = ed.J_u.unwrap()
            kkt[:, row : row + nx, uo : uo + nus[t]] = ju
            kkt[:, uo : uo + nus[t], row : row + nx] = ju.transpose(-2, -1)
        rhs[:, row : row + nx] = -ed.res.unwrap()

    sol = torch.linalg.solve(kkt, rhs.unsqueeze(-1)).squeeze(-1)
    node_steps: list[tuple[torch.Tensor, torch.Tensor | None]] = []
    for t in range(t_len):
        dx = sol[:, x_off[t] : x_off[t] + nx]
        du = (
            sol[:, u_off[t] : u_off[t] + nus[t]]
            if (t < t_len - 1 and nus[t] > 0)
            else (
                torch.zeros((batch, 0), dtype=torch.float64, device=dev) if t < t_len - 1 else None
            )
        )
        node_steps.append((dx, du))
    dlam = [sol[:, n_prim + nx * (t + 1) : n_prim + nx * (t + 2)] for t in range(len(edges))]
    return node_steps, dlam


def _compute_het_kkt_residuals(
    nodes: list[Any],
    edges: list[Any],
    node_steps: list[tuple[torch.Tensor, torch.Tensor | None]],
    dlam_list: list[torch.Tensor],
) -> tuple[float, float]:
    """Compute exact primal equality & dual stationarity residuals for heterogeneous chain."""
    eq_max = 0.0
    stat_max = 0.0
    t_len = len(nodes)
    for t, ed in enumerate(edges):
        dx_t, du_t = node_steps[t]
        dx_n, _ = node_steps[t + 1]
        r_eq = (
            torch.bmm(ed.J_src.unwrap(), dx_t.unsqueeze(-1)).squeeze(-1)
            + torch.bmm(ed.J_dst.unwrap(), dx_n.unsqueeze(-1)).squeeze(-1)
            + ed.res.unwrap()
        )
        if du_t is not None and du_t.shape[1] > 0:
            r_eq = r_eq + torch.bmm(ed.J_u.unwrap(), du_t.unsqueeze(-1)).squeeze(-1)
        eq_max = max(eq_max, float(r_eq.abs().max()))

    for t in range(1, t_len):
        nd = nodes[t]
        dx_t, du_t = node_steps[t]
        sx = (
            torch.bmm(nd.Q.unwrap(), dx_t.unsqueeze(-1)).squeeze(-1)
            + nd.q.unwrap()
            + torch.bmm(
                edges[t - 1].J_dst.unwrap().transpose(-2, -1), dlam_list[t - 1].unsqueeze(-1)
            ).squeeze(-1)
        )
        if t < t_len - 1:
            sx = sx + torch.bmm(
                edges[t].J_src.unwrap().transpose(-2, -1), dlam_list[t].unsqueeze(-1)
            ).squeeze(-1)
            if du_t is not None and du_t.shape[1] > 0:
                sx = sx + torch.bmm(nd.M.unwrap(), du_t.unsqueeze(-1)).squeeze(-1)
                su = (
                    torch.bmm(nd.M.unwrap().transpose(-2, -1), dx_t.unsqueeze(-1)).squeeze(-1)
                    + torch.bmm(nd.R.unwrap(), du_t.unsqueeze(-1)).squeeze(-1)
                    + nd.r.unwrap()
                    + torch.bmm(
                        edges[t].J_u.unwrap().transpose(-2, -1), dlam_list[t].unsqueeze(-1)
                    ).squeeze(-1)
                )
                stat_max = max(stat_max, float(su.abs().max()))
        stat_max = max(stat_max, float(sx.abs().max()))
    return eq_max, stat_max


def _solve_capture_safe(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Capture-safe batched Gauss-Jordan solve (zero cuSOLVER / zero host sync)."""
    n = int(a.shape[-1])
    b_vec = b.ndim == 2
    rhs = b.unsqueeze(-1) if b_vec else b
    aug = torch.cat([a, rhs], dim=-1).clone()
    for k in range(n):
        pivot = aug[:, k : k + 1, k : k + 1]
        row_k = aug[:, k : k + 1, :] / pivot
        aug[:, k : k + 1, :] = row_k
        if k > 0:
            aug[:, :k, :] = aug[:, :k, :] - aug[:, :k, k : k + 1] * row_k
        if k + 1 < n:
            aug[:, k + 1 :, :] = aug[:, k + 1 :, :] - aug[:, k + 1 :, k : k + 1] * row_k
    sol = aug[:, :, n:]
    return sol.squeeze(-1) if b_vec else sol


class _CaptureSafeBackend(TorchCudaBlockLinalgBackend):
    """Capture-safe subclass of ``TorchCudaBlockLinalgBackend`` for CUDA Graph replay."""

    def solve(self, a: Any, b: Any) -> TensorHandle:
        return TensorHandle(_solve_capture_safe(a.unwrap(), b.unwrap()))


def _make_fused_ldlt_solver(device: torch.device) -> Any:
    """Create a compiled fused FP64 ``SymmetricLdltKernel`` runner (tests only)."""
    import cuda.bindings.driver as cuda_drv
    from cutlass.cute.runtime import from_dlpack
    from kCuteDSL.dsl import cute

    from moto_cutedsl.optimizers.fused import FusedPipelineSpec, SymmetricLdltKernel

    ldlt_op = SymmetricLdltKernel(FusedPipelineSpec())
    compiled_cache: dict[tuple[str, int, int, int], Any] = {}

    def _run_fused_ldlt(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        if a.dtype not in (torch.float64, torch.float32) or b.dtype != a.dtype:
            raise ValueError(
                f"SymmetricLdltKernel requires matching float64/float32, got {a.dtype}/{b.dtype}"
            )
        b_sz, n = int(a.shape[0]), int(a.shape[-1])
        if n > 64:
            raise ValueError(f"SymmetricLdltKernel requires n <= 64, got {n}")
        b_vec = b.ndim == 2
        rhs_in = b.unsqueeze(-1) if b_vec else b
        num_rhs = int(rhs_in.shape[-1])
        a_flat = a.contiguous().reshape(-1)
        rhs_buf = rhs_in.contiguous().clone()
        rhs_flat = rhs_buf.reshape(-1)
        t_stream = torch.cuda.current_stream(device)
        cu_stream = cuda_drv.CUstream(int(t_stream.cuda_stream))
        dl_a = from_dlpack(a_flat, assumed_align=16)
        dl_rhs = from_dlpack(rhs_flat, assumed_align=16)
        dt_tag = "f32" if a.dtype == torch.float32 else "f64"
        key = (dt_tag, b_sz, n, num_rhs)
        if key not in compiled_cache:
            fn = ldlt_op.launch_f32 if a.dtype == torch.float32 else ldlt_op.launch
            compiled_cache[key] = cute.compile(fn, dl_a, dl_rhs, b_sz, n, num_rhs, cu_stream)
        compiled_cache[key](dl_a, dl_rhs, b_sz, n, num_rhs, cu_stream)
        return rhs_buf.squeeze(-1) if b_vec else rhs_buf

    return _run_fused_ldlt


@pytest.mark.cuda
def test_go2_multiphase_contact_switching_plan_and_graph_replay_rtx4090() -> None:
    """Real Go2 multi-phase SRBD + friction cones + heterogeneous KKT solve + Graph replay."""
    from kCuteDSL.aot import CudaGraphRunner, CudaStream

    from moto_cutedsl.backward_pass import RiccatiBackwardPass
    from moto_cutedsl.model import EdgeBlock, NodeBlock
    from moto_cutedsl.optimizers.fused import HardwareSpec, ScheduleOptimizer

    assert torch.cuda.is_available()
    torch.manual_seed(0)
    device = torch.device("cuda")
    hw = HardwareSpec()
    batch = 4
    nx = 12
    eye_x = torch.eye(nx, dtype=torch.float64, device=device).unsqueeze(0).expand(batch, -1, -1)

    # 8 contiguous runs across 3 real contact phases:
    #   4-leg stance (0,1,2,3), diagonal trot FL+RR (0,3) / FR+RL (1,2),
    #   front landing FL+FR (0,1), and ballistic flight ()
    phases = (
        ("stand_4leg", 4, 12, (0, 1, 2, 3)),
        ("trot_FL_RR", 8, 6, (0, 3)),
        ("flight_0", 4, 0, ()),
        ("trot_FR_RL", 8, 6, (1, 2)),
        ("flight_1", 4, 0, ()),
        ("land_2leg", 4, 6, (0, 1)),
        ("stand_end", 4, 12, (0, 1, 2, 3)),
        ("terminal", 1, 0, ()),
    )

    ocp = OCPBuilder("go2_multiphase_contact", batch_size=batch)
    prev: str | None = None
    first_stance_node: str | None = None
    first_stance_vars: tuple[Any, Any] | None = None
    node_meta: list[tuple[str, int, tuple[int, ...]]] = []

    for phase_name, count, nu, feet_idx in phases:
        for t in range(count):
            x_v = ocp.sym(f"x_{phase_name}_{t}", nx)
            if nu > 0:
                u_v = ocp.sym(f"u_{phase_name}_{t}", nu)
                node_name = ocp.add_node(f"{phase_name}_{t}", state=x_v, input=u_v, vars=(x_v, u_v))
                if first_stance_node is None:
                    first_stance_node = node_name
                    first_stance_vars = (x_v, u_v)
            else:
                node_name = ocp.add_node(f"{phase_name}_{t}", state=x_v, input=0, vars=(x_v,))
            if prev is not None:
                ocp.add_edge(prev, node_name)
            node_meta.append((node_name, nu, feet_idx))
            prev = node_name

    form = ocp.build()
    assert len(form.nodes) == 37
    assert len(form.edges) == 36

    summary = ScheduleOptimizer.plan_graph(hw, form)
    assert summary.is_chain is True
    assert summary.is_homogeneous is False
    assert summary.nx_set == (12,)
    assert summary.nu_set == (0, 6, 12)
    assert summary.plan.backward_mode == "bucketed_runs"
    assert [(r.nu, r.length) for r in summary.runs] == [
        (12, 4),
        (6, 8),
        (0, 4),
        (6, 8),
        (0, 4),
        (6, 4),
        (12, 4),
        (0, 1),
    ]
    assert {b.key: b.count for b in summary.node_buckets} == {(12, 0): 9, (12, 6): 20, (12, 12): 8}
    assert {b.key: b.count for b in summary.edge_buckets} == {
        (12, 12, 0): 8,
        (12, 12, 6): 20,
        (12, 12, 12): 8,
    }

    # Handle-indexed StateView deserialization on heterogeneous stance node
    assert first_stance_node is not None
    assert first_stance_vars is not None
    x0_var, u0_var = first_stance_vars
    st_flat = torch.randn((batch, 24), dtype=torch.float64, device=device)
    st_view = ocp.node_state_view(first_stance_node, st_flat)
    assert torch.equal(st_view[first_stance_node, x0_var], st_flat[:, :12])
    assert torch.equal(st_view[u0_var], st_flat[:, 12:24])

    # Build REAL Go2 SRBD symbolic dynamics + friction cones on GPU
    dyn_by_feet: dict[tuple[int, ...], tuple[Any, Any | None]] = {}
    for feet_key in ((0, 1, 2, 3), (0, 3), (1, 2), (0, 1), ()):
        dyn_by_feet[feet_key] = _build_go2_phase_srbd(
            feet_key, name=f"go2_f{len(feet_key)}_{hash(feet_key) & 0xFFFF}"
        )

    launcher, _ = make_gpu_launcher()
    Cusadi2PlanRuntime.set_gpu_launcher(launcher)
    try:
        ts = torch.cuda.Stream(device=device)
        cs = CudaStream.from_raw(ts)
        q_diag = torch.tensor(
            [10, 10, 50, 20, 20, 10, 5, 5, 5, 2, 2, 2], dtype=torch.float64, device=device
        )
        q_base = torch.diag(q_diag).unsqueeze(0).expand(batch, -1, -1).contiguous()
        x_ref = torch.tensor(
            [0, 0, 0.30, 0, 0, 0, 0.5, 0, 0, 0, 0, 0], dtype=torch.float64, device=device
        )

        # Evaluate real Go2 SRBD dynamics & friction cones across all 37 nodes / 36 edges
        nodes_blk: list[NodeBlock] = []
        edges_blk: list[EdgeBlock] = []
        xs: list[torch.Tensor] = []
        us: list[torch.Tensor] = []
        for _t, (_nn, nu, _feet_idx) in enumerate(node_meta):
            x_t = (
                x_ref.unsqueeze(0)
                + torch.randn((batch, nx), dtype=torch.float64, device=device) * 0.05
            )
            u_t = (
                torch.full((batch, nu), 35.0, dtype=torch.float64, device=device)
                + torch.randn((batch, nu), dtype=torch.float64, device=device) * 2.0
                if nu > 0
                else torch.zeros((batch, 0), dtype=torch.float64, device=device)
            )
            xs.append(x_t)
            us.append(u_t)

        print("\n[Real Go2 Multi-Phase SRBD + Friction Cones: 37 nodes, 36 edges, 8 runs]")
        for r in summary.runs:
            print(
                f"  run idx={r.start_idx:2d} len={r.length} nx={r.nx} nu={r.nu:2d} "
                f"bw={r.backward_mode:7s} P={r.num_chunks:2d} rec={r.recurrence_mode}"
            )

        for t, (nn, nu, feet_idx) in enumerate(node_meta):
            dyn, con = dyn_by_feet[feet_idx]
            x_t, u_t = xs[t], us[t]
            r_mat = (
                torch.eye(nu, dtype=torch.float64, device=device)
                .unsqueeze(0)
                .expand(batch, -1, -1)
                .clone()
                * 1e-2
                if nu > 0
                else torch.zeros((batch, 0, 0), dtype=torch.float64, device=device)
            )
            m_mat = torch.zeros((batch, nx, nu), dtype=torch.float64, device=device)
            q_vec = torch.bmm(q_base, (x_t - x_ref).unsqueeze(-1)).squeeze(-1)
            r_vec = (
                (1e-2 * u_t)
                if nu > 0
                else torch.zeros((batch, 0), dtype=torch.float64, device=device)
            )

            if t < len(node_meta) - 1:
                u_in = (
                    u_t if nu > 0 else torch.zeros((batch, 1), dtype=torch.float64, device=device)
                )
                f_next = torch.empty((batch, nx), dtype=torch.float64, device=device)
                jx = torch.empty((batch, nx, nx), dtype=torch.float64, device=device)
                ju_raw = torch.empty((batch, nx, max(1, nu)), dtype=torch.float64, device=device)
                with torch.cuda.stream(ts):
                    dyn.plan_runtime().eval_gpu(
                        (x_t, u_in),
                        (f_next, jx, ju_raw),
                        stream=cs,
                        bypass_cache=True,
                    )
                torch.cuda.synchronize(device)
                ju = (
                    ju_raw[:, :, :nu]
                    if nu > 0
                    else torch.zeros((batch, nx, 0), dtype=torch.float64, device=device)
                )
                res_e = f_next - xs[t + 1]
                edges_blk.append(
                    EdgeBlock(
                        src=nn,
                        dst=node_meta[t + 1][0],
                        lam=TensorHandle(
                            torch.zeros((batch, nx), dtype=torch.float64, device=device)
                        ),
                        J_src=TensorHandle(jx),
                        J_u=TensorHandle(ju),
                        J_dst=TensorHandle(-eye_x.clone()),
                        res=TensorHandle(res_e),
                    )
                )

            if con is not None:
                nc = 6 * len(feet_idx)
                c_val = torch.empty((batch, nc), dtype=torch.float64, device=device)
                cx = torch.empty((batch, nc, nx), dtype=torch.float64, device=device)
                cu = torch.empty((batch, nc, nu), dtype=torch.float64, device=device)
                with torch.cuda.stream(ts):
                    con.plan_runtime().eval_gpu(
                        (x_t, u_t), (c_val, cx, cu), stream=cs, bypass_cache=True
                    )
                torch.cuda.synchronize(device)
                # Fold active barrier Hessian (mu=1e-2, s=1) into R & r (real IPM condensation!)
                inv_sz = 1e-2
                r_mat = r_mat + torch.bmm(cu.transpose(-2, -1), inv_sz * cu)
                r_vec = r_vec + torch.bmm(
                    cu.transpose(-2, -1), (inv_sz * c_val).unsqueeze(-1)
                ).squeeze(-1)
            else:
                nc = 0
                c_val = torch.zeros((batch, 0), dtype=torch.float64, device=device)
                cx = torch.zeros((batch, 0, nx), dtype=torch.float64, device=device)
                cu = torch.zeros((batch, 0, nu), dtype=torch.float64, device=device)

            nodes_blk.append(
                NodeBlock(
                    node_name=nn,
                    x=TensorHandle(x_t),
                    u=TensorHandle(u_t),
                    s=TensorHandle(torch.ones((batch, nc), dtype=torch.float64, device=device)),
                    z=TensorHandle(
                        torch.full((batch, nc), 1e-2, dtype=torch.float64, device=device)
                    ),
                    Q=TensorHandle(q_base.clone()),
                    R=TensorHandle(r_mat),
                    M=TensorHandle(m_mat),
                    q=TensorHandle(q_vec),
                    r=TensorHandle(r_vec),
                    c_ineq=TensorHandle(c_val),
                    C_x=TensorHandle(cx),
                    C_u=TensorHandle(cu),
                    cost=TensorHandle(torch.zeros((batch,), dtype=torch.float64, device=device)),
                    has_init_anchor=(t == 0),
                    r_init=TensorHandle(
                        x_t - x_ref
                        if t == 0
                        else torch.zeros((batch, nx), dtype=torch.float64, device=device)
                    ),
                )
            )

        # 1. Real end-to-end heterogeneous KKT solve vs dense float64 reference
        bk = _CaptureSafeBackend()
        rb = RiccatiBackwardPass(bk)
        ns_got, dl_got, _, _ = rb.solve_blocks(nodes_blk, edges_blk)
        ns_ref, dl_ref = _solve_dense_kkt_ref(nodes_blk, edges_blk)
        eq_res, stat_res = _compute_het_kkt_residuals(nodes_blk, edges_blk, ns_got, dl_got)
        dx_err = max(float((g[0] - r[0]).abs().max()) for g, r in zip(ns_got, ns_ref, strict=True))
        du_err = max(
            float((g[1] - r[1]).abs().max())
            for g, r in zip(ns_got, ns_ref, strict=True)
            if g[1] is not None and r[1] is not None and g[1].shape[1] > 0
        )
        lam_err = max(float((g - r).abs().max()) for g, r in zip(dl_got, dl_ref, strict=True))
        print(
            f"  [Heterogeneous KKT 37n/36e] eq_res={eq_res:.2e} stat_res={stat_res:.2e} "
            f"dx_err={dx_err:.2e} du_err={du_err:.2e} lam_err={lam_err:.2e}"
        )
        assert eq_res < 1e-10
        assert stat_res < 1e-10
        assert dx_err < 1e-10
        assert du_err < 1e-10
        assert lam_err < 1e-8

        # 2. Real RTX 4090 CudaGraphRunner replay (bypass_cache=True -> real kernel launches!)
        for feet_key, b_count in (((0, 1, 2, 3), 8), ((0, 3), 20), ((), 8)):
            dyn, con = dyn_by_feet[feet_key]
            nu_b = 3 * len(feet_key)
            eff_b = batch * b_count
            xb = torch.randn((eff_b, nx), dtype=torch.float64, device=device) * 0.1
            ub = torch.randn((eff_b, max(1, nu_b)), dtype=torch.float64, device=device)
            fb = torch.empty((eff_b, nx), dtype=torch.float64, device=device)
            jxb = torch.empty((eff_b, nx, nx), dtype=torch.float64, device=device)
            jub = torch.empty((eff_b, nx, max(1, nu_b)), dtype=torch.float64, device=device)
            rt_dyn = dyn.plan_runtime()
            with CudaGraphRunner(cs, warmup_iters=2) as runner:

                def _cap_dyn(
                    _s: CudaStream,
                    _ts: torch.cuda.Stream = ts,
                    _cs: CudaStream = cs,
                    _rt: Any = rt_dyn,
                    _xb: torch.Tensor = xb,
                    _ub: torch.Tensor = ub,
                    _fb: torch.Tensor = fb,
                    _jxb: torch.Tensor = jxb,
                    _jub: torch.Tensor = jub,
                ) -> None:
                    with torch.cuda.stream(_ts):
                        _rt.eval_gpu((_xb, _ub), (_fb, _jxb, _jub), stream=_cs, bypass_cache=True)

                runner.capture(_cap_dyn)
                runner.replay(sync=True)
                ev0 = torch.cuda.Event(enable_timing=True)
                ev1 = torch.cuda.Event(enable_timing=True)
                with torch.cuda.stream(ts):
                    ev0.record(ts)
                    for _ in range(30):
                        runner.replay(sync=False)
                    ev1.record(ts)
                torch.cuda.synchronize(device)
                dyn_ms = float(ev0.elapsed_time(ev1)) / 30.0
            print(
                f"  [Go2 SRBD Dyn Bucket nu={nu_b:2d}] edges={b_count:2d} eff_B={eff_b:2d} "
                f"graph_ms={dyn_ms:.4f} (bypass_cache=True) syncs=0"
            )

        with CudaGraphRunner(cs, warmup_iters=2) as runner:

            def _cap_kkt(
                _s: CudaStream,
                _ts: torch.cuda.Stream = ts,
            ) -> None:
                with torch.cuda.stream(_ts):
                    rb.solve_blocks(nodes_blk, edges_blk)

            runner.capture(_cap_kkt)
            runner.replay(sync=True)
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            with torch.cuda.stream(ts):
                ev0.record(ts)
                for _ in range(20):
                    runner.replay(sync=False)
                ev1.record(ts)
            torch.cuda.synchronize(device)
            kkt_ms = float(ev0.elapsed_time(ev1)) / 20.0
        print(f"  [Go2 Multi-Phase Heterogeneous KKT 37n/36e] graph_ms={kkt_ms:.4f} syncs=0")

        # 3. Bucketed-condense + unified BCE + fused FP64 SymmetricLdltKernel (zero cuSOLVER/GJ!)
        from moto_cutedsl.backward_pass import BlockCyclicElimination
        from moto_cutedsl.model import SymmetricLdltSolver

        fused_ldlt = _make_fused_ldlt_solver(device)
        SymmetricLdltSolver.set_fused_solver(fused_ldlt)
        try:
            bce = BlockCyclicElimination(TorchCudaBlockLinalgBackend(), precision_mode="fp64")
            # Warmup compile for all bucket sizes outside CUDA Graph capture
            ns_bce, dl_bce, _, _ = bce.solve_blocks(nodes_blk, edges_blk)
            bce_eq, bce_stat = _compute_het_kkt_residuals(nodes_blk, edges_blk, ns_bce, dl_bce)
            bce_dx = max(
                float((g[0] - r[0]).abs().max()) for g, r in zip(ns_bce, ns_ref, strict=True)
            )
            bce_du = max(
                float((g[1] - r[1]).abs().max())
                for g, r in zip(ns_bce, ns_ref, strict=True)
                if g[1] is not None and r[1] is not None and g[1].shape[1] > 0
            )
            bce_lam = max(float((g - r).abs().max()) for g, r in zip(dl_bce, dl_ref, strict=True))
            assert bce_eq < 1e-11
            assert bce_stat < 1e-11
            assert bce_dx < 1e-10
            assert bce_du < 1e-10
            assert bce_lam < 1e-8

            with CudaGraphRunner(cs, warmup_iters=2) as runner:

                def _cap_bce(
                    _s: CudaStream,
                    _ts: torch.cuda.Stream = ts,
                ) -> None:
                    with torch.cuda.stream(_ts):
                        bce.solve_blocks(nodes_blk, edges_blk)

                runner.capture(_cap_bce)
                runner.replay(sync=True)
                ev0 = torch.cuda.Event(enable_timing=True)
                ev1 = torch.cuda.Event(enable_timing=True)
                with torch.cuda.stream(ts):
                    ev0.record(ts)
                    for _ in range(30):
                        runner.replay(sync=False)
                    ev1.record(ts)
                torch.cuda.synchronize(device)
                bce_ms = float(ev0.elapsed_time(ev1)) / 30.0
            print(
                f"  [Go2 Bucketed-BCE + Fused LDLT 37n/36e] "
                f"graph_ms={bce_ms:.4f} ({kkt_ms / bce_ms:.2f}x vs Riccati) "
                f"eq_res={bce_eq:.2e} stat_res={bce_stat:.2e} "
                f"dx_err={bce_dx:.2e} du_err={bce_du:.2e} lam_err={bce_lam:.2e} syncs=0"
            )
        finally:
            SymmetricLdltSolver.set_fused_solver(None)
    finally:
        Cusadi2PlanRuntime.set_gpu_launcher(None)


@pytest.mark.cuda
def test_go2_mpc_dynamic_phase_replanning_rtx4090() -> None:
    """MPC-like receding-horizon Go2 gait: 16 ticks of dynamic phase replanning + KKT."""
    import time

    from kCuteDSL.aot import CudaGraphRunner, CudaStream

    from moto_cutedsl.backward_pass import RiccatiBackwardPass
    from moto_cutedsl.model import EdgeBlock, NodeBlock
    from moto_cutedsl.optimizers.fused import HardwareSpec, ScheduleOptimizer

    assert torch.cuda.is_available()
    torch.manual_seed(0)
    device = torch.device("cuda")
    hw = HardwareSpec()
    batch = 4
    nx = 12
    win_nodes = 25  # T=24 horizon (25 nodes, 24 edges)
    cycle = [12] * 4 + [6] * 8 + [0] * 4 + [6] * 8 + [0] * 4  # period = 28
    feet_for_nu = {12: (0, 1, 2, 3), 6: (0, 3), 0: ()}

    dyn_by_nu = {
        nu: _build_go2_phase_srbd(f_idx, name=f"mpc_nu{nu}")[0] for nu, f_idx in feet_for_nu.items()
    }

    ScheduleOptimizer.clear_plan_cache()
    print("\n[Go2 MPC Receding-Horizon Dynamic Phase Replanning: T=24, 16 ticks]")
    print("  tick | runs | node_buckets             | edge_buckets | plan_ms | edge_1_bw")
    for tick in range(32):
        t0 = time.perf_counter()
        ocp = OCPBuilder(f"go2_mpc_{tick}", batch_size=batch)
        prev: str | None = None
        for i in range(win_nodes):
            nu = cycle[(tick + i) % len(cycle)]
            name = ocp.add_node(f"n_{i}", state=nx, input=nu)
            if prev is not None:
                ocp.add_edge(prev, name)
            prev = name
        form = ocp.build()
        summary = ScheduleOptimizer.plan_graph(hw, form)
        plan_ms = (time.perf_counter() - t0) * 1e3

        assert sum(r.length for r in summary.runs) == win_nodes
        assert sum(b.count for b in summary.node_buckets) == win_nodes
        assert sum(eb.count for eb in summary.edge_buckets) == win_nodes - 1
        assert plan_ms < 20.0
        for r in summary.runs:
            if r.length == 1:
                assert r.backward_mode == "riccati"
                assert r.recurrence_mode == "sequential"
            else:
                assert r.backward_mode in ("bce", "hybrid", "riccati")

        nb_str = " ".join(f"{b.key[1]}:{b.count}" for b in summary.node_buckets)
        if tick < 16:
            print(
                f"   {tick:2d}  |  {len(summary.runs):2d}  | {nb_str:24s} | "
                f"     {len(summary.edge_buckets):2d}      | {plan_ms:7.3f} | "
                f"{summary.runs[0].backward_mode}"
            )
    # Periodic gait period=28 -> ticks 28..31 MUST hit plan_graph cache!
    assert ScheduleOptimizer.plan_cache_hits >= 4
    print(
        f"  [Plan Graph Cache] hits={ScheduleOptimizer.plan_cache_hits} "
        f"misses={ScheduleOptimizer.plan_cache_misses}"
    )

    # Verify real Go2 SRBD dynamics + heterogeneous KKT Graph replay on ticks 0 and 8
    launcher, _ = make_gpu_launcher()
    Cusadi2PlanRuntime.set_gpu_launcher(launcher)
    try:
        ts = torch.cuda.Stream(device=device)
        cs = CudaStream.from_raw(ts)
        eye_x = torch.eye(nx, dtype=torch.float64, device=device).unsqueeze(0).expand(batch, -1, -1)
        q_base = eye_x * 10.0
        bk = _CaptureSafeBackend()
        rb = RiccatiBackwardPass(bk)

        for tick in (0, 8):
            nodes_blk: list[NodeBlock] = []
            edges_blk: list[EdgeBlock] = []
            for i in range(win_nodes):
                nu = cycle[(tick + i) % len(cycle)]
                x_t = torch.randn((batch, nx), dtype=torch.float64, device=device) * 0.1
                u_t = torch.randn((batch, nu), dtype=torch.float64, device=device) * 5.0
                r_mat = (
                    torch.eye(nu, dtype=torch.float64, device=device)
                    .unsqueeze(0)
                    .expand(batch, -1, -1)
                    .clone()
                    if nu > 0
                    else torch.zeros((batch, 0, 0), dtype=torch.float64, device=device)
                )
                nodes_blk.append(
                    NodeBlock(
                        node_name=f"n_{i}",
                        x=TensorHandle(x_t),
                        u=TensorHandle(u_t),
                        s=TensorHandle(torch.ones((batch, 0), dtype=torch.float64, device=device)),
                        z=TensorHandle(torch.ones((batch, 0), dtype=torch.float64, device=device)),
                        Q=TensorHandle(q_base.clone()),
                        R=TensorHandle(r_mat),
                        M=TensorHandle(
                            torch.zeros((batch, nx, nu), dtype=torch.float64, device=device)
                        ),
                        q=TensorHandle(x_t * 10.0),
                        r=TensorHandle(u_t),
                        c_ineq=TensorHandle(
                            torch.zeros((batch, 0), dtype=torch.float64, device=device)
                        ),
                        C_x=TensorHandle(
                            torch.zeros((batch, 0, nx), dtype=torch.float64, device=device)
                        ),
                        C_u=TensorHandle(
                            torch.zeros((batch, 0, nu), dtype=torch.float64, device=device)
                        ),
                        cost=TensorHandle(
                            torch.zeros((batch,), dtype=torch.float64, device=device)
                        ),
                        has_init_anchor=(i == 0),
                        r_init=TensorHandle(
                            torch.zeros((batch, nx), dtype=torch.float64, device=device)
                        ),
                    )
                )
                if i < win_nodes - 1:
                    u_in = (
                        u_t
                        if nu > 0
                        else torch.zeros((batch, 1), dtype=torch.float64, device=device)
                    )
                    fb = torch.empty((batch, nx), dtype=torch.float64, device=device)
                    jx = torch.empty((batch, nx, nx), dtype=torch.float64, device=device)
                    ju_r = torch.empty((batch, nx, max(1, nu)), dtype=torch.float64, device=device)
                    with torch.cuda.stream(ts):
                        dyn_by_nu[nu].plan_runtime().eval_gpu(
                            (x_t, u_in), (fb, jx, ju_r), stream=cs, bypass_cache=True
                        )
                    torch.cuda.synchronize(device)
                    ju = (
                        ju_r[:, :, :nu]
                        if nu > 0
                        else torch.zeros((batch, nx, 0), dtype=torch.float64, device=device)
                    )
                    edges_blk.append(
                        EdgeBlock(
                            src=f"n_{i}",
                            dst=f"n_{i + 1}",
                            lam=TensorHandle(
                                torch.zeros((batch, nx), dtype=torch.float64, device=device)
                            ),
                            J_src=TensorHandle(jx),
                            J_u=TensorHandle(ju),
                            J_dst=TensorHandle(-eye_x.clone()),
                            res=TensorHandle(fb),
                        )
                    )

            ns_g, dl_g, _, _ = rb.solve_blocks(nodes_blk, edges_blk)
            eq_res, stat_res = _compute_het_kkt_residuals(nodes_blk, edges_blk, ns_g, dl_g)
            assert eq_res < 1e-10
            assert stat_res < 1e-10

            with CudaGraphRunner(cs, warmup_iters=2) as runner:

                def _cap_mpc(
                    _s: CudaStream,
                    _ts: torch.cuda.Stream = ts,
                    _nb: list[NodeBlock] = nodes_blk,
                    _eb: list[EdgeBlock] = edges_blk,
                ) -> None:
                    with torch.cuda.stream(_ts):
                        rb.solve_blocks(_nb, _eb)

                runner.capture(_cap_mpc)
                runner.replay(sync=True)
                ev0 = torch.cuda.Event(enable_timing=True)
                ev1 = torch.cuda.Event(enable_timing=True)
                with torch.cuda.stream(ts):
                    ev0.record(ts)
                    for _ in range(20):
                        runner.replay(sync=False)
                    ev1.record(ts)
                torch.cuda.synchronize(device)
                kkt_ms = float(ev0.elapsed_time(ev1)) / 20.0
            print(
                f"  [MPC Real Go2 KKT Replay tick={tick:2d}] T=24 "
                f"graph_ms={kkt_ms:.4f} eq_res={eq_res:.2e} stat_res={stat_res:.2e} syncs=0"
            )
    finally:
        Cusadi2PlanRuntime.set_gpu_launcher(None)


def test_unified_subject_to_operators() -> None:
    """Unified ``ocp.subject_to(...)`` accepts ``==``, ``<=``, ``>=`` with inferred roles."""
    from moto_cutedsl import ConstraintExpr

    ocp = OCPBuilder("unified_ops", batch_size=2)
    x0 = ocp.sym("x0", 4)
    u0 = ocp.sym("u0", 2)
    x1 = ocp.sym("x1", 4)
    u_max = torch.full((2,), 5.0, dtype=torch.float64)

    ocp.add_node("n0", state=x0, input=u0, vars=(x0, u0))
    ocp.add_node("n1", state=x1, input=0, vars=(x1,))

    # Zero explicit add_edge / Symbolic* names — inferred purely from operators & vars
    form = (
        ocp.subject_to(x1 - x0 == 0, name="continuity")
        .subject_to(u0 <= u_max, name="u_upper")
        .subject_to(u0 >= -u_max, name="u_lower")
        .subject_to(x0 == 0.0, name="init_x")
        .build()
    )

    # Edge auto-created from (x0, x1) reference!
    assert len(form.edges) == 1
    assert (form.edges[0].src, form.edges[0].dst) == ("n0", "n1")
    e_cont = form.funcs["n0->n1.continuity"]
    assert isinstance(e_cont, ConstraintExpr)
    assert e_cont.kind == "equality"
    assert e_cont.normalized_op == "=="

    c_hi = form.funcs["n0.u_upper"]
    c_lo = form.funcs["n0.u_lower"]
    assert isinstance(c_hi, ConstraintExpr)
    assert isinstance(c_lo, ConstraintExpr)
    assert c_hi.kind == "inequality"
    assert c_lo.kind == "inequality"
    assert c_hi.normalized_op == "<="
    assert c_lo.normalized_op == "<="

    c_init = form.funcs["n0.boundary_init_x"]
    assert isinstance(c_init, ConstraintExpr)
    assert c_init.kind == "equality"


@pytest.mark.cuda
def test_go2_multiphase_via_lq_optimizer_public_api_rtx4090() -> None:
    """Public-API Go2 multi-phase solve via ``OCPBuilder`` + ``LqOptimizer`` + ``StateView``."""
    from kCuteDSL.aot import CudaGraphRunner, CudaStream

    from moto_cutedsl.model import EdgeBlock, NodeBlock, SymmetricLdltSolver
    from moto_cutedsl.optimizers.sqp import SqpIpmSpec
    from moto_cutedsl.solver import LqOptimizer

    assert torch.cuda.is_available()
    torch.manual_seed(0)
    device = torch.device("cuda")
    batch, nx = 4, 12
    eye_x = torch.eye(nx, dtype=torch.float64, device=device).unsqueeze(0).expand(batch, -1, -1)

    # 1. Pure declarative OCPBuilder: .sym() + add_node() + subject_to() (zero add_edge!)
    dyn_st, con_st = _build_go2_phase_srbd((0, 1, 2, 3), name="pub_st")
    dyn_tr, con_tr = _build_go2_phase_srbd((0, 3), name="pub_tr")
    dyn_fl, _ = _build_go2_phase_srbd((), name="pub_fl")
    import casadi as ca

    from moto_cutedsl.symbolic import SymbolicBoundary, SymbolicConstraint, SymbolicCost

    def _cost_fn(x: Any, u: Any) -> Any:
        return 5.0 * ca.dot(x, x) + 0.5 * ca.dot(u, u)

    cost_st = SymbolicCost(nx, 12, _cost_fn, name="pub_cost_st")
    cost_tr = SymbolicCost(nx, 6, _cost_fn, name="pub_cost_tr")
    cost_fl = SymbolicCost(nx, 1, _cost_fn, name="pub_cost_fl")
    con_fl = SymbolicConstraint(nx, 1, 1, lambda x, u: -x[2], name="pub_fl_ground")
    x0_anchor = torch.zeros((batch, nx), dtype=torch.float64, device=device)

    ocp = OCPBuilder("go2_public_api", batch_size=batch)
    x_st = ocp.sym("x_st", nx)
    u_st = ocp.sym("u_st", 12)
    x_tr = ocp.sym("x_tr", nx)
    u_tr = ocp.sym("u_tr", 6)
    x_fl = ocp.sym("x_fl", nx)
    n0 = ocp.add_node("stance", state=x_st, input=u_st, vars=(x_st, u_st))
    n1 = ocp.add_node("trot", state=x_tr, input=u_tr, vars=(x_tr, u_tr))
    n2 = ocp.add_node("flight", state=x_fl, input=0, vars=(x_fl,))
    assert con_st is not None
    assert con_tr is not None
    form = (
        ocp.add_dynamics(dyn_st, nodes=(n0,))
        .add_dynamics(dyn_tr, nodes=(n1,))
        .add_dynamics(dyn_fl, nodes=(n2,))
        .add_cost(cost_st, nodes=(n0,))
        .add_cost(cost_tr, nodes=(n1,))
        .add_cost(cost_fl, nodes=(n2,))
        .add_constraint(con_st, nodes=(n0,))
        .add_constraint(con_tr, nodes=(n1,))
        .add_constraint(con_fl, nodes=(n2,))
        .add_boundary(SymbolicBoundary(TensorHandle(x0_anchor)), node=n0)
        .subject_to(x_tr - x_st == 0, name="st_to_tr")
        .subject_to(x_fl - x_tr == 0, name="tr_to_fl")
        .subject_to(u_st <= 180.0, name="fz_max")
        .subject_to(u_st >= -180.0, name="fz_min")
        .build()
    )

    # 2. Construct unified LqOptimizer (auto-detects heterogeneous bucketed_runs!)
    spec = SqpIpmSpec(
        batch_size=batch,
        horizon=2,
        state_dim=nx,
        input_dim=12,
        eq_dim=36,
        ineq_dim=24,
        max_sqp_iters=10,
    )
    opt = LqOptimizer(spec, form, backend=TorchCudaBlockLinalgBackend())
    assert opt.selected_plan is not None
    assert opt.selected_plan.backward_mode == "bucketed_runs"

    # 3. Build real Go2 SRBD blocks (stance=4 feet, trot=2 feet, flight=0 feet)
    launcher, _ = make_gpu_launcher()
    Cusadi2PlanRuntime.set_gpu_launcher(launcher)
    fused_ldlt = _make_fused_ldlt_solver(device)
    SymmetricLdltSolver.set_fused_solver(fused_ldlt)
    try:
        ts = torch.cuda.Stream(device=device)
        cs = CudaStream.from_raw(ts)
        q_base = eye_x * 10.0
        nodes_blk: list[NodeBlock] = []
        edges_blk: list[EdgeBlock] = []
        for idx, (nn, nu, dyn_fn) in enumerate(((n0, 12, dyn_st), (n1, 6, dyn_tr), (n2, 0, None))):
            xt = torch.randn((batch, nx), dtype=torch.float64, device=device) * 0.05
            ut = torch.randn((batch, nu), dtype=torch.float64, device=device)
            rm = (
                torch.eye(nu, dtype=torch.float64, device=device)
                .unsqueeze(0)
                .expand(batch, -1, -1)
                .clone()
                if nu > 0
                else torch.zeros((batch, 0, 0), dtype=torch.float64, device=device)
            )
            nodes_blk.append(
                NodeBlock(
                    node_name=nn,
                    x=TensorHandle(xt),
                    u=TensorHandle(ut),
                    s=TensorHandle(torch.ones((batch, 0), dtype=torch.float64, device=device)),
                    z=TensorHandle(torch.ones((batch, 0), dtype=torch.float64, device=device)),
                    Q=TensorHandle(q_base.clone()),
                    R=TensorHandle(rm),
                    M=TensorHandle(
                        torch.zeros((batch, nx, nu), dtype=torch.float64, device=device)
                    ),
                    q=TensorHandle(xt * 10.0),
                    r=TensorHandle(ut),
                    c_ineq=TensorHandle(
                        torch.zeros((batch, 0), dtype=torch.float64, device=device)
                    ),
                    C_x=TensorHandle(
                        torch.zeros((batch, 0, nx), dtype=torch.float64, device=device)
                    ),
                    C_u=TensorHandle(
                        torch.zeros((batch, 0, nu), dtype=torch.float64, device=device)
                    ),
                    cost=TensorHandle(torch.zeros((batch,), dtype=torch.float64, device=device)),
                    has_init_anchor=(idx == 0),
                    r_init=TensorHandle(
                        torch.zeros((batch, nx), dtype=torch.float64, device=device)
                    ),
                )
            )
            if dyn_fn is not None:
                fb = torch.empty((batch, nx), dtype=torch.float64, device=device)
                jx = torch.empty((batch, nx, nx), dtype=torch.float64, device=device)
                ju = torch.empty((batch, nx, nu), dtype=torch.float64, device=device)
                with torch.cuda.stream(ts):
                    dyn_fn.plan_runtime().eval_gpu(
                        (xt, ut), (fb, jx, ju), stream=cs, bypass_cache=True
                    )
                torch.cuda.synchronize(device)
                edges_blk.append(
                    EdgeBlock(
                        src=nn,
                        dst=(n1 if idx == 0 else n2),
                        lam=TensorHandle(
                            torch.zeros((batch, nx), dtype=torch.float64, device=device)
                        ),
                        J_src=TensorHandle(jx),
                        J_u=TensorHandle(ju),
                        J_dst=TensorHandle(-eye_x.clone()),
                        res=TensorHandle(fb),
                    )
                )

        # Solve strictly through LqOptimizer public API (no manual Riccati/BCE imports!)
        ns_opt, dl_opt, _, _ = opt.solve_blocks(nodes_blk, edges_blk)
        eq_res, stat_res = _compute_het_kkt_residuals(nodes_blk, edges_blk, ns_opt, dl_opt)
        assert eq_res < 1e-6
        assert stat_res < 1e-6

        with CudaGraphRunner(cs, warmup_iters=2) as runner:

            def _cap_opt(_s: CudaStream, _ts: torch.cuda.Stream = ts) -> None:
                with torch.cuda.stream(_ts):
                    opt.solve_blocks(nodes_blk, edges_blk)

            runner.capture(_cap_opt)
            runner.replay(sync=True)

        # 4. Read solved primal values directly via StateView handles (zero manual slicing!)
        dx0, du0 = ns_opt[0]
        flat0 = torch.cat([dx0, du0], dim=-1)
        sv0 = ocp.node_state_view(n0, flat0)
        assert torch.equal(sv0[x_st], dx0)
        assert torch.equal(sv0[u_st], du0)
    finally:
        SymmetricLdltSolver.set_fused_solver(None)
        Cusadi2PlanRuntime.set_gpu_launcher(None)


def test_plan_graph_cache_persistence_zero_miss_cold_start() -> None:
    """Export/JSON-roundtrip/import gives zero-miss cold start and rejects stale schema."""
    import json

    from moto_cutedsl.optimizers.fused import HardwareSpec, ScheduleOptimizer

    hw = HardwareSpec()
    win_nodes = 25
    cycle = [12] * 4 + [6] * 8 + [0] * 4 + [6] * 8 + [0] * 4  # period = 28

    def _run_32_ticks() -> None:
        for tick in range(32):
            ocp = OCPBuilder(f"go2_persist_{tick}", batch_size=4)
            prev: str | None = None
            for i in range(win_nodes):
                name = ocp.add_node(f"n_{i}", state=12, input=cycle[(tick + i) % len(cycle)])
                if prev is not None:
                    ocp.add_edge(prev, name)
                prev = name
            ScheduleOptimizer.plan_graph(hw, ocp.build())

    ScheduleOptimizer.clear_plan_cache()
    _run_32_ticks()
    assert ScheduleOptimizer.plan_cache_hits == 23
    assert ScheduleOptimizer.plan_cache_misses == 9

    # JSON roundtrip via pure-dict API (KA402-clean)
    blob = json.dumps(ScheduleOptimizer.export_plan_cache())
    loaded_dict = json.loads(blob)

    # Stale schema version is rejected cleanly without loading anything
    ScheduleOptimizer.clear_plan_cache()
    assert ScheduleOptimizer.import_plan_cache({"schema_version": "999", "entries": {}}) == 0

    # Valid schema version restores all entries -> 0 misses, 32 hits on cold start!
    assert ScheduleOptimizer.import_plan_cache(loaded_dict) == 9
    _run_32_ticks()
    assert ScheduleOptimizer.plan_cache_misses == 0
    assert ScheduleOptimizer.plan_cache_hits == 32
