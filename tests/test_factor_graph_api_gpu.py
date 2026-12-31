"""Tests for pure declarative minimize + subject_to FactorGraph & OCPBuilder API."""

from __future__ import annotations

import pytest
import torch
from kCuteDSL.aot import CudaGraphRunner, CudaStream

from moto_cutedsl import (
    ExecutionDispatchPlan,
    FactorGraph,
    HardwareSpec,
    OCPBuilder,
)
from moto_cutedsl.optimizers.fused import (
    ScheduleAutotuner,
    ScheduleOptimizer,
)

pytestmark = pytest.mark.xdist_group("gpu_serial")


def test_cross_hardware_dispatch_matrix() -> None:
    """Verify ScheduleOptimizer.plan_dispatch adapts cleanly across 4090/5090/H100/Orin/SM75."""
    rtx4090 = HardwareSpec(
        device_name="RTX 4090", cc_major=8, cc_minor=9, sms=128, max_smem_optin=100 * 1024
    )
    rtx5090 = HardwareSpec(
        device_name="RTX 5090", cc_major=12, cc_minor=0, sms=170, max_smem_optin=128 * 1024
    )
    h100 = HardwareSpec(
        device_name="H100", cc_major=9, cc_minor=0, sms=132, max_smem_optin=228 * 1024
    )
    orin = HardwareSpec(
        device_name="Jetson Orin", cc_major=8, cc_minor=7, sms=16, max_smem_optin=64 * 1024
    )
    sm75 = HardwareSpec(device_name="T4", cc_major=7, cc_minor=5, sms=40, max_smem_optin=64 * 1024)

    assert HardwareSpec.from_dict(rtx4090.to_dict()) == rtx4090
    assert (
        ScheduleOptimizer.plan_dispatch(16, horizon=16, nx=4, nu=2, hw=rtx4090).chain_solver
        == "persistent_bcr"
    )
    p_g1 = ScheduleOptimizer.plan_dispatch(128, horizon=100, nx=70, nu=29, hw=rtx4090)
    assert p_g1.spd_solver == "smem_narrow"
    assert p_g1.chain_solver == "twisted_bt"
    assert p_g1.use_tf32_mma is True
    assert (
        ScheduleOptimizer.plan_dispatch(128, horizon=100, nx=118, nu=53, hw=rtx4090).spd_solver
        == "smem_wide"
    )
    p_fem = ScheduleOptimizer.plan_dispatch(128, horizon=1, nx=3000, hw=rtx4090)
    assert p_fem.spd_solver == "blocked_ldlt"
    assert p_fem.blocked_nb == 128

    for hw in (rtx5090, h100):
        pd = ScheduleOptimizer.plan_dispatch(128, horizon=100, nx=118, nu=53, hw=hw)
        assert pd.spd_solver == "smem_wide"
        assert pd.use_tf32_mma is True

    p_orin = ScheduleOptimizer.plan_dispatch(4, horizon=100, nx=118, nu=53, hw=orin)
    assert p_orin.spd_solver == "blocked_ldlt"
    assert p_orin.chain_solver == "twisted_bt"
    assert (
        ScheduleOptimizer.plan_dispatch(32, horizon=100, nx=70, nu=29, hw=sm75).use_tf32_mma
        is False
    )
    assert (
        ScheduleOptimizer.plan_dispatch(
            1, horizon=256, nx=171, heterogeneous=True, num_tasks=256, hw=rtx4090
        ).spd_solver
        == "persistent_hetero"
    )
    assert (
        ScheduleOptimizer.plan_dispatch(
            1, horizon=12800, nx=171, heterogeneous=True, num_tasks=12800, hw=rtx4090
        ).spd_solver
        == "smem_wide"
    )


def test_autotuner_and_ocp_builder_minimize() -> None:
    """Verify ScheduleAutotuner round-trip and OCPBuilder.minimize() alias exists."""
    hw = HardwareSpec()
    tuner = ScheduleAutotuner()
    table: dict[str, dict[str, object]] = {}

    def _measure(plan: ExecutionDispatchPlan) -> tuple[float, float]:
        if plan.blocked_nb == 64:
            return (1.25, 1e-6)
        if plan.blocked_nb == 128:
            return (0.50, 1e-2)
        return (2.50, 1e-6)

    winner = tuner.tune_dispatch(
        hw, batch=128, horizon=1, nx=3000, measure_fn=_measure, tuning_table=table
    )
    assert winner.blocked_nb == 64
    assert hasattr(OCPBuilder, "minimize")


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_declarative_minimize_subject_to_all_4_scenarios_gpu() -> None:
    """Verify ZERO-config var/vars + minimize + subject_to + compile + solve (no bootstrap!)."""
    stream = CudaStream.create()
    torch.cuda.set_stream(torch.cuda.ExternalStream(stream.handle))
    gen = torch.Generator(device="cuda").manual_seed(2026)

    # 1. FEM dense SPD: minimize(0.5 * u.T @ A @ u - u.T @ b) -> A u = b
    g_fem = FactorGraph("fem_spd", batch_size=4)
    u = g_fem.var("u", dim=70)
    m = torch.randn((4, 70, 70), dtype=torch.float32, device="cuda", generator=gen) * 0.04
    a_mat = (torch.bmm(m, m.transpose(-1, -2)) + 2.0 * torch.eye(70, device="cuda")).contiguous()
    b_vec = torch.randn((4, 70, 1), dtype=torch.float32, device="cuda", generator=gen)
    g_fem.minimize(0.5 * u.T @ a_mat @ u - u.T @ b_vec)
    c_fem = g_fem.compile()
    assert c_fem.topology == "single_dense_spd"
    assert c_fem.plan.spd_solver == "smem_narrow"
    sol_fem = c_fem.solve()
    torch.cuda.synchronize()
    rel_fem = float(
        (torch.bmm(a_mat.double(), sol_fem[u].double()) - b_vec.double()).norm()
        / (1.0 + b_vec.double().norm())
    )
    assert rel_fem < 1e-5

    # 2. Block-tridiagonal chain: minimize unary + pairwise cross terms
    for b_sz, m_len, n_dim, expected_chain in (
        (16, 17, 4, "persistent_bcr"),
        (32, 17, 24, "twisted_bt"),
    ):
        g_ch = FactorGraph("chain", batch_size=b_sz)
        x = g_ch.vars("x", m_len, dim=n_dim)
        d_blk = (
            (4.0 * torch.eye(n_dim, device="cuda"))
            .unsqueeze(0)
            .expand(b_sz, n_dim, n_dim)
            .contiguous()
        )
        l_all = torch.randn((b_sz, m_len, n_dim, n_dim), device="cuda", generator=gen) * 0.02
        r_all = torch.randn((b_sz, m_len, n_dim), device="cuda", generator=gen)
        for i in range(m_len):
            g_ch.minimize(0.5 * x[i].T @ d_blk @ x[i] - x[i].T @ r_all[:, i])
        for i in range(m_len - 1):
            c_ij = l_all[:, i + 1].transpose(-1, -2).contiguous()
            g_ch.minimize(x[i].T @ c_ij @ x[i + 1])
        c_ch = g_ch.compile()
        assert c_ch.topology == "tridiagonal_chain"
        assert c_ch.plan.chain_solver == expected_chain
        sol_ch = c_ch.solve()
        torch.cuda.synchronize()
        runner = CudaGraphRunner(stream=stream)

        def _cap_ch(_s: CudaStream, _cc: object = c_ch) -> None:
            _ = _cc.solve(stream=_s)  # type: ignore[attr-defined]

        runner.capture(_cap_ch)
        runner.replay()
        torch.cuda.synchronize()
        res_sq = 0.0
        for t in range(m_len):
            rt = (
                torch.bmm(d_blk.double(), sol_ch[x[t]].double().unsqueeze(-1)).squeeze(-1)
                - r_all[:, t].double()
            )
            if t > 0:
                rt = rt + torch.bmm(
                    l_all[:, t].double(), sol_ch[x[t - 1]].double().unsqueeze(-1)
                ).squeeze(-1)
            if t < m_len - 1:
                c_ij = l_all[:, t + 1].transpose(-1, -2).double()
                rt = rt + torch.bmm(c_ij, sol_ch[x[t + 1]].double().unsqueeze(-1)).squeeze(-1)
            res_sq += float(rt.pow(2).sum())
        assert (res_sq**0.5) / (1.0 + float(r_all.double().norm())) < 1e-4

    # 3. Heterogeneous multi-robot fleet: pure loop of minimize() — NO special API!
    dims = [70, 99, 128, 171] * 2
    g_het = FactorGraph("fleet")
    robots = [g_het.var(f"r{i}", dim=d) for i, d in enumerate(dims)]
    h_list = [(2.0 * torch.eye(d, dtype=torch.float32, device="cuda")).contiguous() for d in dims]
    b_list = [
        torch.randn((d, 141 if d <= 128 else 237), device="cuda", generator=gen) for d in dims
    ]
    for r_i, h_i, b_i in zip(robots, h_list, b_list, strict=True):
        g_het.minimize(0.5 * r_i.T @ h_i @ r_i - r_i.T @ b_i)
    c_het = g_het.compile()
    assert c_het.topology == "hetero_block_forest"
    assert c_het.plan.spd_solver == "persistent_hetero"
    sol_het = c_het.solve()
    torch.cuda.synchronize()
    for r_i, b_i in zip(robots, b_list, strict=True):
        assert float((sol_het[r_i] - 0.5 * b_i).abs().max()) < 1e-4

    # 4. Vectorized OCP chain via minimize + subject_to (zero Python stage loops!)
    b_c, t_c, nx, nu = 4, 4, 70, 29
    eye_x = torch.eye(nx, dtype=torch.float32, device="cuda").unsqueeze(0)
    eye_u = torch.eye(nu, dtype=torch.float32, device="cuda").unsqueeze(0)
    q_s = (2.0 * eye_x).expand(b_c * t_c, nx, nx).contiguous()
    gx_s = torch.randn((b_c * t_c, nx), device="cuda", generator=gen)
    r_s = (1.5 * eye_u).expand(b_c * t_c, nu, nu).contiguous()
    gu_s = torch.randn((b_c * t_c, nu), device="cuda", generator=gen)
    m_s = torch.zeros((b_c * t_c, nx, nu), device="cuda")
    q_term = (2.0 * eye_x).expand(b_c, nx, nx).contiguous()
    gx_term = torch.randn((b_c, nx), device="cuda", generator=gen)
    j_src = eye_x.expand(b_c * t_c, nx, nx).contiguous()
    j_dst = (-eye_x).expand(b_c * t_c, nx, nx).contiguous()
    j_u = torch.zeros((b_c * t_c, nx, nu), device="cuda")
    res_e = torch.randn((b_c, t_c, nx), device="cuda", generator=gen) * 0.1
    x_init = torch.randn((b_c, nx), device="cuda", generator=gen) * 0.1

    g_ocp = FactorGraph("g1_ocp", batch_size=b_c)
    xs = g_ocp.vars("x", t_c + 1, dim=nx)
    us = g_ocp.vars("u", t_c, dim=nu)
    g_ocp.minimize(0.5 * xs[:-1].T @ q_s @ xs[:-1] + xs[:-1].T @ gx_s)
    g_ocp.minimize(0.5 * us.T @ r_s @ us + us.T @ gu_s + xs[:-1].T @ m_s @ us)
    g_ocp.minimize(0.5 * xs[-1].T @ q_term @ xs[-1] + xs[-1].T @ gx_term)
    g_ocp.subject_to(j_dst @ xs[1:] + j_src @ xs[:-1] + j_u @ us + res_e == 0)
    g_ocp.subject_to(xs[0] == x_init)
    c_ocp = g_ocp.compile()
    assert c_ocp.topology == "stage_ocp_chain"
    sol_ocp = c_ocp.solve(stream=stream)
    torch.cuda.synchronize()
    assert sol_ocp.x.shape == (b_c, nx)
    assert sol_ocp.lam.shape == (b_c, t_c + 1, nx)


def test_factor_graph_traversal_and_solver_config() -> None:
    """Verify SolverConfig validation, per-factor hessian, and full graph traversal API."""
    from moto_cutedsl import SolverConfig

    cfg = SolverConfig(default_hessian="exact", tol=1e-6, primal_reg=1e-4, max_iters=15)
    assert cfg.default_hessian == "exact"
    with pytest.raises(ValueError, match="default_hessian"):
        SolverConfig(default_hessian="bfgs")
    with pytest.raises(ValueError, match="primal_reg"):
        SolverConfig(primal_reg=-1.0)

    g = FactorGraph("traversal_demo")
    a = g.sym("a", q=2, v=1)
    b = g.sym("b", 3)
    c = g.sym("c", 3)
    d = g.sym("d", 2)  # disconnected component

    eye3 = torch.eye(3, dtype=torch.float32)
    f0 = g.minimize(0.5 * a.T @ eye3 @ a, hessian="gauss_newton", name="cost_a")
    g.minimize(a.T @ eye3 @ b, hessian="exact", name="pair_ab")
    fc = g.subject_to(b - c == 0, hessian="exact", name="eq_bc")
    g.minimize(0.5 * d.T @ torch.eye(2) @ d, name="cost_d")

    assert f0.hessian_mode == "gauss_newton"
    assert fc.hessian_mode == "exact"
    assert len(g) == 4
    assert list(g) == [a, b, c, d]
    assert "a" in g
    assert b in g
    assert "missing" not in g
    assert g.node("a") == a
    assert len(g.nodes) == 4
    assert len(g.factors) == 4
    assert len(g.edges) == 2
    assert g.neighbors(b) == (a, c)
    assert g.degree(b) == 2
    assert len(g.incident_factors(a)) == 2
    assert g.bfs(a) == (a, b, c)
    assert g.dfs(a) == (a, b, c)
    comps = g.connected_components()
    assert len(comps) == 2
    assert comps[0] == (a, b, c)
    assert comps[1] == (d,)
    mmd = g.to_mermaid()
    assert "graph LR" in mmd
    assert "cost_a" in mmd
    assert "eq_bc" in mmd


def test_factor_graph_casadi_gn_vs_exact_and_symbolic_retrieval() -> None:
    """Verify Moto-style g.sym + separate multi-symbol CasADi + GN vs exact Hessian & duals."""
    from typing import Any

    from moto_cutedsl import FactorConstraint, FactorSolution, FactorVar, SolverConfig

    ca: Any = pytest.importorskip("casadi")

    # 1. Separate first-class symbols: theta = g.sym("theta", 1); y = g.sym("y", 1)
    def _solve_nls(hmode: str) -> tuple[FactorSolution, FactorVar, FactorVar, Any, Any]:
        g = FactorGraph("nls_sincos")
        theta = g.sym("theta", 1)
        y = g.sym("y", 1)
        n0 = g.add_node("state", vars=(theta, y))
        assert isinstance(theta, FactorVar)
        assert isinstance(theta, ca.SX)
        th_s: Any = theta
        y_s: Any = y
        r = ca.vertcat(ca.sin(th_s) - 0.3, ca.cos(th_s) - 0.2, y_s - 0.5)
        g.minimize(r, vars=(theta, y), hessian=hmode, least_squares=True, name="nls_r")
        compiled = g.compile(
            config=SolverConfig(tol=1e-9, eq_tol=1e-9, stat_tol=1e-9, max_iters=60)
        )
        sol = compiled.solve(x0=[0.7, 0.0])
        return sol, theta, y, n0, compiled.last_hessian

    sol_gn, th_gn, y_gn, n0_gn, h_gn = _solve_nls("gauss_newton")
    sol_ex, th_ex, y_ex, _n0_ex, h_ex = _solve_nls("exact")
    assert sol_gn.converged
    assert sol_ex.converged
    assert sol_ex.iterations < sol_gn.iterations
    assert abs(sol_gn(th_gn)[0] - sol_ex.get(th_ex)[0]) < 1e-6
    assert abs(sol_gn(y_gn)[0] - 0.5) < 1e-6
    assert abs(sol_ex[y_ex][0] - 0.5) < 1e-6
    assert abs(sol_gn[n0_gn, y_gn][0] - 0.5) < 1e-6
    sv_n0 = sol_gn.node_state_view(n0_gn)
    assert abs(sv_n0[y_gn.name][0] - 0.5) < 1e-6
    assert float(ca.norm_fro(h_gn - h_ex)) > 1e-3

    # 2. Named attribute sub-symbols (x.a, x.b) with nonlinear constraint: GN vs Exact
    def _solve_con(hmode: str) -> tuple[FactorSolution, FactorConstraint, Any]:
        g = FactorGraph("nl_con")
        x = g.sym("x", a=1, b=1)
        assert isinstance(x, FactorVar)
        assert isinstance(x, ca.SX)
        xv: Any = x
        g.minimize(
            0.5 * ((xv.a - 1.0) ** 2 + (xv.b - 2.0) ** 2),
            hessian="exact",
            name="obj",
        )
        c = g.subject_to(xv.b - 0.3 * ca.sin(xv.a) == 0, hessian=hmode, name="sin_eq")
        compiled = g.compile(
            config=SolverConfig(tol=1e-9, eq_tol=1e-9, stat_tol=1e-9, max_iters=60)
        )
        sol = compiled.solve(x0=[0.5, 0.5])
        return sol, c, compiled.last_hessian

    sol_c_gn, c_gn, hc_gn = _solve_con("gauss_newton")
    sol_c_ex, c_ex, hc_ex = _solve_con("exact")
    assert sol_c_gn.converged
    assert sol_c_ex.converged
    assert sol_c_ex.iterations < sol_c_gn.iterations
    assert abs(sol_c_ex.residual(c_ex)[0]) < 1e-8
    assert abs(sol_c_gn.dual(c_gn)[0] - sol_c_ex(c_ex)[0]) < 1e-6
    assert float(ca.norm_fro(hc_gn - hc_ex)) > 1e-2


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_factor_solution_fields_and_state_view_gpu() -> None:
    """Verify Moto attribute retrieval (sol(x.q), sol.get(xs[2].v), sol(xs[:-1].q), StateView)."""
    from typing import Any

    g = FactorGraph("fields_spd", batch_size=2)
    x: Any = g.sym("x", q=2, v=2)
    a_mat = (
        (2.0 * torch.eye(4, dtype=torch.float32, device="cuda"))
        .unsqueeze(0)
        .expand(2, 4, 4)
        .contiguous()
    )
    b_vec = torch.tensor([[2.0, 4.0, 6.0, 8.0], [10.0, 12.0, 14.0, 16.0]], device="cuda")
    g.minimize(0.5 * x.T @ a_mat @ x - x.T @ b_vec)
    sol = g.compile().solve()
    torch.cuda.synchronize()
    assert torch.allclose(sol(x.q), 0.5 * b_vec[:, :2], atol=1e-4)
    assert torch.allclose(sol.get(x.v), 0.5 * b_vec[:, 2:], atol=1e-4)
    sv = sol.state_view(x)
    assert torch.allclose(sv["q"], 0.5 * b_vec[:, :2], atol=1e-4)

    # Sequence attribute sub-symbols on tridiagonal chain (B=8 != n=4)
    g_ch = FactorGraph("fields_chain", batch_size=8)
    xs: Any = g_ch.syms("x", 5, q=2, v=2)
    d_blk = (4.0 * torch.eye(4, device="cuda")).unsqueeze(0).expand(8, 4, 4).contiguous()
    r_all = torch.randn((8, 5, 4), device="cuda")
    c_ij = (0.05 * torch.eye(4, device="cuda")).unsqueeze(0).expand(8, 4, 4).contiguous()
    for i in range(5):
        g_ch.minimize(0.5 * xs[i].T @ d_blk @ xs[i] - xs[i].T @ r_all[:, i])
    for i in range(4):
        g_ch.minimize(xs[i].T @ c_ij @ xs[i + 1])
    sol_ch = g_ch.compile().solve()
    torch.cuda.synchronize()
    assert sol_ch(xs.q).shape == (8, 5, 2)
    assert sol_ch.get(xs[2].v).shape == (8, 2)
    assert sol_ch(xs[:-1].q).shape == (8, 4, 2)


@pytest.mark.xdist_group("gpu_serial")
@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_mixed_per_constraint_handling_factor_graph_and_composite_gpu() -> None:
    """Mix NullSpaceProjection, PmmInequality, & ImplicitIpm(GondzioBarrier) in one problem."""
    from tests.test_friction_cone_ipm_gpu import build_friction_cone_formulation
    from tests.torch_backend import TorchCudaBlockLinalgBackend

    from moto_cutedsl import (
        FilterLineSearchGlobalization,
        GondzioBarrier,
        ImplicitIpm,
        NullSpaceProjection,
        PmmInequality,
        PmmParamUpdate,
    )
    from moto_cutedsl.backward_pass import BlockCyclicElimination
    from moto_cutedsl.lqoc import CompositeSubBlockSolver
    from moto_cutedsl.optimizers.sqp import SqpIpmSpec

    # 1. Declarative FactorGraph per-constraint handling + type fail-closed checks
    g = FactorGraph("mixed_handling")
    x = g.sym("x", 2)
    u = g.sym("u", 1)
    h_eq = NullSpaceProjection()
    h_fric = PmmInequality(param_update=PmmParamUpdate())
    h_tau = ImplicitIpm(barrier=GondzioBarrier(max_corrections=2))
    c_dyn = g.subject_to(x - torch.zeros(2) == 0, handling=h_eq, name="dyn")
    c_fric = g.subject_to(u <= 1.0, handling=h_fric, name="fric")
    c_tau = g.subject_to(u >= -1.0, handling=h_tau, name="tau")
    assert c_dyn.handling is h_eq
    assert c_fric.handling is h_fric
    assert c_tau.handling is h_tau
    assert [f.handling for f in g.factors] == [h_eq, h_fric, h_tau]
    assert g.constraint_handlers == {"dyn": h_eq, "fric": h_fric, "tau": h_tau}
    with pytest.raises(ValueError, match="does not execute per-constraint mixed handling"):
        g.compile()
    with pytest.raises(TypeError, match="Equality constraint handling"):
        g.subject_to(x - torch.zeros(2) == 0, handling=h_fric)
    with pytest.raises(TypeError, match="Inequality constraint handling"):
        g.subject_to(u <= 1.0, handling=h_eq)

    # 2. Live RTX 4090 GPU solve via CompositeSubBlockSolver with mixed handlers
    batch, horizon, nx, n_feet, n_tau = 4, 8, 12, 2, 6
    form, nu, ni = build_friction_cone_formulation(
        batch_size=batch, horizon=horizon, nx=nx, n_feet=n_feet, n_tau=n_tau
    )
    spec = SqpIpmSpec(
        batch_size=batch,
        horizon=horizon,
        state_dim=nx,
        input_dim=nu,
        eq_dim=horizon * nx,
        ineq_dim=horizon * ni,
        max_sqp_iters=60,
        mu_init=0.5,
        eq_tol=1e-5,
        ineq_tol=1e-5,
        stat_tol=1e-4,
    )
    bk = TorchCudaBlockLinalgBackend()
    comp = CompositeSubBlockSolver(
        spec,
        form,
        backend=bk,
        backward_pass=BlockCyclicElimination(bk, precision_mode="fp64"),
        constraint_handlers={
            "dynamics": h_eq,
            "friction": h_fric,
            "torque": h_tau,
        },
        constraint_slices={
            "friction": slice(0, 12),
            "torque": slice(12, 24),
        },
    )
    assert comp.constraint_handlers()["friction"] is h_fric
    assert comp.constraint_handlers()["torque"] is h_tau
    glob = FilterLineSearchGlobalization()
    from kCuteDSL.aot import CudaStream

    res = glob.run(comp, max_iters=60, stream=CudaStream.create())
    assert res.is_converged(), f"mixed handling failed: {res.metrics}"
    assert res.metrics.max_eq_res <= 1e-5
    assert res.metrics.max_ineq_viol <= 1e-5
    assert res.metrics.max_compl <= 1e-4
    meh_m = comp.mehrotra_mask()
    mcc_m = comp.mcc_mask()
    rho_v = comp.rho_vector()
    assert meh_m is not None
    assert not bool(meh_m[:12].any().item())
    assert bool(meh_m[12:].all().item())
    assert mcc_m is not None
    assert not bool(mcc_m[:12].any().item())
    assert bool(mcc_m[12:].all().item())
    assert rho_v is not None
    assert float(rho_v[:12].min().item()) >= 1e-10
    assert float(rho_v[12:].max().item()) == pytest.approx(1e-10)
