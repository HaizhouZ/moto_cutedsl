"""Live RTX 4090 GPU tests for end-to-end declarative ``FactorGraph`` mixed IPM/PMM compiler."""

from __future__ import annotations

import pytest
import torch

from moto_cutedsl import (
    ConstraintHandlingSpec,
    ExplicitIpm,
    FactorGraph,
    GondzioBarrier,
    ImplicitIpm,
    MonotoneBarrier,
    NullSpaceProjection,
    PmmInequality,
    PmmParamUpdate,
    SocpConeHandling,
    SolverConfig,
)
from moto_cutedsl.globalization import MeritBacktrackGlobalization
from moto_cutedsl.optimizers.fused import HardwareSpec

pytestmark = pytest.mark.xdist_group("gpu_serial")


def _build_go2_stance_matrices(
    *,
    batch: int,
    nx: int = 12,
    n_feet: int = 2,
    n_tau: int = 6,
    mu_fric: float = 0.6,
    f_min: float = 0.5,
    f_max: float = 12.0,
    f_z0: float = 3.0,
    tau_max: float = 1.8,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    nu = 3 * n_feet + n_tau
    dt = 0.04
    a_mat = torch.eye(nx, dtype=torch.float64, device=device)
    half = nx // 2
    for i in range(half):
        a_mat[i, half + i] = dt
    b_mat = torch.zeros((nx, nu), dtype=torch.float64, device=device)
    for j in range(nu):
        b_mat[half + (j % half), j] = 0.08 * dt

    x_ref = torch.zeros((batch, nx), dtype=torch.float64, device=device)
    x_ref[:, 0] = 0.6
    x_ref[:, 1] = 0.4
    x0 = torch.zeros((batch, nx), dtype=torch.float64, device=device)
    gen = torch.Generator(device=device).manual_seed(42)
    x0[:, :2] = torch.randn((batch, 2), dtype=torch.float64, device=device, generator=gen) * 0.05

    q_w = torch.full((nx,), 8.0, dtype=torch.float64, device=device)
    q_w[:2] = 60.0
    r_w = torch.full((nu,), 0.05, dtype=torch.float64, device=device)
    qt_w = torch.full((nx,), 12.0, dtype=torch.float64, device=device)
    qt_w[:2] = 80.0

    # 12 friction-cone + normal-force rows for 2 feet (6 rows per foot)
    fric_rows: list[list[float]] = []
    fric_rhs: list[float] = []
    for k in range(n_feet):
        ix, iy, iz = 3 * k, 3 * k + 1, 3 * k + 2
        for sgn, idx in ((1.0, ix), (-1.0, ix), (1.0, iy), (-1.0, iy)):
            row = [0.0] * nu
            row[idx] = sgn
            row[iz] = -mu_fric
            fric_rows.append(row)
            fric_rhs.append(-mu_fric * f_z0)
        row_lo = [0.0] * nu
        row_lo[iz] = -1.0
        fric_rows.append(row_lo)
        fric_rhs.append(f_min - f_z0)
        row_hi = [0.0] * nu
        row_hi[iz] = 1.0
        fric_rows.append(row_hi)
        fric_rhs.append(f_z0 - f_max)

    # 12 torque-limit rows (6 upper + 6 lower) written via <= and >=
    tau_rows: list[list[float]] = []
    tau_rhs: list[float] = []
    for j in range(n_tau):
        it = 3 * n_feet + j
        r_hi = [0.0] * nu
        r_hi[it] = 1.0
        tau_rows.append(r_hi)
        tau_rhs.append(-tau_max)
        r_lo = [0.0] * nu
        r_lo[it] = -1.0
        tau_rows.append(r_lo)
        tau_rhs.append(-tau_max)

    tau_sel = torch.zeros((n_tau, nu), dtype=torch.float64, device=device)
    for j in range(n_tau):
        tau_sel[j, 3 * n_feet + j] = 1.0

    return {
        "A": a_mat,
        "B": b_mat,
        "x_ref": x_ref,
        "x0": x0,
        "Q": torch.diag(q_w),
        "R": torch.diag(r_w),
        "Q_T": torch.diag(qt_w),
        "C_fric": torch.tensor(fric_rows, dtype=torch.float64, device=device),
        "b_fric": torch.tensor(fric_rhs, dtype=torch.float64, device=device),
        "C_tau": torch.tensor(tau_rows, dtype=torch.float64, device=device),
        "b_tau": torch.tensor(tau_rhs, dtype=torch.float64, device=device),
        "tau_sel": tau_sel,
        "tau_max": torch.tensor(tau_max, dtype=torch.float64, device=device),
    }


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_factor_graph_go2_stance_mixed_ipm_gpu() -> None:
    """Declarative Go2 stance OCP mixing NullSpace, PMM, & Gondzio ImplicitIpm converges."""
    batch, horizon, nx, nu = 4, 8, 12, 12
    dev = torch.device("cuda")
    m = _build_go2_stance_matrices(batch=batch, nx=nx, device=dev)

    g = FactorGraph("go2_stance_mixed_ipm", batch_size=batch)
    xs = g.syms("x", horizon + 1, pos=3, vel=3, ori=3, omega=3)
    us = g.syms("u", horizon, nu)

    q_lin = -(m["x_ref"] @ m["Q"]).unsqueeze(1).expand(batch, horizon, nx)
    qt_lin = -(m["x_ref"] @ m["Q_T"])
    g.minimize(
        0.5 * (xs[:-1].T @ m["Q"] @ xs[:-1])
        + q_lin @ xs[:-1]
        + 0.5 * (us.T @ m["R"] @ us)
        + 0.5 * (xs[-1].T @ m["Q_T"] @ xs[-1])
        + qt_lin @ xs[-1]
    )

    h_eq = NullSpaceProjection()
    h_fric = PmmInequality(param_update=PmmParamUpdate())
    h_tau = ImplicitIpm(barrier=GondzioBarrier(max_corrections=2))

    c_init = g.subject_to(xs[0] == m["x0"], name="init")
    c_dyn = g.subject_to(m["A"] @ xs[:-1] + m["B"] @ us - xs[1:] == 0, handling=h_eq, name="dyn")
    c_fric = g.subject_to(m["C_fric"] @ us + m["b_fric"] <= 0, handling=h_fric, name="fric")
    c_tau = g.subject_to(m["C_tau"] @ us + m["b_tau"] <= 0, handling=h_tau, name="tau")
    # Also exercise `>=` inequality syntax on the same mixed Gondzio handler
    c_tau_ge = g.subject_to(
        m["tau_sel"] @ us >= -float(m["tau_max"].item()), handling=h_tau, name="tau_ge"
    )

    cfg = SolverConfig(tol=1e-5, eq_tol=1e-5, stat_tol=1e-4, max_iters=60)
    compiled = g.compile(config=cfg, hw=HardwareSpec())
    assert compiled.topology == "constrained_ocp_ipm"
    sol = compiled.solve()

    assert sol.converged, (
        f"Failed: eq={sol.max_eq_residual}, stat={sol.max_stat_residual}, "
        f"last={compiled.last_result.metrics if compiled.last_result else None}"
    )
    assert sol(xs).shape == (4, 9, 12)
    assert sol(us).shape == (4, 8, 12)
    assert sol(xs.pos).shape == (4, 9, 3)
    assert sol(xs[:-1].vel).shape == (4, 8, 3)
    assert sol.dual(c_fric).shape == (4, 8, 12)
    assert sol.dual(c_tau).shape == (4, 8, 12)
    assert sol.dual(c_tau_ge).shape == (4, 8, 6)
    assert sol.dual(c_dyn).shape == (4, 8, 12)
    assert sol.dual(c_init).shape == (4, 12)
    assert sol.max_eq_residual <= 1e-5
    assert sol.max_stat_residual <= 1e-4

    # Verify primal & dual KKT conditions directly on GPU
    x_sol = sol(xs)
    u_sol = sol(us)
    z_fric = sol.dual(c_fric)
    z_tau = sol.dual(c_tau)
    z_tau_ge = sol.dual(c_tau_ge)
    r_fric = sol.residual(c_fric)
    r_tau = sol.residual(c_tau)
    r_tau_ge = sol.residual(c_tau_ge)

    assert float((x_sol[:, 0] - m["x0"]).abs().max().item()) <= 1e-5
    assert float(sol.residual(c_dyn).abs().max().item()) <= 1e-5
    assert float(r_fric.max().item()) <= 1e-5
    assert float(r_tau.max().item()) <= 1e-5
    assert float(r_tau_ge.min().item()) >= -1e-5
    assert float(z_fric.min().item()) >= 0.0
    assert float(z_tau.min().item()) >= 0.0
    assert float(z_tau_ge.min().item()) >= 0.0
    assert float((r_fric * z_fric).abs().max().item()) <= 1e-4
    assert float((r_tau * z_tau).abs().max().item()) <= 1e-4
    assert float((r_tau_ge * z_tau_ge).abs().max().item()) <= 1e-4

    # Verify control-input stationarity directly: R u + B^T lam + C^T z = 0
    # Note internal dynamics residual is x' - (A x + B u), so J_u = -B.
    bt = batch * horizon
    lam_dyn = sol.dual(c_dyn)
    grad_u = u_sol.reshape(bt, nu) @ m["R"]
    stat_u = (
        grad_u
        - (lam_dyn.reshape(bt, nx) @ m["B"])
        + (z_fric.reshape(bt, 12) @ m["C_fric"])
        + (z_tau.reshape(bt, 12) @ m["C_tau"])
        - (z_tau_ge.reshape(bt, 6) @ m["tau_sel"])
    )
    assert float(stat_u.abs().max().item()) <= 1e-4


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_factor_graph_single_stage_qp_mixed_ipm_matches_kkt_gpu() -> None:
    """Single-stage 4D QP with mixed PmmInequality + ExplicitIpm(MonotoneBarrier)."""
    # min 0.5 * ||x - target||^2  s.t.  x[0] + x[1] <= 1.0,  x[2] >= 0.5,  x[3] <= 0.2
    # target = [2.0, 2.0, -1.0, 1.5]
    # Analytical KKT solution:
    #   x0* = 0.5, x1* = 0.5, z_sum = 1.5
    #   x2* = 0.5, z_x2  = 1.5
    #   x3* = 0.2, z_x3  = 1.3
    dev = torch.device("cuda")
    h_mat = torch.eye(4, dtype=torch.float64, device=dev)
    q_vec = torch.tensor([-2.0, -2.0, 1.0, -1.5], dtype=torch.float64, device=dev)
    c_sum = torch.tensor([[1.0, 1.0, 0.0, 0.0]], dtype=torch.float64, device=dev)
    c_x2 = torch.tensor([[0.0, 0.0, 1.0, 0.0]], dtype=torch.float64, device=dev)
    c_x3 = torch.tensor([[0.0, 0.0, 0.0, 1.0]], dtype=torch.float64, device=dev)

    g = FactorGraph("mixed_qp_4d", batch_size=1)
    x = g.sym("x", 4)
    g.minimize(0.5 * (x.T @ h_mat @ x) + q_vec @ x)
    c_pmm = g.subject_to(c_sum @ x <= 1.0, handling=PmmInequality(), name="c_sum")
    c_mono_lo = g.subject_to(
        c_x2 @ x >= 0.5,
        handling=ExplicitIpm(barrier=MonotoneBarrier()),
        name="c_x2_lo",
    )
    c_mono_hi = g.subject_to(
        c_x3 @ x <= 0.2,
        handling=ExplicitIpm(barrier=MonotoneBarrier()),
        name="c_x3_hi",
    )

    # Note: MeritBacktrackGlobalization handles infeasible initial point x=0 cleanly
    # (FilterLineSearchGlobalization's switching test backtracks when s hits clamp floor).
    cfg = SolverConfig(
        tol=1e-6,
        eq_tol=1e-6,
        stat_tol=1e-5,
        max_iters=40,
        globalization=MeritBacktrackGlobalization(),
    )
    compiled = g.compile(config=cfg, hw=HardwareSpec())
    assert compiled.topology == "constrained_qp_ipm"
    sol = compiled.solve()

    assert sol.converged, (
        f"QP failed: eq={sol.max_eq_residual}, stat={sol.max_stat_residual}, "
        f"last={compiled.last_result.metrics if compiled.last_result else None}"
    )
    x_star = torch.tensor([[0.5, 0.5, 0.5, 0.2]], dtype=torch.float64, device=dev)
    assert sol(x).shape == (1, 4)
    assert float((sol(x) - x_star).abs().max().item()) < 1e-5
    assert float((sol.dual(c_pmm) - 1.5).abs().max().item()) < 1e-5
    assert float((sol.dual(c_mono_lo) - 1.5).abs().max().item()) < 1e-5
    assert float((sol.dual(c_mono_hi) - 1.3).abs().max().item()) < 1e-5
    assert float(sol.residual(c_pmm).max().item()) < 1e-5
    assert float(sol.residual(c_mono_lo).min().item()) > -1e-5
    assert float(sol.residual(c_mono_hi).max().item()) < 1e-5


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_factor_graph_qp_with_equality_and_cross_term_ocp_gpu() -> None:
    """Verify QP equality lifting and OCP cross-term M + non-identity J_dst normalization."""
    dev = torch.device("cuda")

    # 1. Batched QP with equality x[0] + x[1] == 1.0 and bounds x >= 0, x[2] <= 0.3
    # min 0.5 * ||x - [2, 0, 1, -0.5]||^2 => x* = [1.0, 0.0, 0.3, 0.0]
    g_qp = FactorGraph("qp_with_eq", batch_size=2)
    x = g_qp.sym("x", 4)
    q_qp = torch.tensor([-2.0, 0.0, -1.0, 0.5], dtype=torch.float64, device=dev)
    a_eq = torch.tensor([[1.0, 1.0, 0.0, 0.0]], dtype=torch.float64, device=dev)
    eye4 = torch.eye(4, dtype=torch.float64, device=dev)
    c_hi = torch.tensor([[0.0, 0.0, 1.0, 0.0]], dtype=torch.float64, device=dev)
    g_qp.minimize(0.5 * (x.T @ eye4 @ x) + q_qp @ x)
    c_eq = g_qp.subject_to(a_eq @ x == 1.0, name="sum_eq")
    g_qp.subject_to(eye4 @ x >= 0.0, name="nonneg")
    g_qp.subject_to(c_hi @ x <= 0.3, name="x2_hi")

    cfg_qp = SolverConfig(
        tol=1e-5,
        eq_tol=1e-5,
        stat_tol=1e-4,
        max_iters=60,
        constraint_handling=ConstraintHandlingSpec.nullspace_ipm(),
    )
    sol_qp = g_qp.compile(config=cfg_qp, hw=HardwareSpec()).solve()
    assert sol_qp.converged
    x_exp = torch.tensor([[1.0, 0.0, 0.3, 0.0]], dtype=torch.float64, device=dev).expand(2, 4)
    assert float((sol_qp(x) - x_exp).abs().max().item()) < 1e-4
    assert float(sol_qp.residual(c_eq).abs().max().item()) < 1e-5

    # 2. Small OCP with cross-term M (square nx==nu=2 for FactorTranspose AST) and J_dst = 2*I
    batch, horizon, nx, nu = 2, 4, 2, 2
    g_ocp = FactorGraph("ocp_cross_jdst", batch_size=batch)
    xs = g_ocp.syms("x", horizon + 1, nx)
    us = g_ocp.syms("u", horizon, nu)
    q_m = torch.diag(torch.tensor([4.0, 2.0], dtype=torch.float64, device=dev))
    r_m = torch.diag(torch.tensor([2.0, 1.5], dtype=torch.float64, device=dev))
    m_m = torch.tensor([[0.5, -0.1], [-0.2, 0.3]], dtype=torch.float64, device=dev)
    a_m = torch.tensor([[2.0, 0.2], [0.0, 1.8]], dtype=torch.float64, device=dev)
    b_m = torch.tensor([[0.3, 0.0], [0.0, 0.4]], dtype=torch.float64, device=dev)
    jdst_m = 2.0 * torch.eye(nx, dtype=torch.float64, device=dev)
    x0 = torch.tensor([[1.0, -0.5]], dtype=torch.float64, device=dev).expand(batch, nx)
    c_u_box = torch.cat(
        [
            torch.eye(nu, dtype=torch.float64, device=dev),
            -torch.eye(nu, dtype=torch.float64, device=dev),
        ],
        dim=0,
    )

    g_ocp.minimize(
        0.5 * (xs[:-1].T @ q_m @ xs[:-1])
        + 0.5 * (us.T @ r_m @ us)
        + xs[:-1].T @ m_m @ us
        + 0.5 * (xs[-1].T @ (2.0 * q_m) @ xs[-1])
    )
    g_ocp.subject_to(xs[0] == x0, name="init")
    c_dyn = g_ocp.subject_to(a_m @ xs[:-1] + b_m @ us - jdst_m @ xs[1:] == 0, name="dyn")
    c_u = g_ocp.subject_to(c_u_box @ us <= 1.5, name="u_box")

    cfg_ocp = SolverConfig(tol=1e-5, eq_tol=1e-5, stat_tol=1e-4, max_iters=60)
    sol_ocp = g_ocp.compile(config=cfg_ocp, hw=HardwareSpec()).solve()
    assert sol_ocp.converged
    assert float(sol_ocp.residual(c_dyn).abs().max().item()) <= 1e-5
    assert float(sol_ocp.residual(c_u).max().item()) <= 1e-5
    # Verify exact control stationarity including cross-term M^T x and normalized dynamics
    bt = batch * horizon
    x_ocp = sol_ocp(xs)[:, :-1].reshape(bt, nx)
    u_ocp = sol_ocp(us).reshape(bt, nu)
    lam_ocp = sol_ocp.dual(c_dyn).reshape(bt, nx)
    z_ocp = sol_ocp.dual(c_u).reshape(bt, 2 * nu)
    b_eff = 0.5 * b_m  # since J_dst = 2 * I
    stat_u_ocp = (u_ocp @ r_m) + (x_ocp @ m_m) - (lam_ocp @ b_eff) + (z_ocp @ c_u_box)
    assert float(stat_u_ocp.abs().max().item()) <= 1e-4


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_factor_graph_mixed_socp_lorentz_cone_and_torque_limits_gpu() -> None:
    """Flagship test: one FactorGraph mixing NullSpaceProjection + 3D SOCP cones + Gondzio."""
    dev = torch.device("cuda")
    batch, horizon, nx, n_feet, n_tau = 4, 8, 12, 2, 6
    nu = 3 * n_feet + n_tau
    mu_fric = 0.6
    m = _build_go2_stance_matrices(
        batch=batch, nx=nx, n_feet=n_feet, n_tau=n_tau, mu_fric=mu_fric, device=dev
    )

    # Exact 3D Lorentz cone rows per foot: c_cone = (-mu*fz, -fx, -fy) => s = (mu*fz, fx, fy) in Q^3
    c_socp = torch.zeros((2 * 3, nu), dtype=torch.float64, device=dev)
    for f in range(n_feet):
        base_u = 3 * f
        base_r = 3 * f
        c_socp[base_r + 0, base_u + 2] = -mu_fric
        c_socp[base_r + 1, base_u + 0] = -1.0
        c_socp[base_r + 2, base_u + 1] = -1.0

    # Linear torque bounds: |tau| <= tau_max (12 rows)
    tau_max = 1.8
    c_tau = torch.zeros((2 * n_tau, nu), dtype=torch.float64, device=dev)
    for j in range(n_tau):
        c_tau[2 * j, 3 * n_feet + j] = 1.0
        c_tau[2 * j + 1, 3 * n_feet + j] = -1.0
    b_tau = torch.full((2 * n_tau,), -tau_max, dtype=torch.float64, device=dev)

    g = FactorGraph("go2_socp_mixed", batch_size=batch)
    xs = g.syms("x", horizon + 1, nx)
    us = g.syms("u", horizon, nu)

    q_lin = -(m["x_ref"] @ m["Q"]).unsqueeze(1).expand(batch, horizon, nx)
    qt_lin = -(m["x_ref"] @ m["Q_T"])
    g.minimize(
        0.5 * (xs[:-1].T @ m["Q"] @ xs[:-1])
        + q_lin @ xs[:-1]
        + 0.5 * (us.T @ m["R"] @ us)
        + 0.5 * (xs[-1].T @ m["Q_T"] @ xs[-1])
        + qt_lin @ xs[-1]
    )
    g.subject_to(xs[0] == m["x0"], name="init")
    c_dyn = g.subject_to(
        m["A"] @ xs[:-1] + m["B"] @ us - xs[1:] == 0,
        handling=NullSpaceProjection(),
        name="dyn",
    )
    c_fric = g.subject_to(
        c_socp @ us <= 0.0,
        handling=SocpConeHandling(cone_dims=(3, 3)),
        name="fric_socp",
    )
    c_tau_h = g.subject_to(
        c_tau @ us + b_tau <= 0.0,
        handling=ImplicitIpm(barrier=GondzioBarrier(max_corrections=2)),
        name="tau",
    )

    cfg = SolverConfig(
        tol=1e-5,
        eq_tol=1e-5,
        stat_tol=1e-4,
        max_iters=80,
        globalization=MeritBacktrackGlobalization(),
    )
    sol = g.compile(config=cfg, hw=HardwareSpec()).solve()
    assert sol.converged, (
        f"SOCP mixed FactorGraph did not converge: iters={sol.iterations} "
        f"eq={sol.max_eq_residual:.2e} ineq={sol.max_ineq_violation:.2e} "
        f"compl={sol.max_compl_residual:.2e} stat={sol.max_stat_residual:.2e}"
    )
    u_sol = sol(us)
    z_socp = sol.dual(c_fric)
    z_tau = sol.dual(c_tau_h)
    assert u_sol.shape == (batch, horizon, nu)
    assert z_socp.shape == (batch, horizon, 6)
    assert z_tau.shape == (batch, horizon, 12)
    assert float(sol.residual(c_dyn).abs().max().item()) <= 1e-5
    # Verify exact radial Lorentz friction cone: sqrt(fx^2 + fy^2) <= mu*fz (even fx, fy < 0!)
    for f in range(n_feet):
        fx = u_sol[:, :, 3 * f + 0]
        fy = u_sol[:, :, 3 * f + 1]
        fz = u_sol[:, :, 3 * f + 2]
        cone_viol = torch.sqrt(fx * fx + fy * fy) - mu_fric * fz
        assert float(cone_viol.max().item()) <= 1e-5
        assert float(fz.min().item()) >= -1e-5
        # Verify dual cone membership: ||z_1|| <= z_0
        zs = z_socp[:, :, 3 * f : 3 * f + 3]
        assert (
            float((torch.sqrt(zs[:, :, 1] ** 2 + zs[:, :, 2] ** 2) - zs[:, :, 0]).max().item())
            <= 1e-5
        )
    # Verify torque bounds
    assert float(u_sol[:, :, 3 * n_feet :].abs().max().item()) <= tau_max + 1e-5
    assert float(z_tau.min().item()) >= -1e-6
