"""RTX 4090 GPU tests for node/edge ``RiccatiBackwardPass`` and ``BlockCyclicElimination``."""

from __future__ import annotations

import pytest
import torch
from tests.test_hippo_moto_gpu import (
    build_batched_double_integrator_formulation,
    independent_reference_ipm,
)
from tests.test_implicit_dynamics_gpu import (
    build_implicit_damped_formulation,
    independent_reference_implicit_ipm,
)
from tests.torch_backend import TorchCudaBlockLinalgBackend, unwrap_tensor

from moto_cutedsl.backward_pass import BlockCyclicElimination, RiccatiBackwardPass
from moto_cutedsl.constraint_handling import ConstraintHandlingSpec
from moto_cutedsl.globalization import FilterLineSearchGlobalization
from moto_cutedsl.lqoc import SubBlockSolver
from moto_cutedsl.model import EdgeBlock, NodeBlock
from moto_cutedsl.optimizers.sqp import SqpIpmSpec
from moto_cutedsl.solver import LqOptimizer


def _make_spec(horizon: int = 10, batch_size: int = 4) -> SqpIpmSpec:
    return SqpIpmSpec(
        batch_size=batch_size,
        horizon=horizon,
        state_dim=4,
        input_dim=2,
        eq_dim=(horizon + 2) * 4,
        ineq_dim=horizon * 4,
        max_sqp_iters=60,
        mu_init=1.0,
        mu_min=1e-8,
        mu_shrink=0.5,
        barrier_factor=0.2,
        eq_tol=1e-4,
        ineq_tol=1e-5,
        stat_tol=1e-3,
        fraction_to_boundary=0.995,
        block_size=128,
    )


@pytest.mark.cuda
def test_riccati_and_block_cyclic_match_dense_kkt_rtx4090() -> None:
    """Compare node/edge ``solve_blocks`` against an independent float64 dense KKT reference."""
    assert torch.cuda.is_available()
    torch.manual_seed(42)
    device = torch.device("cuda")
    batch, horizon, nx, nu = 4, 8, 4, 2
    n_states = (horizon + 1) * nx
    n_inputs = horizon * nu
    ny = n_states + n_inputs
    ne = (horizon + 1) * nx

    # Build NodeBlock / EdgeBlock lists directly (zero global KKT inside src/moto_cutedsl/)
    Q = torch.zeros((batch, horizon, nx, nx), dtype=torch.float64, device=device)
    R = torch.zeros((batch, horizon, nu, nu), dtype=torch.float64, device=device)
    M = torch.zeros((batch, horizon, nx, nu), dtype=torch.float64, device=device)
    q = torch.randn((batch, horizon, nx), dtype=torch.float64, device=device)
    r = torch.randn((batch, horizon, nu), dtype=torch.float64, device=device)
    A = torch.zeros((batch, horizon, nx, nx), dtype=torch.float64, device=device)
    B = torch.zeros((batch, horizon, nx, nu), dtype=torch.float64, device=device)
    d = torch.randn((batch, horizon, nx), dtype=torch.float64, device=device) * 0.1
    for t in range(horizon):
        Q[:, t] = 2.0 * torch.eye(nx, dtype=torch.float64, device=device)
        R[:, t] = 0.5 * torch.eye(nu, dtype=torch.float64, device=device)
        A[:, t] = torch.eye(nx, dtype=torch.float64, device=device) + 0.05 * torch.randn(
            (batch, nx, nx), dtype=torch.float64, device=device
        )
        B[:, t] = 0.1 * torch.randn((batch, nx, nu), dtype=torch.float64, device=device)
    Q_term = (
        5.0
        * torch.eye(nx, dtype=torch.float64, device=device)
        .unsqueeze(0)
        .expand(batch, -1, -1)
        .contiguous()
    )
    q_term = torch.randn((batch, nx), dtype=torch.float64, device=device)
    x0 = torch.randn((batch, nx), dtype=torch.float64, device=device)
    eye_x = torch.eye(nx, dtype=torch.float64, device=device).unsqueeze(0)

    nodes: list[NodeBlock] = []
    edges: list[EdgeBlock] = []
    z_empty = torch.zeros((batch, 0), dtype=torch.float64, device=device)
    for t in range(horizon):
        nodes.append(
            NodeBlock(
                node_name=f"n_{t}",
                x=torch.zeros((batch, nx), dtype=torch.float64, device=device),
                u=torch.zeros((batch, nu), dtype=torch.float64, device=device),
                s=z_empty,
                z=z_empty,
                Q=Q[:, t],
                R=R[:, t],
                M=M[:, t],
                q=q[:, t],
                r=r[:, t],
                c_ineq=z_empty,
                C_x=torch.zeros((batch, 0, nx), dtype=torch.float64, device=device),
                C_u=torch.zeros((batch, 0, nu), dtype=torch.float64, device=device),
                cost=torch.zeros((batch,), dtype=torch.float64, device=device),
                has_init_anchor=(t == 0),
                r_init=(-x0 if t == 0 else None),
            )
        )
        edges.append(
            EdgeBlock(
                src=f"n_{t}",
                dst=f"n_{t + 1}",
                lam=torch.zeros((batch, nx), dtype=torch.float64, device=device),
                res=-d[:, t],
                J_src=-A[:, t],
                J_u=-B[:, t],
                J_dst=eye_x.expand(batch, nx, nx).clone(),
            )
        )
    nodes.append(
        NodeBlock(
            node_name=f"n_{horizon}",
            x=torch.zeros((batch, nx), dtype=torch.float64, device=device),
            u=None,
            s=z_empty,
            z=z_empty,
            Q=Q_term,
            R=None,
            M=None,
            q=q_term,
            r=None,
            c_ineq=z_empty,
            C_x=torch.zeros((batch, 0, nx), dtype=torch.float64, device=device),
            C_u=torch.zeros((batch, 0, 0), dtype=torch.float64, device=device),
            cost=torch.zeros((batch,), dtype=torch.float64, device=device),
        )
    )

    # Independent dense float64 reference solve (tests/ ONLY)
    H = torch.zeros((batch, ny, ny), dtype=torch.float64, device=device)
    g = torch.zeros((batch, ny), dtype=torch.float64, device=device)
    A_eq = torch.zeros((batch, ne, ny), dtype=torch.float64, device=device)
    rhs_eq = torch.zeros((batch, ne), dtype=torch.float64, device=device)
    A_eq[:, 0:nx, 0:nx] = eye_x
    rhs_eq[:, 0:nx] = x0
    for t in range(horizon):
        xs = slice(t * nx, (t + 1) * nx)
        xn = slice((t + 1) * nx, (t + 2) * nx)
        us = slice(n_states + t * nu, n_states + (t + 1) * nu)
        H[:, xs, xs] = Q[:, t]
        H[:, us, us] = R[:, t]
        H[:, xs, us] = M[:, t]
        H[:, us, xs] = M[:, t].transpose(-1, -2)
        g[:, xs] = q[:, t]
        g[:, us] = r[:, t]
        row = slice((t + 1) * nx, (t + 2) * nx)
        A_eq[:, row, xn] = eye_x
        A_eq[:, row, xs] = -A[:, t]
        A_eq[:, row, us] = -B[:, t]
        rhs_eq[:, row] = d[:, t]
    xT = slice(horizon * nx, (horizon + 1) * nx)
    H[:, xT, xT] = Q_term
    g[:, xT] = q_term

    K = torch.zeros((batch, ny + ne, ny + ne), dtype=torch.float64, device=device)
    K[:, :ny, :ny] = H
    K[:, :ny, ny:] = A_eq.transpose(-1, -2)
    K[:, ny:, :ny] = A_eq
    sol_ref = torch.linalg.solve(K, torch.cat([-g, rhs_eq], dim=-1))
    dy_ref = sol_ref[:, :ny]
    dlam_ref = sol_ref[:, ny:]

    # 1. Node/edge Riccati recursion
    bk = TorchCudaBlockLinalgBackend()
    riccati = RiccatiBackwardPass(bk)
    ns_r, el_r, li_r, _ = riccati.solve_blocks(nodes, edges)
    dy_ric = torch.cat(
        [torch.cat([dx for dx, _ in ns_r], dim=-1), torch.cat([du for _, du in ns_r[:-1]], dim=-1)],
        dim=-1,
    )
    dlam_ric = torch.cat([li_r, *el_r], dim=-1)

    # 2. Node/edge Block Cyclic Elimination
    bce = BlockCyclicElimination(bk)
    ns_b, el_b, li_b, _ = bce.solve_blocks(nodes, edges)
    dy_bc = torch.cat(
        [torch.cat([dx for dx, _ in ns_b], dim=-1), torch.cat([du for _, du in ns_b[:-1]], dim=-1)],
        dim=-1,
    )
    dlam_bc = torch.cat([li_b, *el_b], dim=-1)

    err_ric_dx = float((dy_ric[:, :n_states] - dy_ref[:, :n_states]).abs().max().item())
    err_ric_du = float((dy_ric[:, n_states:] - dy_ref[:, n_states:]).abs().max().item())
    err_ric_lam = float((dlam_ric - dlam_ref).abs().max().item())
    err_bc = float(
        max((dy_bc - dy_ref).abs().max().item(), (dlam_bc - dlam_ref).abs().max().item())
    )
    diff_ric_bc = float(
        max((dy_ric - dy_bc).abs().max().item(), (dlam_ric - dlam_bc).abs().max().item())
    )

    kkt_stat_ric = float(
        (
            torch.bmm(H, dy_ric.unsqueeze(-1)).squeeze(-1)
            + torch.bmm(A_eq.transpose(-1, -2), dlam_ric.unsqueeze(-1)).squeeze(-1)
            + g
        )
        .abs()
        .max()
        .item()
    )
    eq_res_ric = float(
        (torch.bmm(A_eq, dy_ric.unsqueeze(-1)).squeeze(-1) - rhs_eq).abs().max().item()
    )
    kkt_stat_bc = float(
        (
            torch.bmm(H, dy_bc.unsqueeze(-1)).squeeze(-1)
            + torch.bmm(A_eq.transpose(-1, -2), dlam_bc.unsqueeze(-1)).squeeze(-1)
            + g
        )
        .abs()
        .max()
        .item()
    )
    eq_res_bc = float(
        (torch.bmm(A_eq, dy_bc.unsqueeze(-1)).squeeze(-1) - rhs_eq).abs().max().item()
    )

    print(
        f"\n[RTX 4090 Node/Edge BackwardPass vs Dense Ref] "
        f"ric_err=(dx:{err_ric_dx:.2e}, du:{err_ric_du:.2e}, dlam:{err_ric_lam:.2e}) "
        f"bce_err={err_bc:.2e} diff_ric_bce={diff_ric_bc:.2e} "
        f"stat=(ric:{kkt_stat_ric:.2e}, bce:{kkt_stat_bc:.2e}) "
        f"eq=(ric:{eq_res_ric:.2e}, bce:{eq_res_bc:.2e})"
    )

    assert err_ric_dx < 1e-4
    assert err_ric_du < 1e-4
    assert err_ric_lam < 1e-4
    assert err_bc < 1e-4
    assert diff_ric_bc < 1e-4
    assert kkt_stat_ric < 1e-6
    assert eq_res_ric < 1e-6
    assert kkt_stat_bc < 1e-6
    assert eq_res_bc < 1e-6


@pytest.mark.cuda
@pytest.mark.parametrize("bp_name", ["riccati", "block_cyclic"])
def test_hippo_optimizer_with_injected_backward_pass_rtx4090(bp_name: str) -> None:
    assert torch.cuda.is_available()
    formulation, ref_spec = build_batched_double_integrator_formulation(
        batch_size=4, horizon=10, dt=0.1, u_max=2.0
    )
    bk = TorchCudaBlockLinalgBackend()
    bp = RiccatiBackwardPass(bk) if bp_name == "riccati" else BlockCyclicElimination(bk)
    opt = LqOptimizer(_make_spec(), formulation, backend=bk, backward_pass=bp)
    res = opt.solve()

    ref_y = independent_reference_ipm(ref_spec)
    diff_y = float((unwrap_tensor(res.primal).to(torch.float64) - ref_y).abs().max().item())
    m = res.metrics
    print(
        f"\n[RTX 4090 Hippo+{bp_name}] iters={m.iterations} gpu={m.gpu_kernel_launches} "
        f"eq={m.max_eq_res:.2e} ineq={m.max_ineq_viol:.2e} compl={m.max_compl:.2e} "
        f"stat={m.max_stat_res:.2e} diff_ref={diff_y:.2e}"
    )
    assert res.is_converged() is True
    assert m.gpu_kernel_launches == m.iterations
    assert m.max_eq_res < 1e-4
    assert m.max_ineq_viol <= 1e-5
    assert m.max_compl < 1e-4
    assert m.max_stat_res < 1e-3
    assert diff_y < 1e-3


@pytest.mark.cuda
def test_implicit_pdipm_with_block_cyclic_rtx4090() -> None:
    assert torch.cuda.is_available()
    formulation, ref_spec = build_implicit_damped_formulation(
        batch_size=4, horizon=10, dt=0.1, stiffness=4.0, damping=2.0, u_max=1.6
    )
    spec = _make_spec()
    bk = TorchCudaBlockLinalgBackend()
    lqoc = SubBlockSolver(
        spec,
        formulation,
        backend=bk,
        constraint_handling=ConstraintHandlingSpec.implicit_pdipm(),
        require_implicit=True,
        backward_pass=BlockCyclicElimination(bk),
    )
    opt = LqOptimizer(
        spec,
        formulation,
        lqoc_solver=lqoc,
        globalization=FilterLineSearchGlobalization(),
    )
    res = opt.solve()

    ref_y = independent_reference_implicit_ipm(ref_spec)
    diff_y = float((unwrap_tensor(res.primal).to(torch.float64) - ref_y).abs().max().item())
    m = res.metrics
    print(
        f"\n[RTX 4090 ImplicitPDIPM+BlockCyclic] iters={m.iterations} gpu={m.gpu_kernel_launches} "
        f"eq={m.max_eq_res:.2e} ineq={m.max_ineq_viol:.2e} compl={m.max_compl:.2e} "
        f"stat={m.max_stat_res:.2e} diff_ref={diff_y:.2e}"
    )
    assert res.is_converged() is True
    assert m.gpu_kernel_launches == m.iterations
    assert m.max_eq_res < 1e-4
    assert m.max_ineq_viol <= 1e-5
    assert m.max_compl < 1e-4
    assert m.max_stat_res < 1e-3
    assert diff_y < 1e-3
