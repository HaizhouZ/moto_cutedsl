"""Live RTX 4090 test for heterogeneous ``OCPGraph`` with cross-formulation coupling edges."""

from __future__ import annotations

import pytest
import torch
from kCuteDSL.contracts import ViolationError
from tests.test_hippo_moto_gpu import (
    build_batched_double_integrator_formulation,
    independent_reference_ipm,
)
from tests.test_implicit_dynamics_gpu import (
    build_implicit_damped_formulation,
    independent_reference_implicit_ipm,
)
from tests.torch_backend import TensorHandle, TorchCudaBlockLinalgBackend, unwrap_tensor

from moto_cutedsl.backward_pass import BlockCyclicElimination
from moto_cutedsl.constraint_handling import ConstraintHandlingSpec, NullSpaceProjection
from moto_cutedsl.globalization import FilterLineSearchGlobalization
from moto_cutedsl.lqoc import SubBlockSolver
from moto_cutedsl.model import EdgeBlock, NodeBlock, OCPGraph, OCPGraphEdge
from moto_cutedsl.optimizers.results import OCPGraphEdgeResult, OCPGraphResult
from moto_cutedsl.optimizers.sqp import SqpIpmSpec
from moto_cutedsl.solver import LqOptimizer


def test_ocp_graph_single_wrapper_and_validation() -> None:
    form_exp, _ = build_batched_double_integrator_formulation(
        batch_size=4, horizon=10, dt=0.1, u_max=2.0
    )
    single = OCPGraph.from_formulation(form_exp, node_name="main")
    assert single.node_names() == ("main",)
    assert single.get_node("main") is form_exp
    assert single.has_cycle() is False

    with pytest.raises(ViolationError):
        OCPGraph(
            name="bad_edge",
            nodes={"main": form_exp},
            edges=(OCPGraphEdge(src="main", dst="missing"),),
        )


@pytest.mark.cuda
def test_heterogeneous_ocp_graph_rtx4090() -> None:
    assert torch.cuda.is_available()
    form_exp, ref_exp = build_batched_double_integrator_formulation(
        batch_size=4, horizon=10, dt=0.1, u_max=2.0
    )
    form_imp, ref_imp = build_implicit_damped_formulation(
        batch_size=4, horizon=10, dt=0.1, stiffness=4.0, damping=2.0, u_max=1.6
    )

    fwd_edge = OCPGraphEdge(src="explicit_cart", dst="implicit_damper", label="fwd")
    fb_edge = OCPGraphEdge(src="implicit_damper", dst="explicit_cart", label="feedback")
    graph = OCPGraph(
        name="hybrid_coupled_ocp",
        nodes={
            "explicit_cart": form_exp,
            "implicit_damper": form_imp,
        },
        edges=(fwd_edge, fb_edge),
    )
    assert graph.node_names() == ("explicit_cart", "implicit_damper")
    assert graph.neighbors("explicit_cart") == ("implicit_damper",)
    assert graph.predecessors("explicit_cart") == ("implicit_damper",)
    assert graph.has_cycle() is True

    spec = SqpIpmSpec(
        batch_size=4,
        horizon=10,
        state_dim=4,
        input_dim=2,
        eq_dim=48,
        ineq_dim=40,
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

    bk = TorchCudaBlockLinalgBackend()
    res_exp = LqOptimizer(spec, graph.get_node("explicit_cart"), backend=bk).solve()
    res_imp = LqOptimizer(
        spec,
        graph.get_node("implicit_damper"),
        lqoc_solver=SubBlockSolver(
            spec,
            graph.get_node("implicit_damper"),
            backend=bk,
            constraint_handling=ConstraintHandlingSpec.implicit_pdipm(),
            require_implicit=True,
        ),
        globalization=FilterLineSearchGlobalization(),
    ).solve()

    # Cross-formulation coupling residual on edge: x_T(explicit_cart) - x_0(implicit_damper)
    x_exp_end = unwrap_tensor(res_exp.node("stage_9").state)
    x_imp_start = unwrap_tensor(res_imp.node("stage_0").state)
    fwd_coupling = TensorHandle(x_exp_end - x_imp_start)
    fb_coupling = TensorHandle(x_imp_start - x_exp_end)

    graph_res = OCPGraphResult(
        graph_name=graph.name,
        node_results={
            "explicit_cart": res_exp,
            "implicit_damper": res_imp,
        },
        edge_results={
            fwd_edge.key: OCPGraphEdgeResult(
                edge_key=fwd_edge.key,
                src=fwd_edge.src,
                dst=fwd_edge.dst,
                coupling=fwd_coupling,
            ),
            fb_edge.key: OCPGraphEdgeResult(
                edge_key=fb_edge.key,
                src=fb_edge.src,
                dst=fb_edge.dst,
                coupling=fb_coupling,
            ),
        },
    )

    assert graph_res.is_converged() is True
    assert graph_res.node_names() == ("explicit_cart", "implicit_damper")
    assert graph_res.edge_keys() == (fwd_edge.key, fb_edge.key)
    assert graph_res.edge(fwd_edge.key).coupling is not None

    diff_exp = float(
        (unwrap_tensor(res_exp.primal).to(torch.float64) - independent_reference_ipm(ref_exp))
        .abs()
        .max()
        .item()
    )
    diff_imp = float(
        (
            unwrap_tensor(res_imp.primal).to(torch.float64)
            - independent_reference_implicit_ipm(ref_imp)
        )
        .abs()
        .max()
        .item()
    )
    print(
        f"\n[RTX 4090 OCPGraph] nodes={graph_res.node_names()} has_cycle={graph.has_cycle()} "
        f"exp_diff={diff_exp:.3e} imp_diff={diff_imp:.3e}"
    )
    assert diff_exp < 1e-3
    assert diff_imp < 1e-3


@pytest.mark.cuda
def test_coupled_heterogeneous_ocp_graph_joint_solve_rtx4090() -> None:
    """Jointly solve heterogeneous ``explicit_cart`` + ``implicit_damper`` via coupling edge."""
    assert torch.cuda.is_available()
    torch.manual_seed(42)
    device = torch.device("cuda")
    batch, h1, h2, nx, nu = 4, 4, 4, 4, 2
    dt = 0.1
    eye_x = torch.eye(nx, dtype=torch.float64, device=device).unsqueeze(0)
    eye_u = torch.eye(nu, dtype=torch.float64, device=device).unsqueeze(0)
    z_empty = torch.zeros((batch, 0), dtype=torch.float64, device=device)
    z_u = torch.zeros((batch, nu), dtype=torch.float64, device=device)
    z_c = torch.zeros((batch, 0, nx), dtype=torch.float64, device=device)
    z_cu = torch.zeros((batch, 0, nu), dtype=torch.float64, device=device)

    form_exp, _ = build_batched_double_integrator_formulation(
        batch_size=batch, horizon=h1, dt=dt, u_max=2.0
    )
    form_imp, _ = build_implicit_damped_formulation(
        batch_size=batch, horizon=h2, dt=dt, stiffness=4.0, damping=2.0, u_max=1.6
    )
    couple_edge = OCPGraphEdge(src="explicit_cart", dst="implicit_damper", label="bridge")
    graph = OCPGraph(
        name="joint_coupled_ocp",
        nodes={"explicit_cart": form_exp, "implicit_damper": form_imp},
        edges=(couple_edge,),
    )

    # Explicit cart dynamics: x_{t+1} = A_exp x_t + B_exp u_t
    A_exp = eye_x + dt * torch.randn((1, nx, nx), dtype=torch.float64, device=device) * 0.2
    B_exp = 0.15 * torch.randn((1, nx, nu), dtype=torch.float64, device=device)
    # Implicit Backward-Euler damper dynamics: (I - dt A_imp) x_{t+1} - x_t - dt B_imp u_t = 0
    A_imp = -torch.tensor(
        [
            [0.0, 0.0, -1.0, 0.0],
            [0.0, 0.0, 0.0, -1.0],
            [4.0, 0.0, 2.0, 0.0],
            [0.0, 4.0, 0.0, 2.0],
        ],
        dtype=torch.float64,
        device=device,
    ).unsqueeze(0)
    J_dst_imp = eye_x - dt * A_imp  # genuinely implicit (non-identity!)
    B_imp = 0.1 * torch.randn((1, nx, nu), dtype=torch.float64, device=device)
    # Real cross-subgraph coupling constraint: x_B[0] - C_couple x_A[h1] - d_couple = 0
    C_couple = eye_x + 0.05 * torch.randn((1, nx, nx), dtype=torch.float64, device=device)
    d_couple = 0.2 * torch.randn((batch, nx), dtype=torch.float64, device=device)

    x0_a = torch.randn((batch, nx), dtype=torch.float64, device=device)
    x_goal_b = torch.randn((batch, nx), dtype=torch.float64, device=device)
    total_stages = h1 + 1 + h2  # 4 explicit + 1 coupling + 4 implicit = 9 edges, 10 nodes

    Q_b = 2.0 * eye_x.expand(batch, nx, nx).clone()
    R_b = 0.5 * eye_u.expand(batch, nu, nu).clone()
    M_z = torch.zeros((batch, nx, nu), dtype=torch.float64, device=device)
    q_list = [torch.randn((batch, nx), dtype=torch.float64, device=device) for _ in range(10)]
    r_list = [torch.randn((batch, nu), dtype=torch.float64, device=device) for _ in range(9)]
    # Dummy coupling node control has zero effect on dynamics -> exact du_c = 0.
    r_list[h1] = z_u

    nodes: list[NodeBlock] = []
    edges: list[EdgeBlock] = []
    for k in range(total_stages):
        is_exp = k < h1
        is_couple = k == h1
        nodes.append(
            NodeBlock(
                node_name=f"exp_{k}" if k <= h1 else f"imp_{k - h1 - 1}",
                x=torch.zeros((batch, nx), dtype=torch.float64, device=device),
                u=z_u,
                s=z_empty,
                z=z_empty,
                Q=Q_b,
                R=R_b,
                M=M_z,
                q=q_list[k],
                r=r_list[k],
                c_ineq=z_empty,
                C_x=z_c,
                C_u=z_cu,
                cost=torch.zeros((batch,), dtype=torch.float64, device=device),
                has_init_anchor=(k == 0),
                r_init=(-x0_a if k == 0 else None),
            )
        )
        if is_exp:
            edges.append(
                EdgeBlock(
                    src=f"exp_{k}",
                    dst=f"exp_{k + 1}",
                    lam=torch.zeros((batch, nx), dtype=torch.float64, device=device),
                    res=torch.zeros((batch, nx), dtype=torch.float64, device=device),
                    J_src=(-A_exp).expand(batch, nx, nx).clone(),
                    J_u=(-B_exp).expand(batch, nx, nu).clone(),
                    J_dst=eye_x.expand(batch, nx, nx).clone(),
                )
            )
        elif is_couple:
            edges.append(
                EdgeBlock(
                    src=f"exp_{h1}",
                    dst="imp_0",
                    lam=torch.zeros((batch, nx), dtype=torch.float64, device=device),
                    res=-d_couple,
                    J_src=(-C_couple).expand(batch, nx, nx).clone(),
                    J_u=torch.zeros((batch, nx, nu), dtype=torch.float64, device=device),
                    J_dst=eye_x.expand(batch, nx, nx).clone(),
                )
            )
        else:
            ti = k - h1 - 1
            edges.append(
                EdgeBlock(
                    src=f"imp_{ti}",
                    dst=f"imp_{ti + 1}",
                    lam=torch.zeros((batch, nx), dtype=torch.float64, device=device),
                    res=torch.zeros((batch, nx), dtype=torch.float64, device=device),
                    J_src=(-eye_x).expand(batch, nx, nx).clone(),
                    J_u=(-dt * B_imp).expand(batch, nx, nu).clone(),
                    J_dst=J_dst_imp.expand(batch, nx, nx).clone(),
                )
            )
    nodes.append(
        NodeBlock(
            node_name=f"imp_{h2}",
            x=torch.zeros((batch, nx), dtype=torch.float64, device=device),
            u=None,
            s=z_empty,
            z=z_empty,
            Q=5.0 * eye_x.expand(batch, nx, nx).clone(),
            R=None,
            M=None,
            q=q_list[total_stages],
            r=None,
            c_ineq=z_empty,
            C_x=z_c,
            C_u=torch.zeros((batch, 0, 0), dtype=torch.float64, device=device),
            cost=torch.zeros((batch,), dtype=torch.float64, device=device),
            has_term_anchor=True,
            r_term=-x_goal_b,
        )
    )

    # Solve jointly through sealed library API (NullSpaceProjection + BlockCyclicElimination)
    bk = TorchCudaBlockLinalgBackend()
    nsp = NullSpaceProjection(reg=0.0)
    bce = BlockCyclicElimination(bk, precision_mode="fp64")
    ns, el, li, lt = LqOptimizer.solve_coupled_blocks(
        bk,
        graph,
        couple_edge,
        nodes,
        edges,
        equality=nsp,
        backward_pass=bce,
        primal_reg=0.0,
        dual_reg=0.0,
    )
    assert bce.last_plan is not None
    assert bce.last_plan.parallel_levels >= 1
    assert nsp.reduced_nullspace_calls == 1

    # Independent float64 joint KKT reference across both subgraphs + coupling edge
    n_nodes = total_stages + 1
    n_states = n_nodes * nx
    ny = n_states + total_stages * nu
    ne = (total_stages + 2) * nx  # init + total_stages edges + term
    H = torch.zeros((batch, ny, ny), dtype=torch.float64, device=device)
    g = torch.zeros((batch, ny), dtype=torch.float64, device=device)
    A_eq = torch.zeros((batch, ne, ny), dtype=torch.float64, device=device)
    rhs_eq = torch.zeros((batch, ne), dtype=torch.float64, device=device)
    A_eq[:, :nx, :nx] = eye_x
    rhs_eq[:, :nx] = x0_a
    for k in range(total_stages):
        xs = slice(k * nx, (k + 1) * nx)
        xn = slice((k + 1) * nx, (k + 2) * nx)
        us = slice(n_states + k * nu, n_states + (k + 1) * nu)
        H[:, xs, xs] = nodes[k].Q
        H[:, us, us] = nodes[k].R
        g[:, xs] = nodes[k].q
        g[:, us] = nodes[k].r
        row = slice((k + 1) * nx, (k + 2) * nx)
        A_eq[:, row, xs] = edges[k].J_src
        A_eq[:, row, us] = edges[k].J_u
        A_eq[:, row, xn] = edges[k].J_dst
        rhs_eq[:, row] = -edges[k].res
    xT = slice(total_stages * nx, (total_stages + 1) * nx)
    H[:, xT, xT] = nodes[total_stages].Q
    g[:, xT] = nodes[total_stages].q
    A_eq[:, (total_stages + 1) * nx :, xT] = eye_x
    rhs_eq[:, (total_stages + 1) * nx :] = x_goal_b

    K = torch.zeros((batch, ny + ne, ny + ne), dtype=torch.float64, device=device)
    K[:, :ny, :ny] = H
    K[:, :ny, ny:] = A_eq.transpose(-1, -2)
    K[:, ny:, :ny] = A_eq
    sol_ref = torch.linalg.solve(K, torch.cat([-g, rhs_eq], dim=-1))
    dy_ref, dlam_ref = sol_ref[:, :ny], sol_ref[:, ny:]

    dy = torch.cat(
        [torch.cat([dx for dx, _ in ns], dim=-1), torch.cat([du for _, du in ns[:-1]], dim=-1)],
        dim=-1,
    )
    dlam = torch.cat([li, *el, lt], dim=-1)

    dx_exp_end = ns[h1][0]
    dx_imp_start = ns[h1 + 1][0]
    coupling_res = float(
        (
            dx_imp_start
            - torch.bmm(C_couple.expand(batch, nx, nx), dx_exp_end.unsqueeze(-1)).squeeze(-1)
            - d_couple
        )
        .abs()
        .max()
        .item()
    )
    diff_ref = float((dy - dy_ref).abs().max().item())
    dlam_err = float((dlam - dlam_ref).abs().max().item())
    stat_res = float(
        (
            torch.bmm(H, dy.unsqueeze(-1)).squeeze(-1)
            + torch.bmm(A_eq.transpose(-1, -2), dlam.unsqueeze(-1)).squeeze(-1)
            + g
        )
        .abs()
        .max()
        .item()
    )
    print(
        f"\n[RTX 4090 Joint Coupled OCPGraph] levels={bce.last_plan.num_levels} "
        f"par_levels={bce.last_plan.parallel_levels} coupling_res={coupling_res:.2e} "
        f"stat={stat_res:.2e} dy_diff_ref={diff_ref:.2e} dlam_err={dlam_err:.2e}"
    )
    assert coupling_res < 1e-6
    assert stat_res < 1e-11
    assert diff_ref < 1e-3
    assert dlam_err < 1e-8
