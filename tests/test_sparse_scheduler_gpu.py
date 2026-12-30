"""RTX 4090 tests verifying DAG auto-scheduling in ``SparseBlockScheduler``."""

from __future__ import annotations

import math

import pytest
import torch
from tests.torch_backend import TorchCudaBlockLinalgBackend

from moto_cutedsl.backward_pass import BlockCyclicElimination, RiccatiBackwardPass
from moto_cutedsl.model import BlockTask, EdgeBlock, NodeBlock, SparseBlockScheduler


def _build_lqr_blocks(
    *, batch: int = 4, horizon: int = 16, nx: int = 4, nu: int = 2
) -> tuple[list[NodeBlock], list[EdgeBlock], torch.Tensor, torch.Tensor]:
    """Build random SPD batched LQR node/edge blocks + dense float64 reference."""
    torch.manual_seed(7)
    device = torch.device("cuda")
    eye_x = torch.eye(nx, dtype=torch.float64, device=device).unsqueeze(0)
    z_empty = torch.zeros((batch, 0), dtype=torch.float64, device=device)

    Q = 2.0 * eye_x.expand(batch, horizon, nx, nx).clone()
    R = (
        0.5
        * torch.eye(nu, dtype=torch.float64, device=device)
        .reshape(1, 1, nu, nu)
        .expand(batch, horizon, nu, nu)
        .clone()
    )
    M = torch.zeros((batch, horizon, nx, nu), dtype=torch.float64, device=device)
    q = torch.randn((batch, horizon, nx), dtype=torch.float64, device=device)
    r = torch.randn((batch, horizon, nu), dtype=torch.float64, device=device)
    A = eye_x.unsqueeze(1).expand(batch, horizon, nx, nx) + 0.05 * torch.randn(
        (batch, horizon, nx, nx), dtype=torch.float64, device=device
    )
    B = 0.1 * torch.randn((batch, horizon, nx, nu), dtype=torch.float64, device=device)
    d = 0.1 * torch.randn((batch, horizon, nx), dtype=torch.float64, device=device)
    Q_term = 5.0 * eye_x.expand(batch, nx, nx).clone()
    q_term = torch.randn((batch, nx), dtype=torch.float64, device=device)
    x0 = torch.randn((batch, nx), dtype=torch.float64, device=device)

    nodes: list[NodeBlock] = []
    edges: list[EdgeBlock] = []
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

    n_states = (horizon + 1) * nx
    ny = n_states + horizon * nu
    ne = (horizon + 1) * nx
    H = torch.zeros((batch, ny, ny), dtype=torch.float64, device=device)
    g = torch.zeros((batch, ny), dtype=torch.float64, device=device)
    A_eq = torch.zeros((batch, ne, ny), dtype=torch.float64, device=device)
    rhs_eq = torch.zeros((batch, ne), dtype=torch.float64, device=device)
    A_eq[:, :nx, :nx] = eye_x
    rhs_eq[:, :nx] = x0
    for t in range(horizon):
        xs = slice(t * nx, (t + 1) * nx)
        xn = slice((t + 1) * nx, (t + 2) * nx)
        us = slice(n_states + t * nu, n_states + (t + 1) * nu)
        H[:, xs, xs] = Q[:, t]
        H[:, us, us] = R[:, t]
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
    sol = torch.linalg.solve(K, torch.cat([-g, rhs_eq], dim=-1))
    return nodes, edges, sol[:, :ny], sol[:, ny:]


def test_scheduler_rejects_cycles_and_missing_deps() -> None:
    """DAG scheduler MUST fail closed on cyclic or dangling dependencies."""
    with pytest.raises(ValueError, match="unknown task"):
        SparseBlockScheduler.schedule_dag("bad", [BlockTask(task_id="a", depends_on=("missing",))])
    with pytest.raises(ValueError, match="cycle"):
        SparseBlockScheduler.schedule_dag(
            "cyc",
            [
                BlockTask(task_id="a", depends_on=("b",)),
                BlockTask(task_id="b", depends_on=("a",)),
            ],
        )


@pytest.mark.cuda
def test_bcr_and_riccati_auto_schedule_rtx4090() -> None:
    """Verify BCR merges odd blocks into 1 batched solve/level; Riccati is serial T levels."""
    assert torch.cuda.is_available()
    horizon = 16
    nodes, edges, dy_ref, dlam_ref = _build_lqr_blocks(batch=4, horizon=horizon)

    bk = TorchCudaBlockLinalgBackend()
    bce = BlockCyclicElimination(bk)
    bk.reset_counters()
    ns_b, el_b, li_b, _ = bce.solve_blocks(nodes, edges)
    bcr_solve_calls = bk.solve_calls
    bcr_plan = bce.last_plan
    assert bcr_plan is not None

    # BCR has O(log2(T+1)) levels, parallel levels >= 1, and 1 batched solve per reduction level
    expected_bcr_levels = math.ceil(math.log2(horizon + 1)) + 1
    assert bcr_plan.num_levels == expected_bcr_levels
    assert bcr_plan.parallel_levels >= 1
    assert bcr_plan.total_solve_calls == bcr_plan.num_levels
    # Total backend.solve calls = 2 vectorized node inversions (stage batch + terminal)
    # + num_levels batched BCR solves!
    expected_total_calls = 2 + bcr_plan.num_levels
    assert bcr_solve_calls == expected_total_calls

    dy_bc = torch.cat(
        [torch.cat([dx for dx, _ in ns_b], dim=-1), torch.cat([du for _, du in ns_b[:-1]], dim=-1)],
        dim=-1,
    )
    dlam_bc = torch.cat([li_b, *el_b], dim=-1)
    err_bcr = float(
        max((dy_bc - dy_ref).abs().max().item(), (dlam_bc - dlam_ref).abs().max().item())
    )
    assert err_bcr < 1e-12

    # Riccati is automatically recognized as a strictly serial chain of T levels
    ric = RiccatiBackwardPass(bk)
    ns_r, el_r, li_r, _ = ric.solve_blocks(nodes, edges)
    ric_plan = ric.last_plan
    assert ric_plan is not None
    assert ric_plan.num_levels == horizon
    assert ric_plan.parallel_levels == 0
    assert ric_plan.total_solve_calls == horizon

    dy_ric = torch.cat(
        [torch.cat([dx for dx, _ in ns_r], dim=-1), torch.cat([du for _, du in ns_r[:-1]], dim=-1)],
        dim=-1,
    )
    dlam_ric = torch.cat([li_r, *el_r], dim=-1)
    err_ric = float(
        max((dy_ric - dy_ref).abs().max().item(), (dlam_ric - dlam_ref).abs().max().item())
    )
    assert err_ric < 1e-12

    print(
        f"\n[SparseScheduler RTX 4090] horizon={horizon} "
        f"BCR(levels={bcr_plan.num_levels}, par_levels={bcr_plan.parallel_levels}, "
        f"total_solves={bcr_solve_calls}, err={err_bcr:.2e}) "
        f"Riccati(levels={ric_plan.num_levels}, par_levels={ric_plan.parallel_levels}, "
        f"err={err_ric:.2e})"
    )
