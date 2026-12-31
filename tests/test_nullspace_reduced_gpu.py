"""RTX 4090 acceptance tests for true Range-Space + Null-Space ``NullSpaceProjection``."""

from __future__ import annotations

import pytest
import torch
from kCuteDSL.types import CuteStreamLike, CuteTensorLike
from tests.test_hippo_moto_gpu import (
    build_batched_double_integrator_formulation,
    independent_reference_ipm,
)
from tests.torch_backend import TensorHandle, TorchCudaBlockLinalgBackend, unwrap_tensor

from moto_cutedsl.backward_pass import BlockCyclicElimination
from moto_cutedsl.constraint_handling import ConstraintHandlingSpec, NullSpaceProjection
from moto_cutedsl.globalization import FilterLineSearchGlobalization, MeritBacktrackGlobalization
from moto_cutedsl.model import (
    EdgeBlock,
    LqocEval,
    LqocStep,
    LQOCSubBlockSolver,
    NodeBlock,
    ProblemFormulation,
)
from moto_cutedsl.optimizers.results import ConvergenceMetrics, OptimizationResult
from moto_cutedsl.optimizers.sqp import SqpIpmSpec
from moto_cutedsl.solver import LqOptimizer


def _build_lqr_with_dense_ref(
    *, batch: int = 4, horizon: int = 8, nx: int = 4, nu: int = 2
) -> tuple[
    list[NodeBlock],
    list[EdgeBlock],
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    torch.manual_seed(2025)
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
    return nodes, edges, H, g, A_eq, rhs_eq, sol[:, :ny], sol[:, ny:]


@pytest.mark.cuda
def test_range_space_null_space_decomposition_rtx4090() -> None:
    """Verify particular step, null-space orthogonality, and exact reduced KKT solution."""
    assert torch.cuda.is_available()
    bk = TorchCudaBlockLinalgBackend()
    nodes, edges, H, g, A_eq, rhs_eq, dy_ref, dlam_ref = _build_lqr_with_dense_ref()
    batch, horizon, nx, nu = 4, 8, 4, 2
    n_states = (horizon + 1) * nx

    nsp = NullSpaceProjection(reg=0.0)
    a_list, b_list, d_list, _ = NullSpaceProjection.normalize_edges(bk, edges, lambda t: t, nx)

    # 1. Range-space particular solution residual: ||A dy_p - rhs_eq|| < 1e-12
    dx_p = NullSpaceProjection.range_space_particular(bk, nodes, a_list, d_list, lambda t: t)
    dy_p = torch.cat(
        [
            torch.cat(dx_p, dim=-1),
            torch.zeros((batch, horizon * nu), dtype=torch.float64, device=A_eq.device),
        ],
        dim=-1,
    )
    res_p = float((torch.bmm(A_eq, dy_p.unsqueeze(-1)).squeeze(-1) - rhs_eq).abs().max().item())

    # 2. Null-space basis orthogonality: ||A Z w|| < 1e-12 for random w
    w_rand = [
        torch.randn((batch, nu), dtype=torch.float64, device=A_eq.device) for _ in range(horizon)
    ]
    dx_z = NullSpaceProjection.apply_null_space_basis(bk, a_list, b_list, w_rand, lambda t: t)
    zw = torch.cat([torch.cat(dx_z, dim=-1), torch.cat(w_rand, dim=-1)], dim=-1)
    res_zw = float(torch.bmm(A_eq, zw.unsqueeze(-1)).abs().max().item())

    # 3. Full reduced null-space solve vs dense float64 KKT reference
    ns, el, li, _ = nsp.solve_reduced_nullspace(bk, nodes, edges, primal_reg=0.0, dual_reg=0.0)
    dy = torch.cat(
        [torch.cat([dx for dx, _ in ns], dim=-1), torch.cat([du for _, du in ns[:-1]], dim=-1)],
        dim=-1,
    )
    dlam = torch.cat([li, *el], dim=-1)

    dy_err = float((dy - dy_ref).abs().max().item())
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
    eq_res = float((torch.bmm(A_eq, dy.unsqueeze(-1)).squeeze(-1) - rhs_eq).abs().max().item())
    _ = n_states

    print(
        f"\n[Reduced NullSpace RTX 4090] res_p={res_p:.2e} res_zw={res_zw:.2e} "
        f"dy_err={dy_err:.2e} dlam_err={dlam_err:.2e} stat={stat_res:.2e} eq={eq_res:.2e}"
    )
    assert res_p < 1e-12
    assert res_zw < 1e-12
    assert dy_err < 1e-11
    assert dlam_err < 1e-11
    assert stat_res < 1e-11
    assert eq_res < 1e-12
    assert nsp.reduced_nullspace_calls == 1


@pytest.mark.cuda
def test_end_to_end_lq_optimizer_uses_reduced_nullspace_rtx4090() -> None:
    """Verify ``LqOptimizer`` + ``nullspace_ipm`` truly invokes ``solve_reduced_nullspace``."""
    assert torch.cuda.is_available()
    form, ref_spec = build_batched_double_integrator_formulation(
        batch_size=4, horizon=10, dt=0.1, u_max=2.0
    )
    spec = SqpIpmSpec(
        batch_size=4,
        horizon=10,
        state_dim=4,
        input_dim=2,
        eq_dim=48,
        ineq_dim=40,
        max_sqp_iters=50,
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
    opt = LqOptimizer(
        spec,
        form,
        backend=TorchCudaBlockLinalgBackend(),
        constraint_handling=ConstraintHandlingSpec.nullspace_ipm(),
    )
    res = opt.solve()
    ref_y = independent_reference_ipm(ref_spec)
    diff = float((unwrap_tensor(res.primal).double() - ref_y).abs().max().item())
    print(
        f"\n[LqOptimizer+ReducedNullSpace] iters={res.metrics.iterations} "
        f"reduced_calls={opt.reduced_nullspace_calls} eq={res.metrics.max_eq_res:.2e} "
        f"diff_ref={diff:.2e}"
    )
    assert res.is_converged()
    assert opt.reduced_nullspace_calls >= res.metrics.iterations
    assert opt.last_proj_res < 1e-12
    assert diff < 1e-3


@pytest.mark.cuda
def test_nullspace_projection_with_block_cyclic_elimination_rtx4090() -> None:
    """Verify ``NullSpaceProjection.solve_step`` actively executes ``BlockCyclicElimination``."""
    assert torch.cuda.is_available()
    bk = TorchCudaBlockLinalgBackend()
    nodes, edges, H, g, A_eq, rhs_eq, dy_ref, dlam_ref = _build_lqr_with_dense_ref()
    nsp = NullSpaceProjection(reg=0.0)
    bce = BlockCyclicElimination(bk, precision_mode="fp64")

    ns, el, li, _ = nsp.solve_step(
        bk, nodes, edges, primal_reg=0.0, dual_reg=0.0, backward_pass=bce
    )
    assert bce.last_plan is not None
    assert bce.last_plan.parallel_levels >= 1
    assert nsp.reduced_nullspace_calls == 1

    dy = torch.cat(
        [torch.cat([dx for dx, _ in ns], dim=-1), torch.cat([du for _, du in ns[:-1]], dim=-1)],
        dim=-1,
    )
    dlam = torch.cat([li, *el], dim=-1)
    dy_err = float((dy - dy_ref).abs().max().item())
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
    eq_res = float((torch.bmm(A_eq, dy.unsqueeze(-1)).squeeze(-1) - rhs_eq).abs().max().item())

    print(
        f"\n[NullSpace+BCE RTX 4090] levels={bce.last_plan.num_levels} "
        f"par_levels={bce.last_plan.parallel_levels} "
        f"res_p={nsp.last_particular_res:.2e} res_z={nsp.last_nullspace_res:.2e} "
        f"dy_err={dy_err:.2e} dlam_err={dlam_err:.2e} stat={stat_res:.2e} eq={eq_res:.2e}"
    )
    assert nsp.last_particular_res < 1e-12
    assert nsp.last_nullspace_res < 1e-12
    assert dy_err < 1e-11
    assert dlam_err < 1e-11
    assert stat_res < 1e-11
    assert eq_res < 1e-12


@pytest.mark.cuda
def test_end_to_end_lq_optimizer_nullspace_with_bce_rtx4090() -> None:
    """Verify ``LqOptimizer`` + ``nullspace_ipm`` + ``BlockCyclicElimination`` converges."""
    assert torch.cuda.is_available()
    bk = TorchCudaBlockLinalgBackend()
    bce = BlockCyclicElimination(bk, precision_mode="fp64")
    form, ref_spec = build_batched_double_integrator_formulation(
        batch_size=4, horizon=10, dt=0.1, u_max=2.0
    )
    spec = SqpIpmSpec(
        batch_size=4,
        horizon=10,
        state_dim=4,
        input_dim=2,
        eq_dim=48,
        ineq_dim=40,
        max_sqp_iters=50,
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
    opt = LqOptimizer(
        spec,
        form,
        backend=bk,
        backward_pass=bce,
        constraint_handling=ConstraintHandlingSpec.nullspace_ipm(),
    )
    res = opt.solve()
    ref_y = independent_reference_ipm(ref_spec)
    diff = float((unwrap_tensor(res.primal).double() - ref_y).abs().max().item())
    assert bce.last_plan is not None
    assert bce.last_plan.parallel_levels >= 1
    assert res.is_converged()
    assert opt.reduced_nullspace_calls >= res.metrics.iterations
    assert opt.last_proj_res < 1e-12
    assert diff < 1e-3
    print(
        f"\n[LqOptimizer+NullSpace+BCE] iters={res.metrics.iterations} "
        f"par_levels={bce.last_plan.parallel_levels} "
        f"reduced_calls={opt.reduced_nullspace_calls} diff_ref={diff:.2e}"
    )


class _RejectingTrialSolver(LQOCSubBlockSolver):
    """Minimal contract stub whose trial evaluations always fail Armijo/filter acceptance."""

    def __init__(self, form: ProblemFormulation) -> None:
        super().__init__()
        self._form = form
        self.apply_calls = 0

    def formulation(self) -> ProblemFormulation:
        return self._form

    def gpu_kernel_launches(self) -> int:
        return 0

    def initial_state_tuple(
        self,
    ) -> tuple[CuteTensorLike, CuteTensorLike, CuteTensorLike, CuteTensorLike, CuteTensorLike]:
        z = TensorHandle(torch.zeros((1, 1), dtype=torch.float32))
        c = TensorHandle(torch.zeros((1,), dtype=torch.float32))
        return (z, z, z, z, c)

    def inspected_nodes(self) -> tuple[str, ...]:
        return ()

    def evaluate_current(self, *, stream: CuteStreamLike) -> LqocEval:
        _ = stream
        return LqocEval(
            cost=1.0,
            barrier_obj=1.0,
            eq_l1=0.5,
            ineq_l1=0.0,
            max_eq_res=0.5,
            max_ineq_viol=0.0,
            min_slack=0.1,
            min_dual_ineq=0.1,
            max_compl=0.1,
            max_stat_res=1.0,
        )

    def compute_step(self, *, stream: CuteStreamLike) -> LqocStep:
        _ = stream
        z = TensorHandle(torch.zeros((1,), dtype=torch.float32))
        o = TensorHandle(torch.ones((1,), dtype=torch.float32))
        return LqocStep(
            dy=z,
            dlam=z,
            ds=z,
            dz=z,
            alpha_p_max=o,
            alpha_d_max=o,
            comp_gap=z,
            directional_deriv=-1.0,
        )

    def evaluate_trial(
        self, step: LqocStep, alpha_p: float, alpha_d: float, *, stream: CuteStreamLike
    ) -> LqocEval:
        _ = (step, alpha_p, alpha_d, stream)
        # Strictly worse cost, barrier objective, and violation at every step size.
        return LqocEval(
            cost=100.0,
            barrier_obj=100.0,
            eq_l1=10.0,
            ineq_l1=0.0,
            max_eq_res=10.0,
            max_ineq_viol=0.0,
            min_slack=0.1,
            min_dual_ineq=0.1,
            max_compl=1.0,
            max_stat_res=10.0,
        )

    def apply_step(
        self, step: LqocStep, alpha_p: float, alpha_d: float, *, stream: CuteStreamLike
    ) -> None:
        _ = (step, alpha_p, alpha_d, stream)
        self.apply_calls += 1

    def is_converged(self, metrics: LqocEval) -> bool:
        _ = metrics
        return False

    def build_result(
        self, *, iterations: int, converged: bool, metrics: LqocEval
    ) -> OptimizationResult:
        m = ConvergenceMetrics(
            iterations=iterations,
            gpu_kernel_launches=0,
            converged=converged,
            max_eq_res=metrics.max_eq_res,
            max_ineq_viol=metrics.max_ineq_viol,
            min_slack=metrics.min_slack,
            min_dual_ineq=metrics.min_dual_ineq,
            max_compl=metrics.max_compl,
            max_stat_res=metrics.max_stat_res,
        )
        t = TensorHandle(torch.zeros((1, 1), dtype=torch.float32))
        c = TensorHandle(torch.zeros((1,), dtype=torch.float32))
        return OptimizationResult(
            formulation_name="rejecting_stub",
            batch_size=1,
            primal=t,
            duals_eq=t,
            slacks=t,
            duals_ineq=t,
            barrier_mu=c,
            cost=c,
            metrics=m,
            node_layouts=(),
        )


def test_line_search_rejection_fails_closed() -> None:
    """Line search MUST fail closed (never silently accept alpha=1.0) on rejected steps."""
    form, _ = build_batched_double_integrator_formulation(
        batch_size=1, horizon=2, dt=0.1, u_max=2.0
    )
    stream = TorchCudaBlockLinalgBackend().current_stream(None)
    s_merit = _RejectingTrialSolver(form)
    g_merit = MeritBacktrackGlobalization()
    r_merit = g_merit.run(s_merit, max_iters=5, stream=stream)
    assert not r_merit.is_converged()
    assert g_merit.status == "line_search_failed"
    assert s_merit.apply_calls == 0

    s_filt = _RejectingTrialSolver(form)
    g_filt = FilterLineSearchGlobalization(enable_restoration=False)
    r_filt = g_filt.run(s_filt, max_iters=5, stream=stream)
    assert not r_filt.is_converged()
    assert g_filt.status == "line_search_failed"
    assert s_filt.apply_calls == 0
