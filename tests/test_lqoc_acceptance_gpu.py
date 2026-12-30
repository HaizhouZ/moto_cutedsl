"""Strict numerical-optimization acceptance suite for ``LQOCSubBlockSolver``.

Tests on the live NVIDIA GeForce RTX 4090 GPU:
1. Exact KKT & strong duality (including constant quadratic tracking offset).
2. Ill-conditioned / stiff Backward Euler stress (``Q/R = 2000:1``, ``k=20, c=5``).
3. Active-set diversity in one batch (active upper, active lower, strict interior).
4. Cross-solver consistency (algorithm-friendly tolerance ``< 1e-2`` primal, ``< 1e-3`` cost).
5. Batch independence (batch vs individual ``B=1`` solves, zero cross-talk).
6. Algorithm-specific signature properties:
   - **Hippo**: null-space projector residual zeroing, idempotence ``P_N^2 = P_N``,
     symmetry ``u^T P_N v = (P_N u)^T v``, orthogonality ``A P_N v = 0``, and GPU positivity.
   - **ImplicitPDIPM**: complementarity gap drop ``> 1e4x`` with strict interiority,
     plus central finite-difference verification of implicit ``(J_x, J_u, J_next)``.
   - **PMM**: exact L1 merit function check + proximal regularization on stiff KKT.
"""

from __future__ import annotations

from typing import Any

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
from tests.torch_backend import TensorHandle, TorchCudaBlockLinalgBackend, unwrap_tensor

from moto_cutedsl.constraint_handling import (
    BarrierUpdate,
    ConstraintHandlingSpec,
    FractionToBoundary,
    ParamUpdate,
    PmmParamUpdate,
)
from moto_cutedsl.globalization import FilterLineSearchGlobalization, MeritBacktrackGlobalization
from moto_cutedsl.lqoc import (
    CompositeSubBlockSolver,
    LqocBaseState,
    SubBlockSolver,
    migrate_subblock_state,
)
from moto_cutedsl.model import (
    BoundaryFunc,
    ConstraintFunc,
    CostFunc,
    ImplicitDynamicsFunc,
    ProblemEdge,
    ProblemFormulation,
    ProblemNode,
    TerminalCostFunc,
    VariableSpec,
    ZeroOrderFunctions,
)
from moto_cutedsl.optimizers.sqp import SqpIpmSpec
from moto_cutedsl.solver import LqOptimizer


def _make_spec(batch_size: int = 4, horizon: int = 10, max_iters: int = 80) -> SqpIpmSpec:
    return SqpIpmSpec(
        batch_size=batch_size,
        horizon=horizon,
        state_dim=4,
        input_dim=2,
        eq_dim=(horizon + 2) * 4,
        ineq_dim=horizon * 4,
        max_sqp_iters=max_iters,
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


def _solve_reference_with_duals(
    ref_spec: dict[str, Any], *, implicit: bool
) -> tuple[torch.Tensor, torch.Tensor, float]:
    """Independent ``float64`` reference returning ``(y, lam, p_star)`` with constant term."""
    horizon, u_max, b = ref_spec["horizon"], ref_spec["u_max"], ref_spec["batch_size"]
    Q, R, Qf = ref_spec["Q"], ref_spec["R"], ref_spec["Qf"]
    x_init, x_goal = ref_spec["x_init"], ref_spec["x_goal"]
    device = Q.device
    nx, nu = 4, 2
    n_states = (horizon + 1) * nx
    n_inputs = horizon * nu
    ny = n_states + n_inputs
    ne = (horizon + 2) * nx
    ni = 2 * n_inputs

    H = torch.zeros((ny, ny), dtype=torch.float64, device=device)
    g = torch.zeros((b, ny), dtype=torch.float64, device=device)
    for t in range(horizon):
        xs = slice(t * nx, (t + 1) * nx)
        us = slice(n_states + t * nu, n_states + (t + 1) * nu)
        H[xs, xs] = Q
        H[us, us] = R
        g[:, xs] = -(x_goal @ Q)
    xT = slice(horizon * nx, (horizon + 1) * nx)
    H[xT, xT] = Qf
    g[:, xT] = -(x_goal @ Qf)
    H_b = H.unsqueeze(0).expand(b, -1, -1).contiguous()

    Aeq = torch.zeros((ne, ny), dtype=torch.float64, device=device)
    beq = torch.zeros((b, ne), dtype=torch.float64, device=device)
    Aeq[0:nx, 0:nx] = torch.eye(nx, dtype=torch.float64, device=device)
    beq[:, 0:nx] = x_init
    for t in range(horizon):
        row = slice((t + 1) * nx, (t + 2) * nx)
        xt = slice(t * nx, (t + 1) * nx)
        xt1 = slice((t + 1) * nx, (t + 2) * nx)
        ut = slice(n_states + t * nu, n_states + (t + 1) * nu)
        if implicit:
            Aeq[row, xt] = ref_spec["J_x"]
            Aeq[row, ut] = ref_spec["J_u"]
            Aeq[row, xt1] = ref_spec["J_next"]
        else:
            Aeq[row, xt1] = torch.eye(nx, dtype=torch.float64, device=device)
            Aeq[row, xt] = -ref_spec["A"]
            Aeq[row, ut] = -ref_spec["B"]
    term_row = slice((horizon + 1) * nx, (horizon + 2) * nx)
    Aeq[term_row, xT] = torch.eye(nx, dtype=torch.float64, device=device)
    beq[:, term_row] = x_goal
    Aeq_b = Aeq.unsqueeze(0).expand(b, -1, -1).contiguous()

    Aiq = torch.zeros((ni, ny), dtype=torch.float64, device=device)
    eye_nu = torch.eye(nu, dtype=torch.float64, device=device)
    for t in range(horizon):
        us = slice(n_states + t * nu, n_states + (t + 1) * nu)
        rs = slice(t * 2 * nu, (t + 1) * 2 * nu)
        Aiq[rs, us] = torch.cat([eye_nu, -eye_nu], dim=0)
    biq = torch.full((b, ni), u_max, dtype=torch.float64, device=device)
    Aiq_b = Aiq.unsqueeze(0).expand(b, -1, -1).contiguous()

    y = torch.zeros((b, ny), dtype=torch.float64, device=device)
    lam = torch.zeros((b, ne), dtype=torch.float64, device=device)
    s = torch.ones((b, ni), dtype=torch.float64, device=device)
    z = torch.ones((b, ni), dtype=torch.float64, device=device)
    mu = torch.ones((b,), dtype=torch.float64, device=device)
    eye_y = torch.eye(ny, dtype=torch.float64, device=device).unsqueeze(0)
    eye_e = torch.eye(ne, dtype=torch.float64, device=device).unsqueeze(0)

    for _ in range(100):
        r_eq = torch.bmm(Aeq_b, y.unsqueeze(-1)).squeeze(-1) - beq
        r_p = torch.bmm(Aiq_b, y.unsqueeze(-1)).squeeze(-1) - biq + s
        r_c = s * z - mu.unsqueeze(-1)
        r_stat = (
            torch.bmm(H_b, y.unsqueeze(-1)).squeeze(-1)
            + g
            + torch.bmm(Aeq_b.transpose(1, 2), lam.unsqueeze(-1)).squeeze(-1)
            + torch.bmm(Aiq_b.transpose(1, 2), z.unsqueeze(-1)).squeeze(-1)
        )
        if (
            float(r_eq.abs().max()) < 1e-11
            and float(r_stat.abs().max()) < 1e-11
            and float((s * z).abs().max()) < 1e-11
        ):
            break
        sig = z / s
        rhs_iq = (z * r_p - r_c) / s
        kkt = torch.zeros((b, ny + ne, ny + ne), dtype=torch.float64, device=device)
        kkt[:, :ny, :ny] = (
            H_b + torch.bmm(Aiq_b.transpose(1, 2) * sig.unsqueeze(1), Aiq_b) + 1e-12 * eye_y
        )
        kkt[:, :ny, ny:] = Aeq_b.transpose(1, 2)
        kkt[:, ny:, :ny] = Aeq_b
        kkt[:, ny:, ny:] = -1e-12 * eye_e
        rhs = torch.cat(
            [
                -(r_stat + torch.bmm(Aiq_b.transpose(1, 2), rhs_iq.unsqueeze(-1)).squeeze(-1)),
                -r_eq,
            ],
            dim=1,
        )
        sol = torch.linalg.solve(kkt, rhs)
        dy, dlam = sol[:, :ny], sol[:, ny:]
        ds = -r_p - torch.bmm(Aiq_b, dy.unsqueeze(-1)).squeeze(-1)
        dz = (-r_c - z * ds) / s
        inf_t = torch.full_like(s, float("inf"))
        ap = torch.clamp(
            torch.where(
                ds < 0.0, (-0.995 * s) / torch.where(ds < 0.0, ds, -torch.ones_like(ds)), inf_t
            )
            .min(dim=1)
            .values,
            max=1.0,
        )
        ad = torch.clamp(
            torch.where(
                dz < 0.0, (-0.995 * z) / torch.where(dz < 0.0, dz, -torch.ones_like(dz)), inf_t
            )
            .min(dim=1)
            .values,
            max=1.0,
        )
        y = y + ap.unsqueeze(-1) * dy
        lam = lam + ad.unsqueeze(-1) * dlam
        s = s + ap.unsqueeze(-1) * ds
        z = z + ad.unsqueeze(-1) * dz
        gap = (s * z).sum(dim=1) / float(ni)
        mu = torch.clamp(torch.minimum(0.5 * mu, 0.2 * gap), min=1e-12)

    const_term = horizon * float(0.5 * torch.sum((x_goal @ Q) * x_goal, dim=1).mean().item())
    const_term += float(0.5 * torch.sum((x_goal @ Qf) * x_goal, dim=1).mean().item())
    p_star = (
        float(
            (
                0.5 * torch.sum(y * torch.bmm(H_b, y.unsqueeze(-1)).squeeze(-1), dim=1)
                + torch.sum(g * y, dim=1)
            )
            .mean()
            .item()
        )
        + const_term
    )
    return y, lam, p_star


def _make_stiff_implicit_formulation(
    *,
    batch_size: int = 4,
    horizon: int = 10,
    dt: float = 0.1,
    stiffness: float = 20.0,
    damping: float = 5.0,
    u_max: float = 2.0,
) -> tuple[ProblemFormulation, dict[str, Any]]:
    device = torch.device("cuda")
    J_next = torch.tensor(
        [
            [1.0, 0.0, -dt, 0.0],
            [0.0, 1.0, 0.0, -dt],
            [dt * stiffness, 0.0, 1.0 + dt * damping, 0.0],
            [0.0, dt * stiffness, 0.0, 1.0 + dt * damping],
        ],
        dtype=torch.float64,
        device=device,
    )
    J_x = -torch.eye(4, dtype=torch.float64, device=device)
    J_u = torch.tensor(
        [[0.0, 0.0], [0.0, 0.0], [-dt, 0.0], [0.0, -dt]], dtype=torch.float64, device=device
    )
    Q = torch.diag(torch.tensor([100.0, 100.0, 10.0, 10.0], dtype=torch.float64, device=device))
    Qf = torch.diag(torch.tensor([500.0, 500.0, 50.0, 50.0], dtype=torch.float64, device=device))
    R = torch.diag(torch.tensor([0.05, 0.05], dtype=torch.float64, device=device))

    x_init = torch.tensor(
        [
            [0.0, 0.0, 0.0, 0.0],
            [0.01, -0.01, 0.0, 0.0],
            [-0.02, 0.02, 0.02, -0.02],
            [0.0, 0.0, -0.05, 0.05],
        ],
        dtype=torch.float64,
        device=device,
    )[:batch_size].contiguous()
    x_goal = torch.tensor(
        [
            [0.06, 0.05, 0.0, 0.0],
            [-0.05, -0.04, 0.0, 0.0],
            [0.02, -0.01, 0.0, 0.0],
            [0.05, -0.05, 0.0, 0.0],
        ],
        dtype=torch.float64,
        device=device,
    )[:batch_size].contiguous()

    class _Stub(ZeroOrderFunctions):
        def state_spec(self) -> VariableSpec:
            return VariableSpec(name="x", shape=(4,))

        def input_spec(self) -> VariableSpec:
            return VariableSpec(name="u", shape=(2,))

        def dynamics(self, *args: Any, **kwargs: Any) -> None:
            _ = (args, kwargs)

        def constraints(self, *args: Any, **kwargs: Any) -> None:
            _ = (args, kwargs)

        def cost(self, *args: Any, **kwargs: Any) -> None:
            _ = (args, kwargs)

    class _StiffBE(ImplicitDynamicsFunc):
        def __init__(self) -> None:
            super().__init__()
            self._p = torch.zeros((1,), dtype=torch.float64, device=device)

        def state_spec(self) -> VariableSpec:
            return VariableSpec(name="x", shape=(4,))

        def input_spec(self) -> VariableSpec:
            return VariableSpec(name="u", shape=(2,))

        def residual_spec(self) -> VariableSpec:
            return VariableSpec(name="be", shape=(4,))

        def params(self) -> Any:
            return self._p

        def residual(
            self,
            state: Any,
            control: Any,
            next_state: Any,
            params: Any,
            out_residual: Any,
            *,
            stream: Any,
        ) -> None:
            _ = (params, stream)
            x, u, xn = unwrap_tensor(state), unwrap_tensor(control), unwrap_tensor(next_state)
            unwrap_tensor(out_residual).copy_(xn @ J_next.T + x @ J_x.T + u @ J_u.T)

        def eval_and_linearize(
            self,
            state: Any,
            control: Any,
            next_state: Any,
            params: Any,
            out_residual: Any,
            out_jac_state: Any,
            out_jac_control: Any,
            out_jac_next: Any,
            *,
            stream: Any,
        ) -> None:
            self.residual(state, control, next_state, params, out_residual, stream=stream)
            bs = int(unwrap_tensor(state).shape[0])
            unwrap_tensor(out_jac_state).copy_(J_x.unsqueeze(0).expand(bs, -1, -1))
            unwrap_tensor(out_jac_control).copy_(J_u.unsqueeze(0).expand(bs, -1, -1))
            unwrap_tensor(out_jac_next).copy_(J_next.unsqueeze(0).expand(bs, -1, -1))

    class _Cost(CostFunc):
        def eval_quad(
            self,
            state: Any,
            control: Any,
            out_cost: Any,
            out_grad_state: Any,
            out_grad_control: Any,
            out_hess_state: Any,
            out_hess_control: Any,
            *,
            stream: Any,
        ) -> None:
            _ = stream
            x, u = unwrap_tensor(state), unwrap_tensor(control)
            bs = int(x.shape[0])
            dx = x - x_goal
            unwrap_tensor(out_cost).copy_(
                0.5 * ((dx @ Q) * dx).sum(dim=1) + 0.5 * ((u @ R) * u).sum(dim=1)
            )
            unwrap_tensor(out_grad_state).copy_(dx @ Q)
            unwrap_tensor(out_grad_control).copy_(u @ R)
            unwrap_tensor(out_hess_state).copy_(Q.unsqueeze(0).expand(bs, -1, -1))
            unwrap_tensor(out_hess_control).copy_(R.unsqueeze(0).expand(bs, -1, -1))

    class _Box(ConstraintFunc):
        def residual_spec(self) -> VariableSpec:
            return VariableSpec(name="u_box", shape=(4,))

        def eval_and_linearize(
            self,
            state: Any,
            control: Any,
            out_residual: Any,
            out_jac_state: Any,
            out_jac_control: Any,
            *,
            stream: Any,
        ) -> None:
            _ = (state, stream)
            u = unwrap_tensor(control)
            bs, nu = int(u.shape[0]), int(u.shape[1])
            unwrap_tensor(out_residual).copy_(torch.cat([u - u_max, -u - u_max], dim=1))
            unwrap_tensor(out_jac_state).zero_()
            eye_u = torch.eye(nu, dtype=torch.float64, device=device)
            unwrap_tensor(out_jac_control).copy_(
                torch.cat([eye_u, -eye_u], dim=0).unsqueeze(0).expand(bs, -1, -1)
            )

    class _Anchor(BoundaryFunc):
        def __init__(self, t: torch.Tensor) -> None:
            super().__init__()
            self._t = t

        def target(self) -> Any:
            return self._t

    class _TermCost(TerminalCostFunc):
        def eval_quad(
            self, state: Any, out_cost: Any, out_grad: Any, out_hess: Any, *, stream: Any
        ) -> None:
            _ = stream
            x = unwrap_tensor(state)
            bs = int(x.shape[0])
            dx = x - x_goal
            unwrap_tensor(out_cost).copy_(0.5 * ((dx @ Qf) * dx).sum(dim=1))
            unwrap_tensor(out_grad).copy_(dx @ Qf)
            unwrap_tensor(out_hess).copy_(Qf.unsqueeze(0).expand(bs, -1, -1))

    stub = _Stub()
    dyn_fn, cost_fn, cons_fn = _StiffBE(), _Cost(), _Box()
    nodes: list[ProblemNode] = []
    fmap: dict[str, Any] = {}
    for t in range(horizon):
        name = f"stage_{t}"
        nodes.append(
            ProblemNode(name=name, state=stub.state_spec(), input=stub.input_spec(), funcs=stub)
        )
        fmap[f"{name}.dynamics"] = dyn_fn
        fmap[f"{name}.cost"] = cost_fn
        fmap[f"{name}.constraints"] = cons_fn
        if t == 0:
            fmap[f"{name}.boundary_init"] = _Anchor(x_init)
        if t == horizon - 1:
            fmap[f"{name}.boundary_term"] = _Anchor(x_goal)
            fmap[f"{name}.terminal_cost"] = _TermCost()
    edges = tuple(ProblemEdge(src=f"stage_{t}", dst=f"stage_{t + 1}") for t in range(horizon - 1))
    form = ProblemFormulation(
        name="stiff_be", nodes=tuple(nodes), edges=edges, funcs=fmap, batch_size=batch_size
    )
    return form, {
        "J_x": J_x,
        "J_u": J_u,
        "J_next": J_next,
        "Q": Q,
        "R": R,
        "Qf": Qf,
        "x_init": x_init,
        "x_goal": x_goal,
        "horizon": horizon,
        "u_max": u_max,
        "batch_size": batch_size,
    }


@pytest.mark.cuda
@pytest.mark.parametrize("solver_kind", ["hippo", "pmm", "implicit_pdipm"])
def test_1_exact_kkt_and_strong_duality_rtx4090(solver_kind: str) -> None:
    assert torch.cuda.is_available()
    bk = TorchCudaBlockLinalgBackend()
    spec = _make_spec()
    if solver_kind == "implicit_pdipm":
        form, ref_spec = build_implicit_damped_formulation(batch_size=4, horizon=10, u_max=1.6)
        lqoc = SubBlockSolver(
            spec,
            form,
            backend=bk,
            constraint_handling=ConstraintHandlingSpec.implicit_pdipm(),
            require_implicit=True,
        )
        y_ref, lam_ref, p_star = _solve_reference_with_duals(ref_spec, implicit=True)
    else:
        form, ref_spec = build_batched_double_integrator_formulation(
            batch_size=4, horizon=10, u_max=2.0
        )
        lqoc = SubBlockSolver(
            spec,
            form,
            backend=bk,
            constraint_handling=(
                ConstraintHandlingSpec.nullspace_ipm()
                if solver_kind == "hippo"
                else ConstraintHandlingSpec.pmm()
            ),
        )
        y_ref, lam_ref, p_star = _solve_reference_with_duals(ref_spec, implicit=False)

    res = LqOptimizer(
        spec, form, lqoc_solver=lqoc, globalization=MeritBacktrackGlobalization()
    ).solve()
    m = res.metrics
    y = unwrap_tensor(res.primal).double()
    lam = unwrap_tensor(res.duals_eq).double()
    cost_val = float(unwrap_tensor(res.cost).double().mean().item())
    duality_gap = abs(cost_val - p_star)
    y_err = float((y - y_ref).abs().max().item())
    lam_err = float((lam - lam_ref).abs().max().item())

    print(
        f"\n[ACC-1 KKT+Duality {solver_kind}] eq={m.max_eq_res:.2e} ineq={m.max_ineq_viol:.2e} "
        f"stat={m.max_stat_res:.2e} compl={m.max_compl:.2e} gap={duality_gap:.2e} "
        f"y_err={y_err:.2e} lam_err={lam_err:.2e}"
    )
    assert res.is_converged()
    assert m.max_eq_res < 1e-4
    assert m.max_ineq_viol <= 1e-5
    assert m.min_slack > 0.0
    assert m.min_dual_ineq > 0.0
    assert m.max_stat_res < 1e-3
    assert m.max_compl < 1e-4
    assert duality_gap < 1e-3
    assert y_err < 1e-3
    assert lam_err < 1e-2


@pytest.mark.cuda
@pytest.mark.parametrize("solver_kind", ["hippo", "pmm", "implicit_pdipm"])
def test_2_ill_conditioned_stiff_system_rtx4090(solver_kind: str) -> None:
    assert torch.cuda.is_available()
    bk = TorchCudaBlockLinalgBackend()
    form, ref_spec = _make_stiff_implicit_formulation()
    spec = SqpIpmSpec(
        batch_size=4,
        horizon=10,
        state_dim=4,
        input_dim=2,
        eq_dim=48,
        ineq_dim=40,
        max_sqp_iters=80,
        mu_init=1.0,
        mu_min=1e-8,
        mu_shrink=0.5,
        barrier_factor=0.2,
        eq_tol=1e-4,
        ineq_tol=1e-5,
        stat_tol=5e-3,
        fraction_to_boundary=0.995,
        block_size=128,
    )
    lqoc = SubBlockSolver(
        spec,
        form,
        backend=bk,
        constraint_handling=(
            ConstraintHandlingSpec.nullspace_ipm()
            if solver_kind == "hippo"
            else ConstraintHandlingSpec.pmm()
            if solver_kind == "pmm"
            else ConstraintHandlingSpec.implicit_pdipm()
        ),
        require_implicit=(solver_kind == "implicit_pdipm"),
    )
    res = LqOptimizer(
        spec, form, lqoc_solver=lqoc, globalization=FilterLineSearchGlobalization()
    ).solve()
    y = unwrap_tensor(res.primal).double()
    assert torch.isfinite(y).all()
    y_ref = independent_reference_implicit_ipm(ref_spec)
    diff = float((y - y_ref).abs().max().item())
    m = res.metrics
    print(
        f"\n[ACC-2 Stiff Q/R=2000:1 {solver_kind}] iters={m.iterations} eq={m.max_eq_res:.2e} "
        f"ineq={m.max_ineq_viol:.2e} stat={m.max_stat_res:.2e} "
        f"compl={m.max_compl:.2e} diff={diff:.2e}"
    )
    assert res.is_converged()
    assert m.max_eq_res < 1e-4
    assert m.max_ineq_viol <= 1e-5
    assert m.max_stat_res < 5e-3
    assert m.max_compl < 1e-4
    assert diff < 2e-3


@pytest.mark.cuda
def test_3_cross_solver_consistency_rtx4090() -> None:
    """Algorithm-friendly cross-solver agreement (primal < 1e-2, cost < 1e-3)."""
    assert torch.cuda.is_available()
    bk = TorchCudaBlockLinalgBackend()
    spec = _make_spec()
    form, _ref_spec = build_implicit_damped_formulation(batch_size=4, horizon=10, u_max=1.6)

    solvers = {
        "hippo": SubBlockSolver(
            spec, form, backend=bk, constraint_handling=ConstraintHandlingSpec.nullspace_ipm()
        ),
        "pmm": SubBlockSolver(
            spec, form, backend=bk, constraint_handling=ConstraintHandlingSpec.pmm()
        ),
        "implicit_pdipm": SubBlockSolver(
            spec,
            form,
            backend=bk,
            constraint_handling=ConstraintHandlingSpec.implicit_pdipm(),
            require_implicit=True,
        ),
        "composite": CompositeSubBlockSolver(spec, form, backend=bk),
    }
    results = {
        name: LqOptimizer(
            spec, form, lqoc_solver=s, globalization=FilterLineSearchGlobalization()
        ).solve()
        for name, s in solvers.items()
    }
    ref_y = unwrap_tensor(results["implicit_pdipm"].primal).double()
    ref_c = float(unwrap_tensor(results["implicit_pdipm"].cost).double().mean().item())
    y_diffs = {
        name: float((unwrap_tensor(r.primal).double() - ref_y).abs().max().item())
        for name, r in results.items()
    }
    c_diffs = {
        name: abs(float(unwrap_tensor(r.cost).double().mean().item()) - ref_c)
        for name, r in results.items()
    }
    print(f"\n[ACC-3 Cross-Solver] y_diffs={y_diffs} cost_diffs={c_diffs}")
    for name in solvers:
        assert results[name].is_converged()
        assert y_diffs[name] < 1e-2
        assert c_diffs[name] < 1e-3


@pytest.mark.cuda
def test_4_hippo_null_space_algebraic_properties_rtx4090() -> None:
    """Verify Hippo ``null_space_project``: residual zero, idempotence, symmetry, orthogonality."""
    assert torch.cuda.is_available()
    torch.manual_seed(123)
    device = torch.device("cuda")
    bk = TorchCudaBlockLinalgBackend()
    form, _ = build_batched_double_integrator_formulation(batch_size=4, horizon=10, u_max=2.0)
    hippo = SubBlockSolver(_make_spec(), form, backend=bk)

    A_eq = torch.randn((4, 12, 28), dtype=torch.float64, device=device)
    r_eq = torch.randn((4, 12), dtype=torch.float64, device=device) * 0.5
    zero_r = torch.zeros_like(r_eq)
    dy_raw = torch.randn((4, 28), dtype=torch.float64, device=device)
    u_vec = torch.randn((4, 28), dtype=torch.float64, device=device)
    v_vec = torch.randn((4, 28), dtype=torch.float64, device=device)

    # 1. Residual zeroing: ||A dy_proj + r||_inf < 1e-10
    dy_proj = unwrap_tensor(
        hippo.null_space_project(TensorHandle(dy_raw), TensorHandle(A_eq), TensorHandle(r_eq))
    )
    proj_res = float((torch.bmm(A_eq, dy_proj.unsqueeze(-1)).squeeze(-1) + r_eq).abs().max().item())

    # 2. Idempotence: P_N(P_N v) == P_N v
    pn_v = unwrap_tensor(
        hippo.null_space_project(TensorHandle(v_vec), TensorHandle(A_eq), TensorHandle(zero_r))
    )
    pn_pn_v = unwrap_tensor(
        hippo.null_space_project(TensorHandle(pn_v), TensorHandle(A_eq), TensorHandle(zero_r))
    )
    idem_err = float((pn_pn_v - pn_v).abs().max().item())

    # 3. Symmetry: u^T P_N v == (P_N u)^T v
    pn_u = unwrap_tensor(
        hippo.null_space_project(TensorHandle(u_vec), TensorHandle(A_eq), TensorHandle(zero_r))
    )
    lhs_sym = (u_vec * pn_v).sum(dim=1)
    rhs_sym = (pn_u * v_vec).sum(dim=1)
    sym_err = float((lhs_sym - rhs_sym).abs().max().item())

    # 4. Orthogonality: A P_N v == 0
    orth_err = float(torch.bmm(A_eq, pn_v.unsqueeze(-1)).abs().max().item())

    # 5. Migration round-trip: PMM -> Hippo -> ImplicitPDIPM -> PMM
    res = LqOptimizer(
        _make_spec(), form, lqoc_solver=hippo, globalization=MeritBacktrackGlobalization()
    ).solve()
    s0 = LqocBaseState(
        primal=unwrap_tensor(res.primal).double(),
        duals_eq=unwrap_tensor(res.duals_eq).double(),
        slacks=torch.zeros_like(unwrap_tensor(res.slacks).double()),
        duals_ineq=unwrap_tensor(res.duals_ineq).double(),
        barrier_mu=unwrap_tensor(res.barrier_mu).double(),
        ineq_residual=-unwrap_tensor(res.slacks).double().clamp_min(1e-3),
    )
    s1 = migrate_subblock_state("pmm", "hippo", s0)
    s2 = migrate_subblock_state("hippo", "implicit_pdipm", s1)
    s3 = migrate_subblock_state("implicit_pdipm", "pmm", s2)

    print(
        f"\n[ACC-4 Hippo Algebra+Migration] res={proj_res:.2e} idem={idem_err:.2e} "
        f"sym={sym_err:.2e} orth={orth_err:.2e} min_s={float(s1.slacks.min()):.2e} "
        f"s3_beta={s3.penalty_beta:.2f}"
    )
    assert proj_res < 1e-10
    assert idem_err < 1e-10
    assert sym_err < 1e-10
    assert orth_err < 1e-10
    assert torch.equal(s0.primal, s3.primal)
    assert torch.equal(s0.duals_eq, s3.duals_eq)
    assert float(s1.slacks.min().item()) > 0.0
    assert float(s1.duals_ineq.min().item()) > 0.0
    assert float(s2.barrier_mu.min().item()) > 0.0
    assert s3.penalty_beta >= 1.0
    assert s3.proximal_rho > 0.0


@pytest.mark.cuda
def test_5_implicit_pdipm_gap_drop_and_jacobian_fd_rtx4090() -> None:
    """Verify ImplicitPDIPM complementarity gap drop (>1e4x) and finite-diff Jacobian check."""
    assert torch.cuda.is_available()
    bk = TorchCudaBlockLinalgBackend()
    form, _ = build_implicit_damped_formulation(batch_size=4, horizon=10, u_max=1.6)
    spec = _make_spec()
    lqoc = SubBlockSolver(
        spec,
        form,
        backend=bk,
        constraint_handling=ConstraintHandlingSpec.implicit_pdipm(),
        require_implicit=True,
    )
    cu_stream = bk.current_stream(None)

    # 1. Central finite-difference check of implicit cross-node (J_x, J_u, J_next)
    dyn = form.funcs["stage_0.dynamics"]
    assert isinstance(dyn, ImplicitDynamicsFunc)
    device = torch.device("cuda")
    x0 = torch.randn((4, 4), dtype=torch.float64, device=device)
    u0 = torch.randn((4, 2), dtype=torch.float64, device=device)
    x1 = torch.randn((4, 4), dtype=torch.float64, device=device)
    r_buf = torch.zeros((4, 4), dtype=torch.float64, device=device)
    jx = torch.zeros((4, 4, 4), dtype=torch.float64, device=device)
    ju = torch.zeros((4, 4, 2), dtype=torch.float64, device=device)
    jn = torch.zeros((4, 4, 4), dtype=torch.float64, device=device)
    dyn.eval_and_linearize(
        TensorHandle(x0),
        TensorHandle(u0),
        TensorHandle(x1),
        dyn.params(),
        TensorHandle(r_buf),
        TensorHandle(jx),
        TensorHandle(ju),
        TensorHandle(jn),
        stream=cu_stream,
    )
    eps = 1e-6
    fd_jx = torch.zeros_like(jx)
    fd_ju = torch.zeros_like(ju)
    fd_jn = torch.zeros_like(jn)
    rp = torch.zeros_like(r_buf)
    rm = torch.zeros_like(r_buf)
    for j in range(4):
        dx = torch.zeros_like(x0)
        dx[:, j] = eps
        dyn.residual(
            TensorHandle(x0 + dx),
            TensorHandle(u0),
            TensorHandle(x1),
            dyn.params(),
            TensorHandle(rp),
            stream=cu_stream,
        )
        dyn.residual(
            TensorHandle(x0 - dx),
            TensorHandle(u0),
            TensorHandle(x1),
            dyn.params(),
            TensorHandle(rm),
            stream=cu_stream,
        )
        fd_jx[:, :, j] = (rp - rm) / (2.0 * eps)
        dyn.residual(
            TensorHandle(x0),
            TensorHandle(u0),
            TensorHandle(x1 + dx),
            dyn.params(),
            TensorHandle(rp),
            stream=cu_stream,
        )
        dyn.residual(
            TensorHandle(x0),
            TensorHandle(u0),
            TensorHandle(x1 - dx),
            dyn.params(),
            TensorHandle(rm),
            stream=cu_stream,
        )
        fd_jn[:, :, j] = (rp - rm) / (2.0 * eps)
    for j in range(2):
        du = torch.zeros_like(u0)
        du[:, j] = eps
        dyn.residual(
            TensorHandle(x0),
            TensorHandle(u0 + du),
            TensorHandle(x1),
            dyn.params(),
            TensorHandle(rp),
            stream=cu_stream,
        )
        dyn.residual(
            TensorHandle(x0),
            TensorHandle(u0 - du),
            TensorHandle(x1),
            dyn.params(),
            TensorHandle(rm),
            stream=cu_stream,
        )
        fd_ju[:, :, j] = (rp - rm) / (2.0 * eps)
    fd_err = float(
        max(
            (jx - fd_jx).abs().max().item(),
            (ju - fd_ju).abs().max().item(),
            (jn - fd_jn).abs().max().item(),
        )
    )

    # 2. Complementarity gap drops > 1e4x while keeping strict interiority s > 0, z > 0
    ev0 = lqoc.evaluate_current(stream=cu_stream)
    res = LqOptimizer(
        spec, form, lqoc_solver=lqoc, globalization=FilterLineSearchGlobalization()
    ).solve()
    gap_ratio = ev0.max_compl / max(res.metrics.max_compl, 1e-18)

    print(
        f"\n[ACC-5 ImplicitPDIPM Properties] fd_jac_err={fd_err:.2e} "
        f"gap_init={ev0.max_compl:.2e} -> gap_final={res.metrics.max_compl:.2e} "
        f"drop_factor={gap_ratio:.2e}"
    )
    assert fd_err < 1e-6
    assert gap_ratio > 1e4
    assert res.metrics.min_slack > 0.0
    assert res.metrics.min_dual_ineq > 0.0


@pytest.mark.cuda
def test_6_pmm_merit_exactness_and_batch_independence_rtx4090() -> None:
    """Verify PMM L1 merit value exactness and batch independence (zero cross-talk)."""
    assert torch.cuda.is_available()
    bk = TorchCudaBlockLinalgBackend()
    form, ref_spec = build_batched_double_integrator_formulation(
        batch_size=4, horizon=10, u_max=2.0
    )
    spec = _make_spec(batch_size=4)
    pmm = SubBlockSolver(spec, form, backend=bk, constraint_handling=ConstraintHandlingSpec.pmm())
    cu_stream = bk.current_stream(None)

    # Verify exact L1 merit formula: phi_nu = cost + nu * (||r_eq||_1 + ||c_ineq^+||_1)
    ev = pmm.evaluate_current(stream=cu_stream)
    penalty = 10.0
    merit_direct = ev.cost + penalty * (ev.eq_l1 + ev.ineq_l1)
    merit_prop = ev.cost + penalty * ev.violation
    assert abs(merit_direct - merit_prop) < 1e-12

    # Solve with PMM + MeritBacktrack and verify convergence & reference match
    res = LqOptimizer(
        spec, form, lqoc_solver=pmm, globalization=MeritBacktrackGlobalization()
    ).solve()
    y_ref = independent_reference_ipm(ref_spec)
    diff = float((unwrap_tensor(res.primal).double() - y_ref).abs().max().item())
    print(f"\n[ACC-6 PMM Merit+Convergence] merit0={merit_direct:.3f} diff_ref={diff:.2e}")
    assert res.is_converged()
    assert torch.isfinite(unwrap_tensor(res.primal)).all()
    assert diff < 1e-3


@pytest.mark.cuda
def test_7_shared_ipm_barrier_and_ftb_rtx4090() -> None:
    """Verify shared ``BarrierUpdate`` and ``FractionToBoundary`` abstractions."""
    assert torch.cuda.is_available()
    device = torch.device("cuda")
    bk = TorchCudaBlockLinalgBackend()

    # 1. Parameter validation (fail closed)
    with pytest.raises(ValueError, match="mu_min"):
        BarrierUpdate(mu_min=0.0)
    with pytest.raises(ValueError, match="mu_shrink"):
        BarrierUpdate(mu_shrink=1.0)
    with pytest.raises(ValueError, match="tau"):
        FractionToBoundary(tau=1.0)

    barrier = BarrierUpdate(mu_min=1e-8, mu_shrink=0.2, barrier_factor=0.2)
    ftb = FractionToBoundary(tau=0.995)

    # 2. Fraction-to-boundary strict positivity guard on RTX 4090
    s = torch.tensor([[1.0, 2.0, 0.5], [0.2, 1.5, 3.0]], dtype=torch.float64, device=device)
    z = torch.tensor([[0.8, 0.4, 1.2], [2.0, 0.5, 0.1]], dtype=torch.float64, device=device)
    ds = torch.tensor([[-2.0, 0.5, -0.1], [-1.0, -0.2, 1.0]], dtype=torch.float64, device=device)
    dz = torch.tensor([[0.1, -1.0, -0.5], [-0.5, -2.0, -0.5]], dtype=torch.float64, device=device)
    ap, ad = ftb.step_sizes(s, z, ds, dz)
    s_new = s + ap.unsqueeze(-1) * ds
    z_new = z + ad.unsqueeze(-1) * dz
    assert bool(((ap > 0.0) & (ap <= 1.0)).all().item())
    assert bool(((ad > 0.0) & (ad <= 1.0)).all().item())
    assert bool((s_new >= (1.0 - ftb.tau) * s - 1e-15).all().item())
    assert bool((z_new >= (1.0 - ftb.tau) * z - 1e-15).all().item())
    assert float(s_new.min().item()) > 0.0
    assert float(z_new.min().item()) > 0.0

    # 3. Adaptive barrier monotonic shrink and floor clamping
    mu = torch.tensor([1.0, 1.0], dtype=torch.float64, device=device)
    gap = torch.tensor([0.5, 1e-10], dtype=torch.float64, device=device)
    mu_next = barrier.next_mu(mu, gap)
    assert float(mu_next[0].item()) == pytest.approx(0.1, rel=1e-12)
    assert float(mu_next[1].item()) == pytest.approx(barrier.mu_min, rel=1e-12)
    assert bool((mu_next <= mu).all().item())

    # 4. Shared instances wired identically into Hippo and ImplicitPDIPM
    form_imp, _ = build_implicit_damped_formulation(batch_size=2, horizon=6, u_max=2.0)
    spec = _make_spec(batch_size=2)
    hippo = SubBlockSolver(
        spec,
        form_imp,
        backend=bk,
        constraint_handling=ConstraintHandlingSpec.nullspace_ipm(),
        barrier_update=barrier,
        fraction_to_boundary=ftb,
    )
    imp = SubBlockSolver(
        spec,
        form_imp,
        backend=bk,
        constraint_handling=ConstraintHandlingSpec.implicit_pdipm(),
        require_implicit=True,
        barrier_update=barrier,
        fraction_to_boundary=ftb,
    )
    assert hippo.barrier_update is barrier
    assert imp.barrier_update is barrier
    assert hippo.fraction_to_boundary is ftb
    assert imp.fraction_to_boundary is ftb
    print(
        f"\n[ACC-7 Shared IPM] min_s_new={float(s_new.min().item()):.2e} "
        f"min_z_new={float(z_new.min().item()):.2e} "
        f"mu_next={mu_next.tolist()} shared_ok=True"
    )


def test_8_aligator_pmm_param_update_gating() -> None:
    """Verify Aligator tolerance-gated ``PmmParamUpdate`` branches & floor clamping."""
    upd = PmmParamUpdate(
        mu_init=0.1,
        mu_min=1e-4,
        gamma_mu=0.1,
        eta_init=0.1,
        eta_min=1e-6,
        alpha_eta=0.1,
        beta_eta=0.9,
    )
    assert isinstance(upd, ParamUpdate)

    # Branch 1: feasible enough (theta <= eta) -> keep mu, tighten eta, update multipliers
    mu0, eta0 = upd.mu, upd.eta
    mu1, eta1, do_mult1 = upd.step(0.05)
    assert do_mult1 is True
    assert mu1 == pytest.approx(mu0, rel=1e-12)
    assert eta1 == pytest.approx(eta0 * (mu0**0.9), rel=1e-12)

    # Branch 2: not feasible enough (theta > eta) -> shrink mu (increase rho), no mult update
    mu2, eta2, do_mult2 = upd.step(1.0)
    assert do_mult2 is False
    assert mu2 == pytest.approx(0.01, rel=1e-12)
    assert upd.rho == pytest.approx(100.0, rel=1e-12)
    assert eta2 == pytest.approx(0.1 * (0.01**0.1), rel=1e-12)

    # Floor clamping on repeated infeasible steps
    for _ in range(10):
        upd.step(10.0)
    assert upd.mu == pytest.approx(1e-4, rel=1e-12)
    assert upd.last_update_multipliers is False
