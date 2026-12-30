"""Live RTX 4090 GPU acceptance test for implicit cross-node dynamics in ``HippoSqpSolver``.

Solves a batched Backward Euler damped 2D spring-mass-damper trajectory optimization
problem where ``formulation.funcs["stage_t.dynamics"]`` implements ``ImplicitDynamicsFunc``:
    r_p = p_{t+1} - p_t - dt * v_{t+1} = 0
    r_v = v_{t+1} - v_t - dt * (-k * p_{t+1} - c * v_{t+1} + u_t) = 0
with hard initial/terminal state equalities, active control box bounds ``|u_t| <= u_max``,
and quadratic tracking cost. Cross-checked against an independent ``float64`` reference IPM.
"""

from __future__ import annotations

from typing import Any

import pytest
import torch
from kCuteDSL.contracts import ContractBase
from kCuteDSL.types import CuteStreamLike, CuteTensorLike, DType
from tests.torch_backend import TorchCudaBlockLinalgBackend

from moto_cutedsl.constraint_handling import ConstraintHandlingSpec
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
from moto_cutedsl.optimizers.results import BatchItemResult, NodeResult, OptimizationResult
from moto_cutedsl.optimizers.sqp import SqpIpmSpec
from moto_cutedsl.solver import LqOptimizer


def _as_torch(handle: CuteTensorLike) -> torch.Tensor:
    if isinstance(handle, torch.Tensor):
        return handle
    unwrap = getattr(handle, "unwrap", None)
    if callable(unwrap):
        val = unwrap()
        if isinstance(val, torch.Tensor):
            return val
    raise TypeError(f"Expected torch.Tensor or tensor handle, got {type(handle).__name__}")


def _write_back(target: CuteTensorLike, value: torch.Tensor) -> None:
    if isinstance(target, torch.Tensor):
        target.copy_(value)
        return
    unwrap = getattr(target, "unwrap", None)
    if callable(unwrap):
        buf = unwrap()
        if isinstance(buf, torch.Tensor):
            buf.copy_(value)
            return
    raise TypeError(f"Expected writable tensor handle, got {type(target).__name__}")


class _NodeStub(ZeroOrderFunctions):
    def state_spec(self) -> VariableSpec:
        return VariableSpec(name="x", shape=(4,), dtype=DType.FLOAT32)

    def input_spec(self) -> VariableSpec:
        return VariableSpec(name="u", shape=(2,), dtype=DType.FLOAT32)

    def dynamics(
        self,
        state: CuteTensorLike,
        control: CuteTensorLike,
        params: CuteTensorLike,
        out_next_state: CuteTensorLike,
        *,
        stream: CuteStreamLike,
    ) -> None:
        _ = (state, control, params, out_next_state, stream)

    def constraints(
        self,
        state: CuteTensorLike,
        control: CuteTensorLike,
        params: CuteTensorLike,
        out_residual: CuteTensorLike,
        *,
        stream: CuteStreamLike,
    ) -> None:
        _ = (state, control, params, out_residual, stream)

    def cost(
        self,
        state: CuteTensorLike,
        control: CuteTensorLike,
        params: CuteTensorLike,
        out_cost: CuteTensorLike,
        *,
        stream: CuteStreamLike,
    ) -> None:
        _ = (state, control, params, out_cost, stream)


class _BackwardEulerDamped2D(ImplicitDynamicsFunc):
    """Implicit Backward Euler residual ``J_next x_{t+1} + J_x x_t + J_u u_t = 0``."""

    def __init__(self, J_x: torch.Tensor, J_u: torch.Tensor, J_next: torch.Tensor) -> None:
        super().__init__()
        self._J_x = J_x
        self._J_u = J_u
        self._J_next = J_next
        self._dummy_params = torch.zeros((1,), dtype=torch.float64, device=J_x.device)

    def state_spec(self) -> VariableSpec:
        return VariableSpec(name="x", shape=(4,), dtype=DType.FLOAT32)

    def input_spec(self) -> VariableSpec:
        return VariableSpec(name="u", shape=(2,), dtype=DType.FLOAT32)

    def residual_spec(self) -> VariableSpec:
        return VariableSpec(name="be_defect", shape=(4,), dtype=DType.FLOAT32)

    def params(self) -> CuteTensorLike:
        return self._dummy_params  # type: ignore[return-value]

    def residual(
        self,
        state: CuteTensorLike,
        control: CuteTensorLike,
        next_state: CuteTensorLike,
        params: CuteTensorLike,
        out_residual: CuteTensorLike,
        *,
        stream: CuteStreamLike,
    ) -> None:
        _ = (params, stream)
        x = _as_torch(state)
        u = _as_torch(control)
        xn = _as_torch(next_state)
        res = xn @ self._J_next.T + x @ self._J_x.T + u @ self._J_u.T
        _write_back(out_residual, res)

    def eval_and_linearize(
        self,
        state: CuteTensorLike,
        control: CuteTensorLike,
        next_state: CuteTensorLike,
        params: CuteTensorLike,
        out_residual: CuteTensorLike,
        out_jac_state: CuteTensorLike,
        out_jac_control: CuteTensorLike,
        out_jac_next: CuteTensorLike,
        *,
        stream: CuteStreamLike,
    ) -> None:
        self.residual(state, control, next_state, params, out_residual, stream=stream)
        b = int(_as_torch(state).shape[0])
        _write_back(out_jac_state, self._J_x.unsqueeze(0).expand(b, -1, -1).contiguous())
        _write_back(out_jac_control, self._J_u.unsqueeze(0).expand(b, -1, -1).contiguous())
        _write_back(out_jac_next, self._J_next.unsqueeze(0).expand(b, -1, -1).contiguous())


class _QuadraticStageCost(CostFunc):
    def __init__(self, Q: torch.Tensor, R: torch.Tensor, x_goal: torch.Tensor) -> None:
        super().__init__()
        self._Q = Q
        self._R = R
        self._x_goal = x_goal

    def eval_quad(
        self,
        state: CuteTensorLike,
        control: CuteTensorLike,
        out_cost: CuteTensorLike,
        out_grad_state: CuteTensorLike,
        out_grad_control: CuteTensorLike,
        out_hess_state: CuteTensorLike,
        out_hess_control: CuteTensorLike,
        *,
        stream: CuteStreamLike,
    ) -> None:
        _ = stream
        x = _as_torch(state)
        u = _as_torch(control)
        b = int(x.shape[0])
        dx = x - self._x_goal
        cost = 0.5 * ((dx @ self._Q) * dx).sum(dim=1) + 0.5 * ((u @ self._R) * u).sum(dim=1)
        _write_back(out_cost, cost)
        _write_back(out_grad_state, dx @ self._Q)
        _write_back(out_grad_control, u @ self._R)
        _write_back(out_hess_state, self._Q.unsqueeze(0).expand(b, -1, -1).contiguous())
        _write_back(out_hess_control, self._R.unsqueeze(0).expand(b, -1, -1).contiguous())


class _ControlBoxConstraint(ConstraintFunc):
    def __init__(self, u_max: float, device: torch.device) -> None:
        super().__init__()
        self._u_max = u_max
        self._device = device

    def residual_spec(self) -> VariableSpec:
        return VariableSpec(name="u_box", shape=(4,), dtype=DType.FLOAT32)

    def eval_and_linearize(
        self,
        state: CuteTensorLike,
        control: CuteTensorLike,
        out_residual: CuteTensorLike,
        out_jac_state: CuteTensorLike,
        out_jac_control: CuteTensorLike,
        *,
        stream: CuteStreamLike,
    ) -> None:
        _ = (state, stream)
        u = _as_torch(control)
        b = int(u.shape[0])
        nu = int(u.shape[1])
        res = torch.cat([u - self._u_max, -u - self._u_max], dim=1)
        ji_x = torch.zeros((b, 2 * nu, 4), dtype=torch.float64, device=self._device)
        eye_u = torch.eye(nu, dtype=torch.float64, device=self._device)
        ji_u = torch.cat([eye_u, -eye_u], dim=0).unsqueeze(0).expand(b, -1, -1).contiguous()
        _write_back(out_residual, res)
        _write_back(out_jac_state, ji_x)
        _write_back(out_jac_control, ji_u)


class _StateAnchor(BoundaryFunc):
    def __init__(self, target: torch.Tensor) -> None:
        super().__init__()
        self._target = target

    def target(self) -> CuteTensorLike:
        return self._target  # type: ignore[return-value]


class _QuadraticTerminalCost(TerminalCostFunc):
    def __init__(self, Qf: torch.Tensor, x_goal: torch.Tensor) -> None:
        super().__init__()
        self._Qf = Qf
        self._x_goal = x_goal

    def eval_quad(
        self,
        state: CuteTensorLike,
        out_cost: CuteTensorLike,
        out_grad: CuteTensorLike,
        out_hess: CuteTensorLike,
        *,
        stream: CuteStreamLike,
    ) -> None:
        _ = stream
        x = _as_torch(state)
        b = int(x.shape[0])
        dx = x - self._x_goal
        _write_back(out_cost, 0.5 * ((dx @ self._Qf) * dx).sum(dim=1))
        _write_back(out_grad, dx @ self._Qf)
        _write_back(out_hess, self._Qf.unsqueeze(0).expand(b, -1, -1).contiguous())


def _build_implicit_damped_formulation(
    *,
    batch_size: int = 4,
    horizon: int = 10,
    dt: float = 0.1,
    stiffness: float = 4.0,
    damping: float = 2.0,
    u_max: float = 2.0,
) -> tuple[ProblemFormulation, dict[str, Any]]:
    device = torch.device("cuda")
    # Backward Euler matrices: J_next x_{t+1} + J_x x_t + J_u u_t = 0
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
        [
            [0.0, 0.0],
            [0.0, 0.0],
            [-dt, 0.0],
            [0.0, -dt],
        ],
        dtype=torch.float64,
        device=device,
    )

    Q = torch.diag(torch.tensor([2.0, 2.0, 0.5, 0.5], dtype=torch.float64, device=device))
    Qf = torch.diag(torch.tensor([10.0, 10.0, 2.0, 2.0], dtype=torch.float64, device=device))
    R = torch.diag(torch.tensor([0.1, 0.1], dtype=torch.float64, device=device))

    # Feasible targets for damped system under |u| <= 2.0 that trigger active box bounds
    x_init = torch.tensor(
        [
            [0.0, 0.0, 0.0, 0.0],
            [0.02, -0.02, 0.0, 0.0],
            [-0.05, 0.05, 0.05, -0.05],
            [0.0, 0.0, -0.1, 0.1],
        ],
        dtype=torch.float64,
        device=device,
    )
    x_goal = torch.tensor(
        [
            [0.28, 0.25, 0.0, 0.0],
            [0.08, 0.03, 0.0, 0.0],
            [0.10, -0.08, 0.0, 0.0],
            [0.20, -0.20, 0.0, 0.0],
        ],
        dtype=torch.float64,
        device=device,
    )

    stub = _NodeStub()
    dyn_fn = _BackwardEulerDamped2D(J_x, J_u, J_next)
    cost_fn = _QuadraticStageCost(Q, R, x_goal)
    cons_fn = _ControlBoxConstraint(u_max, device)

    nodes: list[ProblemNode] = []
    funcs_container: dict[str, ContractBase] = {}
    for t in range(horizon):
        name = f"stage_{t}"
        nodes.append(
            ProblemNode(
                name=name,
                state=stub.state_spec(),
                input=stub.input_spec(),
                funcs=stub,
            )
        )
        funcs_container[f"{name}.dynamics"] = dyn_fn
        funcs_container[f"{name}.cost"] = cost_fn
        funcs_container[f"{name}.constraints"] = cons_fn
        if t == 0:
            funcs_container[f"{name}.boundary_init"] = _StateAnchor(x_init)
        if t == horizon - 1:
            funcs_container[f"{name}.boundary_term"] = _StateAnchor(x_goal)
            funcs_container[f"{name}.terminal_cost"] = _QuadraticTerminalCost(Qf, x_goal)

    edges = tuple(
        ProblemEdge(src=f"stage_{t}", dst=f"stage_{t + 1}", label="implicit_be")
        for t in range(horizon - 1)
    )
    formulation = ProblemFormulation(
        name="batched_backward_euler_damped_2d",
        nodes=tuple(nodes),
        edges=edges,
        funcs=funcs_container,
        batch_size=batch_size,
    )
    ref_spec = {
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
    return formulation, ref_spec


def _independent_reference_implicit_ipm(ref_spec: dict[str, Any]) -> torch.Tensor:
    """Independent ``float64`` reference IPM assembling ``J_x, J_u, J_next`` directly."""
    J_x, J_u, J_next = ref_spec["J_x"], ref_spec["J_u"], ref_spec["J_next"]
    Q, R, Qf = ref_spec["Q"], ref_spec["R"], ref_spec["Qf"]
    x_init, x_goal = ref_spec["x_init"], ref_spec["x_goal"]
    horizon, u_max, b = ref_spec["horizon"], ref_spec["u_max"], ref_spec["batch_size"]
    device = J_x.device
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
        Aeq[row, xt] = J_x
        Aeq[row, ut] = J_u
        Aeq[row, xt1] = J_next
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

    for _ in range(80):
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
            float(r_eq.abs().max()) < 1e-10
            and float(r_stat.abs().max()) < 1e-10
            and float((s * z).abs().max()) < 1e-10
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
    return y


build_implicit_damped_formulation = _build_implicit_damped_formulation
independent_reference_implicit_ipm = _independent_reference_implicit_ipm


@pytest.mark.cuda
def test_implicit_backward_euler_damped_2d_rtx4090() -> None:
    assert torch.cuda.is_available(), "CUDA GPU is required for live RTX 4090 test"

    batch_size = 4
    horizon = 10
    u_max = 1.6
    formulation, ref_spec = _build_implicit_damped_formulation(
        batch_size=batch_size,
        horizon=horizon,
        dt=0.1,
        stiffness=4.0,
        damping=2.0,
        u_max=u_max,
    )
    assert isinstance(formulation.funcs["stage_0.dynamics"], ImplicitDynamicsFunc)

    spec = SqpIpmSpec(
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
    solver = LqOptimizer(
        spec,
        formulation,
        backend=TorchCudaBlockLinalgBackend(),
        constraint_handling=ConstraintHandlingSpec.nullspace_ipm(implicit=True),
    )
    result = solver.solve()
    assert isinstance(result, OptimizationResult)

    n0 = result.node("stage_0")
    assert isinstance(n0, NodeResult)
    assert tuple(n0.state.shape) == (batch_size, 4)
    item0 = result.batch_item(0)
    assert isinstance(item0, BatchItemResult)

    ref_y = _independent_reference_implicit_ipm(ref_spec)
    primal_t = _as_torch(result.primal)
    diff_y = float((primal_t.to(torch.float64) - ref_y).abs().max().item())

    n_states = (horizon + 1) * 4
    controls = primal_t[:, n_states:]
    active_bound_count = int((controls.abs() >= u_max - 1e-3).sum().item())
    m = result.metrics

    print(
        f"\n[RTX 4090 Implicit BE] device={torch.cuda.get_device_name(0)} "
        f"iters={m.iterations} gpu_launches={m.gpu_kernel_launches} "
        f"converged={m.converged} "
        f"max_eq_res={m.max_eq_res:.3e} max_ineq_viol={m.max_ineq_viol:.3e} "
        f"active_bounds={active_bound_count} "
        f"min_s={m.min_slack:.3e} min_z={m.min_dual_ineq:.3e} "
        f"max_compl={m.max_compl:.3e} max_stat_res={m.max_stat_res:.3e} "
        f"max_diff_vs_ref={diff_y:.3e}"
    )

    assert len(solver.inspected_nodes) == horizon
    assert m.gpu_kernel_launches == m.iterations
    assert m.gpu_kernel_launches >= 1
    assert result.is_converged() is True
    assert m.max_eq_res < 1e-4
    assert m.max_ineq_viol <= 1e-5
    assert active_bound_count >= 1
    assert m.min_slack > 0.0
    assert m.min_dual_ineq > 0.0
    assert m.max_compl < 1e-4
    assert m.max_stat_res < 1e-3
    assert diff_y < 1e-3
