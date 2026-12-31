"""Live RTX 4090 GPU tests for friction-cone + torque-limit IPM across all 4 presets."""

from __future__ import annotations

from typing import Any

import pytest
import torch
from kCuteDSL.contracts import ContractBase
from kCuteDSL.types import CuteStreamLike, CuteTensorLike, DType
from tests.torch_backend import TensorHandle, unwrap_tensor

from moto_cutedsl import (
    ConstraintHandlingSpec,
    FactorGraph,
    FilterLineSearchGlobalization,
    LqOptimizer,
    SolverConfig,
)
from moto_cutedsl.backward_pass import BlockCyclicElimination
from moto_cutedsl.model import (
    BoundaryFunc,
    ConstraintFunc,
    CostFunc,
    DynamicsFunc,
    ProblemEdge,
    ProblemFormulation,
    ProblemNode,
    TerminalCostFunc,
    VariableSpec,
    ZeroOrderFunctions,
)
from moto_cutedsl.optimizers.sqp import SqpIpmSpec

pytestmark = pytest.mark.xdist_group("gpu_serial")


def _write_back(dst: CuteTensorLike, val: torch.Tensor) -> None:
    raw = unwrap_tensor(dst)
    raw.copy_(val.to(dtype=raw.dtype, device=raw.device))


class _NodeStub(ZeroOrderFunctions):
    def __init__(self, nx: int, nu: int, ni: int) -> None:
        super().__init__()
        self._nx = nx
        self._nu = nu
        self._ni = ni

    def state_spec(self) -> VariableSpec:
        return VariableSpec(name="x", shape=(self._nx,), dtype=DType.FLOAT64)

    def input_spec(self) -> VariableSpec:
        return VariableSpec(name="u", shape=(self._nu,), dtype=DType.FLOAT64)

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


class _ForceTorqueDyn(DynamicsFunc, ContractBase):
    """Linearized stance CoM + angular momentum dynamics: x' = A x + B u."""

    def __init__(self, a_mat: torch.Tensor, b_mat: torch.Tensor) -> None:
        super().__init__()
        self._a = a_mat
        self._b = b_mat

    def eval_and_linearize(
        self,
        state: CuteTensorLike,
        control: CuteTensorLike,
        out_next_state: CuteTensorLike,
        out_jac_state: CuteTensorLike,
        out_jac_control: CuteTensorLike,
        *,
        stream: CuteStreamLike | None = None,
    ) -> None:
        _ = stream
        x = unwrap_tensor(state)
        u = unwrap_tensor(control)
        bsz = int(x.shape[0])
        _write_back(out_next_state, x @ self._a.T + u @ self._b.T)
        _write_back(out_jac_state, self._a.unsqueeze(0).expand(bsz, -1, -1))
        _write_back(out_jac_control, self._b.unsqueeze(0).expand(bsz, -1, -1))


class _QuadCost(CostFunc, ContractBase):
    """Stage tracking cost with lateral push target engaging friction cone & torque bounds."""

    def __init__(self, q_diag: torch.Tensor, r_diag: torch.Tensor, x_ref: torch.Tensor) -> None:
        super().__init__()
        self._q = q_diag
        self._r = r_diag
        self._xref = x_ref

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
        stream: CuteStreamLike | None = None,
    ) -> None:
        _ = stream
        x = unwrap_tensor(state)
        u = unwrap_tensor(control)
        bsz = int(x.shape[0])
        dx = x - self._xref
        qx = dx * self._q.unsqueeze(0)
        ru = u * self._r.unsqueeze(0)
        _write_back(out_cost, 0.5 * ((dx * qx).sum(dim=1) + (u * ru).sum(dim=1)))
        _write_back(out_grad_state, qx)
        _write_back(out_grad_control, ru)
        _write_back(out_hess_state, torch.diag(self._q).unsqueeze(0).expand(bsz, -1, -1))
        _write_back(out_hess_control, torch.diag(self._r).unsqueeze(0).expand(bsz, -1, -1))


class _TermCost(TerminalCostFunc, ContractBase):
    def __init__(self, q_diag: torch.Tensor, x_ref: torch.Tensor) -> None:
        super().__init__()
        self._q = q_diag
        self._xref = x_ref

    def eval_quad(
        self,
        state: CuteTensorLike,
        out_cost: CuteTensorLike,
        out_grad: CuteTensorLike,
        out_hess: CuteTensorLike,
        *,
        stream: CuteStreamLike | None = None,
    ) -> None:
        _ = stream
        x = unwrap_tensor(state)
        bsz = int(x.shape[0])
        dx = x - self._xref
        qx = dx * self._q.unsqueeze(0)
        _write_back(out_cost, 0.5 * (dx * qx).sum(dim=1))
        _write_back(out_grad, qx)
        _write_back(out_hess, torch.diag(self._q).unsqueeze(0).expand(bsz, -1, -1))


class _FrictionTorqueIneq(ConstraintFunc, ContractBase):
    """Pyramid friction cone (mu=0.6) + normal force + joint torque limits (c(x,u) <= 0)."""

    def __init__(
        self,
        *,
        n_feet: int,
        n_tau: int,
        mu_fric: float = 0.6,
        f_min: float = 5.0,
        f_max: float = 120.0,
        f_z0: float = 30.0,
        tau_max: float = 18.0,
        device: torch.device,
    ) -> None:
        super().__init__()
        nu = 3 * n_feet + n_tau
        rows: list[list[float]] = []
        rhs: list[float] = []
        for k in range(n_feet):
            ix, iy, iz = 3 * k, 3 * k + 1, 3 * k + 2
            for sgn, idx in ((1.0, ix), (-1.0, ix), (1.0, iy), (-1.0, iy)):
                row = [0.0] * nu
                row[idx] = sgn
                row[iz] = -mu_fric
                rows.append(row)
                rhs.append(-mu_fric * f_z0)
            row_lo = [0.0] * nu
            row_lo[iz] = -1.0
            rows.append(row_lo)
            rhs.append(f_min - f_z0)
            row_hi = [0.0] * nu
            row_hi[iz] = 1.0
            rows.append(row_hi)
            rhs.append(f_z0 - f_max)
        for j in range(n_tau):
            it = 3 * n_feet + j
            r_hi = [0.0] * nu
            r_hi[it] = 1.0
            rows.append(r_hi)
            rhs.append(-tau_max)
            r_lo = [0.0] * nu
            r_lo[it] = -1.0
            rows.append(r_lo)
            rhs.append(-tau_max)
        self._c_u = torch.tensor(rows, dtype=torch.float64, device=device)
        self._d = torch.tensor(rhs, dtype=torch.float64, device=device)
        self.ni = len(rows)

    def residual_spec(self) -> VariableSpec:
        return VariableSpec(name="c_fric_tau", shape=(self.ni,), dtype=DType.FLOAT64)

    def eval_and_linearize(
        self,
        state: CuteTensorLike,
        control: CuteTensorLike,
        out_residual: CuteTensorLike,
        out_jac_state: CuteTensorLike,
        out_jac_control: CuteTensorLike,
        *,
        stream: CuteStreamLike | None = None,
    ) -> None:
        _ = stream
        x = unwrap_tensor(state)
        u = unwrap_tensor(control)
        bsz = int(x.shape[0])
        _write_back(out_residual, u @ self._c_u.T + self._d.unsqueeze(0))
        unwrap_tensor(out_jac_state).zero_()
        _write_back(out_jac_control, self._c_u.unsqueeze(0).expand(bsz, -1, -1))


class _StateAnchor(BoundaryFunc, ContractBase):
    def __init__(self, target: torch.Tensor) -> None:
        super().__init__()
        self._target = TensorHandle(target)

    def target(self) -> CuteTensorLike:
        return self._target


def build_friction_cone_formulation(
    *,
    batch_size: int,
    horizon: int,
    nx: int,
    n_feet: int,
    n_tau: int,
    mu_fric: float = 0.6,
    f_min: float = 0.5,
    f_max: float = 12.0,
    f_z0: float = 3.0,
    tau_max: float = 1.8,
) -> tuple[ProblemFormulation, int, int]:
    """Build batched Go2/G1 pyramid friction-cone + torque-limit OCP formulation."""
    dev = torch.device("cuda")
    nu = 3 * n_feet + n_tau
    dt = 0.04
    a_mat = torch.eye(nx, dtype=torch.float64, device=dev)
    half = nx // 2
    for i in range(half):
        a_mat[i, half + i] = dt
    b_mat = torch.zeros((nx, nu), dtype=torch.float64, device=dev)
    for j in range(nu):
        b_mat[half + (j % half), j] = 0.08 * dt
    x_ref = torch.zeros((batch_size, nx), dtype=torch.float64, device=dev)
    x_ref[:, 0] = 0.6
    x_ref[:, 1] = 0.4
    x0 = torch.zeros((batch_size, nx), dtype=torch.float64, device=dev)
    gen = torch.Generator(device=dev).manual_seed(42)
    x0[:, :2] = torch.randn((batch_size, 2), dtype=torch.float64, device=dev, generator=gen) * 0.05

    q_w = torch.full((nx,), 8.0, dtype=torch.float64, device=dev)
    q_w[:2] = 60.0
    r_w = torch.full((nu,), 0.05, dtype=torch.float64, device=dev)
    qt_w = torch.full((nx,), 12.0, dtype=torch.float64, device=dev)
    qt_w[:2] = 80.0

    ineq = _FrictionTorqueIneq(
        n_feet=n_feet,
        n_tau=n_tau,
        mu_fric=mu_fric,
        f_min=f_min,
        f_max=f_max,
        f_z0=f_z0,
        tau_max=tau_max,
        device=dev,
    )
    stub = _NodeStub(nx, nu, ineq.ni)
    dyn = _ForceTorqueDyn(a_mat, b_mat)
    cost = _QuadCost(q_w, r_w, x_ref)
    tcost = _TermCost(qt_w, x_ref)
    anchor = _StateAnchor(x0)

    nodes: list[ProblemNode] = []
    funcs_map: dict[str, ContractBase] = {}
    for t in range(horizon):
        name = f"stage_{t}"
        nodes.append(
            ProblemNode(name=name, state=stub.state_spec(), input=stub.input_spec(), funcs=stub)
        )
        funcs_map[f"{name}.dynamics"] = dyn
        funcs_map[f"{name}.cost"] = cost
        funcs_map[f"{name}.constraints"] = ineq
        if t == 0:
            funcs_map[f"{name}.boundary_init"] = anchor
        if t == horizon - 1:
            funcs_map[f"{name}.terminal_cost"] = tcost
    edges = tuple(ProblemEdge(src=f"stage_{t}", dst=f"stage_{t + 1}") for t in range(horizon - 1))
    form = ProblemFormulation(
        name="friction_cone_ipm",
        nodes=tuple(nodes),
        edges=edges,
        funcs=funcs_map,
        batch_size=batch_size,
    )
    return form, nu, ineq.ni


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("preset_name", ["nullspace_ipm", "implicit_pdipm", "pmm", "piqp"])
def test_go2_friction_cone_torque_limit_all_4_presets_rtx4090(preset_name: str) -> None:
    """All 4 presets converge on Go2 pyramid friction cone + torque limits."""
    from tests.torch_backend import TorchCudaBlockLinalgBackend

    preset_map = {
        "nullspace_ipm": (ConstraintHandlingSpec.nullspace_ipm(), None),
        "implicit_pdipm": (ConstraintHandlingSpec.implicit_pdipm(), None),
        "pmm": (ConstraintHandlingSpec.pmm(), FilterLineSearchGlobalization()),
        "piqp": (
            ConstraintHandlingSpec.piqp(rho_init=1e-6, delta_init=1e-6, implicit=True),
            FilterLineSearchGlobalization(),
        ),
    }
    ch, glob = preset_map[preset_name]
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
    opt = LqOptimizer(
        spec,
        form,
        backend=bk,
        constraint_handling=ch,
        globalization=glob,
        backward_pass=BlockCyclicElimination(bk, precision_mode="fp64"),
    )
    res = opt.solve()
    assert res.is_converged(), f"{preset_name} failed: {res.metrics}"
    assert res.metrics.max_eq_res <= 1e-5
    assert res.metrics.max_ineq_viol <= 1e-5
    assert res.metrics.max_compl <= 1e-4


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_mehrotra_implicit_pdipm_zero_corrector_refactorization() -> None:
    """Assert ``implicit_pdipm`` (Mehrotra) hits 0 corrector refactorizations via iter-61."""
    from tests.torch_backend import TorchCudaBlockLinalgBackend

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
    bp = BlockCyclicElimination(bk, precision_mode="fp64")
    factor_calls = [0]
    reuse_calls = [0]
    orig_fs = bp.factor_and_solve_blocks
    orig_sw = bp.solve_blocks_with_factors

    def _fs(*a: Any, **k: Any) -> Any:
        factor_calls[0] += 1
        return orig_fs(*a, **k)

    def _sw(*a: Any, **k: Any) -> Any:
        reuse_calls[0] += 1
        return orig_sw(*a, **k)

    bp.factor_and_solve_blocks = _fs  # type: ignore[method-assign]
    bp.solve_blocks_with_factors = _sw  # type: ignore[method-assign]
    opt = LqOptimizer(
        spec,
        form,
        backend=bk,
        constraint_handling=ConstraintHandlingSpec.implicit_pdipm(),
        backward_pass=bp,
    )
    res = opt.solve()
    assert res.is_converged()
    assert factor_calls[0] > 0
    assert reuse_calls[0] == factor_calls[0]


def test_nonlinear_soc_friction_cone_casadi_gn_vs_exact() -> None:
    """Nonlinear second-order friction cone fx^2 + fy^2 - (mu * fz)^2 <= 0 via zero-.sx() CasADi."""
    ca: Any = pytest.importorskip("casadi")
    mu_fric = 0.6

    def _solve(hmode: str) -> tuple[Any, Any, Any]:
        g = FactorGraph("soc_friction_cone")
        f = g.sym("f", fx=1, fy=1, fz=1)
        fs: Any = f
        g.minimize(
            0.5 * ((fs.fx - 40.0) ** 2 + (fs.fy - 30.0) ** 2 + (fs.fz - 50.0) ** 2),
            hessian="exact",
            name="track_f",
        )
        c = g.subject_to(
            fs.fx**2 + fs.fy**2 - (mu_fric * fs.fz) ** 2 == 0,
            hessian=hmode,
            name="soc_cone",
        )
        comp = g.compile(config=SolverConfig(tol=1e-9, eq_tol=1e-9, stat_tol=1e-9, max_iters=60))
        sol = comp.solve(x0=[20.0, 15.0, 60.0])
        return sol, c, comp.last_hessian

    sol_gn, c_gn, h_gn = _solve("gauss_newton")
    sol_ex, c_ex, h_ex = _solve("exact")
    assert sol_gn.converged
    assert sol_ex.converged
    assert sol_ex.iterations < sol_gn.iterations
    assert abs(sol_ex.residual(c_ex)[0]) < 1e-8
    assert abs(sol_gn.dual(c_gn)[0] - sol_ex(c_ex)[0]) < 1e-6
    assert float(ca.norm_fro(h_gn - h_ex)) > 1e-2


def test_barrier_update_monotone_formula_and_fail_closed() -> None:
    """Verify IPOPT/Fiacco-McCormick monotone barrier update holds/shrinks & fails closed."""
    from moto_cutedsl.constraint_handling import BarrierUpdate

    with pytest.raises(ValueError, match="strategy"):
        BarrierUpdate(strategy="invalid")

    bu = BarrierUpdate(strategy="monotone", mu_min=1e-8, kappa_mu=0.2, theta_mu=1.5, kappa_eps=10.0)
    mu = torch.tensor([0.5, 0.01], dtype=torch.float64)
    gap = torch.tensor([0.05, 0.001], dtype=torch.float64)

    with pytest.raises(ValueError, match="barrier_kkt_err"):
        bu.next_mu(mu, gap)

    # Batch 0: E_mu = 10.0 > 10 * 0.5 = 5.0 -> hold mu = 0.5
    # Batch 1: E_mu = 0.05 <= 10 * 0.01 = 0.1 -> min(0.2 * 0.01, 0.01^1.5) = 0.001
    err = torch.tensor([10.0, 0.05], dtype=torch.float64)
    nxt = bu.next_mu(mu, gap, barrier_kkt_err=err)
    assert float(nxt[0].item()) == pytest.approx(0.5)
    assert float(nxt[1].item()) == pytest.approx(0.001)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_nullspace_ipm_mehrotra_orthogonal_zero_refactorization() -> None:
    """Assert ``nullspace_ipm(mehrotra=True)`` converges with 0 corrector refactorizations."""
    from tests.torch_backend import TorchCudaBlockLinalgBackend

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
    bp = BlockCyclicElimination(bk, precision_mode="fp64")
    factor_calls = [0]
    reuse_calls = [0]
    orig_fs = bp.factor_and_solve_blocks
    orig_sw = bp.solve_blocks_with_factors

    def _fs(*a: Any, **k: Any) -> Any:
        factor_calls[0] += 1
        return orig_fs(*a, **k)

    def _sw(*a: Any, **k: Any) -> Any:
        reuse_calls[0] += 1
        return orig_sw(*a, **k)

    bp.factor_and_solve_blocks = _fs  # type: ignore[method-assign]
    bp.solve_blocks_with_factors = _sw  # type: ignore[method-assign]
    opt = LqOptimizer(
        spec,
        form,
        backend=bk,
        constraint_handling=ConstraintHandlingSpec.nullspace_ipm(mehrotra=True),
        globalization=FilterLineSearchGlobalization(),
        backward_pass=bp,
    )
    res = opt.solve()
    assert res.is_converged(), f"nullspace_ipm(mehrotra=True) failed: {res.metrics}"
    assert factor_calls[0] > 0
    assert reuse_calls[0] == factor_calls[0]


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    ("label", "ch"),
    [
        ("nullspace_mono", ConstraintHandlingSpec.nullspace_ipm(barrier_strategy="monotone")),
        (
            "implicit_mono_nom",
            ConstraintHandlingSpec.implicit_pdipm(barrier_strategy="monotone", mehrotra=False),
        ),
    ],
)
def test_monotone_barrier_go2_friction_cone_rtx4090(label: str, ch: ConstraintHandlingSpec) -> None:
    """Monotone IPOPT/Fiacco-McCormick barrier converges on Go2 friction cone."""
    from tests.torch_backend import TorchCudaBlockLinalgBackend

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
        max_sqp_iters=80,
        mu_init=0.5,
        eq_tol=1e-5,
        ineq_tol=1e-5,
        stat_tol=1e-4,
    )
    bk = TorchCudaBlockLinalgBackend()
    opt = LqOptimizer(
        spec,
        form,
        backend=bk,
        constraint_handling=ch,
        globalization=FilterLineSearchGlobalization(),
        backward_pass=BlockCyclicElimination(bk, precision_mode="fp64"),
    )
    res = opt.solve()
    assert res.is_converged(), f"{label} failed: {res.metrics}"
    assert res.metrics.max_eq_res <= 1e-5
    assert res.metrics.max_ineq_viol <= 1e-5
    assert res.metrics.max_compl <= 1e-4
