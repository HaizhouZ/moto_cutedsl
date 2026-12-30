"""Live RTX 4090 GPU acceptance suite for ``LQOCSolver -> Globalization -> Optimizer``."""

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

from moto_cutedsl.constraint_handling import ConstraintHandlingSpec
from moto_cutedsl.globalization import (
    FilterLineSearchGlobalization,
    MeritBacktrackGlobalization,
    TrustRegionGlobalization,
)
from moto_cutedsl.lqoc import (
    CompositeSubBlockSolver,
    LqocBaseState,
    SubBlockSolver,
    migrate_subblock_state,
)
from moto_cutedsl.optimizers.results import OptimizationResult
from moto_cutedsl.optimizers.sqp import SqpIpmSpec
from moto_cutedsl.solver import LqOptimizer


def _check_and_print(
    label: str,
    result: OptimizationResult,
    ref_y: torch.Tensor,
    *,
    horizon: int,
    u_max: float,
) -> None:
    primal_t = unwrap_tensor(result.primal)
    diff_y = float((primal_t.to(torch.float64) - ref_y).abs().max().item())
    n_states = (horizon + 1) * 4
    controls = primal_t[:, n_states:]
    active_bounds = int((controls.abs() >= u_max - 1e-3).sum().item())
    m = result.metrics

    print(
        f"\n[RTX 4090 {label}] iters={m.iterations} gpu_launches={m.gpu_kernel_launches} "
        f"converged={m.converged} max_eq_res={m.max_eq_res:.3e} "
        f"max_ineq_viol={m.max_ineq_viol:.3e} active_bounds={active_bounds} "
        f"min_s={m.min_slack:.3e} min_z={m.min_dual_ineq:.3e} "
        f"max_compl={m.max_compl:.3e} max_stat_res={m.max_stat_res:.3e} "
        f"max_diff_vs_ref={diff_y:.3e}"
    )

    assert m.gpu_kernel_launches == m.iterations
    assert m.gpu_kernel_launches >= 1
    assert result.is_converged() is True
    assert m.max_eq_res < 1e-4
    assert m.max_ineq_viol <= 1e-5
    assert active_bounds >= 1
    assert m.min_slack > 0.0
    assert m.min_dual_ineq > 0.0
    assert m.max_compl < 1e-4
    assert m.max_stat_res < 1e-3
    assert diff_y < 1e-3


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
def test_hippo_optimizer_standalone_rtx4090() -> None:
    assert torch.cuda.is_available()
    formulation, ref_spec = build_batched_double_integrator_formulation(
        batch_size=4, horizon=10, dt=0.1, u_max=2.0
    )
    opt = LqOptimizer(_make_spec(), formulation, backend=TorchCudaBlockLinalgBackend())
    res = opt.solve()
    _check_and_print(
        "LqOptimizer (hippo preset)",
        res,
        independent_reference_ipm(ref_spec),
        horizon=10,
        u_max=2.0,
    )


@pytest.mark.cuda
@pytest.mark.parametrize(
    ("lqoc_name", "glob_name"),
    [
        ("hippo", "merit"),
        ("hippo", "filter"),
        ("hippo", "trust"),
        ("pmm", "merit"),
        ("pmm", "filter"),
    ],
)
def test_explicit_lqoc_globalizations_rtx4090(lqoc_name: str, glob_name: str) -> None:
    assert torch.cuda.is_available()
    formulation, ref_spec = build_batched_double_integrator_formulation(
        batch_size=4, horizon=10, dt=0.1, u_max=2.0
    )
    spec = _make_spec()
    bk = TorchCudaBlockLinalgBackend()
    lqoc = SubBlockSolver(
        spec,
        formulation,
        backend=bk,
        constraint_handling=(
            ConstraintHandlingSpec.nullspace_ipm()
            if lqoc_name == "hippo"
            else ConstraintHandlingSpec.pmm()
        ),
    )
    glob = (
        MeritBacktrackGlobalization()
        if glob_name == "merit"
        else FilterLineSearchGlobalization()
        if glob_name == "filter"
        else TrustRegionGlobalization()
    )
    opt = LqOptimizer(spec, formulation, lqoc_solver=lqoc, globalization=glob)
    res = opt.solve()
    _check_and_print(
        f"{lqoc_name}+{glob_name} (explicit)",
        res,
        independent_reference_ipm(ref_spec),
        horizon=10,
        u_max=2.0,
    )


@pytest.mark.cuda
@pytest.mark.parametrize("glob_name", ["merit", "filter", "trust"])
def test_implicit_pdipm_globalizations_rtx4090(glob_name: str) -> None:
    assert torch.cuda.is_available()
    formulation, ref_spec = build_implicit_damped_formulation(
        batch_size=4, horizon=10, dt=0.1, stiffness=4.0, damping=2.0, u_max=1.6
    )
    spec = _make_spec()
    lqoc = SubBlockSolver(
        spec,
        formulation,
        backend=TorchCudaBlockLinalgBackend(),
        constraint_handling=ConstraintHandlingSpec.implicit_pdipm(),
        require_implicit=True,
    )
    glob = (
        MeritBacktrackGlobalization()
        if glob_name == "merit"
        else FilterLineSearchGlobalization()
        if glob_name == "filter"
        else TrustRegionGlobalization()
    )
    opt = LqOptimizer(spec, formulation, lqoc_solver=lqoc, globalization=glob)
    res = opt.solve()
    _check_and_print(
        f"implicit_pdipm+{glob_name} (implicit BE)",
        res,
        independent_reference_implicit_ipm(ref_spec),
        horizon=10,
        u_max=1.6,
    )


@pytest.mark.cuda
def test_mixed_subblock_collaboration_and_migration_rtx4090() -> None:
    assert torch.cuda.is_available()
    formulation, ref_spec = build_implicit_damped_formulation(
        batch_size=4, horizon=10, dt=0.1, stiffness=4.0, damping=2.0, u_max=1.6
    )
    # Assign distinct sub-block solver kinds inside the same ProblemFormulation:
    # implicit dynamics -> implicit_pdipm, control box bounds -> pmm.
    spec = _make_spec()
    composite = CompositeSubBlockSolver(spec, formulation, backend=TorchCudaBlockLinalgBackend())
    assigned = composite.assigned_kinds()
    assert assigned["stage_0.dynamics"] == "implicit_pdipm"
    assert assigned["stage_0.constraints"] in {"hippo", "pmm"}

    opt = LqOptimizer(
        spec,
        formulation,
        lqoc_solver=composite,
        globalization=FilterLineSearchGlobalization(),
    )
    res = opt.solve()
    _check_and_print(
        "CompositeSubBlock (mixed implicit_pdipm+filter)",
        res,
        independent_reference_implicit_ipm(ref_spec),
        horizon=10,
        u_max=1.6,
    )

    # Verify meaningful numerical state migration across PMM <-> Hippo <-> ImplicitPDIPM.
    primal_t = unwrap_tensor(res.primal).to(torch.float64)
    duals_eq_t = unwrap_tensor(res.duals_eq).to(torch.float64)
    slacks_t = unwrap_tensor(res.slacks).to(torch.float64)
    duals_iq_t = unwrap_tensor(res.duals_ineq).to(torch.float64)
    mu_t = unwrap_tensor(res.barrier_mu).to(torch.float64)

    pmm_state = LqocBaseState(
        primal=primal_t,
        duals_eq=duals_eq_t,
        slacks=torch.zeros_like(slacks_t),
        duals_ineq=duals_iq_t,
        barrier_mu=mu_t,
        ineq_residual=-slacks_t.clamp_min(1e-3),
    )
    ipm_state = migrate_subblock_state("pmm", "hippo", pmm_state)
    assert torch.allclose(ipm_state.primal, pmm_state.primal)
    assert torch.allclose(ipm_state.duals_eq, pmm_state.duals_eq)
    assert float(ipm_state.slacks.min().item()) > 0.0
    assert float(ipm_state.duals_ineq.min().item()) > 0.0
    assert float(ipm_state.barrier_mu.min().item()) > 0.0

    imp_state = migrate_subblock_state("hippo", "implicit_pdipm", ipm_state)
    assert torch.allclose(imp_state.primal, pmm_state.primal)
    assert float(imp_state.barrier_mu.min().item()) > 0.0

    back_pmm = migrate_subblock_state("implicit_pdipm", "pmm", imp_state)
    assert torch.allclose(back_pmm.primal, pmm_state.primal)
    assert torch.allclose(back_pmm.duals_eq, pmm_state.duals_eq)
    assert back_pmm.penalty_beta >= 1.0
    assert back_pmm.proximal_rho > 0.0
    assert back_pmm.proximal_delta > 0.0
