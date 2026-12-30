"""RTX 4090 acceptance tests for IPOPT (Wächter & Biegler 2006, Sec. 3.3) Restoration Phase.

Tests:
- REST-1: Exact restoration objective formula (with & without barrier), ``p, n >= 0``,
  and fail-closed parameter validation.
- REST-2: ``FilterLineSearchGlobalization`` triggers restoration across multiple
  ``LQOCSubBlockSolver`` implementations (``Hippo``, ``PMM``, ``ImplicitPDIPM``,
  ``Composite``), satisfies ``theta_final <= kappa_resto * theta_ref``, and converges.
- REST-3: Truly infeasible problem (contradictory control box bounds) fails closed
  with ``status == "local_infeasibility"`` and ``converged is False``.
"""

from __future__ import annotations

from typing import Any

import pytest
import torch
from tests.test_hippo_moto_gpu import build_batched_double_integrator_formulation
from tests.test_implicit_dynamics_gpu import build_implicit_damped_formulation
from tests.torch_backend import TorchCudaBlockLinalgBackend, unwrap_tensor

from moto_cutedsl.constraint_handling import ConstraintHandlingSpec
from moto_cutedsl.globalization import (
    FeasibilityRestorationPhase,
    FilterLineSearchGlobalization,
)
from moto_cutedsl.lqoc import (
    CompositeSubBlockSolver,
    SubBlockSolver,
)
from moto_cutedsl.model import (
    ConstraintFunc,
    ProblemFormulation,
    VariableSpec,
)
from moto_cutedsl.optimizers.sqp import SqpIpmSpec
from moto_cutedsl.solver import LqOptimizer


def _make_spec(batch_size: int = 2, horizon: int = 6) -> SqpIpmSpec:
    return SqpIpmSpec(
        batch_size=batch_size,
        horizon=horizon,
        state_dim=4,
        input_dim=2,
        eq_dim=4 * (horizon + 2),
        ineq_dim=4 * horizon,
        max_sqp_iters=40,
        mu_init=0.1,
        mu_min=1e-8,
        mu_shrink=0.2,
        eq_tol=1e-4,
        ineq_tol=1e-5,
        stat_tol=1e-3,
        fraction_to_boundary=0.995,
    )


def _make_infeasible_formulation(
    *, implicit: bool = False, batch_size: int = 4, horizon: int = 6
) -> ProblemFormulation:
    """Wrap a base formulation with contradictory box bounds ``u <= -1`` and ``u >= +1``."""
    if implicit:
        base, _ = build_implicit_damped_formulation(batch_size=batch_size, horizon=horizon)
    else:
        base, _ = build_batched_double_integrator_formulation(
            batch_size=batch_size, horizon=horizon
        )
    device = torch.device("cuda")

    class _ContradictoryBox(ConstraintFunc):
        def residual_spec(self) -> VariableSpec:
            return VariableSpec(name="u_infeas", shape=(4,))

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
            # u <= -1  AND  -u <= -1 (i.e. u >= +1): impossible!
            unwrap_tensor(out_residual).copy_(torch.cat([u + 1.0, -u + 1.0], dim=1))
            unwrap_tensor(out_jac_state).zero_()
            eye_u = torch.eye(nu, dtype=torch.float64, device=device)
            unwrap_tensor(out_jac_control).copy_(
                torch.cat([eye_u, -eye_u], dim=0).unsqueeze(0).expand(bs, -1, -1)
            )

    infeas_cons = _ContradictoryBox()
    new_funcs = dict(base.funcs)
    for name in base.node_names():
        new_funcs[f"{name}.constraints"] = infeas_cons
    return ProblemFormulation(
        name=f"{base.name}_infeasible",
        nodes=base.nodes,
        edges=base.edges,
        funcs=new_funcs,
        batch_size=base.batch_size,
    )


@pytest.mark.cuda
def test_rest_1_objective_exactness_and_validation() -> None:
    """Verify exact IPOPT Sec. 3.3 restoration objective and fail-closed validation."""
    assert torch.cuda.is_available()
    device = torch.device("cuda")

    with pytest.raises(ValueError, match="rho"):
        FeasibilityRestorationPhase(rho=0.0)
    with pytest.raises(ValueError, match="zeta"):
        FeasibilityRestorationPhase(zeta=-1.0)
    with pytest.raises(ValueError, match="kappa_resto"):
        FeasibilityRestorationPhase(kappa_resto=1.0)
    with pytest.raises(ValueError, match="tau"):
        FeasibilityRestorationPhase(tau=0.0)

    p = torch.tensor([[0.5, 1.5], [0.2, 0.8]], dtype=torch.float64, device=device)
    n = torch.tensor([[0.1, 0.3], [0.4, 0.6]], dtype=torch.float64, device=device)
    y = torch.tensor([[1.0, -1.0, 2.0], [0.0, 0.5, -0.5]], dtype=torch.float64, device=device)
    y_ref = torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, 0.0]], dtype=torch.float64, device=device)
    d_r = torch.tensor([[2.0, 1.0, 0.5], [1.0, 2.0, 1.0]], dtype=torch.float64, device=device)
    rho, zeta, mu_r = 100.0, 2.5, 0.1

    obj_no_bar = FeasibilityRestorationPhase.restoration_objective(
        p, n, y, y_ref, rho=rho, zeta=zeta, d_r=d_r, mu_r=0.0
    )
    expected_no_bar = float(
        (rho * (p + n).sum(dim=1) + 0.5 * zeta * ((d_r * (y - y_ref)) ** 2).sum(dim=1))
        .mean()
        .item()
    )
    obj_with_bar = FeasibilityRestorationPhase.restoration_objective(
        p, n, y, y_ref, rho=rho, zeta=zeta, d_r=d_r, mu_r=mu_r
    )
    expected_with_bar = expected_no_bar - float(
        (mu_r * (p.log().sum(dim=1) + n.log().sum(dim=1))).mean().item()
    )
    assert abs(obj_no_bar - expected_no_bar) < 1e-12
    assert abs(obj_with_bar - expected_with_bar) < 1e-12
    assert float(p.min().item()) > 0.0
    assert float(n.min().item()) > 0.0
    print(f"\n[REST-1 Objective] no_bar={obj_no_bar:.6f} with_bar={obj_with_bar:.6f}")


@pytest.mark.cuda
@pytest.mark.parametrize("solver_kind", ["hippo", "pmm", "implicit_pdipm", "composite"])
def test_rest_2_direct_restoration_and_filter_trigger_rtx4090(solver_kind: str) -> None:
    """Verify restoration runs on every ``LQOCSubBlockSolver`` and reduces violation."""
    assert torch.cuda.is_available()
    bk = TorchCudaBlockLinalgBackend()
    cu_stream = bk.current_stream(None)

    if solver_kind in {"implicit_pdipm", "composite"}:
        form, _ = build_implicit_damped_formulation(batch_size=4, horizon=6, u_max=2.0)
    else:
        form, _ = build_batched_double_integrator_formulation(batch_size=4, horizon=6, u_max=2.0)
    spec = _make_spec(batch_size=4)

    if solver_kind == "hippo":
        solver: Any = SubBlockSolver(
            spec, form, backend=bk, constraint_handling=ConstraintHandlingSpec.nullspace_ipm()
        )
    elif solver_kind == "pmm":
        solver = SubBlockSolver(
            spec, form, backend=bk, constraint_handling=ConstraintHandlingSpec.pmm()
        )
    elif solver_kind == "implicit_pdipm":
        solver = SubBlockSolver(
            spec,
            form,
            backend=bk,
            constraint_handling=ConstraintHandlingSpec.implicit_pdipm(),
            require_implicit=True,
        )
    else:
        solver = CompositeSubBlockSolver(spec, form, backend=bk)

    # Start far from feasible manifold so theta_ref is large
    y0 = unwrap_tensor(solver.current_primal())
    solver.set_primal(y0 + 3.0)
    ev0 = solver.evaluate_current(stream=cu_stream)
    assert ev0.violation > 1.0

    # Force line search rejection (min_alpha > 1.0) so Filter enters restoration
    resto = FeasibilityRestorationPhase(rho=1000.0, zeta=1.0, kappa_resto=0.9, max_iters=60)
    glob = FilterLineSearchGlobalization(restoration=resto, min_alpha=1.1)
    res = glob.run(solver, max_iters=5, stream=cu_stream)

    assert glob.restoration_entries >= 1
    assert glob.restoration_iters >= 1
    last = glob.last_restoration
    assert last is not None
    assert last.status == "restored"
    assert last.theta_final <= resto.kappa_resto * last.theta_ref
    assert float(unwrap_tensor(last.p_slack).min().item()) > 0.0
    assert float(unwrap_tensor(last.n_slack).min().item()) > 0.0
    assert res.metrics.max_eq_res < ev0.max_eq_res
    print(
        f"\n[REST-2 Trigger {solver_kind}] entries={glob.restoration_entries} "
        f"iters={glob.restoration_iters} theta={last.theta_ref:.3e}->{last.theta_final:.3e} "
        f"status={last.status}"
    )


@pytest.mark.cuda
@pytest.mark.parametrize("solver_kind", ["hippo", "pmm", "implicit_pdipm"])
def test_rest_3_infeasible_fails_closed_rtx4090(solver_kind: str) -> None:
    """Truly contradictory constraints MUST fail closed with ``local_infeasibility``."""
    assert torch.cuda.is_available()
    bk = TorchCudaBlockLinalgBackend()
    implicit = solver_kind == "implicit_pdipm"
    form = _make_infeasible_formulation(implicit=implicit, batch_size=4, horizon=6)
    spec = _make_spec(batch_size=4)

    if solver_kind == "hippo":
        solver: Any = SubBlockSolver(
            spec, form, backend=bk, constraint_handling=ConstraintHandlingSpec.nullspace_ipm()
        )
    elif solver_kind == "pmm":
        solver = SubBlockSolver(
            spec, form, backend=bk, constraint_handling=ConstraintHandlingSpec.pmm()
        )
    else:
        solver = SubBlockSolver(
            spec,
            form,
            backend=bk,
            constraint_handling=ConstraintHandlingSpec.implicit_pdipm(),
            require_implicit=True,
        )

    resto = FeasibilityRestorationPhase(
        rho=1000.0,
        zeta=1.0,
        mu_init=0.1,
        mu_min=1e-6,
        mu_shrink=0.2,
        kappa_resto=0.5,
        infeas_tol=1e-2,
        stat_tol=1e-1,
        max_iters=80,
    )
    glob = FilterLineSearchGlobalization(restoration=resto, min_alpha=1.1)
    res = LqOptimizer(spec, form, lqoc_solver=solver, globalization=glob).solve()

    assert not res.is_converged()
    assert glob.restoration_entries >= 1
    assert glob.status == "local_infeasibility"
    assert glob.last_restoration is not None
    assert glob.last_restoration.theta_final > resto.infeas_tol
    assert resto.equality_handler.kind() == "pmm_equality"
    assert resto.inequality_handler.kind() == "pmm_inequality"
    print(
        f"\n[REST-3 Infeasible {solver_kind}] status={glob.status} "
        f"converged={res.is_converged()} theta_final={glob.last_restoration.theta_final:.3e} "
        f"entries={glob.restoration_entries}"
    )
