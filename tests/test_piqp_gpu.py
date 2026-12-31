"""Live RTX 4090 GPU acceptance test for the orthogonal PIQP preset & ``PiqpParamUpdate``.

Verifies Schwan et al. (2023) style coupled proximal + interior-point handling with
**zero new solver subclasses** (reusing ``SubBlockSolver`` + ``LqOptimizer``).
"""

from __future__ import annotations

import pytest
import torch
from tests.test_hippo_moto_gpu import (
    build_batched_double_integrator_formulation,
    independent_reference_ipm,
)
from tests.torch_backend import TorchCudaBlockLinalgBackend

from moto_cutedsl.constraint_handling import (
    ConstraintHandlingSpec,
    ParamUpdate,
    PiqpParamUpdate,
    PmmEquality,
)
from moto_cutedsl.optimizers.sqp import SqpIpmSpec
from moto_cutedsl.solver import LqOptimizer


def test_piqp_param_update_coupled_schedule() -> None:
    """Verify ``PiqpParamUpdate`` couples ``(rho, delta, mu)`` with floor clamping."""
    upd = PiqpParamUpdate(
        rho_init=1e-2,
        rho_min=1e-6,
        delta_init=1e-2,
        delta_min=1e-6,
        mu_init=0.5,
        mu_min=1e-5,
        shrink_factor=0.2,
        tol_scale=10.0,
    )
    assert isinstance(upd, ParamUpdate)
    assert not hasattr(upd, "barrier_update")

    # Large violation: keep (rho, delta) steady while contracting mu.
    rho1, delta1, mu1 = upd.step(violation=1.0, comp_gap=0.4)
    assert rho1 == pytest.approx(1e-2)
    assert delta1 == pytest.approx(1e-2)
    assert mu1 < 0.5
    assert mu1 >= 1e-5

    # Small violation (<= tol_scale * max(rho, delta)): shrink rho, delta, and mu together.
    rho2, delta2, mu2 = upd.step(violation=1e-3, comp_gap=0.05)
    assert rho2 == pytest.approx(1e-2 * 0.2)
    assert delta2 == pytest.approx(1e-2 * 0.2)
    assert mu2 < mu1

    # Sigma coupling modulates rho/delta contraction scale directly.
    rho_s, delta_s, _ = upd.step(violation=1e-4, comp_gap=0.01, sigma=0.4)
    assert rho_s > rho2 * 0.2
    assert delta_s > delta2 * 0.2
    assert rho_s < rho2
    assert delta_s < delta2

    # Repeated small steps clamp cleanly at strict positive floors.
    r_f, d_f, m_f = rho2, delta2, mu2
    for _ in range(25):
        r_f, d_f, m_f = upd.step(violation=0.0, comp_gap=0.0)
    assert r_f == pytest.approx(1e-6)
    assert d_f == pytest.approx(1e-6)
    assert m_f == pytest.approx(1e-5)

    print(
        f"\n[PIQP ParamUpdate] step1=({rho1:.1e},{delta1:.1e},{mu1:.2e}) "
        f"step2=({rho2:.1e},{delta2:.1e},{mu2:.2e}) "
        f"floors=({r_f:.1e},{d_f:.1e},{m_f:.1e})"
    )


@pytest.mark.cuda
def test_piqp_preset_converges_rtx4090() -> None:
    """Verify ``LqOptimizer`` + ``ConstraintHandlingSpec.piqp()`` converges on RTX 4090."""
    assert torch.cuda.is_available(), "CUDA GPU is required for live RTX 4090 test"

    batch_size = 4
    horizon = 10
    formulation, ref_spec = build_batched_double_integrator_formulation(
        batch_size=batch_size,
        horizon=horizon,
        dt=0.1,
        u_max=2.0,
    )
    pu = PiqpParamUpdate(rho_init=1e-4, rho_min=1e-8, delta_init=1e-4, delta_min=1e-8, mu_init=1.0)
    ch = ConstraintHandlingSpec.piqp(param_update=pu)
    assert isinstance(ch.equality, PmmEquality)
    from moto_cutedsl import PiqpInequality

    assert isinstance(ch.inequality, PiqpInequality)
    assert not hasattr(ch.inequality, "barrier_update")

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
        mu_shrink=0.2,
        eq_tol=1e-5,
        ineq_tol=1e-5,
        stat_tol=1e-4,
        fraction_to_boundary=0.995,
    )
    backend = TorchCudaBlockLinalgBackend()
    opt = LqOptimizer(
        spec,
        formulation,
        constraint_handling=ch,
        backend=backend,
    )
    res = opt.solve()
    m = res.metrics
    y_ref = independent_reference_ipm(ref_spec)
    unwrap_fn = getattr(res.primal, "unwrap", None)
    primal_raw = unwrap_fn() if callable(unwrap_fn) else res.primal
    assert isinstance(primal_raw, torch.Tensor)
    diff_ref = float((primal_raw.to(torch.float64) - y_ref).abs().max().item())

    print(
        f"\n[PIQP RTX 4090] iters={m.iterations} converged={m.converged} "
        f"eq={m.max_eq_res:.2e} ineq={m.max_ineq_viol:.2e} "
        f"compl={m.max_compl:.2e} stat={m.max_stat_res:.2e} diff_ref={diff_ref:.2e} "
        f"rho={pu.rho:.2e} delta={pu.delta:.2e}"
    )

    assert m.converged
    assert pu.rho < 1e-4
    assert pu.delta < 1e-4
    assert isinstance(ch.equality, PmmEquality)
    assert ch.equality.delta == pytest.approx(pu.delta)
    assert m.max_eq_res < 1e-4
    assert m.max_ineq_viol <= 1e-5
    assert m.max_compl < 1e-4
    assert m.max_stat_res < 1e-3
    assert m.min_slack > 0.0
    assert m.min_dual_ineq > 0.0
    assert diff_ref < 5e-3
