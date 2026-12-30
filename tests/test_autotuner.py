"""Unit tests for ``ScheduleDefaults``, ``default_plan``, and ``ScheduleAutotuner``."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from moto_cutedsl.optimizers.fused import (
    HardwareSpec,
    ScheduleAutotuner,
    ScheduleDefaults,
    ScheduleOptimizer,
    TileSchedulePlan,
)


def test_default_plan_out_of_the_box() -> None:
    """``ScheduleDefaults.plan`` returns calibrated plans with zero manual tuning."""
    p_small = ScheduleDefaults.plan(batch_size=4, horizon=64, nx=8, nu=4)
    assert p_small.backward_mode == "bce"
    assert p_small.recurrence_mode == "fused_with_bce"
    assert p_small.use_fused_ldlt is True

    p_large = ScheduleDefaults.plan(batch_size=4, horizon=64, nx=32, nu=16)
    assert p_large.backward_mode == "hybrid"
    assert p_large.recurrence_mode == "fused_with_bce"
    assert p_large.use_fused_ldlt is True

    p_f32 = ScheduleOptimizer.default_plan(batch_size=4, horizon=64, nx=8, nu=4, dtype="float32")
    assert p_f32.use_fused_ldlt is False

    with pytest.raises(ValueError, match="Unsupported dtype"):
        ScheduleOptimizer.default_plan(batch_size=4, horizon=64, nx=8, dtype="int8")


def test_autotuner_selection_cache_and_json_roundtrip(tmp_path: Path) -> None:
    """Autotuner rejects invalid residuals, caches winner, and roundtrips via JSON."""
    hw = HardwareSpec()
    tuner = ScheduleAutotuner()
    calls = 0

    def _measure(plan: TileSchedulePlan) -> tuple[float, float]:
        nonlocal calls
        calls += 1
        # Make BCE fastest numerically, but pretend it exceeds max_residual!
        if plan.backward_mode == "bce":
            return 0.5, 1e-2
        if plan.backward_mode == "hybrid" and plan.num_chunks == 8:
            return 1.1, 1e-12
        return 2.5, 1e-12

    best = tuner.tune(
        hw,
        batch_size=4,
        horizon=64,
        nx=8,
        nu=4,
        measure_fn=_measure,
        max_residual=1e-8,
    )
    assert best.backward_mode == "hybrid"
    assert best.num_chunks == 8
    first_calls = calls
    assert first_calls >= 3

    # Cache hit avoids re-measuring
    best2 = tuner.tune(
        hw,
        batch_size=4,
        horizon=64,
        nx=8,
        nu=4,
        measure_fn=_measure,
        max_residual=1e-8,
    )
    assert best2 == best
    assert calls == first_calls

    # JSON save/load roundtrip via pure dict API (keeps src/moto_cutedsl KA402-clean)
    cache_file = tmp_path / "schedules.json"
    cache_file.write_text(json.dumps(tuner.to_dict(), indent=2), encoding="utf-8")
    tuner2 = ScheduleAutotuner()
    assert tuner2.from_dict(json.loads(cache_file.read_text(encoding="utf-8"))) == 1
    best3 = tuner2.tune(
        hw,
        batch_size=4,
        horizon=64,
        nx=8,
        nu=4,
        measure_fn=lambda _p: (_ for _ in ()).throw(AssertionError("should hit cache")),
        max_residual=1e-8,
    )
    assert best3 == best


def test_autotuner_fails_closed_when_all_candidates_invalid() -> None:
    """Autotuner MUST raise ``ValueError`` (no silent fallback) if all candidates fail."""
    tuner = ScheduleAutotuner()
    with pytest.raises(ValueError, match="failed max_residual"):
        tuner.tune(
            HardwareSpec(),
            batch_size=4,
            horizon=16,
            nx=4,
            nu=2,
            measure_fn=lambda _p: (1.0, 1.0),
            max_residual=1e-8,
        )


@pytest.mark.cuda
def test_lq_optimizer_zero_config_default_and_autotune_rtx4090() -> None:
    """True 1-flag UX: zero manual ``HardwareSpec``/``ScheduleAutotuner`` imports needed."""
    import torch
    from tests.test_hippo_moto_gpu import build_batched_double_integrator_formulation
    from tests.torch_backend import TorchCudaBlockLinalgBackend

    from moto_cutedsl.optimizers.sqp import SqpIpmSpec
    from moto_cutedsl.solver import LqOptimizer

    assert torch.cuda.is_available()
    formulation, _ = build_batched_double_integrator_formulation(
        batch_size=4, horizon=10, dt=0.1, u_max=2.0
    )
    spec = SqpIpmSpec(
        batch_size=4,
        horizon=10,
        state_dim=4,
        input_dim=2,
        eq_dim=44,
        ineq_dim=40,
        max_sqp_iters=40,
        mu_init=1.0,
        mu_min=1e-8,
        mu_shrink=0.5,
        barrier_factor=0.2,
        eq_tol=1e-4,
        ineq_tol=1e-5,
        stat_tol=1e-3,
    )

    # 1. Default (autotune=False): auto-selects calibrated default plan transparently
    opt_def = LqOptimizer(spec, formulation, backend=TorchCudaBlockLinalgBackend())
    assert opt_def.selected_plan is not None
    res_def = opt_def.solve()
    assert res_def.is_converged()

    # 2. 1-flag autotune=True: auto-tunes & caches internally with zero manual imports
    opt_auto = LqOptimizer(spec, formulation, backend=TorchCudaBlockLinalgBackend(), autotune=True)
    res_auto = opt_auto.solve()
    assert res_auto.is_converged()
    assert opt_auto.selected_plan is not None


def test_autotuner_submodule_scopes_and_cache_isolation() -> None:
    """Scoped tuning restricts candidate axes, isolates cache keys, and fails closed."""
    hw = HardwareSpec()
    tuner = ScheduleAutotuner()

    # Invalid / empty scopes fail closed
    with pytest.raises(ValueError, match="Unknown autotune scope"):
        ScheduleAutotuner.candidates(hw, batch_size=4, horizon=64, nx=8, scope="bogus")
    with pytest.raises(ValueError, match="must not be empty"):
        ScheduleAutotuner.candidates(hw, batch_size=4, horizon=64, nx=8, scope=())

    # scope="backward": varies only (backward_mode, num_chunks)
    bw_cands = ScheduleAutotuner.candidates(hw, batch_size=4, horizon=64, nx=8, scope="backward")
    assert len({(c.backward_mode, c.num_chunks) for c in bw_cands}) >= 3
    assert {c.symbolic_parallel_mode for c in bw_cands} == {"auto"}

    # scope="recurrence": fixes backward, varies only recurrence_mode
    rec_cands = ScheduleAutotuner.candidates(hw, batch_size=4, horizon=64, nx=8, scope="recurrence")
    assert len({(c.backward_mode, c.num_chunks) for c in rec_cands}) == 1
    assert {c.recurrence_mode for c in rec_cands} == {
        "sequential",
        "parallel_scan",
        "fused_with_bce",
    }

    # scope="symbolic": fixes backward/recurrence, varies only symbolic_parallel_mode
    sym_cands = ScheduleAutotuner.candidates(
        hw,
        batch_size=4,
        horizon=1,
        nx=12,
        scope="symbolic",
        num_levels=9,
        max_level_width=66,
        peak_live_slots=90,
        total_insts=196,
    )
    assert len({(c.backward_mode, c.num_chunks) for c in sym_cands}) == 1
    assert {c.symbolic_parallel_mode for c in sym_cands} == {"batch", "stage", "level"}

    # SMEM overflow excludes "level"
    sym_big = ScheduleAutotuner.candidates(
        hw,
        batch_size=4,
        horizon=1,
        nx=12,
        scope="symbolic",
        num_levels=9,
        max_level_width=66,
        peak_live_slots=5000,
    )
    assert {c.symbolic_parallel_mode for c in sym_big} == {"batch", "stage"}

    # Multi-scope tuple ("backward", "symbolic")
    combo_cands = ScheduleAutotuner.candidates(
        hw,
        batch_size=4,
        horizon=16,
        nx=8,
        scope=("symbolic", "backward"),
        num_levels=9,
        max_level_width=66,
        peak_live_slots=90,
    )
    assert len({(c.backward_mode, c.num_chunks) for c in combo_cands}) >= 3
    assert {c.symbolic_parallel_mode for c in combo_cands} == {"batch", "stage", "level"}

    # Independent cache keys: tuning symbolic does not collide with or overwrite backward
    k_bw = ScheduleAutotuner.cache_key(hw, batch_size=4, horizon=64, nx=8, scope="backward")
    k_sym = ScheduleAutotuner.cache_key(hw, batch_size=4, horizon=64, nx=8, scope="symbolic")
    k_all = ScheduleAutotuner.cache_key(hw, batch_size=4, horizon=64, nx=8, scope="all")
    assert len({k_bw, k_sym, k_all}) == 3

    bw_best = tuner.tune(
        hw,
        batch_size=4,
        horizon=64,
        nx=8,
        scope="backward",
        measure_fn=lambda p: (0.4 if p.backward_mode == "bce" else 1.2, 1e-12),
    )
    sym_best = tuner.tune(
        hw,
        batch_size=4,
        horizon=64,
        nx=8,
        scope="symbolic",
        num_levels=9,
        max_level_width=66,
        peak_live_slots=90,
        measure_fn=lambda p: (0.1 if p.symbolic_parallel_mode == "stage" else 0.9, 1e-12),
    )
    assert bw_best.backward_mode == "bce"
    assert sym_best.symbolic_parallel_mode == "stage"
    assert len(tuner.to_dict()) == 2

    # Retuning only "symbolic" preserves cached "backward" entry untouched
    sym_retuned = tuner.tune(
        hw,
        batch_size=4,
        horizon=64,
        nx=8,
        scope="symbolic",
        num_levels=9,
        max_level_width=66,
        peak_live_slots=90,
        force_retune=True,
        measure_fn=lambda p: (0.05 if p.symbolic_parallel_mode == "level" else 0.9, 1e-12),
    )
    assert sym_retuned.symbolic_parallel_mode == "level"
    bw_cached = tuner.tune(
        hw,
        batch_size=4,
        horizon=64,
        nx=8,
        scope="backward",
        measure_fn=lambda _p: (_ for _ in ()).throw(AssertionError("backward cache must stay")),
    )
    assert bw_cached == bw_best
