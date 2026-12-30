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
