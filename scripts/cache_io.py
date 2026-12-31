"""Host-side 1-line JSON file persistence helper for ``CacheBundle``.

Lives outside sealed ``src/moto_cutedsl/`` to respect ``KA402`` (zero ``json``/``pathlib``
imports inside sealed GPU modules).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from moto_cutedsl.optimizers.fused import CacheBundle, ScheduleAutotuner


def save_cache_bundle(
    path: str | Path,
    *,
    autotuner: ScheduleAutotuner | None = None,
    include_plan_graph: bool = True,
    cusadi2_plans: dict[str, dict[str, Any]] | None = None,
) -> Path:
    """Export all 3 cache layers to ``path`` as formatted JSON."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = CacheBundle.export_all(
        autotuner=autotuner,
        include_plan_graph=include_plan_graph,
        cusadi2_plans=cusadi2_plans,
    )
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out_path


def load_cache_bundle(
    path: str | Path,
    *,
    autotuner: ScheduleAutotuner | None = None,
    include_plan_graph: bool = True,
) -> dict[str, int]:
    """Load a ``CacheBundle`` JSON file from ``path``; returns per-layer loaded counts."""
    in_path = Path(path)
    if not in_path.exists():
        return {"autotuner": 0, "plan_graph": 0, "cusadi2_plans": 0}
    raw: Any = json.loads(in_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return {"autotuner": 0, "plan_graph": 0, "cusadi2_plans": 0}
    return CacheBundle.import_all(
        raw,
        autotuner=autotuner,
        include_plan_graph=include_plan_graph,
    )
