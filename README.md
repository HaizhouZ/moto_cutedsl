# `moto_cutedsl`

[![License: MITNC-1.1](https://img.shields.io/badge/License-MITNC--1.1-blue.svg)](LICENSE)

Agentic-optimized trajectory optimizer collection based on **`kCuteDSL`** with a 100% sealed `src/moto_cutedsl` package (`enforced_modules = ["src/moto_cutedsl"]`), directed-graph `ProblemFormulation` / heterogeneous `OCPGraph` (cycles and nesting allowed), orthogonal `ConstraintHandlingSpec` presets (`.nullspace_ipm()`, `.pmm()`, `.implicit_pdipm()`, `.piqp()`), unified `ParamUpdate` (`BarrierUpdate`, `ProximalParamUpdate`, `PmmParamUpdate`, `PiqpParamUpdate`), fused FP64 `SymmetricLdltKernel` (`n <= 64`), shared `O(log T)` `ParallelAffineScan`, polymorphic `BCE`/`Hybrid` residual fusion (`1.569 ms` end-to-end `T=256` on RTX 4090 `CudaGraphRunner`, `syncs == 0`), `CompiledStageFunc` hot-path guard, out-of-the-box `ScheduleDefaults` + `ScheduleAutotuner`, PMM-backed IPOPT Sec. 3.3 `FeasibilityRestorationPhase`, single generic `SubBlockSolver`, and single unified `LqOptimizer`.

## Quick Start (Zero Config)

```python
from moto_cutedsl.solver import LqOptimizer

opt = LqOptimizer(spec, formulation, backend=backend, autotune=True)
result = opt.solve()  # auto-selects & caches optimal BCE/Hybrid/LDLT plan
```

## Documentation

- User Guide: [docs/USER_GUIDE.md](docs/USER_GUIDE.md)
- Auto-generated API Reference: [docs/API.md](docs/API.md)
- Architecture & Mermaid Workflow: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- Unified Scheduling & Persistence Design: [docs/SCHEDULING_DESIGN.md](docs/SCHEDULING_DESIGN.md)
- Governance & Domain Rules: [AGENTS.md](AGENTS.md)

## Quick Verification

```bash
uv run --no-sync kcutedsl check --strict-ci
```

## License

Licensed under [MITNC-1.1](LICENSE).
