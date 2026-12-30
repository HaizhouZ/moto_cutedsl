# `moto_cutedsl`

[![License: MITNC-1.1](https://img.shields.io/badge/License-MITNC--1.1-blue.svg)](LICENSE)

Agentic-optimized trajectory optimizer collection based on **`kCuteDSL`** with a 100% sealed `src/moto_cutedsl` package (`enforced_modules = ["src/moto_cutedsl"]`), directed-graph `ProblemFormulation` / heterogeneous `OCPGraph` (cycles and nesting allowed), orthogonal `ConstraintHandlingSpec` presets (`.nullspace_ipm()`, `.pmm()`, `.implicit_pdipm()`, `.piqp()`), unified `ParamUpdate` (`BarrierUpdate`, `ProximalParamUpdate`, `PmmParamUpdate`, `PiqpParamUpdate`), node/edge `SparseLinearAlgebraBackend` with automatic `SparseBlockScheduler` DAG scheduling & `IterativeRefinement`, backward passes (`RiccatiBackwardPass`, vectorized `BlockCyclicElimination`, and 3-stage `HybridRiccatiBceBackwardPass`), PMM-backed IPOPT Sec. 3.3 `FeasibilityRestorationPhase`, unified fused/persistent CuTe DSL kernels (joint cost-model `ScheduleOptimizer` + `CudaGraphRunner`, beating `cuSOLVER f64` & `f32` across `nx = 4..1000`), single generic `SubBlockSolver`, and single unified `LqOptimizer`.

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
