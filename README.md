# `cuteOpt`

Batched trajectory optimization framework built on **`kCuteDSL`** with a 100% sealed `src/cuteOpt` package (`enforced_modules = ["src/cuteOpt"]`), directed-graph `ProblemFormulation` / heterogeneous `OCPGraph` (cycles and nesting allowed), orthogonal `ConstraintHandlingSpec` presets (`.nullspace_ipm()`, `.pmm()`, `.implicit_pdipm()`, `.piqp()`), unified `ParamUpdate` (`BarrierUpdate`, `ProximalParamUpdate`, `PmmParamUpdate`, `PiqpParamUpdate`), node/edge `SparseLinearAlgebraBackend` with automatic `SparseBlockScheduler` DAG scheduling & `IterativeRefinement`, PMM-backed IPOPT Sec. 3.3 `FeasibilityRestorationPhase`, single generic `SubBlockSolver`, and single unified `LqOptimizer`.

- Architecture & Mermaid flowcharts: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- Governance & domain rules: [AGENTS.md](AGENTS.md)

## Quick Verification

```bash
uv run --no-sync kcutedsl check --strict-ci
```
