# `moto_cutedsl` User Guide

`moto_cutedsl` is an agentic-optimized batched trajectory optimization collection built on **`kCuteDSL`** with a 100% sealed `src/moto_cutedsl` package (`enforced_modules = ["src/moto_cutedsl"]`).

## 1. Installation

```bash
uv sync
```

`kCuteDSL` is pulled directly from `https://github.com/HaizhouZ/kcutedsl.git` as configured in `pyproject.toml`.

## 2. Core Workflow

1. **Formulate your problem** using `ProblemFormulation` (directed graph — cycles allowed — plus a single `funcs: Mapping[str, ContractBase]` container of small contracts: `DynamicsFunc`, `ImplicitDynamicsFunc`, `CostFunc`, `ConstraintFunc`, `BoundaryFunc`, `TerminalCostFunc`).
   - For heterogeneous coupled sub-problems, wrap multiple distinct `ProblemFormulation` instances inside `OCPGraph` connected by `OCPGraphEdge`.
2. **Choose orthogonal constraint handling** (`ConstraintHandlingSpec`):
   - `ConstraintHandlingSpec.nullspace_ipm()` — `NullSpaceProjection` (Range-Space + Null-Space reduction) + `ExplicitIpm`
   - `ConstraintHandlingSpec.implicit_pdipm()` — `NullSpaceProjection` + `ImplicitIpm` (Mehrotra predictor-corrector)
   - `ConstraintHandlingSpec.pmm()` — `PmmEquality` + `PmmInequality` (with Aligator tolerance-gated `PmmParamUpdate`)
   - `ConstraintHandlingSpec.piqp()` — `PmmEquality` + proximal IPM (with coupled `PiqpParamUpdate`)
3. **Choose backward pass & globalization**:
   - Backward pass (`moto_cutedsl.backward_pass`): `RiccatiBackwardPass` (serial `T` levels), `BlockCyclicElimination` (`O(log T)` batched parallel levels via `SparseBlockScheduler`, plus vectorized `reduce_batched`), or 3-stage `HybridRiccatiBceBackwardPass(backend, num_chunks=P)` (parallel intra-chunk Riccati → `BCE` interface solve → parallel intra-chunk recovery).
   - Globalization (`moto_cutedsl.globalization`): `MeritBacktrackGlobalization`, `FilterLineSearchGlobalization` (with PMM-backed IPOPT Sec. 3.3 `FeasibilityRestorationPhase`), or `TrustRegionGlobalization`.
4. **Solve & inspect results**:
   ```python
   from moto_cutedsl.constraint_handling import ConstraintHandlingSpec
   from moto_cutedsl.optimizers.sqp import SqpIpmSpec
   from moto_cutedsl.solver import LqOptimizer

   opt = LqOptimizer(
       spec,
       formulation,
       backend=backend,
       constraint_handling=ConstraintHandlingSpec.piqp(),
   )
   result = opt.solve()  # OptimizationResult from moto_cutedsl.optimizers.results
   assert result.is_converged()
   ```
   Access solutions strictly through `moto_cutedsl.optimizers.results` (`result.node(name)`, `result.batch_item(b)`, `result.metrics`).

## 3. Fused / Persistent CuTe DSL Kernels & CUDA Graph

The sealed `moto_cutedsl.optimizers.fused` package provides:

- **`ScheduleOptimizer.plan(HardwareSpec(), batch_size=..., horizon=..., nx=...)`** — joint end-to-end cost-model search over panel width `bm ∈ {16, 32, 64}`, `fuse_fwd_into_lu`, `lookahead`, `mma_precision ∈ {"fp32", "tf32"}`, and latency-modeled `use_multi_cta` (reporting `est_total_ms`, `est_hbm_bytes`, `est_sync_count`; no hardcoded `if nx >= ...:` thresholds).
- **`ScheduleOptimizer.plan_chunks(HardwareSpec(), batch_size=..., horizon=..., nx=...)`** — selects the optimal `P*` chunk count for `HybridRiccatiBceBackwardPass`.
- **`ScheduleOptimizer.plan_block_op(BlockStructure.*)`** — lowers `ZERO` / `IDENTITY` / `DIAGONAL` / `GENERAL` blocks via `StructuredBlockOps`.
- **Unified fused kernels** (`NodeParallelFusedKernel`, `PersistentBcrFactorSolveKernel`, `PanelLuTrsmKernel`, `PanelDiagLuKernel`, `MultiCtaPanelTrsmKernel`, `MultiCtaTrailingGemmKernel`, `TriSolveKernel`, `TailStateMachineFusedKernel`) chained inside `kCuteDSL.aot.CudaGraphRunner` with zero host sync in the replay loop.
- **`FusedSolveAdapter`** — implements `BlockLinalgBackend` so `LqOptimizer` can route solves directly through the compiled fused kernels while keeping `src/moto_cutedsl` free of `torch` imports.

## 4. Verification Commands

```bash
# Full sealed-module gate (ruff + basedpyright --strict + AST/ownership + CrossHair + pytest + audit + tach):
uv run --no-sync kcutedsl check --strict-ci

# CPU-only tests (mirrors GPU-less GitHub Actions CI):
uv run --no-sync pytest -m "not cuda" -q

# Live RTX 4090 GPU acceptance tests:
uv run --no-sync pytest -m cuda -q
```

See [API.md](API.md), [ARCHITECTURE.md](ARCHITECTURE.md), and [SCHEDULING_DESIGN.md](SCHEDULING_DESIGN.md) for full details.
