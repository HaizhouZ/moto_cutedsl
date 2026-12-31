# `moto_cutedsl` Architecture

`moto_cutedsl` is a fully sealed (`enforced_modules = ["src/moto_cutedsl"]`), strong-typed, Design-by-Contract batched trajectory optimization framework built on **`kCuteDSL`**.

## 1. End-to-End Execution Workflow

Every operation inside the graph except the forward pass and backward pass is a parallel operation over **`NodeBlock` / `EdgeBlock`** and `batch_size`. `SparseBlockScheduler` automatically batches independent same-level blocks into a single parallel GPU `solve` and steps dependent stages serially.

```mermaid
flowchart TD
    ENTRY(["[HOST once] LqOptimizer.solve() / capture_and_run_graph()"])
    IN["[HOST once] OCPGraph / ProblemFormulation<br/>upload static NodeBlock / EdgeBlock constants & compile kernels"]
    ENTRY --> IN

    subgraph HotPath["Hot-Path Loop [GPU / CUDA Graph — ZERO .item() / ZERO host sync]"]
        ASM["[GPU / CUDA Graph] build_blocks(): dynamics, cost,<br/>constraints, Jacobians (J_src, J_u, J_dst), Hessians, anchors"]
        EQ["[GPU / CUDA Graph] Equality: NullSpaceProjection (Range+Null-Space reduced)<br/>| PmmEquality"]
        INEQ["[GPU / CUDA Graph] Inequality: ExplicitIpm | ImplicitIpm | PmmInequality<br/>(shared BarrierUpdate & FractionToBoundary)"]
        SCHED{"[HOST once] ExecutionPlan<br/>(auto parallel / serial DAG)"}
        RIC["[GPU / CUDA Graph] RiccatiBackwardPass<br/>Serial T levels: local (nu,nu) & (nx,nx) solves"]
        BCE["[GPU / CUDA Graph] BlockCyclicElimination<br/>O(log T) levels: vectorized (B*T) + reduce_batched"]
        HYB["[GPU / CUDA Graph] HybridRiccatiBceBackwardPass<br/>3-stage (B*P) batched: Riccati → BCE interface → Recovery"]
        ROLL["[GPU / CUDA Graph] ForwardRollout / Recovery<br/>(Simultaneous | Plain | NullSpace Projection | Nonlinear OL/CL)"]
        GPU["[GPU CuTe DSL] SqpIpmKernel (RTX 4090)<br/>masked in-place update: y, lam, s > 0, z > 0, mu"]
        STATE["[GPU / CUDA Graph] Branchless Outer State Machine<br/>status_flag (0=run, 1=conv, 2=resto, 3=infeas)<br/>filter / restoration / convergence via torch.where"]
        ASM --> EQ
        ASM --> INEQ
        EQ --> SCHED
        INEQ --> SCHED
        SCHED -->|"Riccati"| RIC
        SCHED -->|"BlockCyclic"| BCE
        SCHED -->|"Hybrid (P chunks)"| HYB
        RIC --> ROLL
        BCE --> ROLL
        HYB --> ROLL
        ROLL --> GPU
        GPU --> STATE
        STATE -->|"graph.replay() (0 sync; freezes when flag in {1,3})"| ASM
    end

    OUT(["[HOST once] Read back status_flag, residuals &<br/>OptimizationResult / OCPGraphResult (by node / edge / batch)"])

    IN --> ASM
    STATE -->|"after replay loop"| OUT
```

> **Execution legend:**
> - **`[HOST once]`**: One-time setup before CUDA Graph capture (topology, DAG `ExecutionPlan`, kernel compilation, static buffer upload) and one-time result readback (`status_flag`, residuals, solution) after the replay loop.
> - **`[GPU / CUDA Graph]`**: Captured hot-path GPU tensor ops **including** the branchless outer state machine (filter, restoration trigger/exit, convergence, `local_infeasibility`) replayed via **`kCuteDSL.aot.CudaGraphRunner`** (pure `cuda.bindings.driver`: `cuStreamBeginCapture` / `cuGraphInstantiate` / `cuGraphLaunch`, zero `import torch`) with **zero `.item()`, zero `.cpu()`, zero Python scalar branches**.
> - **`[GPU CuTe DSL]`**: Compiled sealed CuTe DSL kernel (`SqpIpmKernel`) executing directly on the captured RTX 4090 CUDA stream.

## 2. Core Principles & Layering (`enforced_modules = ["src/moto_cutedsl"]`)

- **Zero** `import torch`, **zero** `import cuda.bindings.driver`, **zero** bare `cute.compile(...)` in `src/moto_cutedsl/`.
- **Zero** global dense KKT assembly (strictly per-node **`NodeBlock`** and per-edge **`EdgeBlock`**).
- **Strict unidirectional layering**: `spec/model` → `backward_pass, rollout` → `constraint_handling` (`BarrierUpdate`, `FractionToBoundary`, `ConstraintHandlingSpec`) → `lqoc` (`SubBlockSolver`, `CompositeSubBlockSolver`) → `globalization` → `solver` (`LqOptimizer`).
- **Single polymorphic dispatch**: `SubBlockSolver` dispatches via `EqualityHandling.solve_step(...)` with **zero `.kind() ==` branches** in `src/moto_cutedsl/`. `NullSpaceProjection.solve_step(...)` always executes `solve_reduced_nullspace(...)`; `PmmEquality` and `PmmInequality` expose Aligator-gated `param_update: PmmParamUpdate`.
- **Unified IR + Mehrotra RHS-only factor reuse**: `BackwardPassBlockElimination` and `EqualityHandling` expose `factor_and_solve_blocks` / `solve_blocks_with_factors` (`factor_and_solve_step` / `solve_step_with_factors`) so Mehrotra predictor-corrector (`src/moto_cutedsl/lqoc/model.py`) reuses saved `H_s^{-1}`, `Q_T^{-1}`, `Q_uu^{-1}`, `J_dst^{-1}`, and `O(log T)` BCR factors with **0 refactorizations** (`1.87×` faster on RTX 4090 `CudaGraphRunner`, `SYNCS=0`).
- **Symmetric `ParamUpdate` hierarchy (`moto_cutedsl.constraint_handling`)**:
  - `BarrierUpdate(ParamUpdate)` — IPM adaptive barrier `mu` shrink & Mehrotra centering
  - `ProximalParamUpdate(ParamUpdate)` — simple floor-clamped proximal update
  - `PmmParamUpdate(ParamUpdate)` — Aligator tolerance-gated PMM/AL update (`theta <= eta` holds `mu` & tightens `eta`; `theta > eta` shrinks `mu` / grows `rho = 1/mu`)
  - `PiqpParamUpdate(ParamUpdate)` — Schwan et al. (2023) coupled `(rho, delta, mu)` update with strict positive floors
- **Universal stacked AOT `SYNCS=0` execution standard**: ALL solvers and constraint handlers (`Monotone`, `LOQO`, `Mehrotra`, `Gondzio(2)`, `PMM`, `PIQP`, `SOCP`, `Composite`, `FactorGraph`, `FEM`, `Hetero`, `BCR`) share the exact same pre-stacked zero-`T`-loop AOT CuTeDSL engine as unconstrained `solve_stacked` (`AotSmemBucketFactor{Narrow,Wide,F64}` + `AotFusedSchurScatter{F32,F64}` + `AotTwistedBtFactor/RhsOnly` FP32/FP64 + `AotBceAssembleRhs/RecoverPrimal` FP32/FP64 + `AotKktResidualF64` + `AotPersistentBcr`), auto-wired via `_AotBceRunnerScope` in both `CompiledConstrainedGraph.solve()` and `LqOptimizer.solve()` (**`8.29×–13.42×`** across all 9 presets on RTX 4090).
- **No `selector` module**; presets (`ConstraintHandlingSpec.nullspace_ipm()`, `.pmm()`, `.implicit_pdipm()`, `.piqp()`) drive the single generic `SubBlockSolver` and single unified `LqOptimizer`.

| Module | `depends_on` | Role |
|---|---|---|
| `moto_cutedsl.spec` / `moto_cutedsl.model` | `[]` / `["moto_cutedsl.spec"]` | Core contracts (`ProblemFormulation`, `OCPGraph`, `NodeBlock`, `EdgeBlock`, `SparseLinearAlgebraBackend`, `BlockLinalgBackend`, `SparseBlockScheduler`, `IterativeRefinement`, `BlockTask`, `ScheduledLevel`, `ExecutionPlan`, `BackwardPassBlockElimination`, `LQOCSubBlockSolver`, `Globalization`, `Optimizer`) |
| `moto_cutedsl.workspace` | `[]` | `OptimizationWorkspace` (`WORLD` / `SOLVER` / `CAPTURE`), `binding_change` |
| `moto_cutedsl.optimizers.results` | `[]` | `OptimizationResult`, `NodeResult`, `BatchItemResult`, `ConvergenceMetrics`, `OCPGraphResult`, `OCPGraphEdgeResult` |
| `moto_cutedsl.optimizers.sqp` | `[]` | Sealed CuTe DSL operator (`SqpIpmSpec`, `SqpIpmWorkspace`, `IpmBarrierComponent`, `SqpIpmKernel`) |
| `moto_cutedsl.optimizers.fused` | `["moto_cutedsl.model"]` | **63 `@aot_kernel` classes** (`24` canonical core + `39` `Aot*Kernel` adapters, incl. `3` FP64 3D SOCP kernels and `17` unified factor-reusing / Schur-scatter / RHS-assembly / primal-recovery / KKT-IR kernels); cross-hardware `HardwareSpec`, `ExecutionDispatchPlan`, `ScheduleOptimizer.plan_dispatch`, `ScheduleAutotuner.tune_dispatch` |
| `moto_cutedsl.backward_pass` | `["moto_cutedsl.model"]` | Node/edge `RiccatiBackwardPass` (serial `T` levels), vectorized `BlockCyclicElimination` (`(B*T)` Schur assembly + `reduce_batched`, `O(log T)` levels), & 3-stage `(B*P)` batched `HybridRiccatiBceBackwardPass` (`last_stage_levels`) |
| `moto_cutedsl.rollout` | `[]` | `NullSpaceProjector` + 5 `ForwardRollout` strategies (linear rollouts under unified `SparseLinearAlgebraBackend`; nonlinear keep `DynamicsFunc` callbacks) |
| `moto_cutedsl.constraint_handling` | `["moto_cutedsl.rollout"]` | Orthogonal `ConstraintHandlingSpec` (`.nullspace_ipm()`, `.pmm()`, `.implicit_pdipm()`, `.piqp()`), `ParamUpdate` (`BarrierUpdate`, `ProximalParamUpdate`, `PmmParamUpdate`, `PiqpParamUpdate`), `FractionToBoundary`, `NullSpaceProjection`, `PmmEquality`, `ExplicitIpm`, `ImplicitIpm`, `PmmInequality` , `SocpConeHandling` |
| `moto_cutedsl.lqoc` | `["moto_cutedsl.backward_pass", "moto_cutedsl.constraint_handling", "moto_cutedsl.model", "moto_cutedsl.optimizers.fused", "moto_cutedsl.optimizers.results", "moto_cutedsl.optimizers.sqp", "moto_cutedsl.rollout"]` | Single generic `SubBlockSolver`, `CompositeSubBlockSolver`, `LqocBaseState`, `StateMigrator` (universal stacked AOT `SYNCS=0` pipeline for all 9 presets + batched SOCP) |
| `moto_cutedsl.globalization` | `["moto_cutedsl.backward_pass", "moto_cutedsl.constraint_handling", "moto_cutedsl.model", "moto_cutedsl.optimizers.results"]` | `MeritBacktrackGlobalization`, `FilterLineSearchGlobalization`, `TrustRegionGlobalization`, PMM-backed `FeasibilityRestorationPhase` |
| `moto_cutedsl.solver` | `["moto_cutedsl.backward_pass", "moto_cutedsl.constraint_handling", "moto_cutedsl.globalization", "moto_cutedsl.lqoc", "moto_cutedsl.model", "moto_cutedsl.optimizers.fused", "moto_cutedsl.optimizers.results", "moto_cutedsl.optimizers.sqp", "moto_cutedsl.rollout"]` | Unified `LqOptimizer`, declarative `FactorGraph`, `CompiledFactorGraph`, `CompiledConstrainedGraph` |
| `moto_cutedsl.functions`, `moto_cutedsl.backends.{rollout,linalg}`, `moto_cutedsl.optimizers.{sampling,grad}` | `[]` | Sealed extension placeholders |

## 3. Execution Boundary (Honest Accounting)

| Responsibility | Execution Location | Implementation |
|---|---|---|
| Primal/dual/slack/barrier in-place update (`y, lam, s, z, mu`) with positivity guard & adaptive barrier shrink | **Sealed CuTe DSL GPU kernel** (`src/moto_cutedsl/optimizers/sqp/kernel.py`) | `SqpIpmKernel` compiled and launched on the live RTX 4090 CUDA stream every iteration |
| Local **block-level** linear algebra (`bmm`, `solve` on `(nx,nx)`, `(nu,nu)`, `(nr,nr)` blocks ONLY), `CUstream` handle wrapping, and `from_dlpack` + `cute.compile` dispatch | **Injected `BlockLinalgBackend`** (`tests/torch_backend.py`, outside `src/moto_cutedsl`) | `TorchCudaBlockLinalgBackend` running `float64` `torch.bmm` / `torch.linalg.solve` on RTX 4090 (with `solve_calls` counter for scheduler verification) |
| Graph topology, `NodeBlock`/`EdgeBlock` assembly, `ConstraintHandlingSpec`, `SparseBlockScheduler`, `SubBlockSolver`, `FeasibilityRestorationPhase`, `LqOptimizer`, `OptimizationResult` / `OCPGraphResult` | **Sealed pure-Python host layer** (`src/moto_cutedsl/`) | Zero `torch`, zero `cuda.bindings.driver`, zero bare `cute.compile` |

## 4. State Migration Between Presets (`StateMigrator`)

```mermaid
flowchart LR
    PMM["ConstraintHandlingSpec.pmm()<br/>(PmmEquality delta, PmmInequality rho)"]
    NS["ConstraintHandlingSpec.nullspace_ipm()<br/>(NullSpaceProjection + ExplicitIpm)"]
    IMPD["ConstraintHandlingSpec.implicit_pdipm()<br/>(NullSpaceProjection + ImplicitIpm / Mehrotra)"]

    PMM -->|"migrate_pmm_to_ipm<br/>keep (y, lam), s=max(-g,eps), z=max(z,eps), mu=mean(s*z)"| NS
    PMM -->|"migrate_pmm_to_ipm"| IMPD
    NS -->|"migrate_ipm_to_pmm<br/>keep (y, lam), beta=clamp(1/sqrt(mu)), rho=delta=clamp(sqrt(mu))"| PMM
    IMPD -->|"migrate_ipm_to_pmm"| PMM
    NS <-->|"preserve (y, lam, s>0, z>0, mu>0)"| IMPD
```

## 5. `ForwardRollout` / Recovery Compatibility Matrix (`moto_cutedsl.rollout`)

Linear rollouts (`SimultaneousStepRollout`, `PlainLinearRollout`, `ProjectedLinearRollout`) belong to the unified `SparseLinearAlgebraBackend` architecture; nonlinear rollouts keep `DynamicsFunc` callbacks. Every strategy enforces `validate_compatibility(...)` and **fails closed with `ViolationError`** on incompatible pairs.

| Strategy | `RiccatiBackwardPass` + Explicit | `BlockCyclicElimination` + Explicit | `RiccatiBackwardPass` + Implicit | `BlockCyclicElimination` + Implicit |
|---|---|---|---|---|
| `SimultaneousStepRollout` | OK | OK | OK | OK |
| `PlainLinearRollout` | OK | OK | OK | OK |
| `ProjectedLinearRollout` (**null-space projection**: `P_N dy - A^T(AA^T)^{-1}r`, not box clipping) | OK | OK | OK | OK |
| `NonlinearOpenLoopRollout` | OK | OK | **Error (`ViolationError`)** | **Error (`ViolationError`)** |
| `NonlinearClosedLoopRollout` (iLQR/DDP) | OK | **Error (`ViolationError`)** | **Error (`ViolationError`)** | **Error (`ViolationError`)** |

## 6. RTX 4090 GPU Acceptance Suite (15 GPU Test Files)

| Test File | Scope & Verified Properties |
|---|---|
| `tests/test_hippo_moto_gpu.py` | Batched 2D double integrator via `LqOptimizer` (`nullspace_ipm` preset); asserts `null_space_projection_calls >= iters`, `last_proj_res < 1e-12`, KKT tolerances, active bounds, `float64` ref match |
| `tests/test_implicit_dynamics_gpu.py` | Backward Euler damped system with implicit cross-node residuals & Jacobians |
| `tests/test_layered_architecture_gpu.py` | `LqOptimizer` + `SubBlockSolver` + `CompositeSubBlockSolver` across `nullspace_ipm` / `pmm` / `implicit_pdipm` presets × `merit` / `filter` / `trust` globalizations |
| `tests/test_ocp_graph_gpu.py` | Heterogeneous cyclic `OCPGraph` (`explicit_cart` + `implicit_damper`) with `OCPGraphResult` |
| `tests/test_backward_pass_gpu.py` | Node/edge `RiccatiBackwardPass` & `BlockCyclicElimination` vs dense `float64` ref (`< 1e-13`) and end-to-end GPU solves |
| `tests/test_rollout_strategies_gpu.py` | Fail-closed compatibility matrix + null-space projection (`~1e-15`) + nonlinear pendulum open-loop vs closed-loop |
| `tests/test_lqoc_acceptance_gpu.py` | ACC-1..ACC-8: KKT & strong duality, stiff `Q/R=2000:1`, relaxed cross-solver consistency (`y < 1e-2, cost < 1e-3`), null-space algebra + migration round-trip, finite-diff Jacobian + gap drop `> 1e4x`, PMM L1 merit exactness, shared `BarrierUpdate` & `FractionToBoundary`, Aligator-gated `PmmParamUpdate` |
| `tests/test_restoration_phase_gpu.py` | REST-1..REST-3: exact IPOPT Sec. 3.3 objective, restoration trigger on all presets + `CompositeSubBlockSolver`, fail-closed `local_infeasibility` reusing `PmmEquality` + `PmmInequality` |
| `tests/test_sparse_scheduler_gpu.py` | DAG cycle/dangling rejection, `BlockCyclicElimination` `O(log T)` levels with 1 batched `solve`/level (`err < 1e-12`), `RiccatiBackwardPass` serial `T` levels (`err < 1e-12`) |
| `tests/test_gpu_full_pipeline.py` | Full-GPU zero-sync CUDA Graph pipeline via `kCuteDSL.aot.CudaGraphRunner` with branchless `status_flag` state machine (`0=run, 1=conv, 2=resto, 3=infeas`), `syncs_in_loop == 0`, `eager_vs_graph == 0.0` |
| `tests/test_iterative_refinement_gpu.py` | Mixed-precision FP32 solve + FP64 residual `IterativeRefinement` (`cond=1e5`), FP64 refinement (`cond=1e9`), branchless fixed-iter CUDA Graph capture |
| `tests/test_nullspace_reduced_gpu.py` | True Range-Space + Null-Space reduced solve (`res_p ~ 1e-16`, `res_zw ~ 1e-16`, `dy_err ~ 1e-14`, `dlam_err ~ 1e-13`) and end-to-end `LqOptimizer` (`reduced_calls == iters`) |
| `tests/test_piqp_gpu.py` | `PiqpParamUpdate` coupled `(rho, delta, mu)` schedule + `LqOptimizer` with `ConstraintHandlingSpec.piqp(implicit=False/True)` converging on RTX 4090 |
| `tests/test_fused_persistent_gpu.py` | Joint cost-model `ScheduleOptimizer` + fused/persistent CuTe DSL kernels (`nx = 4..1000`, `lu_err_ir3 ~ 1e-16`), `fuse_fwd_into_lu`, `batch=1, nx=256` multi-CTA switch, `BlockStructure.DIAGONAL` fast path, `LqOptimizer + FusedSolveAdapter` |
| `tests/test_hybrid_backward_gpu.py` | Vectorized `(B*T)` `BlockCyclicElimination` + `(B*P)` batched 3-stage `HybridRiccatiBceBackwardPass` (`CudaGraphRunner` replay: `T = 64, 128, 256`; up to **`35.81×`** vs `Riccati`, `117` ops at `T=256`) |

## 7. Verification Gates

```bash
# Full sealed-module verification gate (ruff + basedpyright --strict + AST/ownership lint + pytest + audit + tach check):
uv run --no-sync kcutedsl check --strict-ci

# All 15 live RTX 4090 GPU acceptance test files:
uv run --no-sync pytest -s -v \
  tests/test_hippo_moto_gpu.py \
  tests/test_implicit_dynamics_gpu.py \
  tests/test_layered_architecture_gpu.py \
  tests/test_ocp_graph_gpu.py \
  tests/test_backward_pass_gpu.py \
  tests/test_rollout_strategies_gpu.py \
  tests/test_lqoc_acceptance_gpu.py \
  tests/test_restoration_phase_gpu.py \
  tests/test_sparse_scheduler_gpu.py \
  tests/test_gpu_full_pipeline.py \
  tests/test_iterative_refinement_gpu.py \
  tests/test_nullspace_reduced_gpu.py \
  tests/test_piqp_gpu.py \
  tests/test_fused_persistent_gpu.py \
  tests/test_hybrid_backward_gpu.py
```

<details>
<summary>Auto-generated module dependency graph (tach)</summary>

Generated directly from `tach.toml` via **`uv run --no-sync kcutedsl arch-graph`**. **Do NOT hand-draw module dependency diagrams.**

```bash
uv run --no-sync kcutedsl arch-graph
```

```mermaid
graph TD
    moto_cutedsl --> moto_cutedsl_model["moto_cutedsl.model"]
    moto_cutedsl --> moto_cutedsl_optimizers_results["moto_cutedsl.optimizers.results"]
    moto_cutedsl --> moto_cutedsl_workspace["moto_cutedsl.workspace"]
    moto_cutedsl_model["moto_cutedsl.model"] --> moto_cutedsl_spec["moto_cutedsl.spec"]
    moto_cutedsl_optimizers["moto_cutedsl.optimizers"] --> moto_cutedsl_optimizers_results["moto_cutedsl.optimizers.results"]
    moto_cutedsl_optimizers_fused["moto_cutedsl.optimizers.fused"] --> moto_cutedsl_model["moto_cutedsl.model"]
    moto_cutedsl_backward_pass["moto_cutedsl.backward_pass"] --> moto_cutedsl_model["moto_cutedsl.model"]
    moto_cutedsl_rollout["moto_cutedsl.rollout"] --> moto_cutedsl_model["moto_cutedsl.model"]
    moto_cutedsl_lqoc["moto_cutedsl.lqoc"] --> moto_cutedsl_backward_pass["moto_cutedsl.backward_pass"]
    moto_cutedsl_lqoc["moto_cutedsl.lqoc"] --> moto_cutedsl_constraint_handling["moto_cutedsl.constraint_handling"]
    moto_cutedsl_lqoc["moto_cutedsl.lqoc"] --> moto_cutedsl_model["moto_cutedsl.model"]
    moto_cutedsl_lqoc["moto_cutedsl.lqoc"] --> moto_cutedsl_optimizers_results["moto_cutedsl.optimizers.results"]
    moto_cutedsl_lqoc["moto_cutedsl.lqoc"] --> moto_cutedsl_optimizers_sqp["moto_cutedsl.optimizers.sqp"]
    moto_cutedsl_lqoc["moto_cutedsl.lqoc"] --> moto_cutedsl_rollout["moto_cutedsl.rollout"]
    moto_cutedsl_constraint_handling["moto_cutedsl.constraint_handling"] --> moto_cutedsl_model["moto_cutedsl.model"]
    moto_cutedsl_constraint_handling["moto_cutedsl.constraint_handling"] --> moto_cutedsl_rollout["moto_cutedsl.rollout"]
    moto_cutedsl_globalization["moto_cutedsl.globalization"] --> moto_cutedsl_backward_pass["moto_cutedsl.backward_pass"]
    moto_cutedsl_globalization["moto_cutedsl.globalization"] --> moto_cutedsl_constraint_handling["moto_cutedsl.constraint_handling"]
    moto_cutedsl_globalization["moto_cutedsl.globalization"] --> moto_cutedsl_model["moto_cutedsl.model"]
    moto_cutedsl_globalization["moto_cutedsl.globalization"] --> moto_cutedsl_optimizers_results["moto_cutedsl.optimizers.results"]
    moto_cutedsl_solver["moto_cutedsl.solver"] --> moto_cutedsl_constraint_handling["moto_cutedsl.constraint_handling"]
    moto_cutedsl_solver["moto_cutedsl.solver"] --> moto_cutedsl_globalization["moto_cutedsl.globalization"]
    moto_cutedsl_solver["moto_cutedsl.solver"] --> moto_cutedsl_lqoc["moto_cutedsl.lqoc"]
    moto_cutedsl_solver["moto_cutedsl.solver"] --> moto_cutedsl_model["moto_cutedsl.model"]
    moto_cutedsl_solver["moto_cutedsl.solver"] --> moto_cutedsl_optimizers_results["moto_cutedsl.optimizers.results"]
    moto_cutedsl_solver["moto_cutedsl.solver"] --> moto_cutedsl_optimizers_sqp["moto_cutedsl.optimizers.sqp"]
    moto_cutedsl_spec["moto_cutedsl.spec"]
    moto_cutedsl_workspace["moto_cutedsl.workspace"]
    moto_cutedsl_functions["moto_cutedsl.functions"]
    moto_cutedsl_backends["moto_cutedsl.backends"]
    moto_cutedsl_backends_rollout["moto_cutedsl.backends.rollout"]
    moto_cutedsl_backends_linalg["moto_cutedsl.backends.linalg"]
    moto_cutedsl_optimizers_results["moto_cutedsl.optimizers.results"]
    moto_cutedsl_optimizers_sampling["moto_cutedsl.optimizers.sampling"]
    moto_cutedsl_optimizers_grad["moto_cutedsl.optimizers.grad"]
    moto_cutedsl_optimizers_sqp["moto_cutedsl.optimizers.sqp"]
    moto_cutedsl_rollout["moto_cutedsl.rollout"]
```

</details>

## 7. Auto-Generated Module Dependency Graph (`tach show --mermaid -o -`)

```mermaid
graph TD
    moto_cutedsl["moto_cutedsl"] --> moto_cutedsl_backward_pass["moto_cutedsl.backward_pass"]
    moto_cutedsl["moto_cutedsl"] --> moto_cutedsl_constraint_handling["moto_cutedsl.constraint_handling"]
    moto_cutedsl["moto_cutedsl"] --> moto_cutedsl_globalization["moto_cutedsl.globalization"]
    moto_cutedsl["moto_cutedsl"] --> moto_cutedsl_model["moto_cutedsl.model"]
    moto_cutedsl["moto_cutedsl"] --> moto_cutedsl_optimizers_fused["moto_cutedsl.optimizers.fused"]
    moto_cutedsl["moto_cutedsl"] --> moto_cutedsl_optimizers_results["moto_cutedsl.optimizers.results"]
    moto_cutedsl["moto_cutedsl"] --> moto_cutedsl_rollout["moto_cutedsl.rollout"]
    moto_cutedsl["moto_cutedsl"] --> moto_cutedsl_solver["moto_cutedsl.solver"]
    moto_cutedsl_model["moto_cutedsl.model"] --> moto_cutedsl_spec["moto_cutedsl.spec"]
    moto_cutedsl_optimizers["moto_cutedsl.optimizers"] --> moto_cutedsl_optimizers_results["moto_cutedsl.optimizers.results"]
    moto_cutedsl_optimizers_fused["moto_cutedsl.optimizers.fused"] --> moto_cutedsl_model["moto_cutedsl.model"]
    moto_cutedsl_backward_pass["moto_cutedsl.backward_pass"] --> moto_cutedsl_model["moto_cutedsl.model"]
    moto_cutedsl_symbolic["moto_cutedsl.symbolic"] --> moto_cutedsl_model["moto_cutedsl.model"]
    moto_cutedsl_symbolic["moto_cutedsl.symbolic"] --> moto_cutedsl_optimizers_fused["moto_cutedsl.optimizers.fused"]
    moto_cutedsl_rollout["moto_cutedsl.rollout"] --> moto_cutedsl_model["moto_cutedsl.model"]
    moto_cutedsl_lqoc["moto_cutedsl.lqoc"] --> moto_cutedsl_backward_pass["moto_cutedsl.backward_pass"]
    moto_cutedsl_lqoc["moto_cutedsl.lqoc"] --> moto_cutedsl_constraint_handling["moto_cutedsl.constraint_handling"]
    moto_cutedsl_lqoc["moto_cutedsl.lqoc"] --> moto_cutedsl_model["moto_cutedsl.model"]
    moto_cutedsl_lqoc["moto_cutedsl.lqoc"] --> moto_cutedsl_optimizers_fused["moto_cutedsl.optimizers.fused"]
    moto_cutedsl_lqoc["moto_cutedsl.lqoc"] --> moto_cutedsl_optimizers_results["moto_cutedsl.optimizers.results"]
    moto_cutedsl_lqoc["moto_cutedsl.lqoc"] --> moto_cutedsl_optimizers_sqp["moto_cutedsl.optimizers.sqp"]
    moto_cutedsl_lqoc["moto_cutedsl.lqoc"] --> moto_cutedsl_rollout["moto_cutedsl.rollout"]
    moto_cutedsl_constraint_handling["moto_cutedsl.constraint_handling"] --> moto_cutedsl_model["moto_cutedsl.model"]
    moto_cutedsl_constraint_handling["moto_cutedsl.constraint_handling"] --> moto_cutedsl_rollout["moto_cutedsl.rollout"]
    moto_cutedsl_globalization["moto_cutedsl.globalization"] --> moto_cutedsl_backward_pass["moto_cutedsl.backward_pass"]
    moto_cutedsl_globalization["moto_cutedsl.globalization"] --> moto_cutedsl_constraint_handling["moto_cutedsl.constraint_handling"]
    moto_cutedsl_globalization["moto_cutedsl.globalization"] --> moto_cutedsl_model["moto_cutedsl.model"]
    moto_cutedsl_globalization["moto_cutedsl.globalization"] --> moto_cutedsl_optimizers_results["moto_cutedsl.optimizers.results"]
    moto_cutedsl_solver["moto_cutedsl.solver"] --> moto_cutedsl_backward_pass["moto_cutedsl.backward_pass"]
    moto_cutedsl_solver["moto_cutedsl.solver"] --> moto_cutedsl_constraint_handling["moto_cutedsl.constraint_handling"]
    moto_cutedsl_solver["moto_cutedsl.solver"] --> moto_cutedsl_globalization["moto_cutedsl.globalization"]
    moto_cutedsl_solver["moto_cutedsl.solver"] --> moto_cutedsl_lqoc["moto_cutedsl.lqoc"]
    moto_cutedsl_solver["moto_cutedsl.solver"] --> moto_cutedsl_model["moto_cutedsl.model"]
    moto_cutedsl_solver["moto_cutedsl.solver"] --> moto_cutedsl_optimizers_fused["moto_cutedsl.optimizers.fused"]
    moto_cutedsl_solver["moto_cutedsl.solver"] --> moto_cutedsl_optimizers_results["moto_cutedsl.optimizers.results"]
    moto_cutedsl_solver["moto_cutedsl.solver"] --> moto_cutedsl_optimizers_sqp["moto_cutedsl.optimizers.sqp"]
    moto_cutedsl_solver["moto_cutedsl.solver"] --> moto_cutedsl_rollout["moto_cutedsl.rollout"]
    moto_cutedsl_spec["moto_cutedsl.spec"]
    moto_cutedsl_workspace["moto_cutedsl.workspace"]
    moto_cutedsl_functions["moto_cutedsl.functions"]
    moto_cutedsl_backends["moto_cutedsl.backends"]
    moto_cutedsl_backends_rollout["moto_cutedsl.backends.rollout"]
    moto_cutedsl_backends_linalg["moto_cutedsl.backends.linalg"]
    moto_cutedsl_optimizers_results["moto_cutedsl.optimizers.results"]
    moto_cutedsl_optimizers_sampling["moto_cutedsl.optimizers.sampling"]
    moto_cutedsl_optimizers_grad["moto_cutedsl.optimizers.grad"]
    moto_cutedsl_optimizers_sqp["moto_cutedsl.optimizers.sqp"]
```
