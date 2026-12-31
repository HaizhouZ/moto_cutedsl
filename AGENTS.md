# AGENTS.md — kCuteDSL Downstream Governance

This repository uses **kCuteDSL** (strong-typed, OOP-first, Design-by-Contract framework for NVIDIA CUTLASS CuTe DSL).

## 1. Trust Boundary & Core Rules
- **Trust Boundary**: `kCuteDSL` governs business OOP architecture, ownership/permissions, module boundaries, and AOT/CUDA-Graph hygiene — **not** CuTe DSL hardware internals. Call `TiledCopy`, `TiledMma`, `Swizzle`, TMA, WGMMA, `tcgen05`, `SmemAllocator`, and `@cute.extern` directly inside `CuteKernel` / `KernelComponent`.
- **Module Classification (Decide Before Writing Code)**:
  - **New GPU operator**: MUST run `uv run kcutedsl new-op <name> --dest src --register` (or create canonical `spec/workspace/components/kernel.py` + register in `[tool.kcutedsl].enforced_modules`). Standard Spec/AOT/Hypothesis tests run automatically via the `pytest11` plugin — no boilerplate test files needed.
  - **Shared low-level GPU primitive**: MUST live in `common.py` inside a sealed module and be decorated with `@common_kernel` + `@cute.kernel`/`@cute.jit`.
  - **Host orchestration / multi-domain glue**: lives outside `enforced_modules` with zero `@cute.kernel`/`@cute.jit` (`KA403`), calling operators only through public `tach.toml` interfaces.
- **Canonical OOP Layers** (inside every sealed operator module):
  1. `spec.py`: `@dataclass(frozen=True)` `KernelSpec` with real `validate(self)`.
  2. `workspace.py`: `MoveOnly` `KernelWorkspace` / `SmemWorkspace` owning private `self._*` buffers and exposing only `@public_access` typed views (`GMemRead[F32]`, etc.); zero loops.
  3. `components.py`: `NonAssignable` `KernelComponent` holding borrowed views and derived CuTe atoms (auto-frozen after `__init__`, no `object.__setattr__`).
  4. `kernel.py`: `@aot_kernel` `CuteKernel` importing `cute`/`cutlass` from `kCuteDSL.dsl`, explicit `stream: CuteStreamLike`, zero host-device communication/sync (`KC401` — avoid `allow_host_comm` whenever possible; only as a last resort outside CUDA Graph capture, use `with allow_host_comm(reason="..."):`), and 1:1 `aot_signature()` ↔ `launch()` capability views.
  5. `model.py` (optional): pure-Python `IndexModel` & `@symbolic_verified` contracts.
- **Design by Contract & Module Boundaries**:
  - **User-Owned Domain Architecture**: Domain abstractions, public `[[interfaces]]` in `tach.toml`, core data contracts, and allowed cross-module inputs/outputs MUST be decided by the user — agents MUST NOT invent bypass data containers, god-interfaces, or unapproved public exports. Whenever the user decides or revises a domain architecture rule, persist it under **Section 2 (Domain Architecture Rules)** below and enforce it in `tach.toml` (plus architecture-invariant tests in `tests/` when applicable).
  - Enforce module dependencies and public interfaces with `tach.toml` (`tach check`). **Module dependency diagrams in docs MUST be auto-generated via `uv run tach show --mermaid -o -` — never hand-draw them.**
  - Use `kCuteDSL.contracts` (`ContractBase`, `@require`, `@ensure`, `@invariant`, `@host_contract`) on host interfaces/specs/models ONLY — NEVER on `@cute.kernel`/`@cute.jit`.
  - Seal kCuteDSL directories under `[tool.kcutedsl].enforced_modules` with `strict_ci = true`.
- **Zero Fallback Policy（禁止任何形式的非用户许可的 fallback 机制）**: NEVER introduce any unapproved fallback mechanism — including silent slow-path fallbacks when a request exceeds a GPU kernel's supported bounds, `try/except` fake `cute`/`cutlass` fallbacks, `except ImportError: pass` returning `None`/raw handles, CPU fallback paths inside GPU operators, fake CPU mocks, silent full-step (`alpha=1.0`) acceptance when a line search rejects a step, silently discarded strategy parameters (`_ = arg`), or fail-open checks. Always fail closed with an explicit error (or ask the user explicitly before adding any fallback) and fix the root cause.
- **Non-Intrusive Testing Policy (Ask Before Bypassing User APIs)**: End-to-end and benchmark tests MUST exercise the public user API (`OCPBuilder -> LqOptimizer.solve() -> StateView`) by default. When an **intrusive unit test** genuinely needs to call lower-level/internal APIs directly (e.g. `solve_blocks`, `_solve_*`, test-only solver backends), ask the user for explicit confirmation first and label it as a unit test — never report its timing as an end-to-end benchmark.
- **Rule Lookup (Single Source of Truth)**: Run `uv run kcutedsl explain --all` or `uv run kcutedsl explain <CODE>` for exact remediation recipes for all `KC101`–`KC508` and `KA101`–`KA404` rules.

## 2. Domain Architecture Rules (User-Decided)
<!-- Mirror these rules in tach.toml and tests/. Do not change these without explicit user approval. -->
- **`Optimizer` accesses `ProblemFormulation` only**: Optimizers (`LqOptimizer`, etc.) MUST receive and evaluate problems solely through `ProblemFormulation` — never invent or accept bypass data containers (such as `BatchedQpData`) that route around the formulation graph.
- **`ProblemFormulation` holds graph structure + a single `funcs` container**: Keep `ProblemFormulation` minimal (`name`, `nodes`, `edges`, `funcs: Mapping[str, ContractBase]`, `batch_size`). Do NOT stack specialized function fields, business-logic methods, or fat god-interfaces (such as `StageProblemFunctions`) onto `ProblemFormulation`; compose small single-responsibility contracts (`DynamicsFunc`, `CostFunc`, `ConstraintFunc`, `BoundaryFunc`, `TerminalCostFunc`) inside the single `funcs` container.
- **Results access exclusively via `moto_cutedsl.optimizers.results`**: Return and inspect optimization solutions, per-node slices, per-batch items, and convergence metrics strictly through `moto_cutedsl.optimizers.results` (`OptimizationResult`, `NodeResult`, `NodeLayoutEntry`, `BatchItemResult`, `ConvergenceMetrics`) — do not scatter solver-local result dataclasses across modules.
- **Parallelism model & no `selector`**: Parallelism is batched over distinct inputs (`batch_size > 0`) sharing one directed-graph `ProblemFormulation` where **cycles are explicitly allowed** (self-loops, feedback arcs, recurrent transitions). Do NOT introduce any `selector` / aggregator module.
- **3-Layer Solver Architecture (`LQOCSubBlockSolver` → `Globalization` → `Optimizer`)**:
  - `LQOCSubBlockSolver` (`moto_cutedsl.lqoc`, alias `LQOCSolver`): single generic `SubBlockSolver` (+ `CompositeSubBlockSolver` for multi-block `solver_kind()` dispatch) reading strictly from `ProblemFormulation.funcs`, sharing `LqocBaseState` with numerical migration (`migrate_pmm_to_ipm`, `migrate_ipm_to_pmm`, `migrate_subblock_state`), and applying GPU updates via compiled CuTe DSL `SqpIpmKernel`.
  - `Globalization` (`moto_cutedsl.globalization`): drives any `LQOCSubBlockSolver` with line-search / filter / trust-region acceptance (`MeritBacktrackGlobalization`, `FilterLineSearchGlobalization`, `TrustRegionGlobalization`) and returns `OptimizationResult`.
  - `Optimizer` (`moto_cutedsl.solver`): single unified **`LqOptimizer(Optimizer)`** taking `spec`, `formulation`, `constraint_handling`, `globalization`, `backward_pass`, and `backend`.
- **Heterogeneous `OCPGraph` (`moto_cutedsl.model`, `moto_cutedsl.optimizers.results`)**: `OCPGraph` composes multiple distinct `ProblemFormulation` nodes linked by `OCPGraphEdge` coupling edges (cycles and **nested graphs** allowed, including nested CUDA Graph capture) with data and results organized by node and edge (`OCPGraphResult`, `OCPGraphEdgeResult`). Single `ProblemFormulation` instances wrap cleanly via `OCPGraph.from_formulation(...)`.
- **Parallel Execution Rule**: Inside the graph, **every operation except the forward pass and backward pass is defined as a parallel operation** (parallelized across nodes, edges, and batch instances).
- **3 Orthogonal Cores (`ConstraintHandling` + Unified `SparseLinearAlgebraBackend` + PMM-backed `FeasibilityRestorationPhase`)**:
  - **`ConstraintHandling` (`moto_cutedsl.constraint_handling`)**: orthogonally splits equality (`NullSpaceProjection` — true Range-Space + Null-Space reduction, `PmmEquality`) and inequality (`ExplicitIpm`, `ImplicitIpm`, `PmmInequality`) handling, plus shared `FractionToBoundary` and symmetric **`ParamUpdate`** (`BarrierUpdate`, `ProximalParamUpdate`, Aligator-gated `PmmParamUpdate`, coupled PIQP `PiqpParamUpdate`). All algorithm styles exist purely as `ConstraintHandlingSpec` presets (`.nullspace_ipm(...)`, `.pmm()`, `.implicit_pdipm()`, `.piqp(...)`) — NO redundant specialized solver/optimizer subclasses.
  - **Single generic solver & optimizer**: `SubBlockSolver` (+ `CompositeSubBlockSolver`) dispatches polymorphically via `EqualityHandling.solve_step(...)` with **zero `.kind() ==` branches** in `src/moto_cutedsl/`; `NullSpaceProjection.solve_step(...)` always executes `solve_reduced_nullspace(...)`.
  - **Strict unidirectional layering**: `spec/model` → `backward_pass, rollout` → `constraint_handling` → `lqoc` → `globalization` → `solver`.
- **Automatic Parallel/Serial DAG Scheduling & `IterativeRefinement`**: `SparseLinearAlgebraBackend` schedules `BlockTask` DAGs into topological `ExecutionPlan` levels — independent same-level blocks automatically merge into a **single batched parallel GPU `solve`** (`batched_solve_level`), while dependent stages execute serially in topological order (`BlockCyclicElimination` yields `O(log T)` levels; `RiccatiBackwardPass` yields `T` serial levels). `IterativeRefinement` supports adaptive and fixed-iteration branchless CUDA-Graph modes (including mixed-precision FP32 solve + FP64 residual).
- **PMM-backed IPOPT Section 3.3 `FeasibilityRestorationPhase` (`moto_cutedsl.globalization`)**: directly reuses `PmmEquality` + `PmmInequality` over per-node / per-edge slack blocks `(p_i, n_i)` and `(p_e, n_e)` with `BlockCyclicElimination`, integrated into `FilterLineSearchGlobalization` with explicit fail-closed `local_infeasibility` status.
- **`ForwardRollout` / Primal Recovery (`moto_cutedsl.rollout`)**: 5 orthogonal strategies (`SimultaneousStepRollout`, `PlainLinearRollout`, `ProjectedLinearRollout` — **null-space projection** `P_N dy - A^T(AA^T)^{-1}r`, NOT box clipping, `NonlinearOpenLoopRollout`, `NonlinearClosedLoopRollout`) with explicit fail-closed `validate_compatibility(...)` raising `ViolationError` on incompatible pairs (NO silent fallback).
- **Zero-Sync CUDA Graph Hot Path**: Full-GPU hot path and branchless outer state machine (`status_flag`: `0=running, 1=converged, 2=restoration, 3=local_infeasibility`) execute inside **`kCuteDSL.aot.CudaGraphRunner`** (pure `cuda.bindings.driver`) with zero `.item()`, zero `.cpu()`, and zero Python scalar branches inside the loop.
- **Compiled Batched Hot-Path Rule (`CompiledStageFunc`)**: Bare per-node Python callbacks are **strictly forbidden** in compiled/captured hot paths. Callers MUST supply pre-compiled / `@cute.jit` / `AotArtifact` batched `CompiledStageFunc` implementations (`is_compiled() == True`); `CompiledPipelineGuard.require_compiled_func(...)` and `LqOptimizer.run_compiled(...)` **fail closed with `ViolationError`** instead of falling back to a Python `for` loop.
- **Unified Planner-Driven Backward Pass**: All backward-pass scheduling (`riccati` / `hybrid` / `bce` + `num_chunks=P*`) is chosen by `ScheduleOptimizer.plan(...)` (`plan_backward`) and instantiated via `BackwardPassFactory.build(backend, plan)` — zero hardcoded horizon thresholds.

## 3. Unified Verification Gate (Never Bypass CI or `--no-verify`)
```bash
# Fast incremental loop (auto-format + stop on first failure + next_command):
uv run kcutedsl check --changed --fix --stop-on-fail --format json
# Full pre-commit / CI gate:
uv run kcutedsl check --strict-ci
```

## 4. `kCuteDSL` Installation & Skills (Do NOT Copy `skills/` Into This Repo)
- Install `kCuteDSL` as a dependency (e.g. from `https://github.com/HaizhouZ/kcutedsl.git`); **do NOT copy `skills/` into downstream repositories**.
- Look up rules directly from the installed package via `uv run kcutedsl explain --all` or `uv run kcutedsl explain <CODE>`.
- On-demand skills live inside the **upstream `kCuteDSL` package** (read there, do not vendor here):

| Upstream Skill Path | When to Read |
|---|---|
| `skills/kcutedsl-arch/SKILL.md` | Module/interface boundaries (`tach.toml`), `icontract`, `@host_contract` |
| `skills/kcutedsl-authoring/SKILL.md` | Authoring `Spec`/`Workspace`/`KernelComponent`/`CuteKernel` & `KC*` fixes |
| `skills/kcutedsl-aot-graph/SKILL.md` | `AotSpec`, `@variants`, CMake/`--emit-stubs`, `CudaStream`/`CudaEvent`/`CudaGraphRunner` |
| `skills/kcutedsl-testing/SKILL.md` | Hypothesis PBT, `RuleBasedStateMachine`, GPU differential/Graph & CrossHair |
| `skills/kcutedsl-verify/SKILL.md` | Unified `kcutedsl check` triage loop & sealed-module CI (`KA*`) |
