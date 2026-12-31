# `moto_cutedsl` API Reference

> Auto-generated from `src/moto_cutedsl/` public modules, classes, and functions.

## `moto_cutedsl`

``moto_cutedsl``: Sealed batched trajectory optimization framework on ``kCuteDSL``.

## `moto_cutedsl.backends`

Execution backend packages for ``moto_cutedsl``.

## `moto_cutedsl.backends.linalg`

Sealed package placeholder for domain-unaware batched linear algebra backends.

## `moto_cutedsl.backends.rollout`

Sealed package placeholder for batched forward rollout backends (no RNG).

## `moto_cutedsl.backward_pass`

Sealed ``BackwardPassBlockElimination`` package for ``moto_cutedsl``.

## `moto_cutedsl.backward_pass.model`

Sealed node/edge block-level ``BackwardPassBlockElimination`` implementations.

### `class RiccatiBackwardPass(BackwardPassBlockElimination, ContractBase)`

Hippo-style Riccati recursion with exact terminal-anchor multiplier sensitivity.

- `last_plan(self) -> ExecutionPlan | None`
- `solve_blocks(self, nodes: list[NodeBlock], edges: list[EdgeBlock], *, primal_reg: float=0.0, dual_reg: float=0.0, stream: CuteStreamLike | None=None) -> tuple[list[tuple[Any, Any]], list[Any], Any, Any]`

### `class BlockCyclicElimination(BackwardPassBlockElimination, ContractBase)`

Multiplier-sensitivity odd/even Block Cyclic Reduction on node/edge blocks ONLY.

- `last_plan(self) -> ExecutionPlan | None`
- `handles_nonzero_residuals(self) -> bool`
- `reduce_batched(self, D_t: Any, L_t: Any, U_t: Any, rhs_t: Any, wrap: Any) -> Any`
- `solve_blocks(self, nodes: list[NodeBlock], edges: list[EdgeBlock], *, primal_reg: float=0.0, dual_reg: float=0.0, stream: CuteStreamLike | None=None) -> tuple[list[tuple[Any, Any]], list[Any], Any, Any]`

### `class HybridRiccatiBceBackwardPass(BackwardPassBlockElimination, ContractBase)`

True 3-stage ``P``-chunk Hybrid backward pass (Riccati + Multiplier-Sensitivity BCR).

- `num_chunks(self) -> int`
- `last_plan(self) -> ExecutionPlan | None`
- `last_stage_levels(self) -> tuple[int, int, int]`
- `kind(self) -> str`
- `requires_feedback_gains(self) -> bool`
- `handles_nonzero_residuals(self) -> bool`
- `solve_blocks(self, nodes: list[NodeBlock], edges: list[EdgeBlock], *, primal_reg: float=0.0, dual_reg: float=0.0, stream: CuteStreamLike | None=None) -> tuple[list[tuple[Any, Any]], list[Any], Any, Any]`

### `class BackwardPassFactory(ContractBase)`

Factory building backward-pass solvers from ``ScheduleOptimizer.plan(...)``.

- `build(backend: BlockLinalgBackend, plan: Any) -> BackwardPassBlockElimination`

## `moto_cutedsl.constraint_handling`

Sealed orthogonal ``ConstraintHandling`` package for ``moto_cutedsl``.

## `moto_cutedsl.constraint_handling.model`

Sealed orthogonal ``ConstraintHandling`` abstractions (Equality x Inequality).

### `class ParamUpdate(ContractBase)`

Abstract parameter-update rule unifying IPM barrier ``mu`` and PMM ``(delta, rho)``.

- `next_param(self, current: Any, metric: Any) -> Any`

### `class PmmParamUpdate(ParamUpdate, ContractBase)`

Aligator-style tolerance-gated PMM/AL parameter update (peer to ``BarrierUpdate``).

- `mu(self) -> float`
- `rho(self) -> float`
- `eta(self) -> float`
- `last_update_multipliers(self) -> bool`
- `step(self, violation: float) -> tuple[float, float, bool]`
- `next_param(self, current: Any, metric: Any) -> Any`

### `class ProximalParamUpdate(ParamUpdate, ContractBase)`

Adaptive proximal/penalty parameter update rule for PMM ``(delta, rho)``.

- `param_min(self) -> float`
- `next_param(self, current: Any, metric: Any) -> Any`

### `class BarrierUpdate(ParamUpdate, ContractBase)`

Shared adaptive barrier update strategy (``ParamUpdate`` specialization for IPM).

- `mu_min(self) -> float`
- `mu_shrink(self) -> float`
- `barrier_factor(self) -> float`
- `from_spec(cls, spec: Any) -> BarrierUpdate`
- `next_mu(self, mu: Any, comp_gap: Any) -> Any`
- `next_param(self, current: Any, metric: Any) -> Any`
- `mehrotra_mu(self, gap: Any, gap_aff: Any) -> Any`
- `initial_mu(self, s: Any, z: Any, *, eps: float=0.0001) -> Any`

### `class FractionToBoundary(ContractBase)`

Shared fraction-to-boundary step-size rule preserving ``s > 0`` and ``z > 0``.

- `tau(self) -> float`
- `from_spec(cls, spec: Any) -> FractionToBoundary`
- `step_sizes(self, s: Any, z: Any, ds: Any, dz: Any) -> tuple[Any, Any]`

### `class EqualityHandling(ContractBase)`

Abstract equality-constraint handling strategy (uniform polymorphic ``solve_step``).

- `kind(self) -> str`
- `dual_reg(self, kkt_norm: float) -> float`
- `solve_step(self, backend: Any, nodes: list[Any], edges: list[Any], *, primal_reg: float=0.0, dual_reg: float=0.0, backward_pass: Any=None, record_residuals: bool=True) -> tuple[list[tuple[Any, Any]], list[Any], Any, Any]`

### `class InequalityHandling(ContractBase)`

Abstract inequality-constraint handling strategy.

- `kind(self) -> str`
- `uses_mehrotra(self) -> bool`
- `primal_reg(self, kkt_norm: float) -> float`

### `class NullSpaceProjection(EqualityHandling, ContractBase)`

True Range-Space + Null-Space reduced equality solver over ``NodeBlock``/``EdgeBlock``.

- `reduced_nullspace_calls(self) -> int`
- `last_particular_res(self) -> float`
- `last_nullspace_res(self) -> float`
- `kind(self) -> str`
- `dual_reg(self, kkt_norm: float) -> float`
- `project(self, backend: Any, *, dy_raw: Any, A_eq: Any, res_eq: Any, reg: float | None=None) -> Any`
- `normalize_edges(backend: Any, edges: list[Any], wrap: Any, nx: int) -> tuple[list[Any], list[Any], list[Any], list[Any]]`
- `range_space_particular(backend: Any, nodes: list[Any], a_list: list[Any], d_list: list[Any], wrap: Any) -> list[Any]`
- `apply_null_space_basis(backend: Any, a_list: list[Any], b_list: list[Any], w_list: list[Any], wrap: Any) -> list[Any]`
- `solve_reduced_nullspace(self, backend: Any, nodes: list[Any], edges: list[Any], *, primal_reg: float=0.0, dual_reg: float=0.0, backward_pass: Any=None, record_residuals: bool=True) -> tuple[list[tuple[Any, Any]], list[Any], Any, Any]`
- `solve_step(self, backend: Any, nodes: list[Any], edges: list[Any], *, primal_reg: float=0.0, dual_reg: float=0.0, backward_pass: Any=None, record_residuals: bool=True) -> tuple[list[tuple[Any, Any]], list[Any], Any, Any]`

### `class PiqpParamUpdate(ParamUpdate, ContractBase)`

Coupled PIQP parameter update (Schwan et al. 2023) for ``(rho, delta, mu)``.

- `rho(self) -> float`
- `delta(self) -> float`
- `mu(self) -> float`
- `barrier_update(self) -> BarrierUpdate`
- `step(self, violation: float, comp_gap: float | None=None) -> tuple[float, float, float]`
- `next_param(self, current: Any, metric: Any) -> Any`

### `class PmmEquality(EqualityHandling, ContractBase)`

PMM augmented-Lagrangian + proximal dual regularization for equalities.

- `delta(self) -> float`
- `param_update(self) -> PmmParamUpdate`
- `kind(self) -> str`
- `dual_reg(self, kkt_norm: float) -> float`
- `solve_step(self, backend: Any, nodes: list[Any], edges: list[Any], *, primal_reg: float=0.0, dual_reg: float=0.0, backward_pass: Any=None, record_residuals: bool=True) -> tuple[list[tuple[Any, Any]], list[Any], Any, Any]`

### `class ExplicitIpm(InequalityHandling, ContractBase)`

Explicit slack/dual interior-point handling reusing ``BarrierUpdate`` & ``FTB``.

- `barrier_update(self) -> BarrierUpdate`
- `fraction_to_boundary(self) -> FractionToBoundary`
- `kind(self) -> str`
- `uses_mehrotra(self) -> bool`
- `primal_reg(self, kkt_norm: float) -> float`

### `class ImplicitIpm(InequalityHandling, ContractBase)`

Implicit Mehrotra predictor-corrector IPM reusing ``BarrierUpdate`` & ``FTB``.

- `barrier_update(self) -> BarrierUpdate`
- `fraction_to_boundary(self) -> FractionToBoundary`
- `kind(self) -> str`
- `uses_mehrotra(self) -> bool`
- `primal_reg(self, kkt_norm: float) -> float`

### `class PmmInequality(InequalityHandling, ContractBase)`

PMM augmented-Lagrangian + proximal primal regularization for inequalities.

- `rho(self) -> float`
- `param_update(self) -> PmmParamUpdate`
- `kind(self) -> str`
- `uses_mehrotra(self) -> bool`
- `primal_reg(self, kkt_norm: float) -> float`

### `class ConstraintHandlingSpec(ContractBase)`
- `nullspace_ipm(cls, *, barrier: BarrierUpdate | None = None, implicit: bool = False) -> ConstraintHandlingSpec`
- `pmm(cls, *, param_update: PmmParamUpdate | None = None) -> ConstraintHandlingSpec`
- `implicit_pdipm(cls, *, barrier: BarrierUpdate | None = None) -> ConstraintHandlingSpec`
- `piqp(cls, *, param_update: PiqpParamUpdate | None = None, rho_init: float = 1e-4, delta_init: float = 1e-4, mu_min: float = 1e-8) -> ConstraintHandlingSpec`

Peer `ParamUpdate` / `BarrierUpdate` classes exported at top-level `moto_cutedsl`: `BarrierUpdate`, `MonotoneBarrier`, `AdaptiveLoqoBarrier`, `MehrotraBarrier`, `GondzioBarrier`, `PmmParamUpdate`, `PiqpParamUpdate`, `NullSpaceProjection`, `PmmEquality`, `ExplicitIpm`, `ImplicitIpm`, `PmmInequality`, `PiqpInequality`, `SocpConeHandling`.

### `class SocpConeHandling(InequalityHandling, ContractBase)`

Native Second-Order (Lorentz) cone handler (`s = (s_0, s_1)` with `||s_1||_2 <= s_0`) using exact Jordan algebra, Nesterov-Todd scaling, singularity-free spectral closed form for `(W^2 + rho*I)^{-1}`, and branchless eigenvalue step sizes (`step_size_cone`).

- `cone_dims(self) -> tuple[int, ...]`, `num_cones(self) -> int`, `total_dim(self) -> int`
- `jordan_prod`, `jordan_inv`, `lorentz_det`, `nt_scaling`, `step_size_cone`, `cone_step_sizes`
- `condense_cone_block`, `condense_cone_rhs_only`, `recover_cone_block`
- `cone_affine_rhs`, `cone_mehrotra_rhs`, `cone_barrier_rhs`

## `moto_cutedsl.functions`

Sealed package placeholder for concrete problem function operators.

## `moto_cutedsl.globalization`

Sealed ``Globalization`` layer package for ``moto_cutedsl``.

## `moto_cutedsl.globalization.model`

Outer-loop ``Globalization`` strategies (sealed node/edge-organized ``model.py``).

### `class RestorationResult(ContractBase)`

Outcome of an IPOPT Section 3.3 ``FeasibilityRestorationPhase`` run.


### `class FeasibilityRestorationPhase(ContractBase)`

IPOPT (Wächter & Biegler 2006, Section 3.3) Feasibility Restoration Phase.

- `equality_handler(self) -> PmmEquality`
- `inequality_handler(self) -> PmmInequality`
- `rho(self) -> float`
- `zeta(self) -> float`
- `kappa_resto(self) -> float`
- `infeas_tol(self) -> float`
- `restoration_objective(p_slack: Any, n_slack: Any, y: Any, y_ref: Any, *, rho: float, zeta: float, d_r: Any=None, mu_r: float=0.0) -> float`
- `run(self, solver: LQOCSubBlockSolver, *, theta_ref: float, stream: CuteStreamLike, accept_fn: Any=None) -> RestorationResult`

### `class MeritBacktrackGlobalization(Globalization, ContractBase)`

Exact L1 merit function ``phi_nu = f + nu * (||r_eq||_1 + ||c_ineq^+||_1)`` backtracking.

- `status(self) -> str`
- `run(self, solver: LQOCSubBlockSolver, *, max_iters: int, stream: CuteStreamLike) -> OptimizationResult`

### `class FilterLineSearchGlobalization(Globalization, ContractBase)`

IPOPT ``(theta, phi)`` Pareto filter line search with Section 3.3 restoration phase.

- `restoration_entries(self) -> int`
- `restoration_iters(self) -> int`
- `status(self) -> str`
- `last_restoration(self) -> RestorationResult | None`
- `run(self, solver: LQOCSubBlockSolver, *, max_iters: int, stream: CuteStreamLike) -> OptimizationResult`

### `class TrustRegionGlobalization(Globalization, ContractBase)`

Adaptive trust-region globalization over exact L1 merit reduction ratio.

- `run(self, solver: LQOCSubBlockSolver, *, max_iters: int, stream: CuteStreamLike) -> OptimizationResult`

## `moto_cutedsl.lqoc`

Sealed ``LQOCSubBlockSolver`` package for ``moto_cutedsl``.

## `moto_cutedsl.lqoc.model`

Sealed node/edge-organized ``LQOCSubBlockSolver`` layer.

### `class LqocBaseState(ContractBase)`

Shared base primal-dual state migrated between ``LQOCSubBlockSolver`` instances.


### `class StateMigrator(ContractBase)`

Numerical state migration utilities across PMM, Hippo, and ImplicitPDIPM.

- `migrate_pmm_to_ipm(state: LqocBaseState, *, eps: float=0.0001) -> LqocBaseState`
- `migrate_ipm_to_pmm(state: LqocBaseState, *, eps: float=1e-08) -> LqocBaseState`
- `migrate(src_kind: str, dst_kind: str, state: LqocBaseState) -> LqocBaseState`

### `class SubBlockSolver(_BaseFormulationLqocSolver, ContractBase)`

Generic node/edge LQOC sub-block solver driven by ``ConstraintHandlingSpec``.

- `constraint_handling(self) -> Any`
- `reduced_nullspace_calls(self) -> int`
- `null_space_projection_calls(self) -> int`
- `last_proj_res(self) -> float`
- `null_space_project(self, dy_raw: CuteTensorLike, A_eq: CuteTensorLike, r_eq: CuteTensorLike, *, reg: float=0.0) -> CuteTensorLike`
- `compute_step(self, *, stream: CuteStreamLike) -> LqocStep`

### `class CompositeSubBlockSolver(_BaseFormulationLqocSolver, ContractBase)`

Multi-block coordinator dispatching ``formulation.funcs`` by declared ``solver_kind()``.

- `assigned_kinds(self) -> dict[str, str]`
- `compute_step(self, *, stream: CuteStreamLike) -> LqocStep`

## `moto_cutedsl.model`

Pure re-export facade for ``moto_cutedsl.spec`` contracts.

## `moto_cutedsl.optimizers`

Optimizer family packages and unified result accessors for ``moto_cutedsl``.

## `moto_cutedsl.optimizers.fused`

Sealed unified fused/persistent CuTe DSL kernels and schedule planner.

## `moto_cutedsl.optimizers.fused.components`

Shared non-assignable component helpers for the fused/persistent CuTe DSL kernels.

### `class FusedMathComponent(KernelComponent[FusedPipelineSpec])`

Pure device-side barrier/positivity helpers (auto-frozen after ``__init__``).

- `positive_update(self, val: float, alpha: float, step: float) -> float`
- `adaptive_barrier_next(self, mu: float, gap: float) -> float`

## `moto_cutedsl.optimizers.fused.kernel`

**63 `@aot_kernel` classes** in `optimizers/fused/kernel.py` (`24` canonical core + `39` shape-inferring `Aot*Kernel` adapters, incl. `AotFusedSocp{Condense,CondenseRhsOnly,RecoverFtb}F64Kernel` and `17` unified factor-reusing / fused Schur-scatter / RHS-assembly / primal-recovery / KKT-IR kernels), **2** in `optimizers/sqp/kernel.py` (`SqpIpmKernel`, `AotSqpIpmF64Kernel`), and **1** in `symbolic/kernel.py` (**66 total `@aot_kernel` classes**, `enforced_modules = ["src/moto_cutedsl"]`).

### Canonical Kernels (16)

- `SymmetricLdltKernel(CuteKernel[FusedPipelineSpec])` — Single-CTA SMEM `LDL^T` (`n <= 64`, FP64/FP32)
- `BlockedLdltKernel(CuteKernel[FusedPipelineSpec])` — Blocked panel `LDL^T` with `3xTF32_M` Tensor Core `SYRK` (`n > 64`, e.g. `n=3000`)
- `BatchedGemmF32Kernel(CuteKernel[FusedPipelineSpec])` — Native CuTe DSL batched `GEMM` (`MmaTF32Op`)
- `PersistentBcrF32Kernel(CuteKernel[FusedPipelineSpec])` — 1-node persistent SMEM BCR (`M*n*n <= 2048`)
- `TwistedBlockThomasF32Kernel(CuteKernel[FusedPipelineSpec])` — Bidirectional `P=2` SMEM + Tensor Core Block-Thomas (`n <= 128`)
- `FusedSchurScatterF32Kernel(CuteKernel[FusedPipelineSpec])` — Fused Tensor Core Schur complement + direct flat-slot scatter
- `SmemLdltF32Kernel(CuteKernel[FusedPipelineSpec])` — Unified SMEM `LDL^T` (narrow + wide, multi-RHS + bucket, `3xTF32_M` `m16n8k8`)
- `FlatBucketGatherF32Kernel(CuteKernel[FusedPipelineSpec])` — Native CuTe DSL flat-slot bucket gather
- `FlatBcrSchurKernel(CuteKernel[FusedPipelineSpec])` — Flat L2-resident strided BCR Schur elimination
- `FlatBcrMergeKernel(CuteKernel[FusedPipelineSpec])` — Flat L2-resident BCR level merge
- `FlatBcrBackSubKernel(CuteKernel[FusedPipelineSpec])` — Flat L2-resident BCR back-substitution
- `FlatBcrRhsFwdKernel(CuteKernel[FusedPipelineSpec])` — RHS-only flat BCR forward sweep (IR reuse)
- `FlatBcrRhsMergeKernel(CuteKernel[FusedPipelineSpec])` — RHS-only flat BCR merge
- `BucketedCondenseSchurKernel(CuteKernel[FusedPipelineSpec])` — On-chip fused condense + Schur + scatter
- `BucketedRecoveryKernel(CuteKernel[FusedPipelineSpec])` — Fused FP32 primal/dual recovery
- `PersistentHeteroLdltF32Kernel(CuteKernel[FusedPipelineSpec])` — Persistent `atomicAdd` LPT refill kernel for heterogeneous multi-robot batches
- `FusedIpmStationarityF32Kernel` / `FusedIpmStationarityF64Kernel` — Fused stage + terminal IPM stationarity residuals (1 launch)
- `FusedIpmCondenseF32Kernel` / `FusedIpmCondenseF64Kernel` — Fused IPM Hessian/RHS condensation (1 launch)
- `FusedIpmCondenseRhsOnlyF32Kernel` / `FusedIpmCondenseRhsOnlyF64Kernel` — RHS-only IPM condensation for Mehrotra/Gondzio corrector reuse (0 Hessian reads/writes)
- `FusedIpmRecoverFtbF32Kernel` / `FusedIpmRecoverFtbF64Kernel` — Fused `(ds, dz)` recovery + fraction-to-boundary reduction

### Zero-Config `AotCompiler` Adapters (19)

- `AotSmemLdltNarrowKernel`, `AotSmemLdltWideKernel`, `AotSymmetricLdltF64Kernel`
- `AotSmemBucketNarrowKernel`, `AotSmemBucketWideKernel`
- `AotPersistentBcrKernel`, `AotTwistedBtKernel`, `AotHeteroLdltKernel`
- `AotFusedSchurScatterKernel`, `AotFlatBucketGatherKernel`, `AotBatchedGemmKernel`
- `AotFusedIpmStationarityKernel`, `AotFusedIpmCondenseKernel`, `AotFusedIpmCondenseRhsOnlyKernel`, `AotFusedIpmRecoverFtbKernel`
- `AotFusedIpmStationarityF64Kernel`, `AotFusedIpmCondenseF64Kernel`, `AotFusedIpmCondenseRhsOnlyF64Kernel`, `AotFusedIpmRecoverFtbF64Kernel`

## `moto_cutedsl.optimizers.fused.model`

Pure-Python ``IndexModel`` with ``@symbolic_verified`` CrossHair contracts.

- `def check_tile_coverage_bijection(r: int, c: int, nx: int, bm: int, bn: int) -> bool`

- `def check_smem_budget_valid(bm: int, bn: int, bk: int, elem_bytes: int, acc_bytes: int, smem_limit: int) -> bool`

- `def check_swizzle_bank_disjoint(row: int, j1: int, j2: int) -> bool`

- `def check_bcr_step_strictly_shrinks(remaining: int) -> bool`

- `def check_global_write_in_bounds(g_idx: int, total_elems: int) -> bool`

### `class TileLayoutModel(ContractBase)`

Namespace wrapper around the ``@symbolic_verified`` layout invariants.


## `moto_cutedsl.optimizers.fused.spec`

Hardware-parameterized unified schedule planner and spec for fused CuTe DSL kernels.

### `class HardwareSpec(KernelSpec)`

Target GPU hardware specification (defaults to NVIDIA GeForce RTX 4090).

- `validate(self) -> None`

### `class TileSchedulePlan(ContractBase)`

Optimal unified tile schedule selected under hard SMEM/register constraints.


### `class FusedPipelineSpec(KernelSpec)`

Unified parameterized spec shared across all 3 fused/persistent CuTe DSL kernels.

- `validate(self) -> None`

### `class ScheduleOptimizer(ContractBase)`

Constraint-based unified tile planner (ZERO size-based specialization branches).

- `plan(hw: HardwareSpec, *, batch_size: int, horizon: int, nx: int, elem_bytes: int=4, acc_bytes: int=4, nu: int=0, schur_cond: float=1.0) -> TileSchedulePlan`
- `plan_block_op(structure: str) -> str`
- `plan_backward(hw: HardwareSpec, *, batch_size: int, horizon: int, nx: int, nu: int=0, schur_cond: float=1.0) -> tuple[str, int]`
- `plan_recurrence(hw: HardwareSpec, *, batch_size: int, horizon: int, nx: int, backward_mode: str='riccati') -> str`
- `plan_chunks(hw: HardwareSpec, *, batch_size: int, horizon: int, nx: int, nu: int=0, schur_cond: float=1.0) -> int`
- `default_plan(hw: HardwareSpec | None=None, *, batch_size: int, horizon: int, nx: int, nu: int=0, schur_cond: float=1.0, dtype: str='float64') -> TileSchedulePlan`

### `class ScheduleDefaults(ContractBase)`

Out-of-the-box defaults calibrated on NVIDIA GeForce RTX 4090 ``CudaGraphRunner``.

- `hardware() -> HardwareSpec`
- `plan(*, batch_size: int, horizon: int, nx: int, nu: int=0, schur_cond: float=1.0, dtype: str='float64', hw: HardwareSpec | None=None) -> TileSchedulePlan`

### `class ScheduleAutotuner(ContractBase)`

Pure sealed autotuner over ``(backward_mode, num_chunks, recurrence_mode)``.

- `cache_key(hw: HardwareSpec, *, batch_size: int, horizon: int, nx: int, nu: int=0, schur_cond: float=1.0, dtype: str='float64') -> str`
- `candidates(hw: HardwareSpec, *, batch_size: int, horizon: int, nx: int, nu: int=0, schur_cond: float=1.0, dtype: str='float64') -> list[TileSchedulePlan]`
- `tune(self, hw: HardwareSpec, *, batch_size: int, horizon: int, nx: int, nu: int=0, schur_cond: float=1.0, dtype: str='float64', measure_fn: Callable[[TileSchedulePlan], tuple[float, float]], max_residual: float=ScheduleDefaults.DEFAULT_MAX_RESIDUAL, force_retune: bool=False) -> TileSchedulePlan`
- `save_json(self, path: str | Path) -> None`
- `load_json(self, path: str | Path) -> int`

### `class FusedSolveAdapter(ContractBase)`

Wraps a ``BlockLinalgBackend`` to route vector ``solve`` calls through fused kernels.

- `fused_kernel_calls(self) -> int`
- `solve_calls(self) -> int`
- `device_of(self, handle: CuteTensorLike) -> object`
- `zeros(self, shape: tuple[int, ...], *, dtype: str, device: object) -> CuteTensorLike`
- `ones(self, shape: tuple[int, ...], *, dtype: str, device: object) -> CuteTensorLike`
- `full(self, shape: tuple[int, ...], value: float, *, dtype: str, device: object) -> CuteTensorLike`
- `eye(self, n: int, *, dtype: str, device: object) -> CuteTensorLike`
- `bmm(self, a: CuteTensorLike, b: CuteTensorLike) -> CuteTensorLike`
- `solve(self, a: CuteTensorLike, b: CuteTensorLike) -> CuteTensorLike`
- `cat(self, tensors: tuple[CuteTensorLike, ...], dim: int) -> CuteTensorLike`
- `arange(self, start: int, end: int, *, device: object) -> CuteTensorLike`
- `current_stream(self, stream: CuteStreamLike | None) -> CuteStreamLike`
- `launch_hippo_update(self, kernel: object, compiled_cache: object, y: CuteTensorLike, lam: CuteTensorLike, s: CuteTensorLike, z: CuteTensorLike, mu: CuteTensorLike, dy: CuteTensorLike, dlam: CuteTensorLike, ds: CuteTensorLike, dz: CuteTensorLike, alpha_p: CuteTensorLike, alpha_d: CuteTensorLike, comp_gap: CuteTensorLike, batch_size: int, ny: int, ne: int, ni: int, stream: CuteStreamLike) -> object`

### `class StructuredBlockOps(ContractBase)`

Structure-aware block operations dispatching on ``BlockStructure`` tags.

- `bmm(backend: Any, a: Any, b: Any, *, structure: str=BlockStructure.GENERAL) -> Any`
- `solve(backend: Any, a: Any, b: Any, *, structure: str=BlockStructure.GENERAL) -> Any`

## `moto_cutedsl.optimizers.fused.workspace`

Move-only workspace owning buffers for the fused/persistent CuTe DSL pipeline.

### `class FusedPipelineWorkspace(KernelWorkspace[FusedPipelineSpec])`

Owns private working buffers for the 3 unified fused/persistent kernels.

- `work_matrix_view(self) -> GMemReadWrite[F32]`
- `work_rhs_view(self) -> GMemReadWrite[F32]`

## `moto_cutedsl.optimizers.grad`

Sealed package placeholder for gradient-based batched optimizers.

## `moto_cutedsl.optimizers.results`

Sealed optimization result access package for ``moto_cutedsl``.

## `moto_cutedsl.optimizers.results.model`

Pure re-export facade for ``moto_cutedsl.optimizers.results.spec``.

## `moto_cutedsl.optimizers.results.spec`

Strongly-typed optimization result access models (sealed canonical ``spec.py``).

### `class ConvergenceMetrics(ContractBase)`

Immutable primal-dual KKT convergence diagnostics.


### `class NodeLayoutEntry(ContractBase)`

Contiguous slice layout for one ``ProblemNode`` inside flattened batched buffers.


### `class NodeResult(ContractBase)`

Batched primal-dual-slack solution view for a single ``ProblemNode``.


### `class BatchItemResult(ContractBase)`

Solution view for a single problem instance inside a batched solve.


### `class OptimizationResult(ContractBase)`

Unified immutable result returned by ``moto_cutedsl`` optimizers.

- `node_names(self) -> tuple[str, ...]`
- `node(self, node_name: str) -> NodeResult`
- `batch_item(self, batch_index: int) -> BatchItemResult`
- `is_converged(self) -> bool`

### `class OCPGraphEdgeResult(ContractBase)`

Cross-formulation coupling result attached to an ``OCPGraph`` edge.


### `class OCPGraphResult(ContractBase)`

Unified result container organized by ``OCPGraph`` node and edge.

- `node_names(self) -> tuple[str, ...]`
- `node(self, name: str) -> OptimizationResult`
- `edge_keys(self) -> tuple[str, ...]`
- `edge(self, key: str) -> OCPGraphEdgeResult`
- `is_converged(self) -> bool`

## `moto_cutedsl.optimizers.sampling`

Sealed package placeholder for sampling-based batched optimizers.

## `moto_cutedsl.optimizers.sqp`

Sealed Hippo/Moto SQP + Interior-Point + Projection CuTe DSL operator package.

## `moto_cutedsl.optimizers.sqp.components`

Stateless Hippo/Moto interior-point barrier and primal-dual update component.

### `class IpmBarrierComponent(KernelComponent[SqpIpmSpec])`

Device-side adaptive barrier update, positivity guard, and primal-dual step math.

- `adaptive_barrier_next(self, mu: float, gap: float) -> float`
- `positive_update(self, val: float, alpha: float, delta: float) -> float`

## `moto_cutedsl.optimizers.sqp.kernel`

Batched Hippo/Moto SQP+IPM+projection CuTe DSL kernel.

### `class SqpIpmKernel(CuteKernel[SqpIpmSpec])`

Batched primal-dual IPM + fraction-to-boundary + adaptive barrier CuTe DSL kernel.

- `default_spec(cls) -> SqpIpmSpec`
- `aot_signature(self) -> AotSpec`
- `launch_config(self, n: int) -> LaunchConfig`
- `launch(self, primal: CuteTensorLike, duals_eq: CuteTensorLike, slacks: CuteTensorLike, duals_ineq: CuteTensorLike, barrier_mu: CuteTensorLike, step_primal: CuteTensorLike, step_duals_eq: CuteTensorLike, step_slacks: CuteTensorLike, step_duals_ineq: CuteTensorLike, alpha_p: CuteTensorLike, alpha_d: CuteTensorLike, comp_gap: CuteTensorLike, batch_size: IndexLike, n_primal: IndexLike, n_eq: IndexLike, n_ineq: IndexLike, stream: CuteStreamLike) -> None`
- `kernel(self, primal: GMemReadWrite[F32], duals_eq: GMemReadWrite[F32], slacks: GMemReadWrite[F32], duals_ineq: GMemReadWrite[F32], barrier_mu: GMemReadWrite[F32], step_primal: GMemRead[F32], step_duals_eq: GMemRead[F32], step_slacks: GMemRead[F32], step_duals_ineq: GMemRead[F32], alpha_p: GMemRead[F32], alpha_d: GMemRead[F32], comp_gap: GMemRead[F32], batch_size: IndexLike, n_primal: IndexLike, n_eq: IndexLike, n_ineq: IndexLike) -> None`

## `moto_cutedsl.optimizers.sqp.spec`

Immutable compile-time specification for the Hippo/Moto SQP+IPM+projection solver.

### `class SqpIpmSpec(KernelSpec)`

Frozen solver and barrier hyperparameters for batched Hippo/Moto SQP.

- `validate(self) -> None`

## `moto_cutedsl.optimizers.sqp.workspace`

Owned buffer workspace for the batched Hippo/Moto SQP+IPM+projection solver.

### `class SqpIpmWorkspace(KernelWorkspace[SqpIpmSpec])`

Exclusive ``MoveOnly`` owner of batched primal, slack, dual, barrier, and step buffers.

- `primal(self) -> GMemReadWrite[F32]`
- `duals_eq(self) -> GMemReadWrite[F32]`
- `slacks(self) -> GMemReadWrite[F32]`
- `duals_ineq(self) -> GMemReadWrite[F32]`
- `barrier_mu(self) -> GMemReadWrite[F32]`
- `step_primal(self) -> GMemRead[F32]`
- `step_duals_eq(self) -> GMemRead[F32]`
- `step_slacks(self) -> GMemRead[F32]`
- `step_duals_ineq(self) -> GMemRead[F32]`
- `alpha_p(self) -> GMemRead[F32]`
- `alpha_d(self) -> GMemRead[F32]`
- `comp_gap(self) -> GMemRead[F32]`
- `cost(self) -> GMemRead[F32]`
- `primal_handle(self) -> CuteTensorLike`
- `cost_handle(self) -> CuteTensorLike`

## `moto_cutedsl.rollout`

Sealed ``ForwardRollout`` / primal recovery strategy package for ``moto_cutedsl``.

## `moto_cutedsl.rollout.model`

Sealed ``ForwardRollout`` / primal recovery strategy layer (zero ``torch`` imports).

### `class RolloutCapabilities(ContractBase)`

Explicit compatibility declarations for a ``ForwardRollout`` strategy.


### `class ForwardRollout(ContractBase)`

Abstract forward rollout / primal recovery strategy.

- `capabilities(self) -> RolloutCapabilities`
- `validate_compatibility(self, *, backward_pass_kind: str, dynamics_kind: str) -> None`
- `recover(self, *, x: Any, u: Any, dx: Any, du: Any, alpha: float=1.0, gains_K: Any=None, gains_k: Any=None, A: Any=None, B: Any=None, d: Any=None, u_bounds: tuple[float, float] | None=None, x_bounds: tuple[float, float] | None=None, dynamics_fn: Callable[[Any, Any], Any] | None=None) -> tuple[Any, Any]`

### `class SimultaneousStepRollout(ForwardRollout, ContractBase)`

Direct simultaneous update: ``x + alpha * dx, u + alpha * du``.

- `capabilities(self) -> RolloutCapabilities`
- `recover(self, *, x: Any, u: Any, dx: Any, du: Any, alpha: float=1.0, gains_K: Any=None, gains_k: Any=None, A: Any=None, B: Any=None, d: Any=None, u_bounds: tuple[float, float] | None=None, x_bounds: tuple[float, float] | None=None, dynamics_fn: Callable[[Any, Any], Any] | None=None) -> tuple[Any, Any]`

### `class PlainLinearRollout(ForwardRollout, ContractBase)`

Linear forward recurrence: ``du = K dx + k, dx' = A dx + B du + d``.

- `capabilities(self) -> RolloutCapabilities`
- `recover(self, *, x: Any, u: Any, dx: Any, du: Any, alpha: float=1.0, gains_K: Any=None, gains_k: Any=None, A: Any=None, B: Any=None, d: Any=None, u_bounds: tuple[float, float] | None=None, x_bounds: tuple[float, float] | None=None, dynamics_fn: Callable[[Any, Any], Any] | None=None) -> tuple[Any, Any]`

### `class NullSpaceProjector(ContractBase)`

Single-source-of-truth orthogonal null-space + range-space projection operator.

- `unwrap(handle: Any) -> Any`
- `project(backend: Any, *, dy_raw: Any, A_eq: Any, res_eq: Any, reg: float=0.0) -> Any`

### `class ProjectedLinearRollout(ForwardRollout, ContractBase)`

Hippo-style linearized constraint **null-space projection** recovery.

- `capabilities(self) -> RolloutCapabilities`
- `project_null_space(self, *, dy_raw: Any, A_eq: Any, res_eq: Any, reg: float=0.0) -> Any`
- `recover(self, *, x: Any, u: Any, dx: Any, du: Any, alpha: float=1.0, gains_K: Any=None, gains_k: Any=None, A: Any=None, B: Any=None, d: Any=None, u_bounds: tuple[float, float] | None=None, x_bounds: tuple[float, float] | None=None, dynamics_fn: Callable[[Any, Any], Any] | None=None) -> tuple[Any, Any]`

### `class NonlinearOpenLoopRollout(ForwardRollout, ContractBase)`

Open-loop nonlinear integration: ``x_{t+1} = f(x_t, u_t + alpha * du_t)``.

- `capabilities(self) -> RolloutCapabilities`
- `recover(self, *, x: Any, u: Any, dx: Any, du: Any, alpha: float=1.0, gains_K: Any=None, gains_k: Any=None, A: Any=None, B: Any=None, d: Any=None, u_bounds: tuple[float, float] | None=None, x_bounds: tuple[float, float] | None=None, dynamics_fn: Callable[[Any, Any], Any] | None=None) -> tuple[Any, Any]`

### `class NonlinearClosedLoopRollout(ForwardRollout, ContractBase)`

iLQR/DDP closed-loop nonlinear rollout: ``u_hat = u + alpha*k + K*(x_hat - x)``.

- `capabilities(self) -> RolloutCapabilities`
- `recover(self, *, x: Any, u: Any, dx: Any, du: Any, alpha: float=1.0, gains_K: Any=None, gains_k: Any=None, A: Any=None, B: Any=None, d: Any=None, u_bounds: tuple[float, float] | None=None, x_bounds: tuple[float, float] | None=None, dynamics_fn: Callable[[Any, Any], Any] | None=None) -> tuple[Any, Any]`

## `moto_cutedsl.solver`

Top-level sealed ``LqOptimizer`` package for ``moto_cutedsl``.

## `moto_cutedsl.solver.model`

Unified top-level sealed ``LqOptimizer`` composing specs, solvers, and globalization.

### `class GpuPipelineState(ContractBase)`

Device-resident scalar state buffers for branchless CUDA-Graph outer loops.


### `class BranchlessGpuStateMachine(ContractBase)`

Sealed branchless device-side outer loop controller (zero ``.item()`` / zero ``torch``).

- `state(self) -> GpuPipelineState`
- `reset(self) -> None`
- `active_mask(self) -> Any`
- `update(self, *, theta: Any, phi: Any, eq_m: Any, ineq_m: Any, compl_m: Any, stat_m: Any, force_resto_dev: Any) -> None`
- `snapshot(self) -> dict[str, float | int]`

### `class LqOptimizer(Optimizer, ContractBase)`

Unified top-level ``Optimizer`` driven by ``ConstraintHandlingSpec`` + ``Globalization``.

- `step(self, formulation: ProblemFormulation, *, stream: CuteStreamLike) -> None`
- `solve(self, *, stream: CuteStreamLike | None=None) -> OptimizationResult`
- `result(self) -> OptimizationResult`
- `best_control(self) -> CuteTensorLike`
- `best_cost(self) -> CuteTensorLike`
- `num_steps(self) -> int`
- `gpu_kernel_launches(self) -> int`
- `inspected_nodes(self) -> tuple[str, ...]`
- `reduced_nullspace_calls(self) -> int`
- `null_space_projection_calls(self) -> int`
- `last_proj_res(self) -> float`
- `run_captured(cuda_stream: CudaStream, capture_fn: Callable[[CudaStream], None], *, iters: int, warmup_iters: int=2, on_before_replay: Callable[[], None] | None=None, on_after_replay: Callable[[], float] | None=None) -> tuple[int, int, float]`
- `run_compiled(stage_func: object, cuda_stream: CudaStream, capture_fn: Callable[[CudaStream], None], *, iters: int, warmup_iters: int=2, on_before_replay: Callable[[], None] | None=None, on_after_replay: Callable[[], float] | None=None) -> tuple[int, int, float]`
- `make_aot_bce_runners(self, stream_box: dict[str, Any]) -> tuple[Any, Any]` — Build zero-alloc `AotSymmetricLdltF64Kernel` + `AotTwistedBtKernel` runners bound to `stream_box`
- `solve_coupled_blocks(backend: BlockLinalgBackend, graph: OCPGraph, coupling_edge: OCPGraphEdge, nodes: list[NodeBlock], edges: list[EdgeBlock], *, equality: EqualityHandling | None=None, backward_pass: BackwardPassBlockElimination | None=None, primal_reg: float=0.0, dual_reg: float=0.0) -> tuple[list[tuple[Any, Any]], list[Any], Any, Any]`

### `class CompiledConstrainedGraph(ContractBase)`

Compiled constrained `FactorGraph` (multi-stage OCP chains & single-stage QPs) supporting mixed per-constraint `handling=` including native 3D Lorentz `SocpConeHandling`, automatically wiring `AotSymmetricLdltF64Kernel` + `AotTwistedBtKernel` via `_AotBceRunnerScope`.

- `compile(cls, graph: Any, *, config: Any, hw: HardwareSpec, stream: object=None, solution_cls: type[Any] | None=None) -> CompiledConstrainedGraph`
- `solve(self, *, x0: Any=None, stream: CuteStreamLike | None=None) -> FactorSolution`
- Properties: `topology`, `plan`, `config`, `hardware`, `solver`, `last_result`, `last_hessian`

## `moto_cutedsl.spec`

Core sealed architecture contracts for ``moto_cutedsl`` (Design by Contract).

### `class BlockStructure(ContractBase)`

Algebraic sparsity structure tag enabling zero-overhead block fast paths.


### `class VariableSpec(ContractBase)`

Immutable per-problem typed variable specification (shape + dtype).

- `numel(self) -> int`
- `batched_shape(self, batch_size: int) -> tuple[int, ...]`

### `class ProblemEdge(ContractBase)`

Directed edge ``src -> dst`` inside a ``ProblemFormulation`` (cycles/self-loops allowed).


### `class ZeroOrderFunctions(ContractBase)`

0th-order problem functions contract covering ``dynamics``, ``constraints``, and ``cost``.

- `state_spec(self) -> VariableSpec`
- `input_spec(self) -> VariableSpec`
- `dynamics(self, state: CuteTensorLike, control: CuteTensorLike, params: CuteTensorLike, out_next_state: CuteTensorLike, *, stream: CuteStreamLike) -> None`
- `constraints(self, state: CuteTensorLike, control: CuteTensorLike, params: CuteTensorLike, out_residual: CuteTensorLike, *, stream: CuteStreamLike) -> None`
- `cost(self, state: CuteTensorLike, control: CuteTensorLike, params: CuteTensorLike, out_cost: CuteTensorLike, *, stream: CuteStreamLike) -> None`

### `class DynamicsFunc(ContractBase)`

Focused per-node dynamics function contract (evaluation + linearization).

- `solver_kind(self) -> str | None`
- `eval_and_linearize(self, state: CuteTensorLike, control: CuteTensorLike, out_next_state: CuteTensorLike, out_jac_state: CuteTensorLike, out_jac_control: CuteTensorLike, *, stream: CuteStreamLike) -> None`

### `class CostFunc(ContractBase)`

Focused per-node stage cost function contract (value, gradient, Hessian).

- `eval_quad(self, state: CuteTensorLike, control: CuteTensorLike, out_cost: CuteTensorLike, out_grad_state: CuteTensorLike, out_grad_control: CuteTensorLike, out_hess_state: CuteTensorLike, out_hess_control: CuteTensorLike, *, stream: CuteStreamLike) -> None`

### `class ConstraintFunc(ContractBase)`

Focused per-node inequality constraint function contract (``c(x, u) <= 0``).

- `solver_kind(self) -> str | None`
- `residual_spec(self) -> VariableSpec`
- `eval_and_linearize(self, state: CuteTensorLike, control: CuteTensorLike, out_residual: CuteTensorLike, out_jac_state: CuteTensorLike, out_jac_control: CuteTensorLike, *, stream: CuteStreamLike) -> None`

### `class BoundaryFunc(ContractBase)`

Focused boundary anchor contract (initial ``x_0 = x_init`` or terminal ``x_T = x_goal``).

- `target(self) -> CuteTensorLike`

### `class TerminalCostFunc(ContractBase)`

Focused terminal cost function contract (value, gradient, Hessian).

- `eval_quad(self, state: CuteTensorLike, out_cost: CuteTensorLike, out_grad: CuteTensorLike, out_hess: CuteTensorLike, *, stream: CuteStreamLike) -> None`

### `class ExplicitDynamics(ContractBase)`

Explicit batched dynamics contract: ``x_{t+1} = f(x_t, u_t, p)``.

- `state_spec(self) -> VariableSpec`
- `input_spec(self) -> VariableSpec`
- `eval_explicit(self, state: CuteTensorLike, control: CuteTensorLike, params: CuteTensorLike, out_next_state: CuteTensorLike, *, stream: CuteStreamLike) -> None`

### `class ImplicitDynamics(ContractBase)`

Implicit batched dynamics contract: ``r(x_t, u_t, x_{t+1}, p) = 0``.

- `state_spec(self) -> VariableSpec`
- `input_spec(self) -> VariableSpec`
- `residual_spec(self) -> VariableSpec`
- `residual(self, state: CuteTensorLike, control: CuteTensorLike, next_state: CuteTensorLike, params: CuteTensorLike, out_residual: CuteTensorLike, *, stream: CuteStreamLike) -> None`

### `class ImplicitDynamicsFunc(ImplicitDynamics, ContractBase)`

Focused cross-node implicit dynamics contract with ``(J_x, J_u, J_next)`` linearization.

- `solver_kind(self) -> str | None`
- `params(self) -> CuteTensorLike`
- `eval_and_linearize(self, state: CuteTensorLike, control: CuteTensorLike, next_state: CuteTensorLike, params: CuteTensorLike, out_residual: CuteTensorLike, out_jac_state: CuteTensorLike, out_jac_control: CuteTensorLike, out_jac_next: CuteTensorLike, *, stream: CuteStreamLike) -> None`

### `class FirstOrderFunctions(ZeroOrderFunctions, ContractBase)`

1st-order problem functions contract adding ``vjp`` and ``grad``.

- `vjp(self, state: CuteTensorLike, control: CuteTensorLike, params: CuteTensorLike, cotangent: CuteTensorLike, out_vjp_state: CuteTensorLike, out_vjp_control: CuteTensorLike, *, stream: CuteStreamLike) -> None`
- `grad(self, state: CuteTensorLike, control: CuteTensorLike, params: CuteTensorLike, out_grad_state: CuteTensorLike, out_grad_control: CuteTensorLike, *, stream: CuteStreamLike) -> None`

### `class SecondOrderFunctions(FirstOrderFunctions, ContractBase)`

2nd-order / Gauss-Newton functions contract adding ``linearize``, ``jvp``, and HVP.

- `linearize(self, state: CuteTensorLike, control: CuteTensorLike, params: CuteTensorLike, out_jac_state: CuteTensorLike, out_jac_control: CuteTensorLike, *, stream: CuteStreamLike) -> None`
- `jvp(self, state: CuteTensorLike, control: CuteTensorLike, params: CuteTensorLike, tangent_state: CuteTensorLike, tangent_control: CuteTensorLike, out_jvp: CuteTensorLike, *, stream: CuteStreamLike) -> None`
- `gauss_newton_hvp(self, state: CuteTensorLike, control: CuteTensorLike, params: CuteTensorLike, vec_state: CuteTensorLike, vec_control: CuteTensorLike, out_hvp_state: CuteTensorLike, out_hvp_control: CuteTensorLike, *, stream: CuteStreamLike) -> None`

### `class ProblemNode(ContractBase)`

Typed node in a ``ProblemFormulation`` directed graph.


### `class ProblemFormulation(ContractBase)`

Directed-graph formulation holding graph structure and a single ``funcs`` container.

- `edges_valid(nodes: tuple[ProblemNode, ...], edges: tuple[ProblemEdge, ...]) -> bool`
- `node_names(self) -> tuple[str, ...]`
- `node_map(self) -> dict[str, ProblemNode]`
- `get_node(self, name: str) -> ProblemNode`
- `neighbors(self, node_name: str) -> tuple[str, ...]`
- `predecessors(self, node_name: str) -> tuple[str, ...]`
- `has_cycle(self) -> bool`

### `class OCPGraphEdge(ContractBase)`

Cross-formulation coupling edge inside an ``OCPGraph`` (cycles/self-loops allowed).

- `key(self) -> str`

### `class OCPGraph(ContractBase)`

Graph of heterogeneous ``ProblemFormulation`` sub-problems with coupling edges.

- `edges_valid(nodes: Mapping[str, ProblemFormulation], edges: tuple[OCPGraphEdge, ...]) -> bool`
- `from_formulation(cls, formulation: ProblemFormulation, *, node_name: str | None=None) -> OCPGraph`
- `node_names(self) -> tuple[str, ...]`
- `get_node(self, name: str) -> ProblemFormulation`
- `neighbors(self, name: str) -> tuple[str, ...]`
- `predecessors(self, name: str) -> tuple[str, ...]`
- `has_cycle(self) -> bool`

### `class RolloutBackend(ContractBase)`

Batched forward rollout contract (no RNG / distribution updates).

- `rollout(self, formulation: ProblemFormulation, initial_states: CuteTensorLike, controls: CuteTensorLike, params: CuteTensorLike, out_states: CuteTensorLike, out_costs: CuteTensorLike, out_constraints: CuteTensorLike, *, stream: CuteStreamLike) -> None`

### `class SparseLinearAlgebraBackend(ContractBase)`

Domain-unaware batched linear algebra, reduction, and QP-PCG contract.

- `batched_dot(self, x: CuteTensorLike, y: CuteTensorLike, out: CuteTensorLike, *, stream: CuteStreamLike) -> None`
- `batched_axpy(self, alpha: float, x: CuteTensorLike, y: CuteTensorLike, *, stream: CuteStreamLike) -> None`
- `batched_reduce_sum(self, x: CuteTensorLike, out: CuteTensorLike, *, stream: CuteStreamLike) -> None`
- `batched_qp_pcg(self, matvec: Callable[[CuteTensorLike, CuteTensorLike, CuteStreamLike], None], rhs: CuteTensorLike, precond_inv: Callable[[CuteTensorLike, CuteTensorLike, CuteStreamLike], None] | None, out_solution: CuteTensorLike, *, max_iters: int, tol: float, stream: CuteStreamLike) -> None`

### `class BlockTask(ContractBase)`

One block linear-algebra task with explicit DAG dependencies.


### `class ScheduledLevel(ContractBase)`

One topological level produced by ``SparseBlockScheduler.schedule_dag``.


### `class ExecutionPlan(ContractBase)`

Auto-scheduled parallel/sequential execution plan for a block task DAG.

- `num_levels(self) -> int`
- `parallel_levels(self) -> int`
- `total_tasks(self) -> int`
- `total_solve_calls(self) -> int`

### `class IterativeRefinementStats(ContractBase)`

Diagnostics returned by adaptive ``IterativeRefinement.refine``.


### `class IterativeRefinement(ContractBase)`

Generic block-level iterative refinement eliminating linear-solve error.

- `refine(a: Any, b: Any, solve_fn: Callable[[Any, Any], Any], *, max_iters: int=10, tol: float=1e-12, solve_cast: Callable[[Any], Any] | None=None) -> tuple[Any, IterativeRefinementStats]`
- `refine_fixed(a: Any, b: Any, solve_fn: Callable[[Any, Any], Any], *, num_iters: int=4, solve_cast: Callable[[Any], Any] | None=None) -> Any`

### `class SparseBlockScheduler(ContractBase)`

Dependency-aware DAG auto-scheduler merging independent blocks into batched GPU calls.

- `schedule_dag(name: str, tasks: list[BlockTask] | tuple[BlockTask, ...]) -> ExecutionPlan`
- `batched_solve_level(backend: BlockLinalgBackend, mats: list[Any], rhss: list[Any], wrap: Any) -> list[Any]`

### `class NodeBlock(ContractBase)`

Per-node (stage) block data for batched node/edge-organized LQOC solves.


### `class EdgeBlock(ContractBase)`

Per-edge block data connecting ``src -> dst`` (explicit, implicit, or coupling edge).


### `class BlockLinalgBackend(Protocol)`

Injected device-backed **block-level** linear algebra runtime (no global dense KKT).

- `device_of(self, handle: CuteTensorLike) -> object`
- `zeros(self, shape: tuple[int, ...], *, dtype: str, device: object) -> CuteTensorLike`
- `ones(self, shape: tuple[int, ...], *, dtype: str, device: object) -> CuteTensorLike`
- `full(self, shape: tuple[int, ...], value: float, *, dtype: str, device: object) -> CuteTensorLike`
- `eye(self, n: int, *, dtype: str, device: object) -> CuteTensorLike`
- `bmm(self, a: CuteTensorLike, b: CuteTensorLike) -> CuteTensorLike`
- `solve(self, a: CuteTensorLike, b: CuteTensorLike) -> CuteTensorLike`
- `cat(self, tensors: tuple[CuteTensorLike, ...], dim: int) -> CuteTensorLike`
- `arange(self, start: int, end: int, *, device: object) -> CuteTensorLike`
- `current_stream(self, stream: CuteStreamLike | None) -> CuteStreamLike`
- `launch_hippo_update(self, kernel: object, compiled_cache: object, y: CuteTensorLike, lam: CuteTensorLike, s: CuteTensorLike, z: CuteTensorLike, mu: CuteTensorLike, dy: CuteTensorLike, dlam: CuteTensorLike, ds: CuteTensorLike, dz: CuteTensorLike, alpha_p: CuteTensorLike, alpha_d: CuteTensorLike, comp_gap: CuteTensorLike, batch_size: int, ny: int, ne: int, ni: int, stream: CuteStreamLike) -> object`

### `class LqocStep(ContractBase)`

Typed search direction and metadata returned by ``LQOCSubBlockSolver.compute_step``.


### `class LqocEval(ContractBase)`

Scalar aggregate evaluation metrics returned by ``LQOCSubBlockSolver.evaluate_*``.

- `violation(self) -> float`

### `class BackwardPassBlockElimination(ContractBase)`

Abstract backward block-elimination + forward-substitution solver over node/edge blocks.

- `handles_nonzero_residuals(self) -> bool`
- `solve_blocks(self, nodes: list[NodeBlock], edges: list[EdgeBlock], *, primal_reg: float=0.0, dual_reg: float=0.0, stream: CuteStreamLike | None=None) -> tuple[list[tuple[Any, Any]], list[Any], Any, Any]`

### `class LQOCSubBlockSolver(ContractBase)`

Sub-block Linear-Quadratic Optimal Control solver layer.

- `formulation(self) -> ProblemFormulation`
- `initial_state_tuple(self) -> tuple[CuteTensorLike, CuteTensorLike, CuteTensorLike, CuteTensorLike, CuteTensorLike]`
- `compute_step(self, *, stream: CuteStreamLike) -> LqocStep`
- `evaluate_trial(self, step: LqocStep, alpha_p: float, alpha_d: float, *, stream: CuteStreamLike) -> LqocEval`
- `evaluate_current(self, *, stream: CuteStreamLike) -> LqocEval`
- `apply_step(self, step: LqocStep, alpha_p: float, alpha_d: float, *, stream: CuteStreamLike) -> None`
- `is_converged(self, metrics: LqocEval) -> bool`
- `gpu_kernel_launches(self) -> int`
- `inspected_nodes(self) -> tuple[str, ...]`
- `build_result(self, *, iterations: int, converged: bool, metrics: LqocEval) -> object`

### `class Globalization(ContractBase)`

Outer-loop globalization layer driving any ``LQOCSubBlockSolver`` to convergence.

- `run(self, solver: LQOCSubBlockSolver, *, max_iters: int, stream: CuteStreamLike) -> object`

### `class Optimizer(ContractBase)`

Unified narrow contract for Sampling, Grad, and SQP optimizer families.

- `step(self, formulation: ProblemFormulation, *, stream: CuteStreamLike) -> None`
- `best_control(self) -> CuteTensorLike`
- `best_cost(self) -> CuteTensorLike`
- `num_steps(self) -> int`

### `class CompiledStageFunc(ContractBase)`

Contract for pre-compiled / ``@cute.jit`` / ``AotArtifact`` batched stage functions.

- `is_compiled(self) -> bool`
- `batched_eval(self, inputs: CuteTensorLike, out: CuteTensorLike, *, stream: CuteStreamLike) -> None`

### `class CompiledPipelineGuard(ContractBase)`

Validates that hot-path funcs and ``ProblemFormulation.funcs`` are compiled.

- `require_compiled_func(func: object, *, name: str='stage_func') -> CompiledStageFunc`
- `validate_funcs(funcs: Mapping[str, object]) -> None`

### `class SymmetricLdltSolver(ContractBase)`

Capture-safe batched symmetric indefinite ``LDL^T`` solver (zero LU fallback).

- `set_fused_solver(cls, fn: Callable[[Any, Any], Any] | None) -> None`
- `using_fused_solver(cls) -> bool`
- `factor(a: Any) -> tuple[Any, Any]`
- `solve_with_factors(ld_work: Any, d_vec: Any, b: Any) -> Any`
- `solve(a: Any, b: Any) -> Any`

### `class ParallelAffineScan(ContractBase)`

Shared ``O(log T)`` parallel associative affine prefix scan (single source of truth).

- `scan_tensors(a_seq: Any, b_seq: Any, x0: Any, *, mode: str='parallel_scan') -> Any`

## `moto_cutedsl.workspace`

Batched trajectory optimization workspace ownership and lifetime scopes.

### `class OptimizationWorkspaceSpec(KernelSpec)`

Frozen dimensions for a batched ``ProblemFormulation`` workspace.

- `validate(self) -> None`

### `class WorldWorkspace(KernelWorkspace[OptimizationWorkspaceSpec])`

``WORLD``-lifetime owner of shared batched problem parameter buffers.

- `params(self) -> CuteTensorLike`

### `class SolverWorkspace(KernelWorkspace[OptimizationWorkspaceSpec])`

``SOLVER``-lifetime owner of batched trajectory buffers.

- `states(self) -> CuteTensorLike`
- `controls(self) -> CuteTensorLike`
- `costs(self) -> CuteTensorLike`
- `constraints(self) -> CuteTensorLike`

### `class CaptureWorkspace(KernelWorkspace[OptimizationWorkspaceSpec])`

``CAPTURE``-lifetime owner of CUDA-Graph-scoped scratchpad buffers.

- `scratch(self) -> CuteTensorLike`

### `class OptimizationWorkspace(KernelWorkspace[OptimizationWorkspaceSpec])`

Unified batched workspace aggregating private buffers across lifetimes.

- `solver_states(self) -> CuteTensorLike`
- `solver_controls(self) -> CuteTensorLike`
- `solver_costs(self) -> CuteTensorLike`
- `solver_constraints(self) -> CuteTensorLike`
- `world_params(self) -> CuteTensorLike | None`
- `capture_scratch(self) -> CuteTensorLike | None`

### `class FactorGraph(ContractBase)` (Declarative Moto-Style API)

- `sym(self, name, init_or_dim=None, **subfields) -> FactorVar` (lazy `_CasadiFactorVar(FactorVar, ca.SX)` when `casadi` is installed)
- `syms(self, name, count, init_or_dim=None, **subfields) -> FactorVarSeq`
- `add_node(self, name, *, vars) -> FactorNode`
- `minimize(self, expr, *, vars=None, hessian=None, name=None, least_squares=False) -> FactorNode`
- `subject_to(self, constraint, *, vars=None, hessian=None, handling=None, name=None) -> FactorConstraint`
- `compile(self, *, hw=None, config=None, autotune=False, tuning_table=None, stream=None) -> CompiledFactorGraph`
- Traversal: `nodes`, `factors`, `edges`, `node(name)`, `neighbors(v)`, `incident_factors(v)`, `degree(v)`, `bfs(start)`, `dfs(start)`, `connected_components()`, `to_mermaid()`, `__len__`, `__iter__`, `__contains__`

### `class SolverConfig(ContractBase)`

- `default_hessian: str = "gauss_newton"` (`"gauss_newton" | "exact"`)
- `tol: float = 1e-5`, `eq_tol: float = 1e-5`, `stat_tol: float = 1e-6`, `max_iters: int = 20`
- `primal_reg: float = 0.0`, `dual_reg: float = 0.0`, `ir_iters: int = 1`, `precision_mode: str = "mixed_fp32_ir"`
- `constraint_handling: ConstraintHandlingSpec | None = None`
- `globalization: str = "merit_backtrack"` (`"merit_backtrack" | "filter" | "trust_region" | "none"`)
- `rollout: str = "nonlinear_closed_loop"` (`"plain_linear" | "projected_linear" | "nonlinear_open_loop" | "nonlinear_closed_loop" | "simultaneous"`)

### `class FactorSolution(ContractBase)`

- `sol(handle)` / `sol.get(handle)` / `sol[handle]` / `sol[node, var]`
- `sol.state_view(var) -> StateView`, `sol.node_state_view(node) -> StateView`
- `sol.dual(c)` / `sol(c)` / `sol.residual(c)`
- `converged`, `iterations`, `max_eq_residual`, `max_stat_residual`, `plan`, `topology`
