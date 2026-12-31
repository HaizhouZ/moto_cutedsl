# `moto_cutedsl` User Guide

`moto_cutedsl` is an agentic-optimized batched trajectory optimization collection built on **`kCuteDSL`** with a 100% sealed `src/moto_cutedsl` package (`enforced_modules = ["src/moto_cutedsl"]`).

## 1. Installation

```bash
uv sync
```

`kCuteDSL` is pulled directly from `https://github.com/HaizhouZ/kcutedsl.git` as configured in `pyproject.toml`.

## 2. Quick Start (Declarative Graph, Zero Config)

```python
from moto_cutedsl import OCPBuilder
from moto_cutedsl.solver import LqOptimizer
from moto_cutedsl.symbolic import SymbolicEdgeConstraint

# 1. Declare typed symbols once — zero manual (nx, nu, nr) on funcs
ocp = OCPBuilder("go2_gait", batch_size=4)
x_st = ocp.sym("x_stance", 12)
u_st = ocp.sym("u_stance", 12)
x_fl = ocp.sym("x_flight", 12)

# 2. Build a heterogeneous graph (stance nu=12 -> flight nu=0)
n0 = ocp.add_node("stance", state=x_st, input=u_st, vars=(x_st, u_st))
n1 = ocp.add_node("flight", state=x_fl, input=0, vars=(x_fl,))
eq = SymbolicEdgeConstraint(lambda x_k, x_next: x_next - x_k)
formulation = ocp.add_edge(n0, n1, eq).build()

# 3. Solve with 1-flag autotuning (auto-selects & caches optimal schedule)
result = LqOptimizer(spec, formulation, backend=backend, autotune=True).solve()

# 4. Deserialize results directly by handle (zero manual offset slicing)
state = ocp.node_state_view(n0, flat_solution)
x_val, u_val = state[x_st], state[u_st]
```

- **`autotune=False` (default)**: automatically infers problem dims and selects calibrated `ScheduleDefaults.plan(...)` out of the box.
- **`autotune=True`**: runs `ScheduleAutotuner` internally on first `solve()`, caches the winner across calls, and fails closed if no candidate is numerically valid.
- **Public surface**: core (`OCPBuilder`, `StateView`, `ProblemFormulation`, `OCPGraph`, `OptimizationResult`), symbolic (`SymbolicOcpBuilder`, `SymbolicEdgeConstraint`, `SymbolicDynamics`, `SymbolicImplicitDynamics`, `SymbolicCost`, `SymbolicConstraint`), scheduler (`ScheduleOptimizer`, `ScheduleAutotuner`, `ScheduleDefaults`, `GraphScheduleSummary`).

<details>
<summary><h2>3. Advanced: Scoped Autotuning & Low-Level Primitives</h2></summary>

When targeting a new GPU or problem shape, use `ScheduleAutotuner` with a real **`kCuteDSL.aot.CudaGraphRunner`** replay measurement callback. Candidates exceeding `max_residual` are rejected, and `tune(...)` fails closed with `ValueError` if no candidate is valid:

```python
from moto_cutedsl.optimizers.fused import HardwareSpec, ScheduleAutotuner

tuner = ScheduleAutotuner()

def measure_graph_replay(plan) -> tuple[float, float]:
    # Capture & replay with CudaGraphRunner; return (latency_ms, max_residual)
    ...

best_plan = tuner.tune(
    HardwareSpec(),
    batch_size=4,
    horizon=64,
    nx=32,
    nu=16,
    measure_fn=measure_graph_replay,
    max_residual=1e-8,
)
import json
from pathlib import Path

Path("schedules.json").write_text(json.dumps(tuner.to_dict(), indent=2), encoding="utf-8")
tuner.from_dict(json.loads(Path("schedules.json").read_text(encoding="utf-8")))
```

## 4. Core Primitives & Hot-Path Rules

- **Fused FP64 `SymmetricLdltKernel`** (`n <= 64`, fail closed otherwise): single-launch SMEM-resident `A = L D L^T` + parallel multi-RHS solve (supports SPD and negative-pivot symmetric indefinite matrices). Register via `SymmetricLdltSolver.set_fused_solver(...)`.
- **`ParallelAffineScan`** (`O(log T)` associative doubling): shared single source of truth used by `PlainLinearRollout.recover` and `NullSpaceProjection` (`range_space_particular`, `apply_null_space_basis`). Controlled by `ScheduleOptimizer.plan_recurrence(...)` (`"sequential"`, `"parallel_scan"`, `"fused_with_bce"`).
- **Polymorphic `BCE`/`Hybrid` Fusion**: `BlockCyclicElimination` and `HybridRiccatiBceBackwardPass` implement `handles_nonzero_residuals() -> True`; `NullSpaceProjection.solve_reduced_nullspace(..., record_residuals=False)` fuses directly with zero separate prefix scan, zero gradient shift, and **zero `.item()` sync** inside CUDA Graph capture (`syncs == 0`).
- **Batched `NullSpaceProjection`**: `normalize_edges` and adjoint `J_dst^{-T}` are batched into **2** `backend.solve` calls total (instead of `2 * T`), while symmetric solves route through `SymmetricLdltSolver`.
- **Compiled Hot-Path Guard**: `CompiledPipelineGuard.require_compiled_func(...)` and `LqOptimizer.run_compiled(...)` reject bare per-node Python callbacks with `ViolationError`.

## 5. Core Optimization Workflow

```python
from moto_cutedsl.constraint_handling import ConstraintHandlingSpec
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

Access results strictly through `moto_cutedsl.optimizers.results` (`result.node(name)`, `result.batch_item(b)`, `result.metrics`).

</details>

## 6. End-to-End RTX 4090 `CudaGraphRunner` Replay Benchmarks (`syncs == 0`)

Full captured pipeline: `stationarity (B*T) → condense (B*T) → NullSpaceProjection + SymmetricLdltKernel (FP64) → backward pass → ineq (ds,dz) → PlainLinearRollout (ParallelAffineScan) → SqpIpmKernel`.

| `B` | `T` | `nx` | `nu` | Best Mode | `e2e_ms` | vs `P=1` | `ops` | `eq_res` | `stat_res` |
|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|
| 4 | 64 | 8 | 4 | `BCE` | **0.854** | **6.43×** | 127 | `3.42e-12` | `1.35e-13` |
| 4 | 128 | 8 | 4 | `BCE` | **1.073** | **9.20×** | 136 | `1.25e-11` | `3.27e-13` |
| 4 | 256 | 8 | 4 | `BCE` | **1.569** | **11.87×** | 145 | `2.17e-11` | `9.95e-13` |
| 4 | 64 | 16 | 8 | `BCE` | **1.151** | **4.59×** | 127 | `2.14e-12` | `7.82e-14` |
| 4 | 64 | 32 | 16 | **`Hybrid (P=32)`** | **2.346** | **3.71×** | 158 | `1.36e-12` | `4.97e-13` |

Per-stage breakdown (`B=4, T=256, nx=8, nu=4, BCE`):
`stationarity 0.044 ms` · `condense 0.243 ms` · `solve (BCE+LDLT) 0.982 ms (62.5%)` · `ineq (ds,dz) 0.125 ms` · `linear rollout 0.176 ms` · `SqpIpmKernel 0.002 ms`.

## 7. Verification Commands

```bash
# Full sealed-module gate (ruff + basedpyright --strict + AST/ownership + CrossHair + pytest + audit + tach):
uv run --no-sync kcutedsl check --strict-ci

# CPU-only tests (mirrors GPU-less GitHub Actions CI):
uv run --no-sync pytest -m "not cuda" -q

# Live RTX 4090 GPU tests:
uv run --no-sync pytest -m cuda -q
```

## 8. TODO / Roadmap

- **Completed**
  - [x] Fully sealed `src/moto_cutedsl` (`enforced_modules = ["src/moto_cutedsl"]`), zero `torch` imports
  - [x] Orthogonal `ConstraintHandlingSpec` (`.nullspace_ipm()`, `.pmm()`, `.implicit_pdipm()`, `.piqp()`) + `ParamUpdate` (`BarrierUpdate`, `PmmParamUpdate`, `PiqpParamUpdate`)
  - [x] Vectorized `(B*T)` `BlockCyclicElimination`, 3-stage `(B*P)` `HybridRiccatiBceBackwardPass`, & `BackwardPassFactory`
  - [x] Fused FP64 `SymmetricLdltKernel` (`n <= 64`, negative pivots supported, fail closed)
  - [x] Shared `O(log T)` `ParallelAffineScan` + polymorphic `handles_nonzero_residuals()` `BCE`/`Hybrid` fusion
  - [x] `CompiledStageFunc` / `CompiledPipelineGuard` & `LqOptimizer.run_compiled(...)`
  - [x] `ScheduleDefaults`, `nu`-aware `ScheduleOptimizer`, & `ScheduleAutotuner` with JSON cache
- **Open (GitHub Issues `#1`–`#4`)**
  - [ ] `#1` Zero-order 2×2 function taxonomy
  - [ ] `#2` Native CasADi / CuSADi2 modeling integration
  - [ ] `#3` JVP / Gauss-Newton HVP kernels
  - [ ] `#4` Adaptive Hessian regularization strategy

## Cache Persistence (`scripts/cache_io.py`)

To persist `autotuner`, `plan_graph`, and `cusadi2_plans` across restarts without introducing `json`/`pathlib` inside sealed `src/moto_cutedsl/`:

```python
from scripts.cache_io import load_cache_bundle, save_cache_bundle

save_cache_bundle("~/.cache/moto_cutedsl/bundle.json", autotuner=tuner, cusadi2_plans=plans)
counts = load_cache_bundle("~/.cache/moto_cutedsl/bundle.json", autotuner=tuner)
```

See [API.md](API.md), [ARCHITECTURE.md](ARCHITECTURE.md), and [SCHEDULING_DESIGN.md](SCHEDULING_DESIGN.md) for full details.
