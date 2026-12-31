# `moto_cutedsl` User Guide

`moto_cutedsl` is a sealed, zero-config batched trajectory optimization & dense KKT solver framework built on **`kCuteDSL`** (`enforced_modules = ["src/moto_cutedsl"]`). Every sealed runtime path contains zero `import torch`, zero `json`/`pathlib`, zero bare `cute.compile`, and zero top-level `import casadi`.

## 1. Installation

```bash
uv sync
```

Optional CasADi support (for direct symbolic NLP modeling):

```bash
uv pip install casadi
```

## 2. Zero-Config Declarative `FactorGraph` (Moto Style)

`FactorGraph` exposes a clean, handle-based declarative API modeled after Moto — **no** runtime bootstrap, **no** `compiler=` / `backend=` / `stream=` plumbing, and **no** string dict indexing:

```python
from moto_cutedsl import FactorGraph

# 1. Dense batched SPD (FEM / QP)
g = FactorGraph("fem_spd", batch_size=4)
u = g.sym("u", 70)
g.minimize(0.5 * u.T @ A @ u - u.T @ b)
sol = g.compile().solve()
u_val = sol(u)  # (4, 70)
```

- `g.sym(name, init_or_dim=None, **subfields)` infers dimensions from an `int`, `VariableSpec`, GPU tensor `x0` (`x0.shape[-1]`), or keyword subfield lengths (`g.sym("x", q=29, v=29, p=12)`).
- `g.syms(name, count, init_or_dim=None, **subfields)` declares a sequence supporting `xs[i]`, `xs[:-1]`, `xs[1:]`, `xs.q`, `xs[2].v`, and `xs[:-1].q`.
- `g.add_node(name, vars=(x, u))` groups declared symbols into a named Moto-style graph node.
- `g.compile(hw=..., config=..., autotune=...)` infers the topology (`single_dense_spd`, `tridiagonal_chain`, `hetero_block_forest`, `stage_ocp_chain`, or `symbolic_nlp`), picks the optimal kernel plan from `HardwareSpec`, and AOT-compiles via `kCuteDSL.aot.AotCompiler`.
- `CompiledFactorGraph.solve(x0=..., stream=...)` isolates its runner bindings per call (safe across multiple graphs and CUDA streams) and preserves `SYNCS=0` inside `kCuteDSL.aot.CudaGraphRunner`.

## 3. Per-Factor `hessian="gauss_newton" | "exact"` & `SolverConfig`

Control Hessian mode per cost or per constraint, with global defaults and tolerances in `SolverConfig`:

```python
from moto_cutedsl import ConstraintHandlingSpec, SolverConfig

cfg = SolverConfig(
    default_hessian="gauss_newton",  # "gauss_newton" | "exact"
    tol=1e-5,
    eq_tol=1e-5,
    stat_tol=1e-6,
    max_iters=20,
    primal_reg=0.0,
    dual_reg=0.0,
    ir_iters=1,
    precision_mode="mixed_fp32_ir",  # "mixed_fp32_ir" | "fp32" | "fp64"
    constraint_handling=ConstraintHandlingSpec.nullspace_ipm(),  # .pmm() | .implicit_pdipm() | .piqp()
    globalization=FilterLineSearchGlobalization(),  # MeritBacktrackGlobalization() | TrustRegionGlobalization() | None
    rollout=NonlinearClosedLoopRollout(),  # ProjectedLinearRollout() | PlainLinearRollout() | NonlinearOpenLoopRollout() | SimultaneousStepRollout() | None
)
```

- `g.minimize(expr, *, vars=None, hessian=None, name=None, least_squares=False) -> FactorNode`
  - `hessian="gauss_newton"`: uses `H = J_r^T J_r` for vector residuals (`least_squares=True` or vector expressions).
  - `hessian="exact"`: includes the full second-order residual term `J_r^T J_r + Σ r_i ∇²r_i`.
- `g.subject_to(constraint, *, vars=None, hessian=None, handling=None, name=None) -> FactorConstraint`
  - `hessian="gauss_newton"`: omits second-order constraint curvature `λ^T ∇²c`.
  - `hessian="exact"`: includes exact Lagrangian curvature `λ^T ∇²c`.
  - `handling`: optional per-constraint override (`EqualityHandling | ConstraintHandlingSpec` for equalities, `InequalityHandling | ConstraintHandlingSpec` for inequalities) enabling mixed handling in the same graph (e.g., `NullSpaceProjection()` + `PmmInequality()` + `ImplicitIpm(GondzioBarrier())`).
- Passing `hessian=None` inherits `config.default_hessian`. Invalid strings or negative tolerances/regularizations fail closed with `ValueError`.
- **Zero-blacklist polymorphic `ParamUpdate` / `BarrierUpdate` hierarchy** (illegal combos such as monotone + Mehrotra are unrepresentable):
  - `MonotoneBarrier(kappa_mu=0.2, theta_mu=1.5, kappa_eps=10.0, mu_min=1e-8)`: classic IPOPT / Fiacco-McCormick continuation (`uses_mehrotra() -> False`, GPU-side `E_mu`).
  - `AdaptiveLoqoBarrier(mu_shrink=0.2, barrier_factor=0.2, mu_min=1e-8)`: LOQO proportional adaptive shrink.
  - `MehrotraBarrier(mu_shrink=0.2, barrier_factor=0.2, mu_min=1e-8)`: Mehrotra predictor-corrector (`0` extra factorizations).
  - `GondzioBarrier(max_corrections=2, beta_min=0.1, beta_max=10.0, gamma_mcc=0.1)`: Gondzio Multiple Centrality Corrections (MCC) on top of Mehrotra (`0` extra factorizations).
  - `PmmParamUpdate` (peer to `BarrierUpdate`) drives `PmmInequality` via `ConstraintHandlingSpec.pmm(param_update=...)`.
  - `PiqpParamUpdate` (peer to `BarrierUpdate`) drives `PiqpInequality` via `ConstraintHandlingSpec.piqp(param_update=...)` with coupled `(rho, delta, mu, sigma)` contraction.

## 4. Direct CasADi Compatibility (Zero `.sx()`!)

When `casadi` is installed, `g.sym(...)` lazily returns a multiple-inheritance subclass `_CasadiFactorVar(FactorVar, ca.SX)` (and `x.theta` returns `_CasadiFieldVar(FactorFieldVar, ca.SX)`). Pass variables directly to `ca.sin`, `ca.cos`, `ca.vertcat`, `ca.dot`, and GPU tensors alike:

```python
import casadi as ca
from moto_cutedsl import FactorGraph, SolverConfig

g = FactorGraph("nls_and_con")
theta = g.sym("theta", 1)
y = g.sym("y", 1)
n0 = g.add_node("state", vars=(theta, y))

r = ca.vertcat(ca.sin(theta) - 0.3, ca.cos(theta) - 0.2, y - 0.5)
g.minimize(r, vars=(theta, y), hessian="gauss_newton", least_squares=True, name="nls_r")
c = g.subject_to(y - 0.3 * ca.sin(theta) == 0, vars=(theta, y), hessian="exact", name="sin_eq")

compiled = g.compile(config=SolverConfig(tol=1e-9, eq_tol=1e-9, stat_tol=1e-9, max_iters=60))
sol = compiled.solve(x0=[0.7, 0.0])

assert sol.converged
print(sol(theta), sol.get(y), sol[n0, y], sol.dual(c), sol.residual(c))
```

Attribute sub-symbols work the same way:

```python
g = FactorGraph("attr_con")
x = g.sym("x", a=1, b=1)
g.minimize(0.5 * ((x.a - 1.0) ** 2 + (x.b - 2.0) ** 2), hessian="exact")
c = g.subject_to(x.b - 0.3 * ca.sin(x.a) == 0, hessian="exact")
sol = g.compile(config=SolverConfig(tol=1e-9, eq_tol=1e-9, stat_tol=1e-9)).solve(x0=[0.5, 0.5])
state = sol.state_view(x)
```

## 5. Symbolic Handle Retrieval (`FactorSolution`)

Zero string keys required:

| Expression | Result |
|---|---|
| `sol(v)` / `sol.get(v)` / `sol[v]` | Solved tensor/values for `FactorVar` `v` |
| `sol(x.q)` / `sol.get(x.q)` / `sol[x.q]` | Sub-symbol slice for named kwarg `q=...` |
| `sol(xs.q)` / `sol(xs[2].v)` / `sol(xs[:-1].q)` | Sequence / index / slice sub-symbol |
| `sol[n0, v]` / `sol.get(n0, v)` | Moto-style `(node, var)` lookup |
| `sol.state_view(x)` | `StateView` bound directly to `x`'s flat buffer |
| `sol.node_state_view(n0)` | `StateView` over variables grouped in `g.add_node(...)` |
| `sol(c)` / `sol.dual(c)` / `sol[c]` | Lagrange multiplier `λ` for constraint `c` |
| `sol.residual(c)` | Evaluated residual for constraint `c` |
| `sol.converged`, `sol.iterations`, `sol.max_eq_residual`, `sol.max_stat_residual` | Convergence diagnostics |

## 6. Factor Graph Traversal & Mermaid Export

Every `FactorGraph` is inspectable as a bipartite variable/factor graph:

- Properties: `g.nodes`, `g.factors`, `g.edges`
- Container protocol: `len(g)`, `iter(g)`, `v in g`, `g.node(name)`
- Neighborhood: `g.neighbors(v)`, `g.incident_factors(v)`, `g.degree(v)`
- Algorithms: `g.bfs(start)`, `g.dfs(start)`, `g.connected_components()`
- Visualization: `g.to_mermaid()` (returns Mermaid flowchart markup)

## 7. Vectorized OCP Chains, Mixed Constraints & Native 3D SOCP

- **Mixed per-constraint `FactorGraph` with native 3D Lorentz friction cones (`SocpConeHandling`)**:
  ```python
  from moto_cutedsl import (
      FactorGraph,
      GondzioBarrier,
      ImplicitIpm,
      MeritBacktrackGlobalization,
      NullSpaceProjection,
      SocpConeHandling,
      SolverConfig,
  )

  g = FactorGraph("go2_socp_mixed", batch_size=batch)
  xs = g.syms("x", T + 1, 12)
  us = g.syms("u", T, 12)
  g.minimize(0.5 * (xs[:-1].T @ Q @ xs[:-1]) + 0.5 * (us.T @ R @ us))
  g.subject_to(xs[0] == x0, name="init")
  g.subject_to(A @ xs[:-1] + B @ us - xs[1:] == 0, handling=NullSpaceProjection(), name="dyn")
  # Exact radial friction cone sqrt(fx^2 + fy^2) <= mu * fz (c_socp @ u = (-mu*fz, -fx, -fy))
  g.subject_to(c_socp @ us <= 0.0, handling=SocpConeHandling(cone_dims=(3, 3)), name="fric_socp")
  g.subject_to(c_tau @ us + b_tau <= 0.0, handling=ImplicitIpm(barrier=GondzioBarrier(2)), name="tau")

  cfg = SolverConfig(tol=1e-5, eq_tol=1e-5, stat_tol=1e-4, globalization=MeritBacktrackGlobalization())
  sol = g.compile(config=cfg).solve()
  ```
  Constrained `FactorGraph` objects compile automatically to `CompiledConstrainedGraph`, and **both `CompiledConstrainedGraph.solve()` and `LqOptimizer.solve()`** auto-wire the universal pre-stacked AOT `SYNCS=0` pipeline (`AotFusedIpm*F64Kernel` + `AotSymmetricLdltF64Kernel` + `AotTwistedBtKernel`) across all presets (`Monotone`, `LOQO`, `Mehrotra`, `Gondzio(2)`, `PMM`, `PIQP`, `SOCP`, `Composite`).

- **Vectorized OCP chain** (zero Python stage loops):
  ```python
  g = FactorGraph("g1_ocp", batch_size=128)
  xs = g.syms("x", T + 1, 70)
  us = g.syms("u", T, 29)
  g.minimize(0.5 * xs[:-1].T @ q_s @ xs[:-1] + xs[:-1].T @ gx_s)
  g.minimize(0.5 * us.T @ r_s @ us + us.T @ gu_s + xs[:-1].T @ m_s @ us)
  g.minimize(0.5 * xs[-1].T @ q_term @ xs[-1] + xs[-1].T @ gx_term)
  g.subject_to(j_dst @ xs[1:] + j_src @ xs[:-1] + j_u @ us + res_e == 0)
  g.subject_to(xs[0] == x_init)
  sol = g.compile().solve()
  ```
- **Heterogeneous multi-robot fleets**: simply declare variables with distinct dims (`g.sym("r0", 70)`, `g.sym("r1", 171)`, ...) and add `g.minimize(...)` per robot; `ScheduleOptimizer.plan_dispatch` automatically routes skewed fleets through `PersistentHeteroLdltF32Kernel` (LPT `atomicAdd` refill) and saturated large fleets through bucketed `SmemLdltF32Kernel`.

## 8. Cross-Hardware Calibration & Autotuning

Calibrate a new GPU once and persist the profile outside sealed `src/`:

```bash
uv run --no-sync python scripts/calibrate_hardware.py --tune --out hw_profile.json
```

Load and pass it into `compile(...)`:

```python
import json
from pathlib import Path
from moto_cutedsl import FactorGraph, HardwareSpec

hw = HardwareSpec.from_dict(json.loads(Path("hw_profile.json").read_text()))
sol = g.compile(hw=hw, autotune=True).solve()
```

To persist autotuner tables and `Cusadi2` plan caches across restarts:

```python
from scripts.cache_io import load_cache_bundle, save_cache_bundle

save_cache_bundle("~/.cache/moto_cutedsl/bundle.json", autotuner=tuner, cusadi2_plans=plans)
counts = load_cache_bundle("~/.cache/moto_cutedsl/bundle.json", autotuner=tuner)
```

## 9. Verification Commands

> **Zero-refactorization Mehrotra & IR**: `ImplicitIpm` (Mehrotra predictor-corrector) automatically reuses predictor factorization across the corrector via `factor_and_solve_blocks` / `solve_blocks_with_factors` (`0` refactorization solves across `RiccatiBackwardPass`, `BlockCyclicElimination`, and `HybridRiccatiBceBackwardPass`, **`1.87×`** faster on RTX 4090 `CudaGraphRunner`).

```bash
# Full sealed-module CI gate (index + ruff + basedpyright + ownership + CrossHair + pytest + audit + tach):
uv run --no-sync kcutedsl check --strict-ci

# Declarative FactorGraph GPU tests:
uv run --no-sync pytest tests/test_factor_graph_api_gpu.py -v
```

See [ARCHITECTURE.md](ARCHITECTURE.md), [SCHEDULING_DESIGN.md](SCHEDULING_DESIGN.md), and [API.md](API.md) for details.
