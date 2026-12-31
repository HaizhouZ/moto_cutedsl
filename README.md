# `moto_cutedsl`

[![License: MITNC-1.1](https://img.shields.io/badge/License-MITNC--1.1-blue.svg)](LICENSE)

Agentic-optimized batched trajectory optimization & dense KKT solver collection built on **`kCuteDSL`** with a 100% sealed `src/moto_cutedsl` package (`enforced_modules = ["src/moto_cutedsl"]`), zero-config declarative Moto-style **`FactorGraph`** (`sym`/`syms`/`add_node`/`minimize`/`subject_to`/`compile().solve()`), mixed per-constraint `handling=` (including native 3D Lorentz **`SocpConeHandling`**), lazy multiple-inheritance **CasADi `SX`** compatibility (zero `.sx()`!), per-factor `hessian="gauss_newton" | "exact"`, **`SolverConfig`**, and **66 `@aot_kernel` CuTe DSL GPU kernels** (`63` fused incl. `17` unified factor-reusing/Schur/RHS/primal/KKT-IR + `3` FP64 3D SOCP + `2` SQP incl. `AotSqpIpmF64Kernel` + `1` symbolic; `SYNCS=0` CUDA Graph replay).

## Quick Start (Zero Config, Moto-Style Handle API)

```python
import casadi as ca
from moto_cutedsl import FactorGraph, SolverConfig

# 1. Pure GPU dense SPD — zero runtime bootstrap, zero compiler/backend/stream plumbing
g = FactorGraph("fem_spd", batch_size=4)
u = g.sym("u", 70)
g.minimize(0.5 * u.T @ A @ u - u.T @ b)
sol = g.compile().solve()
u_sol = sol(u)

# 2. Direct CasADi nonlinear NLP — FactorVar inherits ca.SX lazily (zero .sx()!)
g_nl = FactorGraph("nl_pendulum")
theta = g_nl.sym("theta", 1)
y = g_nl.sym("y", 1)
n0 = g_nl.add_node("state", vars=(theta, y))

r = ca.vertcat(ca.sin(theta) - 0.3, ca.cos(theta) - 0.2, y - 0.5)
g_nl.minimize(r, vars=(theta, y), hessian="gauss_newton", least_squares=True)
c = g_nl.subject_to(y - 0.3 * ca.sin(theta) == 0, vars=(theta, y), hessian="exact")

cfg = SolverConfig(tol=1e-9, eq_tol=1e-9, stat_tol=1e-9)
sol_nl = g_nl.compile(config=cfg).solve(x0=[0.7, 0.0])

# Moto-style handle & StateView retrieval (zero string dict keys!)
th_val = sol_nl(theta)
y_val = sol_nl[n0, y]
lam_c = sol_nl.dual(c)
res_c = sol_nl.residual(c)
state = sol_nl.node_state_view(n0)
```

For lower-level optimal control graph construction, `OCPBuilder` remains fully supported alongside `FactorGraph`.

## Verified RTX 4090 End-to-End Benchmarks (`CudaGraphRunner`, `SYNCS=0`)

| Scenario | Shape | `e2e_ms` | Throughput / Unit | Peak VRAM | Notes |
|---|---|---:|---:|---:|---|
| **Universal Stacked AOT (`Go2` all 9 presets)** | `B=32, T=8` (`Monotone`/`LOQO`/`Mehrotra`/`Gondzio`/`PMM`/`PIQP`) | **`0.207–0.475 ms`** | **`8.29×–13.42×` vs FP64** | — | Unified `AotSmemBucketFactorF64` + `AotFusedSchurScatterF64` + `AotTwistedBtFactor/RhsOnlyF64` |
| **Native 3D SOCP (`Go2` / `G1`)** | `Go2 B=1..32, T=8` / `G1 B=1..32, T=16` | **`0.300–0.326 ms`** / **`0.853–1.229 ms`** | **`7–8 iters` (6/6 PASS)** | — | `2.1–2.3 ms` / `6.8–9.8 ms` total, `rv <= 2.3e-07` |
| **`g1_29dof` (constrained IPM)** | `B=32, T=16, nx=70, nu=29` | **`6.256 ms`** | **`3.80×` vs `23.775 ms`** | — | `AotSmemBucketFactorNarrow` + `AotFusedSchurScatter` + `AotTwistedBtFactor/RhsOnly` + `AotKktResidualF64` |
| **`tiny_mpc` (constrained IPM)** | `B=128, T=16, nx=4, nu=2` | **`0.571 ms`** | **`4.5 µs/sys`** | — | `AotSmemBucketFactorNarrow` + `AotPersistentBcr` + `AotBceAssembleRhs/RecoverPrimalF32` |
| **`g1_29dof`** (`solve_stacked`) | `B=128, T=100, nx=70, nu=29` | **`42.3 ms`** | **`23.7 Hz` (`0.330 ms/r`)** | **`5.34 GB`** | `SmemLdltF32Kernel` + `TwistedBlockThomas` (`P=2`) |
| **`g1_dex_53dof`** (`solve_stacked`) | `B=128, T=100, nx=118, nu=53` | **`155.0 ms`** | **`6.5 Hz` (`1.211 ms/r`)** | **`15.19 GB`** | `3xTF32_M` MMA `m16n8k8` wide trailing TRSM |
| **Dense FEM `3D_H8_Elast`** | `B=128, n=3000` (FP32) | **`143.2 ms`** | **`2.16×` vs `cuSOLVER`** | — | `BlockedLdltKernel` (`nb=128`), **`0` PyTorch nodes** |
| **Dense FEM `3D_H8_Poiss`** | `B=128, n=1000` (FP32) | **`11.0 ms`** | **`1.28×` vs `cuSOLVER`** | — | `BlockedLdltKernel`, **`0` PyTorch nodes** |
| **Tiny MPC (`tiny_mpc`)** | `B=16/128, M=17, nx=4` | **`0.062 ms`** | **`16,000+ Hz`** | — | `PersistentBcrF32Kernel` (**`1` Graph node**) |
| **Hetero Fleet (`LPT`)** | `N=256` (`n=70..171`) | **`1.16 ms`** | **`1.98×` vs 4-Bucket** | **`39 MB`** | `PersistentHeteroLdltF32Kernel` (`atomicAdd` refill) |

## Documentation

- User Manual: [docs/USER_GUIDE.md](docs/USER_GUIDE.md)
- Benchmarks & Reproduction CLI: [docs/BENCHMARKS.md](docs/BENCHMARKS.md)
- API Reference: [docs/API.md](docs/API.md)
- Architecture & Auto-Generated Module Graph: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)
- Scheduling, Cross-Hardware Dispatch & Autotuning: [docs/SCHEDULING_DESIGN.md](docs/SCHEDULING_DESIGN.md)
- Governance & Domain Rules: [AGENTS.md](AGENTS.md)

## Quick Verification

```bash
uv run --no-sync kcutedsl check --strict-ci
```

## Attribution

The minimal pure-Python CasADi `SXFunction` → `SerialProgram` / `LevelPlan` extractor in [`src/moto_cutedsl/symbolic/_vendor_cusadi2/`](src/moto_cutedsl/symbolic/_vendor_cusadi2/NOTICE.md) is vendored from [`johnviljoen/cusadi2`](https://github.com/johnviljoen/cusadi2) (commit `2c54db97d4f64263601cc157060e77724b26faa3`) under the [MIT License](src/moto_cutedsl/symbolic/_vendor_cusadi2/LICENSE).

The agentic kernel optimization harness under [`tools/ako/`](tools/ako/LICENSE) is adapted from [`TongmingLAIC/AKO4ALL`](https://github.com/TongmingLAIC/AKO4ALL) under the [MIT License](tools/ako/LICENSE).

## License

Licensed under [MITNC-1.1](LICENSE).
