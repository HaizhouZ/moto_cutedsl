# `moto_cutedsl` Benchmarks

All headline GPU timings below are measured end-to-end on a live **NVIDIA GeForce RTX 4090** (`CC 8.9`, `128` SMs, `47.37 GiB` VRAM, `PyTorch 2.8.0+cu128`, `CUDA 12.8`) using **`kCuteDSL.aot.CudaGraphRunner`** replay with **`SYNCS = 0`** and CUDA Event timing after warmup.

## Reproduce

```bash
# Run all suites (ipm, bcr, hetero, fem)
uv run --no-sync python benchmarks/run_all.py --suite all

# Individual suites (universal stacked AOT across ALL 9 presets + native 3D SOCP + hardware)
uv run --no-sync python benchmarks/bench_ipm_friction_cone.py --mode unified --markdown
uv run --no-sync python benchmarks/bench_ipm_friction_cone.py --mode socp --markdown
uv run --no-sync python benchmarks/bench_ipm_friction_cone.py --mode hardware --markdown
uv run --no-sync python benchmarks/bench_ipm_friction_cone.py --mode baseline --markdown
uv run --no-sync python benchmarks/run_all.py --suite ipm --markdown
uv run --no-sync python benchmarks/run_all.py --suite bcr
uv run --no-sync python benchmarks/run_all.py --suite hetero
uv run --no-sync python benchmarks/run_all.py --suite fem
```

---

## 1. Universal Stacked AOT CuTeDSL Pipeline (`SYNCS=0` — ALL 9 Presets + SOCP)

The pre-stacked zero-`T`-loop AOT pipeline (**4 fused FP64 IPM/KKT CuTeDSL kernels** + **17 unified factor-reusing / fused Schur-scatter / RHS-assembly / primal-recovery / KKT-IR kernels**: `AotSmemBucketFactor{Narrow,Wide,F64}`, `AotFusedSchurScatter{F32,F64}`, `AotSmemLdltFactor/RhsOnlyF32`, `AotSymmetricLdltFactor/RhsOnlyF64`, `AotTwistedBtFactor/RhsOnly` FP32 & FP64, `AotBceAssembleRhs/RecoverPrimal` FP32 & FP64, `AotKktResidualF64`, plus `AotPersistentBcrKernel` for `nx <= 8`, auto-wired via `_AotBceRunnerScope` in both `CompiledConstrainedGraph.solve()` and `LqOptimizer.solve()`) is the **universal execution standard** across **every** constraint-handling preset (`Monotone`, `LOQO`, `Mehrotra`, `Gondzio(2)`, `PMM`, `PIQP`, `SOCP`, `Composite`) — **sharing the exact same engine as unconstrained `solve_stacked`**.

### All-9-Preset Universal Matrix (`Go2 B=32 T=8`, `FilterLineSearchGlobalization`, `SYNCS=0`)

| Scenario | `B` | `T` | Preset | Unfused FP64 (`ms`) | **Universal AOT (`ms`)** | **Speedup** | `conv` | `iters` | `eq` | `compl` | `stat` |
|---|---:|---:|---|---:|---:|---:|:---:|---:|---:|---:|---:|
| `Go2` | 32 | 8 | `nullspace_monotone` | 2.776 | **0.252** | **11.03×** | PASS | 13 | `3.1e-13` | `5.1e-06` | `7.4e-13` |
| **`Go2`** | **32** | **8** | **`nullspace_loqo`** | 2.777 | **0.207** | **13.42×** | PASS | 11 | `3.3e-13` | `3.9e-06` | `8.1e-13` |
| `Go2` | 32 | 8 | `nullspace_mehrotra` | 3.172 | **0.296** | **10.71×** | PASS | 11 | `3.1e-13` | `1.4e-06` | `1.0e-07` |
| `Go2` | 32 | 8 | `nullspace_gondzio2` | 3.933 | **0.475** | **8.29×** | PASS | 11 | `2.9e-13` | `1.3e-06` | `4.2e-08` |
| `Go2` | 32 | 8 | `implicit_monotone` | 2.776 | **0.252** | **11.04×** | PASS | 13 | `3.1e-13` | `5.1e-06` | `7.4e-13` |
| `Go2` | 32 | 8 | `implicit_mehrotra` | 3.172 | **0.296** | **10.73×** | PASS | 11 | `3.1e-13` | `1.4e-06` | `1.0e-07` |
| `Go2` | 32 | 8 | `implicit_gondzio2` | 3.934 | **0.474** | **8.29×** | PASS | 11 | `2.9e-13` | `1.3e-06` | `4.2e-08` |
| **`Go2`** | **32** | **8** | **`pmm`** | 2.779 | **0.207** | **13.42×** | PASS | 11 | `3.8e-10` | `3.9e-06` | `9.4e-10` |
| `Go2` | 32 | 8 | `piqp` | 3.176 | **0.296** | **10.74×** | PASS | 11 | `3.1e-09` | `1.4e-06` | `1.0e-07` |

### Horizon & Batch Scaling (All 81 / 81 PASS — Representative `Mehrotra` / `Gondzio(2)` / `PMM` / `PIQP` Rows)

| Scenario | `B` | `T` | Preset | Unfused FP64 (`ms`) | **Unified AOT (`ms`)** | **Speedup** | `iters` | `eq` | `compl` | `stat` |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `Go2` | 1 | 8 | `pmm` | 2.259 | **0.190** | **11.89×** | 11 | `2.8e-10` | `2.4e-06` | `6.1e-10` |
| `Go2` | 1 | 8 | `nullspace_mehrotra` | 2.554 | **0.274** | **9.33×** | 10 | `8.0e-13` | `7.0e-06` | `4.0e-07` |
| `Go2` | 1 | 8 | `nullspace_gondzio2` | 3.191 | **0.444** | **7.18×** | 10 | `7.6e-13` | `6.4e-06` | `8.4e-07` |
| `Go2` | 4 | 8 | `pmm` | 2.427 | **0.190** | **12.77×** | 11 | `2.8e-10` | `2.4e-06` | `6.4e-10` |
| `Go2` | 4 | 8 | `nullspace_mehrotra` | 2.741 | **0.276** | **9.94×** | 10 | `8.0e-13` | `7.6e-06` | `4.2e-06` |
| `Go2` | 4 | 8 | `nullspace_gondzio2` | 3.378 | **0.450** | **7.51×** | 10 | `7.6e-13` | `6.9e-06` | `5.1e-06` |
| `Go2` | 1 | 32 | `pmm` | 4.100 | **0.386** | **10.62×** | 12 | `1.9e-09` | `6.7e-06` | `1.2e-09` |
| `Go2` | 1 | 32 | `nullspace_mehrotra` | 4.508 | **0.534** | **8.44×** | 11 | `2.1e-12` | `2.5e-06` | `3.9e-11` |
| `Go2` | 1 | 32 | `nullspace_gondzio2` | 5.462 | **0.834** | **6.55×** | 11 | `2.1e-12` | `2.5e-06` | `3.9e-11` |
| `Go2` | 4 | 32 | `pmm` | 4.420 | **0.388** | **11.40×** | 13 | `9.3e-10` | `2.4e-06` | `5.8e-10` |
| `Go2` | 4 | 32 | `nullspace_mehrotra` | 4.921 | **0.539** | **9.13×** | 12 | `5.0e-13` | `3.2e-07` | `1.0e-06` |
| `Go2` | 4 | 32 | `nullspace_gondzio2` | 6.022 | **0.841** | **7.16×** | 12 | `5.0e-13` | `3.2e-07` | `1.0e-06` |
| **`Go2`** | **32** | **32** | **`pmm`** | 5.875 | **0.573** | **10.25×** | 13 | `9.3e-10` | `2.4e-06` | `6.4e-10` |
| **`Go2`** | **32** | **32** | **`piqp`** | 6.358 | **0.734** | **8.66×** | 12 | `1.4e-08` | `3.5e-06` | `1.2e-06` |
| `Go2` | 32 | 32 | `nullspace_gondzio2` | 7.996 | **1.048** | **7.63×** | 12 | `1.1e-12` | `2.2e-06` | `1.0e-06` |
| `G1` | 1 | 16 | `pmm` | 5.137 | **0.676** | **7.60×** | 12 | `1.7e-10` | `2.0e-06` | `5.1e-10` |
| `G1` | 1 | 16 | `nullspace_mehrotra` | 5.514 | **0.847** | **6.51×** | 11 | `3.8e-13` | `3.1e-06` | `5.2e-09` |
| `G1` | 1 | 16 | `nullspace_gondzio2` | 6.390 | **1.193** | **5.36×** | 10 | `6.4e-13` | `7.5e-06` | `5.0e-07` |
| `G1` | 4 | 16 | `pmm` | 5.556 | **0.681** | **8.16×** | 12 | `2.2e-10` | `2.0e-06` | `5.1e-10` |
| `G1` | 4 | 16 | `nullspace_mehrotra` | 5.997 | **0.854** | **7.02×** | 11 | `5.6e-13` | `3.1e-06` | `2.6e-06` |
| `G1` | 4 | 16 | `nullspace_gondzio2` | 6.862 | **1.203** | **5.70×** | 11 | `5.5e-13` | `3.0e-06` | `2.8e-06` |
| **`G1`** | **32** | **16** | **`pmm`** | 7.004 | **1.032** | **6.79×** | 12 | `3.8e-10` | `3.2e-06` | `7.2e-10` |
| **`G1`** | **32** | **16** | **`piqp`** | 8.034 | **1.215** | **6.61×** | 10 | `1.0e-08` | `7.9e-06` | `7.2e-06` |
| `G1` | 32 | 16 | `nullspace_gondzio2` | 9.313 | **1.580** | **5.90×** | 11 | `9.4e-13` | `4.8e-06` | `5.8e-06` |

Standalone fused FP32 IPM kernels (`test_fused_ipm_kernels_gpu.py`, `20/20 PASS`, worst rel err `5.16e-07`):
- `Go2_T32 B=32`: `stat=0.0040 ms | condense=0.0195 ms | rhs_only=0.0029 ms | recover_ftb=0.0077 ms` (**`0.034 ms` total**)
- `G1_T16  B=32`: `stat=0.0043 ms | condense=0.0238 ms | rhs_only=0.0030 ms | recover_ftb=0.0092 ms` (**`0.040 ms` total**)

### Native 3D SOCP Lorentz Cone (`SocpConeHandling`) vs 6-Face Linear Pyramid (`SYNCS=0` Graph)

Executed through the unified stacked AOT pipeline (`run_stacked_socp_graph_step`: `AotFusedIpmStationarityF64Kernel` + **3 native FP64 CuTeDSL 3D SOCP kernels** `AotFusedSocp{Condense,CondenseRhsOnly,RecoverFtb}F64Kernel` + authoritative FP64 state / `AotSqpIpmF64Kernel` + Clarabel/ECOS combined symmetric-cone step size + `FilterLineSearchGlobalization()` — **6 / 6 PASS**):

| Scenario | `B` | `T` | Mode | `ni_stage` | `step_ms` (Graph) | `iters` | `total_est_ms` | `conv` | `radial_viol` | `eq` | `compl` | `stat` |
|---|---:|---:|---|---:|---:|---:|---:|:---:|---:|---:|---:|---:|
| `Go2/pyramid_6face` | 1 | 8 | 6-face pyramid | 24 | **0.524** | 49 | 25.67 | PASS | **`+1.4e-01`** | `6.7e-09` | `1.8e-06` | `7.4e-05` |
| **`Go2/socp_3d`** | 1 | 8 | 3D Lorentz SOCP | 18 | **0.300** | **7** | **2.10** | **PASS** | **`-1.0e-07`** | `1.2e-12` | `5.2e-06` | `7.3e-12` |
| `Go2/pyramid_6face` | 4 | 8 | 6-face pyramid | 24 | **0.532** | 43 | 22.87 | PASS | **`+1.5e-01`** | `6.6e-09` | `1.0e-07` | `2.3e-05` |
| **`Go2/socp_3d`** | 4 | 8 | 3D Lorentz SOCP | 18 | **0.302** | **7** | **2.11** | **PASS** | **`-1.7e-08`** | `1.3e-12` | `5.2e-06` | `2.2e-11` |
| `Go2/pyramid_6face` | 32 | 8 | 6-face pyramid | 24 | **0.620** | 44 | 27.28 | PASS | **`+1.5e-01`** | `6.6e-09` | `1.1e-07` | `2.9e-05` |
| **`Go2/socp_3d`** | 32 | 8 | 3D Lorentz SOCP | 18 | **0.326** | **7** | **2.28** | **PASS** | **`-1.7e-08`** | `1.3e-12` | `8.1e-06` | `2.2e-11` |
| `G1/pyramid_6face` | 1 | 16 | 6-face pyramid | 36 | **1.530** | 62 | 94.88 | PASS | **`+5.0e-01`** | `6.4e-09` | `6.2e-07` | `2.4e-05` |
| **`G1/socp_3d`** | 1 | 16 | 3D Lorentz SOCP | 30 | **0.853** | **8** | **6.82** | **PASS** | **`7.7e-08`** | `2.8e-12` | `1.5e-06` | `1.9e-09` |
| `G1/pyramid_6face` | 4 | 16 | 6-face pyramid | 36 | **1.528** | 42 | 64.17 | PASS | **`+5.4e-01`** | `7.1e-09` | `5.0e-07` | `4.7e-05` |
| **`G1/socp_3d`** | 4 | 16 | 3D Lorentz SOCP | 30 | **0.861** | **8** | **6.89** | **PASS** | **`1.1e-07`** | `3.2e-12` | `2.0e-06` | `1.9e-09` |
| `G1/pyramid_6face` | 32 | 16 | 6-face pyramid | 36 | **2.122** | 37 | 78.50 | PASS | **`+5.6e-01`** | `1.0e-08` | `9.1e-07` | `5.9e-05` |
| **`G1/socp_3d`** | 32 | 16 | 3D Lorentz SOCP | 30 | **1.229** | **8** | **9.83** | **PASS** | **`2.3e-07`** | `3.6e-12` | `3.5e-06` | `1.9e-09` |

### Hardware-Level Dispatch Matrix (`g1_29dof` `ny=99` + `tiny_mpc` `PersistentBcr`, `SYNCS=0` Graph)

| Scenario | `B` | `T` | `nx/nu/ny/ni` | Active Hardware Runners | `step_ms` (Graph) | `iters` | `conv` | `eq` | `compl` | `stat` |
|---|---:|---:|---|---|---:|---:|:---:|---:|---:|---:|
| `g1_29dof` | 1 | 16 | `70/29/99/36` | `AotSmemBucketFactorNarrow` + `AotFusedSchurScatter` + `AotTwistedBtFactor/RhsOnly` + `AotKktResidualF64` | **3.705** | 4 | PASS | `2.1e-15` | `7.1e-08` | `1.3e-08` |
| `g1_29dof` | 4 | 16 | `70/29/99/36` | `AotSmemBucketFactorNarrow` + `AotFusedSchurScatter` + `AotTwistedBtFactor/RhsOnly` + `AotKktResidualF64` | **3.669** | 4 | PASS | `2.1e-15` | `7.1e-08` | `1.3e-08` |
| **`g1_29dof`** | **32** | **16** | `70/29/99/36` | `AotSmemBucketFactorNarrow` + `AotFusedSchurScatter` + `AotTwistedBtFactor/RhsOnly` + `AotKktResidualF64` | **6.256** (`0.196 ms/r`) | 4 | PASS | `2.1e-15` | `7.1e-08` | `1.3e-08` |
| `tiny_mpc` | 1 | 16 | `4/2/6/4` | `AotSmemBucketFactorNarrow` + `AotFusedSchurScatter` + `AotPersistentBcr` + `AotBceAssembleRhs/RecoverPrimalF32` | **0.436** | 5 | PASS | `1.1e-13` | `7.5e-07` | `1.3e-06` |
| `tiny_mpc` | 16 | 16 | `4/2/6/4` | `AotSmemBucketFactorNarrow` + `AotFusedSchurScatter` + `AotPersistentBcr` + `AotBceAssembleRhs/RecoverPrimalF32` | **0.473** | 5 | PASS | `1.1e-13` | `7.5e-07` | `1.3e-06` |
| **`tiny_mpc`** | **128** | **16** | `4/2/6/4` | `AotSmemBucketFactorNarrow` + `AotFusedSchurScatter` + `AotPersistentBcr` + `AotBceAssembleRhs/RecoverPrimalF32` | **0.571** (`4.5 µs/sys`) | 5 | PASS | `1.1e-13` | `7.5e-07` | `1.3e-06` |

---

## 2. Friction-Cone + Torque-Limit IPM (Zero-Blacklist Fair Matrix, Unfused FP64 Baseline, `SYNCS=0`)

**Every** configuration below uses the **exact same `FilterLineSearchGlobalization()`** (zero mixed globalization!) on linearized pyramid friction cones (`mu = 0.6`, 6 faces/foot) + joint torque limits (`|tau| <= tau_max`), `O(1)` normalized deca-Newtons, `BlockCyclicElimination (fp64)`. `GondzioBarrier(max_corrections=2)` executes its **branchless, zero-`.item()`, zero-refactorization MCC solves inside `CudaGraphRunner`** — **81 / 81 PASS**.

### Go2 Stance (`T=8`, `nx=12, nu=12, ni=24`)

| Scenario | `B` | `T` | `nx/nu/ni` | `step_ms` (Graph) | `iters` | `total_est_ms` | `conv` | `eq` | `ineq` | `compl` | `stat` |
|---|---:|---:|---|---:|---:|---:|:---:|---:|---:|---:|---:|
| `Go2/nullspace_monotone` | 1 | 8 | `12/12/24` | **2.324** | 13 | 30.22 | PASS | `5.4e-09` | `-6.4e-05` | `3.8e-06` | `1.3e-05` |
| `Go2/nullspace_loqo` | 1 | 8 | `12/12/24` | **2.308** | 11 | 25.39 | PASS | `5.1e-09` | `-1.3e-05` | `2.4e-06` | `1.2e-05` |
| `Go2/nullspace_mehrotra` | 1 | 8 | `12/12/24` | **2.584** | **9** | 23.26 | PASS | `4.3e-09` | `-4.1e-07` | `7.8e-06` | `2.3e-05` |
| `Go2/nullspace_gondzio2` | 1 | 8 | `12/12/24` | **3.230** | **9** | 29.07 | PASS | `4.3e-09` | `-4.1e-07` | `7.4e-06` | `1.2e-05` |
| `Go2/implicit_monotone` | 1 | 8 | `12/12/24` | **2.284** | 13 | 29.70 | PASS | `5.4e-09` | `-6.4e-05` | `3.8e-06` | `1.3e-05` |
| **`Go2/implicit_mehrotra`** | 1 | 8 | `12/12/24` | **2.584** | **9** | **23.25** | PASS | `4.3e-09` | `-4.1e-07` | `7.8e-06` | `2.3e-05` |
| `Go2/implicit_gondzio2` | 1 | 8 | `12/12/24` | **3.230** | **9** | 29.07 | PASS | `4.3e-09` | `-4.1e-07` | `7.4e-06` | `1.2e-05` |
| `Go2/pmm` | 1 | 8 | `12/12/24` | **2.287** | 11 | 25.15 | PASS | `5.4e-09` | `-1.2e-05` | `2.1e-06` | `1.2e-05` |
| **`Go2/piqp`** | 1 | 8 | `12/12/24` | **2.586** | **9** | **23.27** | PASS | `7.0e-09` | `-4.1e-07` | `7.8e-06` | `1.2e-05` |
| `Go2/nullspace_monotone` | 4 | 8 | `12/12/24` | **2.456** | 13 | 31.93 | PASS | `5.4e-09` | `-3.5e-05` | `3.8e-06` | `2.1e-05` |
| `Go2/nullspace_loqo` | 4 | 8 | `12/12/24` | **2.457** | 11 | 27.02 | PASS | `5.1e-09` | `-6.6e-06` | `2.4e-06` | `2.1e-05` |
| **`Go2/nullspace_mehrotra`** | 4 | 8 | `12/12/24` | **2.776** | **9** | **24.98** | PASS | `4.3e-09` | `-1.7e-07` | `7.8e-06` | `2.3e-05` |
| `Go2/nullspace_gondzio2` | 4 | 8 | `12/12/24` | **3.422** | **9** | 30.80 | PASS | `4.3e-09` | `-1.7e-07` | `7.4e-06` | `1.7e-05` |
| `Go2/implicit_monotone` | 4 | 8 | `12/12/24` | **2.456** | 13 | 31.93 | PASS | `5.4e-09` | `-3.5e-05` | `3.8e-06` | `2.1e-05` |
| **`Go2/implicit_mehrotra`** | 4 | 8 | `12/12/24` | **2.776** | **9** | **24.98** | PASS | `4.3e-09` | `-1.7e-07` | `7.8e-06` | `2.3e-05` |
| `Go2/implicit_gondzio2` | 4 | 8 | `12/12/24` | **3.423** | **9** | 30.80 | PASS | `4.3e-09` | `-1.7e-07` | `7.4e-06` | `1.7e-05` |
| `Go2/pmm` | 4 | 8 | `12/12/24` | **2.458** | 11 | 27.04 | PASS | `5.1e-09` | `-6.6e-06` | `2.4e-06` | `2.1e-05` |
| `Go2/piqp` | 4 | 8 | `12/12/24` | **2.779** | **9** | 25.01 | PASS | `7.2e-09` | `-1.7e-07` | `7.8e-06` | `2.0e-05` |
| `Go2/nullspace_monotone` | 32 | 8 | `12/12/24` | **2.812** | 13 | 36.56 | PASS | `6.3e-09` | `-1.4e-07` | `5.1e-06` | `2.7e-05` |
| `Go2/nullspace_loqo` | 32 | 8 | `12/12/24` | **2.812** | 11 | 30.93 | PASS | `6.7e-09` | `-5.5e-06` | `3.9e-06` | `2.7e-05` |
| `Go2/nullspace_mehrotra` | 32 | 8 | `12/12/24` | **3.214** | 10 | 32.14 | PASS | `5.9e-09` | `-1.1e-07` | `1.4e-06` | `2.7e-05` |
| `Go2/nullspace_gondzio2` | 32 | 8 | `12/12/24` | **3.985** | **9** | 35.86 | PASS | `6.2e-09` | `-1.1e-07` | `8.9e-06` | `2.2e-05` |
| `Go2/implicit_monotone` | 32 | 8 | `12/12/24` | **2.778** | 13 | 36.12 | PASS | `6.3e-09` | `-1.4e-07` | `5.1e-06` | `2.7e-05` |
| `Go2/implicit_mehrotra` | 32 | 8 | `12/12/24` | **3.175** | 10 | 31.75 | PASS | `5.9e-09` | `-1.1e-07` | `1.4e-06` | `2.7e-05` |
| `Go2/implicit_gondzio2` | 32 | 8 | `12/12/24` | **3.934** | **9** | 35.40 | PASS | `6.2e-09` | `-1.1e-07` | `8.9e-06` | `2.2e-05` |
| **`Go2/pmm`** | 32 | 8 | `12/12/24` | **2.779** | 11 | **30.57** | PASS | `6.3e-09` | `-5.5e-06` | `3.9e-06` | `2.7e-05` |
| `Go2/piqp` | 32 | 8 | `12/12/24` | **3.176** | 10 | 31.76 | PASS | `5.9e-09` | `-1.1e-07` | `1.4e-06` | `2.7e-05` |

### Go2 Long Horizon (`T=32`, `nx=12, nu=12, ni=24`)

| Scenario | `B` | `T` | `nx/nu/ni` | `step_ms` (Graph) | `iters` | `total_est_ms` | `conv` | `eq` | `ineq` | `compl` | `stat` |
|---|---:|---:|---|---:|---:|---:|:---:|---:|---:|---:|---:|
| `Go2/nullspace_monotone` | 1 | 32 | `12/12/24` | **4.100** | 15 | 61.50 | PASS | `2.5e-08` | `-1.8e-06` | `5.9e-06` | `4.8e-05` |
| **`Go2/nullspace_loqo`** | 1 | 32 | `12/12/24` | **4.100** | 12 | **49.20** | PASS | `2.3e-08` | `-8.8e-07` | `6.7e-06` | `4.2e-05` |
| `Go2/nullspace_mehrotra` | 1 | 32 | `12/12/24` | **4.510** | 12 | 54.12 | PASS | `2.2e-08` | `2.9e-07` | `3.5e-06` | `4.6e-05` |
| `Go2/nullspace_gondzio2` | 1 | 32 | `12/12/24` | **5.465** | 12 | 65.58 | PASS | `2.2e-08` | `2.9e-07` | `3.5e-06` | `4.6e-05` |
| `Go2/implicit_monotone` | 1 | 32 | `12/12/24` | **4.103** | 15 | 61.54 | PASS | `2.5e-08` | `-1.8e-06` | `5.9e-06` | `4.8e-05` |
| `Go2/implicit_mehrotra` | 1 | 32 | `12/12/24` | **4.507** | 12 | 54.08 | PASS | `2.2e-08` | `2.9e-07` | `3.5e-06` | `4.6e-05` |
| `Go2/implicit_gondzio2` | 1 | 32 | `12/12/24` | **5.467** | 12 | 65.61 | PASS | `2.2e-08` | `2.9e-07` | `3.5e-06` | `4.6e-05` |
| **`Go2/pmm`** | 1 | 32 | `12/12/24` | **4.103** | 12 | **49.23** | PASS | `2.4e-08` | `-8.8e-07` | `6.7e-06` | `4.5e-05` |
| `Go2/piqp` | 1 | 32 | `12/12/24` | **4.511** | 12 | 54.13 | PASS | `3.6e-08` | `9.5e-08` | `3.5e-06` | `3.7e-05` |
| `Go2/nullspace_monotone` | 4 | 32 | `12/12/24` | **4.419** | 15 | 66.29 | PASS | `2.9e-08` | `-1.4e-06` | `7.1e-06` | `5.1e-05` |
| **`Go2/nullspace_loqo`** | 4 | 32 | `12/12/24` | **4.420** | 13 | **57.46** | PASS | `2.8e-08` | `1.9e-07` | `2.4e-06` | `7.5e-05` |
| `Go2/nullspace_mehrotra` | 4 | 32 | `12/12/24` | **4.923** | 13 | 64.00 | PASS | `2.7e-08` | `3.8e-07` | `3.2e-07` | `7.5e-05` |
| `Go2/nullspace_gondzio2` | 4 | 32 | `12/12/24` | **6.026** | 13 | 78.34 | PASS | `2.7e-08` | `3.8e-07` | `3.2e-07` | `7.5e-05` |
| `Go2/implicit_monotone` | 4 | 32 | `12/12/24` | **4.420** | 15 | 66.29 | PASS | `2.9e-08` | `-1.4e-06` | `7.1e-06` | `5.1e-05` |
| `Go2/implicit_mehrotra` | 4 | 32 | `12/12/24` | **4.924** | 13 | 64.01 | PASS | `2.7e-08` | `3.8e-07` | `3.2e-07` | `7.5e-05` |
| `Go2/implicit_gondzio2` | 4 | 32 | `12/12/24` | **6.027** | 13 | 78.35 | PASS | `2.7e-08` | `3.8e-07` | `3.2e-07` | `7.5e-05` |
| **`Go2/pmm`** | 4 | 32 | `12/12/24` | **4.420** | 13 | **57.47** | PASS | `2.8e-08` | `1.9e-07` | `2.4e-06` | `4.5e-05` |
| `Go2/piqp` | 4 | 32 | `12/12/24` | **4.926** | 13 | 64.03 | PASS | `2.7e-08` | `2.9e-07` | `3.2e-07` | `5.5e-05` |
| `Go2/nullspace_monotone` | 32 | 32 | `12/12/24` | **5.507** | 15 | 82.60 | PASS | `2.9e-08` | `-1.2e-06` | `7.1e-06` | `7.9e-05` |
| **`Go2/nullspace_loqo`** | 32 | 32 | `12/12/24` | **5.507** | 13 | **71.59** | PASS | `2.8e-08` | `1.9e-07` | `2.4e-06` | `7.7e-05` |
| `Go2/nullspace_mehrotra` | 32 | 32 | `12/12/24` | **6.354** | 13 | 82.61 | PASS | `3.0e-08` | `3.8e-07` | `3.9e-06` | `7.7e-05` |
| `Go2/nullspace_gondzio2` | 32 | 32 | `12/12/24` | **7.998** | 13 | 103.97 | PASS | `3.0e-08` | `3.8e-07` | `2.4e-06` | `7.7e-05` |
| `Go2/implicit_monotone` | 32 | 32 | `12/12/24` | **5.506** | 15 | 82.60 | PASS | `2.9e-08` | `-1.2e-06` | `7.1e-06` | `7.9e-05` |
| `Go2/implicit_mehrotra` | 32 | 32 | `12/12/24` | **6.355** | 13 | 82.62 | PASS | `3.0e-08` | `3.8e-07` | `3.9e-06` | `7.7e-05` |
| `Go2/implicit_gondzio2` | 32 | 32 | `12/12/24` | **8.000** | 13 | 104.00 | PASS | `3.0e-08` | `3.8e-07` | `2.4e-06` | `7.7e-05` |
| **`Go2/pmm`** | 32 | 32 | `12/12/24` | **5.510** | 13 | **71.63** | PASS | `2.9e-08` | `2.9e-07` | `2.4e-06` | `7.7e-05` |
| `Go2/piqp` | 32 | 32 | `12/12/24` | **6.358** | 13 | 82.65 | PASS | `3.0e-08` | `3.8e-07` | `3.9e-06` | `7.6e-05` |

### G1 29-DoF Dual-Foot Friction Cone + Torque Limits (`T=16`, `nx=24, nu=18, ni=36`)

| Scenario | `B` | `T` | `nx/nu/ni` | `step_ms` (Graph) | `iters` | `total_est_ms` | `conv` | `eq` | `ineq` | `compl` | `stat` |
|---|---:|---:|---|---:|---:|---:|:---:|---:|---:|---:|---:|
| `G1/nullspace_monotone` | 1 | 16 | `24/18/36` | **5.137** | 13 | 66.79 | PASS | `1.3e-08` | `-5.3e-06` | `7.3e-06` | `1.9e-05` |
| `G1/nullspace_loqo` | 1 | 16 | `24/18/36` | **5.135** | 12 | 61.62 | PASS | `1.3e-08` | `-6.4e-07` | `2.0e-06` | `3.8e-05` |
| **`G1/nullspace_mehrotra`** | 1 | 16 | `24/18/36` | **5.510** | **10** | **55.10** | PASS | `1.2e-08` | `2.2e-16` | `1.5e-06` | `2.4e-05` |
| `G1/nullspace_gondzio2` | 1 | 16 | `24/18/36` | **6.387** | **10** | 63.87 | PASS | `1.2e-08` | `2.2e-16` | `1.5e-06` | `2.4e-05` |
| `G1/implicit_monotone` | 1 | 16 | `24/18/36` | **5.136** | 13 | 66.77 | PASS | `1.3e-08` | `-5.3e-06` | `7.3e-06` | `1.9e-05` |
| **`G1/implicit_mehrotra`** | 1 | 16 | `24/18/36` | **5.510** | **10** | **55.10** | PASS | `1.2e-08` | `2.2e-16` | `1.5e-06` | `2.4e-05` |
| `G1/implicit_gondzio2` | 1 | 16 | `24/18/36` | **6.385** | **10** | 63.85 | PASS | `1.2e-08` | `2.2e-16` | `1.5e-06` | `2.4e-05` |
| `G1/pmm` | 1 | 16 | `24/18/36` | **5.135** | 12 | 61.62 | PASS | `1.3e-08` | `-6.4e-07` | `2.0e-06` | `3.8e-05` |
| `G1/piqp` | 1 | 16 | `24/18/36` | **5.511** | 11 | 60.63 | PASS | `1.2e-08` | `4.8e-08` | `1.1e-06` | `2.7e-05` |
| `G1/nullspace_monotone` | 4 | 16 | `24/18/36` | **5.557** | 13 | 72.24 | PASS | `1.5e-08` | `-4.1e-06` | `7.3e-06` | `5.1e-05` |
| `G1/nullspace_loqo` | 4 | 16 | `24/18/36` | **5.558** | 12 | 66.69 | PASS | `1.3e-08` | `-5.2e-07` | `2.0e-06` | `3.8e-05` |
| `G1/nullspace_mehrotra` | 4 | 16 | `24/18/36` | **6.001** | **10** | 60.01 | PASS | `1.3e-08` | `9.5e-08` | `7.2e-06` | `3.7e-05` |
| `G1/nullspace_gondzio2` | 4 | 16 | `24/18/36` | **6.863** | **10** | 68.63 | PASS | `1.3e-08` | `9.5e-08` | `7.2e-06` | `3.7e-05` |
| `G1/implicit_monotone` | 4 | 16 | `24/18/36` | **5.558** | 13 | 72.25 | PASS | `1.5e-08` | `-4.1e-06` | `7.3e-06` | `5.1e-05` |
| `G1/implicit_mehrotra` | 4 | 16 | `24/18/36` | **6.001** | **10** | 60.01 | PASS | `1.3e-08` | `9.5e-08` | `7.2e-06` | `3.7e-05` |
| `G1/implicit_gondzio2` | 4 | 16 | `24/18/36` | **6.866** | **10** | 68.66 | PASS | `1.3e-08` | `9.5e-08` | `7.2e-06` | `3.7e-05` |
| `G1/pmm` | 4 | 16 | `24/18/36` | **5.559** | 12 | 66.70 | PASS | `1.3e-08` | `-5.2e-07` | `2.0e-06` | `3.8e-05` |
| **`G1/piqp`** | 4 | 16 | `24/18/36` | **5.999** | **10** | **59.99** | PASS | `1.4e-08` | `2.9e-07` | `1.5e-06` | `4.3e-05` |
| `G1/nullspace_monotone` | 32 | 16 | `24/18/36` | **7.002** | 13 | 91.03 | PASS | `1.5e-08` | `-3.7e-06` | `8.4e-06` | `5.7e-05` |
| `G1/nullspace_loqo` | 32 | 16 | `24/18/36` | **7.002** | 12 | 84.03 | PASS | `1.5e-08` | `-5.2e-07` | `3.2e-06` | `5.5e-05` |
| `G1/nullspace_mehrotra` | 32 | 16 | `24/18/36` | **8.031** | **10** | 80.31 | PASS | `1.4e-08` | `1.9e-07` | `9.3e-06` | `4.5e-05` |
| `G1/nullspace_gondzio2` | 32 | 16 | `24/18/36` | **9.316** | **10** | 93.16 | PASS | `1.4e-08` | `1.9e-07` | `9.3e-06` | `4.5e-05` |
| `G1/implicit_monotone` | 32 | 16 | `24/18/36` | **7.001** | 13 | 91.01 | PASS | `1.5e-08` | `-3.7e-06` | `8.4e-06` | `5.7e-05` |
| **`G1/implicit_mehrotra`** | 32 | 16 | `24/18/36` | **8.024** | **10** | **80.24** | PASS | `1.4e-08` | `1.9e-07` | `9.3e-06` | `4.5e-05` |
| `G1/implicit_gondzio2` | 32 | 16 | `24/18/36` | **9.313** | **10** | 93.13 | PASS | `1.4e-08` | `1.9e-07` | `9.3e-06` | `4.5e-05` |
| `G1/pmm` | 32 | 16 | `24/18/36` | **6.997** | 12 | 83.97 | PASS | `1.4e-08` | `-5.2e-07` | `3.2e-06` | `5.5e-05` |
| `G1/piqp` | 32 | 16 | `24/18/36` | **8.037** | 11 | 88.41 | PASS | `1.5e-08` | `2.9e-07` | `2.4e-06` | `5.2e-05` |

**Honest takeaways (zero-blacklist polymorphic hierarchy, branchless `SYNCS=0` Gondzio MCC, 81 / 81 PASS):**
- **`MehrotraBarrier`** (`0` extra factorizations, `+0.27–1.03 ms`/step) is the clear sweet spot on well-conditioned problems: **`G1 T=16`: `10` vs `12` iters (`55.10 / 60.01 / 80.24 ms`)**, **`Go2 T=8 B=1/4`: `9` vs `11` iters (`23.25 / 24.98 ms`)**.
- **`GondzioBarrier(max_corrections=2)`** runs **branchlessly inside `CudaGraphRunner` (`SYNCS=0`, `0` extra factorizations)** and cuts `Go2 T=8 B=32` from `10 → 9` iters, honestly paying `+0.65–1.64 ms`/step for its 2 extra RHS-only solves (`35.40` vs Mehrotra `31.75 ms`). It earns its keep on harder/ill-conditioned problems where extra centrality corrections prevent stalls or save multiple factorizations.
- **`PiqpParamUpdate`** is a self-contained peer under `ParamUpdate` with live `sigma`-coupled `(rho, delta, mu)` contraction (`Go2 T=8 B=1: 23.27 ms`, `G1 T=16 B=4: 59.99 ms`).
- **`MonotoneBarrier`** passes **18 / 18** (`13–15` iters) and cannot be combined with Mehrotra by type. On `Go2 T=32`, iteration counts tie (`12–13`), so single-solve `AdaptiveLoqoBarrier` / `PmmInequality` wins `total_est_ms` (`49.20 vs 54.08 ms`).

---

## 2. Mehrotra Zero-Refactorization Factor Reuse (`iter-61`)

Measured via `tests/test_mehrotra_factor_reuse_gpu.py` (`B=4, T=32, nx=8, nu=4`):

| Backward Pass | Predictor Solves | **Corrector Solves** | Predictor `max_diff` | Corrector `max_diff` |
|---|---:|---:|---:|---:|
| **`RiccatiBackwardPass`** | `64` | **`0`** | `0.00e+00` | `2.22e-16` |
| **`BlockCyclicElimination (fp64)`** | `9` | **`0`** | `2.22e-16` | `8.88e-16` |
| **`BlockCyclicElimination (mixed_fp32_ir)`** | `9` | **`0`** | `0.00e+00` | `9.10e-09` |
| **`HybridRiccatiBceBackwardPass (P=4)`** | `9` | **`0`** | `1.33e-08` | `3.24e-09` |

`BCE_fp64` CUDA Graph replay (`SYNCS=0`): **`3.205 ms` (2× `solve_blocks`) → `1.710 ms` (1× factor + RHS-only reuse) = `1.87×` speedup**.

---

## 3. Batched Trajectory OCP (`solve_stacked`, `SYNCS=0`)

| Scenario | Shape | `e2e_ms` | Throughput / Unit | Peak VRAM | Primary Kernel Path |
|---|---|---:|---:|---:|---|
| **`g1_29dof`** | `B=128, T=100, nx=70, nu=29` | **`42.3 ms`** | **`23.7 Hz` (`0.330 ms/r`)** | **`5.34 GB`** | `SmemLdltF32Kernel` + `TwistedBlockThomas (P=2)` |
| **`g1_dex_53dof`** | `B=128, T=100, nx=118, nu=53` | **`155.0 ms`** | **`6.5 Hz` (`1.211 ms/r`)** | **`15.19 GB`** | `3xTF32_M` MMA `m16n8k8` wide trailing TRSM |

---

## 4. Dense FEM SPD (`BlockedLdltKernel`, `0` PyTorch Nodes, `SYNCS=0`)

| Scenario | `B` | `n` | `e2e_ms` | vs `cuSOLVER` | Notes |
|---|---:|---:|---:|---:|---|
| `3D_H8_Elast_10x10x10` | `128` | `3,000` | **`143.2 ms`** | **`2.16×`** | `nb=128`, `3xTF32_M` TC `SYRK`, `0` PyTorch nodes |
| `3D_H8_Poiss_10x10x10` | `128` | `1,000` | **`11.0 ms`** | **`1.28×`** | `0` PyTorch nodes |
| `3D_H8_Elast_10x10x10` | `1` | `3,000` | **`7.0 ms`** | — | Blocked `b=32` SMEM `solve_rhs_f32` |

---

## 5. `FlatBcr` / `PersistentBcrF32` & Heterogeneous Multi-Robot Fleets

| Workload | Shape | `e2e_ms` | Speedup / Notes |
|---|---|---:|---|
| `tiny_mpc` (`PersistentBcrF32Kernel`) | `B=16/128, M=17, nx=4` | **`0.062 ms`** | **`16,000+ Hz`**, **`1` Graph node** |
| 6-Shape `FlatBcr` Suite (`GEOMEAN`) | `nx=4..48, M=17..257` | **`0.210 ms`** | `37` regs, `0` spill |
| Hetero Fleet (`PersistentHeteroLdltF32Kernel`) | `N=256` (`n=70..171`) | **`1.16 ms`** | **`1.98×`** vs 4-Bucket, **`39 MB`** VRAM |
| Hetero Fleet (`PersistentHeteroLdltF32Kernel`) | `N=512` (`n=70..171`) | **`1.98 ms`** | **`1.38×`** vs 4-Bucket, **`2.28×`** vs Pad |

---

## Methodology & Honest Notes

- All timings use CUDA Events across repeated **`kCuteDSL.aot.CudaGraphRunner`** replays (`sync=False`, `SYNCS=0`).
- Accuracy is verified against `float64` KKT residuals (`eq`, `ineq`, `compl`, `stat`).
- `benchmarks/bench_ipm_friction_cone.py` captures the pure GPU step graph (`build_blocks` → `stationarity` → `condense` → `factor_and_solve_step` → `mehrotra_mu` → `solve_step_with_factors` → `recover_ineq_steps`) and separately runs full `LqOptimizer.solve()` for exact convergence metrics.
- `benchmarks/` lives outside `enforced_modules = ["src/moto_cutedsl"]` so sealed `src/` remains 100% pure (zero `import torch`).
