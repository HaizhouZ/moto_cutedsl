# `moto_cutedsl` Benchmarks

All headline GPU timings below are measured end-to-end on a live **NVIDIA GeForce RTX 4090** (`CC 8.9`, `128` SMs, `47.37 GiB` VRAM, `PyTorch 2.8.0+cu128`, `CUDA 12.8`) using **`kCuteDSL.aot.CudaGraphRunner`** replay with **`SYNCS = 0`** and CUDA Event timing after warmup.

## Reproduce

```bash
# Run all suites (ipm, bcr, hetero, fem)
uv run --no-sync python benchmarks/run_all.py --suite all

# Individual suites
uv run --no-sync python benchmarks/run_all.py --suite ipm --markdown
uv run --no-sync python benchmarks/run_all.py --suite bcr
uv run --no-sync python benchmarks/run_all.py --suite hetero
uv run --no-sync python benchmarks/run_all.py --suite fem
```

---

## 1. Friction-Cone + Torque-Limit IPM (Fair Apples-to-Apples Matrix)

**Every** configuration below uses the **exact same `FilterLineSearchGlobalization()`** (zero mixed globalization!) on linearized pyramid friction cones (`mu = 0.6`, 6 faces/foot) + joint torque limits (`|tau| <= tau_max`), `O(1)` normalized deca-Newtons, `BlockCyclicElimination (fp64)`, with **`mehrotra`** and **`barrier_strategy`** varied orthogonally:

### Go2 Stance (`T=8`, `nx=12, nu=12, ni=24`)

| Scenario | `B` | `T` | `nx/nu/ni` | `step_ms` (Graph) | `iters` | `total_est_ms` | `conv` | `eq` | `ineq` | `compl` | `stat` |
|---|---:|---:|---|---:|---:|---:|:---:|---:|---:|---:|---:|
| `Go2/nullspace_ada_nom` | 1 | 8 | `12/12/24` | **2.404** | 11 | 26.45 | PASS | `5.1e-09` | `-1.3e-05` | `2.4e-06` | `1.2e-05` |
| **`Go2/nullspace_ada_meh`** | 1 | 8 | `12/12/24` | **2.624** | **9** | **23.61** | PASS | `4.3e-09` | `-4.1e-07` | `7.8e-06` | `2.3e-05` |
| `Go2/nullspace_mono_nom` | 1 | 8 | `12/12/24` | **2.254** | 13 | 29.31 | PASS | `5.4e-09` | `-6.4e-05` | `3.8e-06` | `1.3e-05` |
| `Go2/nullspace_mono_meh` | 1 | 8 | `12/12/24` | **2.553** | 80 | 204.27 | FAIL | `3.7e-09` | `-2.6e-01` | `5.8e-04` | `9.3e-02` |
| **`Go2/implicit_ada_meh`** | 1 | 8 | `12/12/24` | **2.554** | **9** | **22.98** | PASS | `4.3e-09` | `-4.1e-07` | `7.8e-06` | `2.3e-05` |
| `Go2/implicit_mono_nom` | 1 | 8 | `12/12/24` | **2.255** | 13 | 29.31 | PASS | `5.4e-09` | `-6.4e-05` | `3.8e-06` | `1.3e-05` |
| `Go2/pmm` | 1 | 8 | `12/12/24` | **2.257** | 11 | 24.83 | PASS | `5.4e-09` | `-1.2e-05` | `2.1e-06` | `1.2e-05` |
| **`Go2/piqp_ada_meh`** | 1 | 8 | `12/12/24` | **2.557** | **9** | **23.02** | PASS | `6.7e-09` | `-4.1e-07` | `7.8e-06` | `1.3e-05` |
| `Go2/nullspace_ada_nom` | 4 | 8 | `12/12/24` | **2.425** | 11 | 26.68 | PASS | `5.1e-09` | `-6.6e-06` | `2.4e-06` | `2.1e-05` |
| **`Go2/nullspace_ada_meh`** | 4 | 8 | `12/12/24` | **2.741** | **9** | **24.67** | PASS | `4.3e-09` | `-1.7e-07` | `7.8e-06` | `2.3e-05` |
| `Go2/nullspace_mono_nom` | 4 | 8 | `12/12/24` | **2.427** | 13 | 31.55 | PASS | `5.4e-09` | `-3.5e-05` | `3.8e-06` | `2.1e-05` |
| `Go2/nullspace_mono_meh` | 4 | 8 | `12/12/24` | **2.741** | 80 | 219.28 | FAIL | `3.5e-09` | `-4.2e-01` | `8.8e-05` | `1.4e-01` |
| **`Go2/implicit_ada_meh`** | 4 | 8 | `12/12/24` | **2.742** | **9** | **24.68** | PASS | `4.3e-09` | `-1.7e-07` | `7.8e-06` | `2.3e-05` |
| `Go2/implicit_mono_nom` | 4 | 8 | `12/12/24` | **2.428** | 13 | 31.56 | PASS | `5.4e-09` | `-3.5e-05` | `3.8e-06` | `2.1e-05` |
| `Go2/pmm` | 4 | 8 | `12/12/24` | **2.427** | 11 | 26.70 | PASS | `5.1e-09` | `-6.6e-06` | `2.4e-06` | `2.1e-05` |
| **`Go2/piqp_ada_meh`** | 4 | 8 | `12/12/24` | **2.743** | **9** | **24.69** | PASS | `6.7e-09` | `-1.7e-07` | `7.8e-06` | `2.0e-05` |
| **`Go2/nullspace_ada_nom`** | 32 | 8 | `12/12/24` | **2.777** | 11 | **30.55** | PASS | `6.7e-09` | `-5.5e-06` | `3.9e-06` | `2.7e-05` |
| `Go2/nullspace_ada_meh` | 32 | 8 | `12/12/24` | **3.174** | **10** | 31.74 | PASS | `5.9e-09` | `-1.1e-07` | `1.4e-06` | `2.7e-05` |
| `Go2/nullspace_mono_nom` | 32 | 8 | `12/12/24` | **2.778** | 13 | 36.11 | PASS | `6.3e-09` | `-1.4e-07` | `5.1e-06` | `2.7e-05` |
| `Go2/nullspace_mono_meh` | 32 | 8 | `12/12/24` | **3.174** | 80 | 253.92 | FAIL | `6.0e-09` | `-4.2e-01` | `5.2e-04` | `1.4e-01` |
| `Go2/implicit_ada_meh` | 32 | 8 | `12/12/24` | **3.174** | **10** | 31.74 | PASS | `5.9e-09` | `-1.1e-07` | `1.4e-06` | `2.7e-05` |
| `Go2/implicit_mono_nom` | 32 | 8 | `12/12/24` | **2.777** | 13 | 36.10 | PASS | `6.3e-09` | `-1.4e-07` | `5.1e-06` | `2.7e-05` |
| **`Go2/pmm`** | 32 | 8 | `12/12/24` | **2.779** | 11 | **30.57** | PASS | `6.3e-09` | `-5.5e-06` | `3.9e-06` | `2.7e-05` |
| `Go2/piqp_ada_meh` | 32 | 8 | `12/12/24` | **3.177** | **10** | 31.77 | PASS | `5.9e-09` | `-1.1e-07` | `1.4e-06` | `2.7e-05` |

### Go2 Long Horizon (`T=32`, `nx=12, nu=12, ni=24`)

| Scenario | `B` | `T` | `nx/nu/ni` | `step_ms` (Graph) | `iters` | `total_est_ms` | `conv` | `eq` | `ineq` | `compl` | `stat` |
|---|---:|---:|---|---:|---:|---:|:---:|---:|---:|---:|---:|
| **`Go2/nullspace_ada_nom`** | 1 | 32 | `12/12/24` | **4.100** | 12 | **49.20** | PASS | `2.3e-08` | `-8.8e-07` | `6.7e-06` | `4.2e-05` |
| `Go2/nullspace_ada_meh` | 1 | 32 | `12/12/24` | **4.507** | 12 | 54.09 | PASS | `2.2e-08` | `2.9e-07` | `3.5e-06` | `4.6e-05` |
| `Go2/nullspace_mono_nom` | 1 | 32 | `12/12/24` | **4.101** | 15 | 61.51 | PASS | `2.5e-08` | `-1.8e-06` | `5.9e-06` | `4.8e-05` |
| `Go2/nullspace_mono_meh` | 1 | 32 | `12/12/24` | **4.508** | 55 | 247.92 | PASS | `2.9e-08` | `1.9e-07` | `1.0e-08` | `4.7e-05` |
| `Go2/implicit_ada_meh` | 1 | 32 | `12/12/24` | **4.509** | 12 | 54.11 | PASS | `2.2e-08` | `2.9e-07` | `3.5e-06` | `4.6e-05` |
| `Go2/implicit_mono_nom` | 1 | 32 | `12/12/24` | **4.101** | 15 | 61.52 | PASS | `2.5e-08` | `-1.8e-06` | `5.9e-06` | `4.8e-05` |
| **`Go2/pmm`** | 1 | 32 | `12/12/24` | **4.100** | 12 | **49.20** | PASS | `2.4e-08` | `-8.8e-07` | `6.7e-06` | `4.5e-05` |
| `Go2/piqp_ada_meh` | 1 | 32 | `12/12/24` | **4.511** | 12 | 54.13 | PASS | `2.3e-08` | `1.9e-07` | `3.5e-06` | `4.7e-05` |
| **`Go2/nullspace_ada_nom`** | 4 | 32 | `12/12/24` | **4.420** | 13 | **57.46** | PASS | `2.8e-08` | `1.9e-07` | `2.4e-06` | `7.5e-05` |
| `Go2/nullspace_ada_meh` | 4 | 32 | `12/12/24` | **4.921** | 13 | 63.97 | PASS | `2.7e-08` | `3.8e-07` | `3.2e-07` | `7.5e-05` |
| `Go2/nullspace_mono_nom` | 4 | 32 | `12/12/24` | **4.419** | 15 | 66.29 | PASS | `2.9e-08` | `-1.4e-06` | `7.1e-06` | `5.1e-05` |
| `Go2/nullspace_mono_meh` | 4 | 32 | `12/12/24` | **4.922** | 54 | 265.79 | PASS | `2.9e-08` | `1.9e-07` | `2.3e-08` | `6.1e-05` |
| `Go2/implicit_ada_meh` | 4 | 32 | `12/12/24` | **4.923** | 13 | 64.00 | PASS | `2.7e-08` | `3.8e-07` | `3.2e-07` | `7.5e-05` |
| `Go2/implicit_mono_nom` | 4 | 32 | `12/12/24` | **4.419** | 15 | 66.28 | PASS | `2.9e-08` | `-1.4e-06` | `7.1e-06` | `5.1e-05` |
| **`Go2/pmm`** | 4 | 32 | `12/12/24` | **4.420** | 13 | **57.46** | PASS | `2.8e-08` | `1.9e-07` | `2.4e-06` | `4.5e-05` |
| `Go2/piqp_ada_meh` | 4 | 32 | `12/12/24` | **4.923** | 13 | 64.00 | PASS | `2.9e-08` | `1.9e-07` | `3.2e-07` | `7.5e-05` |
| **`Go2/nullspace_ada_nom`** | 32 | 32 | `12/12/24` | **5.508** | 13 | **71.60** | PASS | `2.8e-08` | `1.9e-07` | `2.4e-06` | `7.7e-05` |
| `Go2/nullspace_ada_meh` | 32 | 32 | `12/12/24` | **6.354** | 13 | 82.60 | PASS | `3.0e-08` | `3.8e-07` | `3.9e-06` | `7.7e-05` |
| `Go2/nullspace_mono_nom` | 32 | 32 | `12/12/24` | **5.507** | 15 | 82.61 | PASS | `2.9e-08` | `-1.2e-06` | `7.1e-06` | `7.9e-05` |
| `Go2/nullspace_mono_meh` | 32 | 32 | `12/12/24` | **6.354** | 56 | 355.85 | FAIL | `5.9e-06` | `-4.9e-04` | `1.9e-03` | `2.5e-01` |
| `Go2/implicit_ada_meh` | 32 | 32 | `12/12/24` | **6.359** | 13 | 82.66 | PASS | `3.0e-08` | `3.8e-07` | `3.9e-06` | `7.7e-05` |
| `Go2/implicit_mono_nom` | 32 | 32 | `12/12/24` | **5.521** | 15 | 82.82 | PASS | `2.9e-08` | `-1.2e-06` | `7.1e-06` | `7.9e-05` |
| **`Go2/pmm`** | 32 | 32 | `12/12/24` | **5.523** | 13 | **71.79** | PASS | `2.9e-08` | `2.9e-07` | `2.4e-06` | `7.7e-05` |
| `Go2/piqp_ada_meh` | 32 | 32 | `12/12/24` | **6.373** | 13 | 82.84 | PASS | `2.9e-08` | `3.8e-07` | `3.9e-06` | `7.6e-05` |

### G1 29-DoF Dual-Foot Friction Cone + Torque Limits (`T=16`, `nx=24, nu=18, ni=36`)

| Scenario | `B` | `T` | `nx/nu/ni` | `step_ms` (Graph) | `iters` | `total_est_ms` | `conv` | `eq` | `ineq` | `compl` | `stat` |
|---|---:|---:|---|---:|---:|---:|:---:|---:|---:|---:|---:|
| `G1/nullspace_ada_nom` | 1 | 16 | `24/18/36` | **5.148** | 12 | 61.78 | PASS | `1.3e-08` | `-6.4e-07` | `2.0e-06` | `3.8e-05` |
| **`G1/nullspace_ada_meh`** | 1 | 16 | `24/18/36` | **5.526** | **10** | **55.26** | PASS | `1.2e-08` | `2.2e-16` | `1.5e-06` | `2.4e-05` |
| `G1/nullspace_mono_nom` | 1 | 16 | `24/18/36` | **5.148** | 13 | 66.92 | PASS | `1.3e-08` | `-5.3e-06` | `7.3e-06` | `1.9e-05` |
| `G1/nullspace_mono_meh` | 1 | 16 | `24/18/36` | **5.524** | 80 | 441.96 | FAIL | `7.3e-09` | `-9.4e-01` | `5.5e+00` | `1.4e+00` |
| **`G1/implicit_ada_meh`** | 1 | 16 | `24/18/36` | **5.525** | **10** | **55.25** | PASS | `1.2e-08` | `2.2e-16` | `1.5e-06` | `2.4e-05` |
| `G1/implicit_mono_nom` | 1 | 16 | `24/18/36` | **5.151** | 13 | 66.96 | PASS | `1.3e-08` | `-5.3e-06` | `7.3e-06` | `1.9e-05` |
| `G1/pmm` | 1 | 16 | `24/18/36` | **5.147** | 12 | 61.77 | PASS | `1.3e-08` | `-6.4e-07` | `2.0e-06` | `3.8e-05` |
| **`G1/piqp_ada_meh`** | 1 | 16 | `24/18/36` | **5.527** | **10** | **55.27** | PASS | `1.4e-08` | `-4.8e-08` | `1.5e-06` | `2.4e-05` |
| `G1/nullspace_ada_nom` | 4 | 16 | `24/18/36` | **5.570** | 12 | 66.84 | PASS | `1.3e-08` | `-5.2e-07` | `2.0e-06` | `3.8e-05` |
| **`G1/nullspace_ada_meh`** | 4 | 16 | `24/18/36` | **6.014** | **10** | **60.14** | PASS | `1.3e-08` | `9.5e-08` | `7.2e-06` | `3.7e-05` |
| `G1/nullspace_mono_nom` | 4 | 16 | `24/18/36` | **5.571** | 13 | 72.42 | PASS | `1.5e-08` | `-4.1e-06` | `7.3e-06` | `5.1e-05` |
| `G1/nullspace_mono_meh` | 4 | 16 | `24/18/36` | **6.013** | 80 | 481.05 | FAIL | `1.1e-08` | `-1.2e+00` | `6.2e+00` | `1.9e+00` |
| **`G1/implicit_ada_meh`** | 4 | 16 | `24/18/36` | **6.016** | **10** | **60.16** | PASS | `1.3e-08` | `9.5e-08` | `7.2e-06` | `3.7e-05` |
| `G1/implicit_mono_nom` | 4 | 16 | `24/18/36` | **5.570** | 13 | 72.41 | PASS | `1.5e-08` | `-4.1e-06` | `7.3e-06` | `5.1e-05` |
| `G1/pmm` | 4 | 16 | `24/18/36` | **5.572** | 12 | 66.87 | PASS | `1.3e-08` | `-5.2e-07` | `2.0e-06` | `3.8e-05` |
| **`G1/piqp_ada_meh`** | 4 | 16 | `24/18/36` | **6.017** | **10** | **60.17** | PASS | `1.1e-08` | `9.5e-08` | `7.2e-06` | `3.7e-05` |
| `G1/nullspace_ada_nom` | 32 | 16 | `24/18/36` | **7.015** | 12 | 84.18 | PASS | `1.5e-08` | `-5.2e-07` | `3.2e-06` | `5.5e-05` |
| **`G1/nullspace_ada_meh`** | 32 | 16 | `24/18/36` | **8.045** | **10** | **80.45** | PASS | `1.4e-08` | `1.9e-07` | `9.3e-06` | `4.5e-05` |
| `G1/nullspace_mono_nom` | 32 | 16 | `24/18/36` | **7.015** | 13 | 91.19 | PASS | `1.5e-08` | `-3.7e-06` | `8.4e-06` | `5.7e-05` |
| `G1/nullspace_mono_meh` | 32 | 16 | `24/18/36` | **8.048** | 80 | 643.85 | FAIL | `1.1e-08` | `-1.0e+00` | `4.6e+00` | `1.7e+00` |
| **`G1/implicit_ada_meh`** | 32 | 16 | `24/18/36` | **8.046** | **10** | **80.46** | PASS | `1.4e-08` | `1.9e-07` | `9.3e-06` | `4.5e-05` |
| `G1/implicit_mono_nom` | 32 | 16 | `24/18/36` | **7.020** | 13 | 91.26 | PASS | `1.5e-08` | `-3.7e-06` | `8.4e-06` | `5.7e-05` |
| `G1/pmm` | 32 | 16 | `24/18/36` | **7.021** | 12 | 84.25 | PASS | `1.4e-08` | `-5.2e-07` | `3.2e-06` | `5.5e-05` |
| **`G1/piqp_ada_meh`** | 32 | 16 | `24/18/36` | **8.054** | **10** | **80.54** | PASS | `1.4e-08` | `2.4e-07` | `9.3e-06` | `5.2e-05` |

**Honest apples-to-apples takeaways (identical `FilterLineSearchGlobalization()` across all presets):**
- **`nullspace_ipm`, `implicit_pdipm`, `pmm`, and `piqp` are identical in step cost** for the same `(mehrotra, barrier_strategy)` setting — the earlier `3×–4×` iteration gap was caused by mixing `globalization=None` on some presets and `FilterLineSearchGlobalization()` on others.
- **Adaptive + Mehrotra (`*_ada_meh`)** reuses predictor factorizations with **`0` corrector refactorizations** (`+6%` to `+14%` step cost) and cuts iterations by **`17%` on `G1 T=16`** (`10` vs `12`, **fastest `total_est_ms` at all batch sizes**: `55.25 / 60.14 / 80.45 ms`) and **`10–18%` on `Go2 T=8`** (`9–10` vs `11`, fastest at `B=1/4`). On `Go2 T=32`, iteration count ties (`12–13`), so single-solve `*_ada_nom` / `pmm` wins `total_est_ms` (`49.20 vs 54.09 ms`).
- **Monotone IPOPT / Fiacco–McCormick without Mehrotra (`*_mono_nom`)** passes **9/9** scenarios reliably (`13–15` iters vs `11–13` adaptive).
- **Monotone + Mehrotra (`*_mono_meh`)** mixes a fixed-`mu` continuation gate (`E_mu <= kappa_eps * mu`) with Mehrotra's dynamic `mu_corr` target and fails to converge on `Go2 T=8` and `G1 T=16` (`54–56` iters on `Go2 T=32`). Pair `strategy="monotone"` with `mehrotra=False`, and pair `mehrotra=True` with `strategy="adaptive"`.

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
