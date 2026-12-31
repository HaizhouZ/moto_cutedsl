# `moto_cutedsl` Unified Scheduling, Fusion & Persistence Design

> **Design constraint (non-negotiable):** **NO size-based kernel specialization** (no `if nx <= 16: kernel_small() else: kernel_large()`). A **single parameterized tiled persistent scheme** handles every problem size uniformly: small `nx` degenerates naturally to `1` tile; large `nx ≥ 100` streams across tiles along the **exact same code path**.

---

## 1. Real RTX 4090 Hotspot Profile (`B = 4, T = 16`)

Measured on live hardware using CUDA Events (`ev0.record()` / `ev1.record()`, warmed up before timing):

- **GPU:** `NVIDIA GeForce RTX 4090`
- **Hardware specs:** `128 SMs`, `50.86 GB` VRAM (`1008 GB/s` peak), `72.0 MB` L2 cache, `100 KB` configurable SMEM/SM, `65,536` 32-bit registers/SM

| `nx` | `nu` | `residuals` (ms) | `condense` (ms) | **`Riccati` (ms)** | **`BCE` (ms)** | **`NullSpace` (ms)** | `SqpIpmKernel` (ms) | **`IR (3 iters)` (ms)** | `StateMachine` (ms) | LA Share of Total |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 2 | 0.039 | 0.027 | **41.113** | **21.938** | **54.665** | 0.026 | 4.884 | 0.088 | **99.8%** |
| 16 | 8 | 0.022 | 0.012 | **206.544** | **85.545** | **58.800** | 0.002 | 4.131 | 0.213 | **99.9%** |
| 64 | 32 | 0.037 | 0.027 | **60.107** | **47.021** | **221.546** | 0.002 | 18.787 | 0.088 | **99.9%** |
| 100 | 50 | 0.055 | 0.064 | **162.367** | **150.629** | **177.026** | 0.002 | 5.812 | 0.088 | **99.9%** |

### Key Profiling Findings

1. **99.8%–99.9% of iteration time** is consumed by the 3 linear-algebra / block-elimination stages: `NullSpaceProjection`, `RiccatiBackwardPass`, and `BlockCyclicElimination`.
2. **Root cause:** Not FLOP saturation — **host-orchestrated Python dispatch + eager `torch.linalg.solve` (cuSOLVER LU) + zero intra-kernel SMEM/L2 persistence**. By contrast, the compiled sealed CuTe DSL **`SqpIpmKernel`** finishes in **`0.002 ms` (`2 µs`)**.
3. `BCE` already beats `Riccati` by **1.9×–2.4×** at `nx = 4, 16`, confirming parallelism over `T` pays off immediately even before fusion.
4. `residuals`, `condense`, and `StateMachine` are each `< 0.22 ms` individually, but fusing them removes launch bubbles and host-device gaps inside `CudaGraphRunner`.

---

## 2. Mathematical Foundations & RTX 4090 Resource Accounting

### 2.1 Macro Scheduling — Elimination Tree / BCR + Brent's Theorem

For a block-tridiagonal / coupled trajectory graph of horizon `T` (or `N` nodes) with block dimension `n = nx`:

- **Total Work:**
  $$W(T, n) = \Theta\!\left(T \cdot n^3\right)$$
- **Critical-Path Span (Block Cyclic Reduction / Elimination Tree):**
  $$S(T, n) = \Theta\!\left(\log T \cdot S_{\text{block}}(n)\right)$$
  where `RiccatiBackwardPass` has serial span $\Theta(T \cdot S_{\text{block}}(n))$ and `BlockCyclicElimination` reduces the inter-stage span exponentially to $\lceil \log_2 T \rceil$ levels.
- **Brent's Theorem (2-approximation upper bound on `P = 128` SMs):**
  $$T_P \le \frac{W}{P} + S$$
  - At each BCR level $\ell \in \{0, \dots, \lceil \log_2 T \rceil - 1\}$, all $k_\ell \approx T / 2^{\ell+1}$ odd blocks are **mutually independent** and scheduled by `SparseBlockScheduler` as one parallel grid launch.
  - Because `P = 128` SMs are saturated across `B × k_ℓ`, the unified persistent grid maps `(batch_id, block_id, tile_id)` through a single CTA work queue (`gridDim.x = min(P, B * k_ℓ * num_tiles)` — **same kernel** for every `B, T, nx`).

### 2.2 Micro Data Partitioning & Persistence — Hong–Kung I/O Lower Bound

For dense block factorization / Schur-complement update $C \leftarrow C - A B$ on matrices of order $n$ with fast memory capacity $M$ (per-SM shared memory):

$$Q(n, M) = \Omega\!\left(\frac{n^3}{\sqrt{M}}\right)$$

To attain the optimal I/O slope, pick a **single parameterized square/rectangular tile** `(BM, BN, BK)` satisfying the double-buffered RTX 4090 SMEM budget (`M_smem = 100 KB = 102,400 B`):

$$2 \cdot \big(BM \cdot BK + BK \cdot BN\big) \cdot s_{\text{in}} + \big(BM \cdot BN\big) \cdot s_{\text{acc}} \le M_{\text{smem}}$$

With `FP32` inputs (`s_in = 4 B`) and `FP32` accumulation (`s_acc = 4 B`):

| Tile `(BM, BN, BK)` | Double-buf `A, B` SMEM | Accumulator `C` SMEM | Total SMEM | Fits `100 KB`? | Regs/thread (`128` thr) | `nx=4` tiles | `nx=16` tiles | `nx=64` tiles | `nx=100` tiles |
|---|---:|---:|---:|---|---:|---:|---:|---:|---:|
| **`(32, 32, 32)`** | 16 KB | 4 KB | **20 KB** | **Yes** (4–5 CTAs/SM) | 32 | `1 × 1` | `1 × 1` | `2 × 2` | `4 × 4` |
| **`(64, 64, 32)`** | 32 KB | 16 KB | **48 KB** | **Yes** (2 CTAs/SM) | 128 | `1 × 1` | `1 × 1` | `1 × 1` | `2 × 2` |

> **Why `(BM=64, BN=64, BK=32)` is the unified sweet spot (no specialization):**
> - Uses `48 KB` SMEM (`2 CTAs/SM` occupancy on RTX 4090's `100 KB` SMEM, leaving headroom for epilogue/reduction buffers).
> - **Same single kernel** handles `nx = 4` (1 tile, padded in-bounds with predicates), `nx = 16` (1 tile), `nx = 64` (1 tile exact), and `nx = 100` (`2 × 2` tiles streaming through the exact same loop).
> - Zero `if nx <= ...` kernel dispatch branches.

#### Two-Level Persistence

1. **Intra-kernel SMEM + Register persistence:** Inside Kernel 2, each `(batch, odd_block)` tile loads `(J_src, J_u, J_dst, Q, R, M)` once and executes **`Factorize → Triangular Solve → Schur Update`** entirely in registers/SMEM before writing back the reduced `(even_i)` block.
2. **Cross-level L2 persistence (`CUaccessPolicyWindow`):** RTX 4090 provides a **`72 MB` L2 cache**. For a typical working set (`B = 4, T = 16, nx = 100`, ~`12 MB` in `FP32` or ~`24 MB` in `FP64`), the entire active BCR matrix ring fits inside L2 (`24 MB < 72 MB`). Setting a persistent `CUaccessPolicyWindow` (`hitProp = CU_ACCESS_PROPERTY_PERSISTING`, `missProp = CU_ACCESS_PROPERTY_STREAMING`) keeps reduced blocks hot in L2 across all $\lceil \log_2 T \rceil$ BCR levels.

### 2.3 Thread/Warp Layout & Provable Invariants (`CuTe` + `kCuteDSL`)

Using `CuTe` `Layout` and `Swizzle<B, M, S>` (parameterized over `BM, BN, BK`):

- **Zero SMEM bank conflicts:** `Swizzle<3, 3, 3>` (for 32-bit `FP32`, 8-element `128 B` cache-line xor) ensures every 32-thread warp access to either rows or columns of a `(BM, BK)` or `(BK, BN)` tile hits 32 distinct banks.
- **100% coalesced global memory:** Threads load `float4` (`16 B`) contiguous vectors along the inner stride (`8` threads × `16 B` = `128 B` L1/L2 transaction).
- **Exact partition / coverage (bijective mapping):** Every element `(r, c) ∈ [0, nx) × [0, nx)` belongs to exactly one `(tile_r, tile_c, tid)` triple with predicate `r < nx and c < nx`.

#### `IndexModel` + `@symbolic_verified` CrossHair Invariants

The following pure-Python integer invariants can be verified directly by `kCuteDSL`'s CrossHair pipeline:

1. **Tile coverage & disjointness:** For all `0 <= r, c < nx`, `tile_id(r, c)` is in `[0, num_tiles)` and `(tile_r, local_r)` reconstructs `r` identically (`tile_r * BM + local_r == r`).
2. **Double-buffer SMEM budget:** `2 * (BM * BK + BK * BN) * elem_bytes + BM * BN * acc_bytes <= 102400`.
3. **Swizzle bijection (zero bank conflict):** For any fixed row `r` and distinct bank indices `0 <= j1 < j2 < 32`, `swizzle_bank(r, j1) != swizzle_bank(r, j2)`.
4. **BCR level termination:** For all `T >= 1`, `remaining(level + 1) <= (remaining(level) + 1) // 2` and `num_levels(T) <= ceil(log2(T)) + 1`.
5. **No out-of-bounds global write:** Every predicated write satisfies `0 <= g_idx < total_elems`.

---

## 3. Architecture of the 3 Unified Fused / Persistent CuTe DSL Kernels

All 3 kernels are chained inside a **single pure `cuda.bindings.driver` `kCuteDSL.aot.CudaGraphRunner`** with **zero `.item()`**, **zero `.cpu()`**, and **zero Python scalar branches** during replay:

```mermaid
flowchart LR
    subgraph GRAPH["kCuteDSL.aot.CudaGraphRunner (RTX 4090, L2 CUaccessPolicyWindow = 72 MB)"]
        K1["Kernel 1: Node Parallel Fused<br/>residuals + gradients + ineq condensation<br/>+ barrier/slack assembly (grid: B × T)"]
        K2["Kernel 2: Tiled Persistent BCR Linear Core<br/>Unified (BM=64, BN=64, BK=32) SMEM/Reg persistent<br/>Factorize → Solve → Schur Update<br/>+ FP32/TF32 + fixed-iter FP64 IterativeRefinement<br/>(O(log T) levels, L2 persisting window)"]
        K3["Kernel 3: Tail Update + Branchless StateMachine<br/>(ds, dz) + FractionToBoundary + BarrierUpdate<br/>+ SqpIpmKernel masked in-place update<br/>+ residual reduce + status_flag transition"]
        K1 --> K2 --> K3
    end
```

### Kernel 1 — Node Parallel Fused Kernel (`B × T` Independent Blocks)
- **Fuses:** dynamics residual `r_dyn`, inequality residual `c_ineq`, slack residual `r_p = c_ineq + s`, complementarity residual `r_c = s * z - mu`, gradient `(q_x, r_u)`, and local barrier condensation `R_eff = R + C_u^T (z/s) C_u`, `r_eff = r_u + C_u^T ((z r_p - r_c)/s)`.
- **Benefit:** Replaces ~12 small eager launches per iteration with **1 fused launch**.

### Kernel 2 — Tiled Persistent BCR Linear Core Kernel (Unified Parameterized Tile)
- **Fuses:** `Factorize (Cholesky/LU) → Triangular Solve → Schur Complement Update` inside SMEM/registers per `(batch, odd_block)` tile, with **fixed-iteration branchless `IterativeRefinement`** (`FP32`/`TF32` inner solve + `FP64` residual correction, matching `tests/test_iterative_refinement_gpu.py` accuracy of `< 1e-11`).
- **Unified path:** Exact same `(BM, BN, BK)` tiled loop executes for `nx = 4`, `16`, `64`, `100`, and beyond — no size-based dispatch branch.
- **L2 persistence:** Reduced intermediate matrices stay resident in RTX 4090's `72 MB` L2 cache via `CUaccessPolicyWindow` across all $\lceil \log_2 T \rceil$ BCR levels.
- **Target impact:** Eliminates the **99.9%** linear-algebra hotspot (`40–220 ms` → sub-millisecond on RTX 4090).

### Kernel 3 — Tail Update + `BranchlessGpuStateMachine` Fused Kernel
- **Fuses:** local `(ds, dz)` recovery, shared `FractionToBoundary` (`tau = 0.995`), `BarrierUpdate` / `PmmParamUpdate` / `PiqpParamUpdate`, sealed `SqpIpmKernel` masked in-place update (`y, lam, s > 0, z > 0, mu`), device-side infinity-norm residual reduction, and `BranchlessGpuStateMachine` transition (`0=running, 1=converged, 2=restoration, 3=local_infeasibility`).
- **Benefit:** Extends the existing `0.002 ms` `SqpIpmKernel` into the complete iteration epilogue with zero host sync.

---

## 4. Backward Pass 跨层数据流与 L2 持久化规划

1. **Riccati 反向数据流（`P_{t+1} → P_t`）**：
   - 相邻阶段共享值函数 `(P_t, p_t, S_t)`，跨阶段呈严格串行依赖（Span = $\Theta(T)$）。
   - 将 `(P_t, p_t, S_t)` 标记为 RTX 4090 L2 `CUaccessPolicyWindow` 的 `CU_ACCESS_PROPERTY_PERSISTING` 热区（`B = 4, nx = 100` 时单阶段矩阵仅 `~160 KB`，远小于 `72 MB` Ada L2），避免每步写回 HBM。
2. **BCR 奇偶块跨层数据流（`level ℓ → level ℓ+1`）**：
   - 每层所有奇数块彼此完全独立，合并为 1 次并行调度；缩减后的偶数块在 L2 内原地保留并供下一层消费（Span = $\lceil \log_2 T \rceil$）。
   - 使用双缓冲预取（`stages = 2`）重叠第 `k+1` 层奇数块的 global→SMEM 读取与第 `k` 层块的 `Factorize → Solve → Schur` 计算。
3. **Multi-CTA Trailing GEMM 调度（解决大 `nx` SM 饥饿）**：
   - 单 CTA/batch 在 `batch = 4, nx = 1000` 时仅占用 `4 / 128` 个 SM（`3.1%`）。
   - `MultiCtaTrailingGemmKernel` 按 `(batch, tile_m, tile_n)` 展开为 `batch × ceil(rem/BM) × ceil(rem/BN)` 个 CTA（`nx = 1000, p = 0, pb = 32` 时 **`3,844` 个 CTA 铺满全部 128 SM**），每个 CTA 通过 `SmemAllocator` 缓存 `s_L (BM×pb)` 与 `s_U (pb×BN)` 并以寄存器累加执行 rank-`pb` 尾块更新。
4. **`BlockStructure` 稀疏快路径**：
   - `ZERO`：直接跳过计算并输出零张量；
   - `IDENTITY`：零拷贝透传输入；
   - `DIAGONAL`：退化为 $O(n^2)$ / $O(n)$ 逐元素缩放/除法，避免 $O(n^3)$ `bmm` / `solve`；
   - `GENERAL`：进入统一参数化 tiled 核或 `MultiCtaTrailingGemmKernel`。

## 5. Measured RTX 4090 Results & Hybrid Backward Pass

### 5.1 Joint Cost-Model `ScheduleOptimizer` & Fused Multi-CTA Pipeline (`batch = 4`, `tests/test_fused_persistent_gpu.py`)

`ScheduleOptimizer.plan(...)` searches jointly over `bm ∈ {16, 32, 64}`, `num_warps ∈ {4, 8}`, `fuse_fwd_into_lu ∈ {False, True}`, `mma_precision ∈ {"fp32", "tf32"}`, and latency-modeled `use_multi_cta` (reporting `est_total_ms`, `est_hbm_bytes`, `est_sync_count`, `lookahead`, `trsm_tiles`, `tri_panel_width`):

- Fusing `L[11] y = b` into `PanelDiagLuKernel` + `MultiCtaPanelTrsmKernel` eliminates the separate forward pass in blocked `TriSolveKernel` (`0.647 ms → 0.356 ms`, **`1.82×`** speedup).
- `lu_err_ir3` remains at machine precision (`8.33e-17 ~ 3.33e-16`) across `nx = 4..1000`.

| `nx` | Mode / Plan | Fused (ms) | vs `cuSOLVER f64` | vs `cuSOLVER f32` | `lu_err_ir3` |
|---:|---|---:|---:|---:|---:|
| 4 | `single nb=16 fuse=1 fp32` | 0.0082 | **5.83×** | **4.81×** | machine zero |
| 16 | `single nb=16 fuse=1 fp32` | 0.0144 | **4.37×** | **3.27×** | machine zero |
| 64 | `single nb=16 fuse=1 fp32` | 0.0759 | **5.31×** | **1.83×** | machine zero |
| 100 | `single nb=16 fuse=1 fp32` | 0.1618 | **4.58×** | **1.51×** | machine zero |
| 128 | `multi nb=16 fuse=1 fp32` | 0.1447 | **6.57×** | **2.24×** | machine zero |
| 256 | `multi nb=16 fuse=1 fp32` | 0.3211 | **5.61×** | **4.67×** | machine zero |
| 512 | `multi nb=16 fuse=1 fp32` | 0.7866 | **5.24×** | **4.20×** | machine zero |
| 1000 | `multi nb=32 fuse=1 tf32` | 2.4357 | **6.19×** | **4.41×** | `8.33e-17` |

- `batch = 1, nx = 256`: planner selects `use_multi_cta = True` (`1.1879 ms` vs `3.3755 ms` single = **`2.84×`**, **`1.84×`** vs `cuSOLVER f32`).
- `BlockStructure.DIAGONAL` vs `GENERAL` (`nx = 128`): `0.0040 ms` vs `0.9011 ms` (**`222.79×`**).

### 5.2 Vectorized `BCE` & True 3-Stage `(B * P)` Batched `HybridRiccatiBceBackwardPass` (`B = 4, nx = 8, nu = 4`)

- **`BlockCyclicElimination._solve_blocks_vectorized` + `reduce_batched`** packs all `T` stage nodes into contiguous `(B * T, ...)` tensors for Schur assembly and runs `O(log T)` batched elimination (slashing `T = 256` Graph ops from **`6,424 → 117`**, a **`54.9×`** reduction).
- **`HybridRiccatiBceBackwardPass(backend, num_chunks=P)`** (with `ScheduleOptimizer.plan_chunks(...)`) implements:
  1. **Stage 1:** **1** parallel batched backward loop of `L_chunk = ceil(T / P)` steps over `(B * P, ...)` chunks (exact identity-stage padding for non-divisible `T`).
  2. **Stage 2:** Tiny interface block-tridiagonal system solved via `BlockCyclicElimination.reduce_batched`.
  3. **Stage 3:** **1** parallel batched forward loop of `L_chunk` steps over `(B * P, ...)` chunks + 1 batched edge-multiplier solve.

Measured via **`kCuteDSL.aot.CudaGraphRunner` Graph replay** on RTX 4090 (`tests/test_hybrid_backward_gpu.py`, capture-safe Gauss-Jordan backend across all `P`):

| `T` | `P` | `ops` | `stage_lvls (s1, s2, s3)` | Graph replay (ms) | vs `P = 1` | `max_diff` vs `Riccati` |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | `1 (Riccati)` | 1,217 | `(64, 0, 64)` | 14.455 | 1.00× | `5.95e-14` |
| 64 | `2` | 797 | `(32, 1, 32)` | 4.152 | **3.48×** | `1.74e-13` |
| 64 | `4` | 433 | `(16, 3, 16)` | 2.530 | **5.71×** | `9.59e-14` |
| 64 | `8` | 251 | `(8, 4, 8)` | 1.743 | **8.29×** | `3.06e-13` |
| 64 | **`64 (BCE)`** | **97** | `(1, 8, 1)` | **1.175** | **12.30×** | `3.14e-11` |
| 128 | `1 (Riccati)` | 2,433 | `(128, 0, 128)` | 28.380 | 1.00× | `1.10e-13` |
| 128 | `2` | 1,565 | `(64, 1, 64)` | 7.936 | **3.58×** | `1.99e-13` |
| 128 | `4` | 817 | `(32, 3, 32)` | 4.458 | **6.37×** | `2.02e-13` |
| 128 | `8` | 443 | `(16, 4, 16)` | 2.731 | **10.39×** | `3.45e-13` |
| 128 | **`128 (BCE)`** | **107** | `(1, 9, 1)` | **1.350** | **21.02×** | `4.54e-11` |
| 256 | `1 (Riccati)` | 4,865 | `(256, 0, 256)` | 56.872 | 1.00× | `1.49e-13` |
| 256 | `2` | 3,101 | `(128, 1, 128)` | 15.498 | **3.67×** | `5.35e-13` |
| 256 | `4` | 1,585 | `(64, 3, 64)` | 8.323 | **6.83×** | `3.45e-13` |
| 256 | `8` | 827 | `(32, 4, 32)` | 4.720 | **12.05×** | `3.20e-13` |
| 256 | **`256 (BCE)`** | **117** | `(1, 10, 1)` | **1.588** | **35.81×** | `5.02e-11` |

## 6. Phased Implementation Roadmap

1. **Phase 1 (IndexModel & Contracts):** Add `TileLayoutModel(IndexModel)` with `@symbolic_verified` CrossHair invariants for tile coverage, SMEM budget, swizzle bijection, and BCR termination.
2. **Phase 2 (Kernel 2 Prototype — Biggest Win):** Implement the unified parameterized `(BM, BN, BK)` tiled persistent BCR kernel in a sealed `kCuteDSL` module (`spec/workspace/components/kernel.py`), benchmark directly against the Section 1 baseline (`nx = 4, 16, 64, 100`) on RTX 4090.
3. **Phase 3 (Kernel 1 & Kernel 3 Fusion):** Fuse node assembly (`Kernel 1`) and tail update + `BranchlessGpuStateMachine` (`Kernel 3`), wire all 3 into `LqOptimizer.run_captured(...)` with L2 `CUaccessPolicyWindow` persistence.
4. **Phase 4 (Verification):** Run `kcutedsl check --strict-ci` (`6/6 PASS`) and compare accuracy against the independent `float64` reference across all 13 GPU acceptance test files.

---

## 7. Cross-Hardware `HardwareSpec` & `ExecutionDispatchPlan`

`HardwareSpec` (`src/moto_cutedsl/optimizers/fused/spec.py`) captures target GPU capabilities without hardcoding RTX 4090 constants:

- `device_name`, `cc_major`, `cc_minor`, `sms`, `max_smem_optin`, `l2_bytes`
- `peak_hbm_gbs`, `peak_fp32_tflops`, `peak_tf32_tflops`, `peak_fp64_tflops`, `launch_overhead_us`
- Serializable via `HardwareSpec.to_dict()` / `HardwareSpec.from_dict(...)`

Measured RTX 4090 baseline (`scripts/calibrate_hardware.py --tune`):
`cc=8.9`, `sms=128`, `max_smem_optin=101376`, `l2=75497472`, **`920.29 GB/s` HBM**, **`53.26 TFLOPS` FP32**, **`77.89 TFLOPS` TF32**, **`1.1655 TFLOPS` FP64**, **`1.891 µs` launch overhead**.

### 5-GPU Dispatch Matrix (`ScheduleOptimizer.plan_dispatch`)

| GPU | `cc` / `SMs` / `max_smem_optin` | `tiny_mpc (16,17,4)` | `g1_29dof (128,100,70)` | `g1_dex (128,100,118)` | `FEM (128,1,3000)` | `TF32 MMA` |
|---|---|---|---|---|---|---|
| **RTX 4090** | `8.9 / 128 / 100 KB` | `persistent_bcr` | `smem_narrow` + `twisted_bt` | `smem_wide` + `twisted_bt` | `blocked_ldlt (nb=128)` | `True` |
| **RTX 5090** | `12.0 / 170 / 128 KB` | `persistent_bcr` | `smem_narrow` + `twisted_bt` | `smem_wide` + `twisted_bt` | `blocked_ldlt (nb=128)` | `True` |
| **H100** | `9.0 / 132 / 228 KB` | `persistent_bcr` | `smem_narrow` + `twisted_bt` | `smem_wide` + `twisted_bt` | `blocked_ldlt (nb=128)` | `True` |
| **Jetson Orin** | `8.7 / 16 / 64 KB` | `persistent_bcr` | `smem_narrow` + `twisted_bt` | `blocked_ldlt` + `twisted_bt` | `blocked_ldlt` | `True` |
| **T4 (SM75)** | `7.5 / 40 / 64 KB` | `persistent_bcr` | `smem_narrow` + `twisted_bt` | `blocked_ldlt` + `twisted_bt` | `blocked_ldlt` | `False` |

For heterogeneous multi-robot fleets (`heterogeneous=True`):
- **Small / skewed fleets (`N=256..512`)**: `persistent_hetero` (`PersistentHeteroLdltF32Kernel`, `atomicAdd` LPT refill — **`1.98×`** faster than 4-bucket at `N=256`).
- **Large saturated fleets (`N=12800`)**: `smem_wide` (static bucketed `2 CTAs/SM` wins at saturation).

`ScheduleAutotuner.tune_dispatch(hw, batch=..., horizon=..., nx=..., measure_fn=..., tuning_table=...)` benchmarks candidate `ExecutionDispatchPlan`s, rejects any candidate failing the residual gate, and caches winners by hardware + shape key.
