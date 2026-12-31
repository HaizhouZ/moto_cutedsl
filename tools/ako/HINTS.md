# AKO4ALL Hints — `moto_cutedsl`

Hard constraints for any kernel optimization iteration inside this repository:

- **Static Safety & Governance**:
  - Never bypass `StaticScheduleValidator` or `kCuteDSL` sealed-module rules (`KA101`–`KA405`).
  - Keep `src/moto_cutedsl/` pure: zero `import torch`, zero `import cuda.bindings.driver`, zero bare `cute.compile`, zero `.cpu()` / `.numpy()` / `.item()` / `.tolist()` / `.synchronize()`.
  - Keep `tools/ako/` outside `enforced_modules = ["src/moto_cutedsl"]`.
- **Zero Unapproved Fallbacks**:
  - Never introduce silent slow-path fallbacks, fake mocks, or `try/except` fallbacks.
  - Zero cuSOLVER calls inside CUDA Graph capture.
- **Measurement & Correctness Gate**:
  - Require `SYNCS=0`, `CORRECT=True`, `REL_ERR <= 1e-4` (with `eq_rel <= 1e-4`, `stat_rel <= 1e-4` for full KKT checks).
  - Report median timing over 50 `CudaGraphRunner` replays after warmup (never eager timings).
  - Verify final winning changes with `uv run --no-sync kcutedsl check --strict-ci` (`6/6 PASS`).
- **Inter-Kernel Architecture & Async Multi-Stream Pipelining (EXPLICITLY ALLOWED & ENCOURAGED)**:
  - You are explicitly permitted to reshape **inter-kernel boundaries** (fusing/splitting kernels, reorganizing flat buffer layouts, and hoisting cross-kernel data reuse such as `inv_d` / `inv_d_root`).
  - You are explicitly permitted to build **complex async multi-stream pipelines** (CUDA Graph multi-stream fork/join via `CudaEvent` / stream waits) as long as **host-device syncs remain `SYNCS=0`** and the schedule passes **`StaticScheduleValidator`** (deadlock-free, monotonic `uint32` counters, race-free).
- **Target Hardware**:
  - NVIDIA GeForce RTX 4090 (`sm_89`, `128` SMs, `48 KB` static SMEM cap per CTA).
  - Check `ptxas -v --gpu-name=sm_89` for registers, stack frame, and spill bytes on every kernel rewrite.
