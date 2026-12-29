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
  - Enforce module dependencies and public interfaces with `tach.toml` (`tach check`).
  - Use `kCuteDSL.contracts` (`ContractBase`, `@require`, `@ensure`, `@invariant`, `@host_contract`) on host interfaces/specs/models ONLY — NEVER on `@cute.kernel`/`@cute.jit`.
  - Seal kCuteDSL directories under `[tool.kcutedsl].enforced_modules` with `strict_ci = true`.
- **Zero Fallback Policy**: NEVER write `try/except` fake `cute`/`cutlass` fallbacks, CPU fallback paths inside GPU operators, fake CPU mocks, or fail-open checks — always fail closed and fix the root cause.
- **Rule Lookup (Single Source of Truth)**: Run `uv run kcutedsl explain --all` or `uv run kcutedsl explain <CODE>` for exact remediation recipes for all `KC101`–`KC508` and `KA101`–`KA404` rules.

## 2. Unified Verification Gate (Never Bypass CI or `--no-verify`)
```bash
# Fast incremental loop (auto-format + stop on first failure + next_command):
uv run kcutedsl check --changed --fix --stop-on-fail --format json
# Full pre-commit / CI gate:
uv run kcutedsl check --strict-ci
```

## 3. Skills Routing (Read On Demand)
| Skill Path | When to Read |
|---|---|
| `skills/kcutedsl-arch/SKILL.md` | Module/interface boundaries (`tach.toml`), `icontract`, `@host_contract` |
| `skills/kcutedsl-authoring/SKILL.md` | Authoring `Spec`/`Workspace`/`KernelComponent`/`CuteKernel` & `KC*` fixes |
| `skills/kcutedsl-aot-graph/SKILL.md` | `AotSpec`, `@variants`, CMake/`--emit-stubs`, `CudaStream`/`CudaEvent`/`CudaGraphRunner` |
| `skills/kcutedsl-testing/SKILL.md` | Hypothesis PBT, `RuleBasedStateMachine`, GPU differential/Graph & CrossHair |
| `skills/kcutedsl-verify/SKILL.md` | Unified `kcutedsl check` triage loop & sealed-module CI (`KA*`) |
