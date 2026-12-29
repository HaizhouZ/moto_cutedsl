---
name: kcutedsl-authoring
description: Author OOP CuTe DSL kernels under kCuteDSL with C++20 traits, capability views, SmemArena, @cute.jit device helpers, @cute.extern, and zero AST/ownership lint errors.
contract:
  applies_to: [device_kernel, device_jit, host_spec, host_workspace]
  handles_stages: [style_and_types, ownership_lint]
  requires: [typed_capability_views, explicit_cutlass_range, strict_types]
  forbids: [raw_cute_tensor_kernel_arg, bare_python_range_in_kernel, weak_any_views, device_runtime_dbc_decorators, silent_fallback]
---

# Skill: kCuteDSL OOP Kernel Authoring

Use this skill when creating or modifying a CuTe DSL operator (`Spec`, `Workspace`, `KernelComponent`, `CuteKernel`) or resolving `style_and_types` / `ownership_lint` failures.

## Trust Boundary
`kCuteDSL` is a **business-code OOP framework**, not a formal verifier of CuTe internals. Invoke CuTe DSL primitives (`TiledCopy`, `TiledMma`, `Swizzle`, TMA, WGMMA, `tcgen05`, `SmemAllocator`, `dsl_user_op`, `@cute.extern`) directly inside `CuteKernel` / `KernelComponent`.

## Authoring Workflow
1. **Always start from the scaffolder** (never hand-write boilerplate):
   ```bash
   uv run kcutedsl new-op my_op --dest src --register
   ```
2. **Keep layers separated**:
   - `spec.py`: frozen compile-time constants + non-trivial `validate()`.
   - `workspace.py`: exclusive `MoveOnly` owner of private `self._*` buffers; expose only `@public_access` typed views (`GMemRead[F32]`, etc.); zero loops; rebind inside `with binding_change(...):`.
   - `components.py`: stateless borrowed method objects; decorate device helper subroutines with `@cute.jit` whenever they use `cutlass.range_constexpr`/`cutlass.range`.
   - `kernel.py`: `@aot_kernel` orchestrator importing `cute`/`cutlass` from `kCuteDSL.dsl`, with `CuteStreamLike`, `CuteTensorLike`, and typed capability views (never `Any` or raw `cute.Tensor`).
   - **Zero fallback policy (hard rule)**: NEVER write `try/except` fake `cute`/`cutlass` fallbacks, NEVER silently fall back from a GPU kernel to a CPU/NumPy/PyTorch path inside an operator, and NEVER swallow errors with fail-open fallbacks — fail loudly and fix the root cause.
   - `model.py` (optional): pure-Python business invariants only.
3. **Iterate with machine-readable feedback** (look up any `KCxxx` code directly from code):
   ```bash
   uv run kcutedsl lint --format json src
   uv run kcutedsl explain KC203
   ```
