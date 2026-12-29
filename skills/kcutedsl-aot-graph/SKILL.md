---
name: kcutedsl-aot-graph
description: Configure automated AOT compilation, TVM-FFI/C export, explicit CUDA streams, and CUDA Graph capture/replay for kCuteDSL kernels.
contract:
  applies_to: [host_launch, device_jit]
  handles_stages: [ownership_lint]
  requires: [explicit_stream_arg, non_default_capture_stream, aot_signature_bijection]
  forbids: [host_sync_in_launch, ad_hoc_cute_compile_in_launch, device_runtime_dbc_decorators]
---

# Skill: kCuteDSL Automated AOT, Stream & CUDA Graph Integration

Use this skill when exposing a `CuteKernel` for AOT compilation, C/shared-library export, multi-stream execution, or CUDA Graph capture.

## 1. Declaring an `AotSpec` & Explicit `@variants(...)`

Inside `CuteKernel.aot_signature(self) -> AotSpec`:
- Represent dynamic runtime dimensions with `SymDim(name="N", divisibility=...)` (lowers to `cute.SymInt(divisibility=...)`). Reuse the same `SymDim.name` across tensors that share a symbolic dimension.
- For non-compact dynamic row-major tensors, set `stride_mode="dynamic_row_major"` (lowers to `make_fake_tensor(..., sym_int32, sym_int64)`).
- For variant-dependent optional operands, set `optional=True, enabled=self.spec.use_feature` (omitted from C ABI when disabled, retained as `Any | None` in `.pyi` stubs). Raw device handles use `dtype="pointer"`.
- Decorate multi-specialization kernels with `@variants(SpecA(), SpecB())` (explicit non-Cartesian list, deduplicated by `cache_key()`).
- Set `assumed_align` to match vectorized load/store alignment (typically `16` or `128`).
- Set `access` (`"read"`, `"write"`, or `"readwrite"`) matching the kernel's capability views.
- Keep `enable_tvm_ffi=True` for minimum-overhead PyTorch/DLPack dispatch unless a custom ABI is required.

```python
def aot_signature(self) -> AotSpec:
    n_dim = SymDim("N", divisibility=self.spec.vec_width)
    return AotSpec(
        name="vec_add",
        tensors=(
            SymbolicTensorSpec("a", "float32", (n_dim,), assumed_align=self.spec.align_bytes, access="read"),
            SymbolicTensorSpec("b", "float32", (n_dim,), assumed_align=self.spec.align_bytes, access="read"),
            SymbolicTensorSpec("c", "float32", (n_dim,), assumed_align=self.spec.align_bytes, access="write"),
        ),
        enable_tvm_ffi=True,
    )
```

## 2. Compiling, Exporting Artifacts & Generating `.pyi` Typed Stubs

- **In-process AOT + cache**:
  ```python
  compiler = AotCompiler(cache_dir=".kcutedsl_cache")
  artifact = kernel.compile_aot(compiler)
  artifact(a, b, c, stream=CudaStream.current())
  ```
- **C header / object / `.so` export, CMake fragment & typed `.pyi` stubs**:
  ```bash
  uv run kcutedsl aot examples.vec_add.kernel --export-dir build/aot --build-shared --emit-stubs build/aot/_aot_programs.pyi --emit-cmake build/aot/kcutedsl_aot.cmake
  ```
  Use `--dry-run --emit-stubs ...` to refresh editor/pyright `.pyi` stubs without invoking `cute.compile`.

## 3. Explicit Stream & CUDA Graph Rules

1. **Always create a non-default stream** for CUDA Graph capture via `stream = CudaStream.create()`. Never capture on legacy default stream `0` (`CudaStream.require_non_default()` enforces this).
2. **Zero host-device communication inside capture (`KC401`)**: `kcutedsl lint` (`KC401`) and `CudaStream.synchronize()` reject host syncs and D2H/H2D transfers. **Avoid host-device communication whenever possible** (keep reductions/stopping checks on-device or use `CudaEvent`). Only as a last resort *outside* CUDA Graph capture, scope the minimal lines with `with allow_host_comm(reason="<concrete reason>"):` (or `@allow_host_comm(reason="...")`).
3. **Always verify capture equivalence** using `assert_graph_capture_matches_eager`:
   ```python
   with CudaGraphRunner(warmup_iters=3) as runner:
       runner.capture(lambda st: artifact(a, b, c, stream=st), owner=kernel)
       runner.replay(sync=True)
   ```
4. **Static buffer addresses**: During replay, copy new input data into the captured input buffers (`a.copy_(new_a)`) before calling `runner.replay()`.
