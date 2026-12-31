"""Live RTX 4090 CUDA implementation of ``BlockLinalgBackend`` for tests.

Lives outside ``src/moto_cutedsl`` so the entire ``moto_cutedsl`` package remains 100% sealed
under ``enforced_modules = ["src/moto_cutedsl"]`` with zero ``torch`` / ``cuda.bindings`` /
``cute.compile`` imports.
"""

from __future__ import annotations

from typing import Any

import cuda.bindings.driver as cuda_drv
import torch
from cutlass.cute.runtime import from_dlpack
from kCuteDSL.dsl import cute
from kCuteDSL.types import CuteStreamLike, CuteTensorLike

from moto_cutedsl.model import BlockLinalgBackend

_DTYPE_MAP: dict[str, torch.dtype] = {
    "float32": torch.float32,
    "float64": torch.float64,
}


class TensorHandle:
    """Thin ``CuteTensorLike`` view wrapping a CUDA ``torch.Tensor``."""

    def __init__(self, tensor: torch.Tensor) -> None:
        self._tensor = tensor

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(self._tensor.shape)

    def __getitem__(self, idx: Any) -> Any:
        sub: Any = self._tensor[idx]
        if isinstance(sub, torch.Tensor):
            return TensorHandle(sub)
        return sub

    def __setitem__(self, idx: Any, value: Any) -> None:
        self._tensor[idx] = value.unwrap() if isinstance(value, TensorHandle) else value

    def __float__(self) -> float:
        return float(self._tensor.item())

    def unwrap(self) -> torch.Tensor:
        return self._tensor


def unwrap_tensor(handle: CuteTensorLike) -> torch.Tensor:
    if isinstance(handle, TensorHandle):
        return handle.unwrap()
    if isinstance(handle, torch.Tensor):
        return handle
    fn = getattr(handle, "unwrap", None)
    if callable(fn):
        val = fn()
        if isinstance(val, torch.Tensor):
            return val
    raise TypeError(f"Expected torch.Tensor or TensorHandle, got {type(handle).__name__}")


class TorchCudaBlockLinalgBackend(BlockLinalgBackend):
    """Live RTX 4090 block-level backend executing local block solves and CuTe DSL kernel."""

    def __init__(self) -> None:
        self._solve_calls = 0

    @property
    def solve_calls(self) -> int:
        return self._solve_calls

    def reset_counters(self) -> None:
        self._solve_calls = 0

    def device_of(self, handle: CuteTensorLike) -> torch.device:
        return unwrap_tensor(handle).device

    def tensor_i32(self, values: list[int], *, device: object) -> torch.Tensor:
        return torch.tensor(values, dtype=torch.int32, device=device)  # type: ignore[arg-type]

    def zeros(self, shape: tuple[int, ...], *, dtype: str, device: object) -> TensorHandle:
        return TensorHandle(torch.zeros(shape, dtype=_DTYPE_MAP[dtype], device=device))  # type: ignore[arg-type]

    def ones(self, shape: tuple[int, ...], *, dtype: str, device: object) -> TensorHandle:
        return TensorHandle(torch.ones(shape, dtype=_DTYPE_MAP[dtype], device=device))  # type: ignore[arg-type]

    def full(
        self, shape: tuple[int, ...], value: float, *, dtype: str, device: object
    ) -> TensorHandle:
        return TensorHandle(
            torch.full(shape, value, dtype=_DTYPE_MAP[dtype], device=device)  # type: ignore[arg-type]
        )

    def eye(self, n: int, *, dtype: str, device: object) -> TensorHandle:
        return TensorHandle(torch.eye(n, dtype=_DTYPE_MAP[dtype], device=device))  # type: ignore[arg-type]

    def bmm(self, a: CuteTensorLike, b: CuteTensorLike) -> TensorHandle:
        return TensorHandle(torch.bmm(unwrap_tensor(a), unwrap_tensor(b)))

    def solve(self, a: CuteTensorLike, b: CuteTensorLike) -> TensorHandle:
        self._solve_calls += 1
        return TensorHandle(torch.linalg.solve(unwrap_tensor(a), unwrap_tensor(b)))

    def cat(self, tensors: tuple[CuteTensorLike, ...], dim: int) -> TensorHandle:
        return TensorHandle(torch.cat([unwrap_tensor(t) for t in tensors], dim=dim))

    def arange(self, start: int, end: int, *, device: object) -> TensorHandle:
        return TensorHandle(torch.arange(start, end, device=device))  # type: ignore[arg-type]

    def current_stream(self, stream: CuteStreamLike | None) -> Any:
        if stream is None:
            return cuda_drv.CUstream(torch.cuda.current_stream().cuda_stream)
        if isinstance(stream, torch.cuda.Stream):
            return cuda_drv.CUstream(stream.cuda_stream)
        if isinstance(stream, cuda_drv.CUstream):
            return stream
        return cuda_drv.CUstream(int(stream))  # type: ignore[arg-type]

    def launch_hippo_update(
        self,
        kernel: Any,
        compiled_cache: object,
        y: CuteTensorLike,
        lam: CuteTensorLike,
        s: CuteTensorLike,
        z: CuteTensorLike,
        mu: CuteTensorLike,
        dy: CuteTensorLike,
        dlam: CuteTensorLike,
        ds: CuteTensorLike,
        dz: CuteTensorLike,
        alpha_p: CuteTensorLike,
        alpha_d: CuteTensorLike,
        comp_gap: CuteTensorLike,
        batch_size: int,
        ny: int,
        ne: int,
        ni: int,
        stream: CuteStreamLike,
    ) -> object:
        cu_stream = self.current_stream(stream)
        args = (
            from_dlpack(unwrap_tensor(y), assumed_align=16),
            from_dlpack(unwrap_tensor(lam), assumed_align=16),
            from_dlpack(unwrap_tensor(s), assumed_align=16),
            from_dlpack(unwrap_tensor(z), assumed_align=16),
            from_dlpack(unwrap_tensor(mu), assumed_align=16),
            from_dlpack(unwrap_tensor(dy), assumed_align=16),
            from_dlpack(unwrap_tensor(dlam), assumed_align=16),
            from_dlpack(unwrap_tensor(ds), assumed_align=16),
            from_dlpack(unwrap_tensor(dz), assumed_align=16),
            from_dlpack(unwrap_tensor(alpha_p), assumed_align=16),
            from_dlpack(unwrap_tensor(alpha_d), assumed_align=16),
            from_dlpack(unwrap_tensor(comp_gap), assumed_align=16),
            batch_size,
            ny,
            ne,
            ni,
            cu_stream,
        )
        compiled: Any = compiled_cache
        if compiled is None:
            compiled = cute.compile(kernel.launch, *args)
        compiled(*args)
        return compiled
