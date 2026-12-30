"""Hardware-parameterized unified schedule planner and spec for fused CuTe DSL kernels."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from kCuteDSL.contracts import ContractBase, invariant
from kCuteDSL.core import KernelSpec
from kCuteDSL.types import CuteStreamLike, CuteTensorLike

from moto_cutedsl.model import BlockStructure


@invariant(lambda self: self.sms > 0, "sms must be positive")
@invariant(lambda self: self.smem_bytes > 0, "smem_bytes must be positive")
@invariant(lambda self: self.regs_per_sm > 0, "regs_per_sm must be positive")
@invariant(lambda self: self.l2_bytes > 0, "l2_bytes must be positive")
@dataclass(frozen=True)
class HardwareSpec(KernelSpec):
    """Target GPU hardware specification (defaults to NVIDIA GeForce RTX 4090)."""

    sms: int = 128
    smem_bytes: int = 100 * 1024
    regs_per_sm: int = 65536
    l2_bytes: int = 72 * 1024 * 1024
    peak_fp32_tflops: float = 82.6
    peak_bw_gbps: float = 1008.0

    def validate(self) -> None:
        if self.sms <= 0:
            raise ValueError("sms must be positive")
        if self.smem_bytes <= 0:
            raise ValueError("smem_bytes must be positive")
        if self.regs_per_sm <= 0:
            raise ValueError("regs_per_sm must be positive")
        if self.l2_bytes <= 0:
            raise ValueError("l2_bytes must be positive")


@dataclass(frozen=True)
class TileSchedulePlan(ContractBase):
    """Optimal unified tile schedule selected under hard SMEM/register constraints."""

    bm: int
    bn: int
    bk: int
    num_warps: int
    stages: int
    smem_bytes: int
    cta_occupancy: int
    hong_kung_io_ratio: float
    roofline_intensity: float
    brent_upper_bound: float
    l2_fits: bool
    trailing_tiles_m: int = 0
    trailing_tiles_n: int = 0
    trailing_ctas: int = 0
    use_multi_cta: bool = False
    trsm_tiles: int = 0
    tri_panel_width: int = 32


@invariant(lambda self: self.batch_size > 0, "batch_size must be positive")
@invariant(lambda self: self.horizon > 0, "horizon must be positive")
@invariant(lambda self: self.state_dim > 0, "state_dim must be positive")
@invariant(lambda self: self.bm > 0 and self.bn > 0 and self.bk > 0, "tile dims must be positive")
@invariant(lambda self: 1 <= self.block_size <= 1024, "block_size must be in [1, 1024]")
@dataclass(frozen=True)
class FusedPipelineSpec(KernelSpec):
    """Unified parameterized spec shared across all 3 fused/persistent CuTe DSL kernels."""

    batch_size: int = 4
    horizon: int = 16
    state_dim: int = 16
    input_dim: int = 8
    eq_dim: int = 272
    ineq_dim: int = 256
    bm: int = 64
    bn: int = 64
    bk: int = 32
    num_warps: int = 4
    stages: int = 2
    block_size: int = 128
    mu_min: float = 1e-8
    mu_shrink: float = 0.5
    barrier_factor: float = 0.2
    eq_tol: float = 1e-4
    ineq_tol: float = 1e-5
    compl_tol: float = 1e-4
    stat_tol: float = 1e-3

    def validate(self) -> None:
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self.horizon <= 0:
            raise ValueError("horizon must be positive")
        if self.state_dim <= 0:
            raise ValueError("state_dim must be positive")
        if self.bm <= 0 or self.bn <= 0 or self.bk <= 0:
            raise ValueError("tile dims must be positive")
        if not (1 <= self.block_size <= 1024):
            raise ValueError("block_size must be in [1, 1024]")


class ScheduleOptimizer(ContractBase):
    """Constraint-based unified tile planner (ZERO size-based specialization branches).

    Selects the single best ``(BM, BN, BK, num_warps, stages)`` maximizing arithmetic
    intensity and SM occupancy under hard ``HardwareSpec`` SMEM & register budgets.
    """

    @staticmethod
    def plan(
        hw: HardwareSpec,
        *,
        batch_size: int,
        horizon: int,
        nx: int,
        elem_bytes: int = 4,
        acc_bytes: int = 4,
    ) -> TileSchedulePlan:
        """Solve constrained tile selection over ``(BM, BN, BK, num_warps, stages)``."""
        candidates = (
            (32, 32, 32, 4, 2),
            (64, 64, 32, 4, 2),
            (64, 64, 32, 8, 2),
            (64, 64, 16, 4, 2),
            (128, 64, 32, 8, 2),
        )
        best: TileSchedulePlan | None = None
        best_score = -1.0
        working_set = batch_size * horizon * nx * nx * elem_bytes * 4
        l2_fits = working_set <= hw.l2_bytes
        bcr_levels = max(1, math.ceil(math.log2(max(horizon, 2))))
        work_flops = float(batch_size * horizon) * (2.0 * (float(nx) ** 3) / 3.0)
        span_flops = float(bcr_levels) * (2.0 * (float(nx) ** 3) / 3.0)
        brent_bound = work_flops / float(hw.sms) + span_flops

        for bm, bn, bk, warps, stages in candidates:
            smem = stages * (bm * bk + bk * bn) * elem_bytes + bm * bn * acc_bytes
            if smem > hw.smem_bytes:
                continue
            threads = warps * 32
            regs_needed = threads * 64
            if regs_needed > hw.regs_per_sm:
                continue
            occ_smem = hw.smem_bytes // smem
            occ_regs = hw.regs_per_sm // regs_needed
            occ = max(1, min(occ_smem, occ_regs, 8))
            # Hong-Kung optimal ratio: FLOPs / bytes moved for one tiled GEMM/Schur step
            flops = 2.0 * float(bm * bn * bk)
            bytes_moved = float((bm * bk + bk * bn + bm * bn) * elem_bytes)
            intensity = flops / bytes_moved
            hk_ratio = float(bm * bn) / math.sqrt(float(smem))
            rem = max(0, nx - bm)
            t_m = (rem + bm - 1) // bm if rem > 0 else 0
            t_n = (rem + bn - 1) // bn if rem > 0 else 0
            t_ctas = batch_size * t_m * t_n
            num_panels = max(1, (nx + bm - 1) // bm)
            # First-principles single-CTA vs multi-CTA latency model (no nx threshold).
            trailing_flops = float(batch_size) * 2.0 * float(rem) * float(rem) * float(bm)
            cta_flops_s = (hw.peak_fp32_tflops * 1e12 * 0.008) / float(hw.sms)
            single_sms = float(max(1, min(batch_size, hw.sms)))
            multi_sms = float(max(1, min(t_ctas, hw.sms)))
            t_single_s = trailing_flops / (single_sms * cta_flops_s)
            launch_s = 30e-6
            t_multi_s = (trailing_flops / (multi_sms * cta_flops_s)) + float(num_panels) * launch_s
            use_multi = (t_ctas > batch_size) and (t_multi_s < t_single_s)
            trsm_t = (rem + threads - 1) // threads if rem > 0 else 0
            score = intensity * math.log2(1.0 + float(occ))
            if score > best_score:
                best_score = score
                best = TileSchedulePlan(
                    bm=bm,
                    bn=bn,
                    bk=bk,
                    num_warps=warps,
                    stages=stages,
                    smem_bytes=smem,
                    cta_occupancy=occ,
                    hong_kung_io_ratio=hk_ratio,
                    roofline_intensity=intensity,
                    brent_upper_bound=brent_bound,
                    l2_fits=l2_fits,
                    trailing_tiles_m=t_m,
                    trailing_tiles_n=t_n,
                    trailing_ctas=t_ctas,
                    use_multi_cta=use_multi,
                    trsm_tiles=trsm_t,
                    tri_panel_width=bm,
                )

        if best is None:
            raise ValueError("No feasible tile schedule satisfies HardwareSpec constraints.")
        return best

    @staticmethod
    def plan_block_op(structure: str) -> str:
        """Planner-selected lowering action for a ``BlockStructure`` tag."""
        if structure == BlockStructure.ZERO:
            return "skip_zero"
        if structure == BlockStructure.IDENTITY:
            return "passthrough_identity"
        if structure == BlockStructure.DIAGONAL:
            return "diag_scale"
        return "tiled_gemm"


class FusedSolveAdapter(ContractBase):
    """Wraps a ``BlockLinalgBackend`` to route vector ``solve`` calls through fused kernels.

    Keeps ``src/moto_cutedsl`` 100% pure (zero ``torch``, zero ``cuda.bindings.driver``, zero
    bare ``cute.compile``) while allowing ``LqOptimizer``, ``BlockCyclicElimination``, and
    ``NullSpaceProjection`` to execute solves through ``PersistentBcrFactorSolveKernel``.
    """

    def __init__(
        self,
        base_backend: Any,
        fused_vec_solve: Callable[[Any, Any], Any],
    ) -> None:
        super().__init__()
        self._base = base_backend
        self._fused_vec_solve = fused_vec_solve
        self._fused_kernel_calls = 0

    @property
    def fused_kernel_calls(self) -> int:
        return self._fused_kernel_calls

    @property
    def solve_calls(self) -> int:
        return int(getattr(self._base, "solve_calls", 0))

    def device_of(self, handle: CuteTensorLike) -> object:
        return self._base.device_of(handle)

    def zeros(self, shape: tuple[int, ...], *, dtype: str, device: object) -> CuteTensorLike:
        out: CuteTensorLike = self._base.zeros(shape, dtype=dtype, device=device)
        return out

    def ones(self, shape: tuple[int, ...], *, dtype: str, device: object) -> CuteTensorLike:
        out: CuteTensorLike = self._base.ones(shape, dtype=dtype, device=device)
        return out

    def full(
        self, shape: tuple[int, ...], value: float, *, dtype: str, device: object
    ) -> CuteTensorLike:
        out: CuteTensorLike = self._base.full(shape, value, dtype=dtype, device=device)
        return out

    def eye(self, n: int, *, dtype: str, device: object) -> CuteTensorLike:
        out: CuteTensorLike = self._base.eye(n, dtype=dtype, device=device)
        return out

    def bmm(self, a: CuteTensorLike, b: CuteTensorLike) -> CuteTensorLike:
        out: CuteTensorLike = self._base.bmm(a, b)
        return out

    def solve(self, a: CuteTensorLike, b: CuteTensorLike) -> CuteTensorLike:
        a_fn = getattr(a, "unwrap", None)
        b_fn = getattr(b, "unwrap", None)
        a_raw = a_fn() if callable(a_fn) else a
        b_raw = b_fn() if callable(b_fn) else b
        if getattr(b_raw, "ndim", 0) == 2 and getattr(a_raw, "ndim", 0) == 3:
            self._fused_kernel_calls += 1
            sol = self._fused_vec_solve(a_raw, b_raw)
            if callable(a_fn):
                ctor: Any = type(a)
                wrapped: CuteTensorLike = ctor(sol)
                return wrapped
            return sol
        res: CuteTensorLike = self._base.solve(a, b)
        return res

    def cat(self, tensors: tuple[CuteTensorLike, ...], dim: int) -> CuteTensorLike:
        out: CuteTensorLike = self._base.cat(tensors, dim=dim)
        return out

    def arange(self, start: int, end: int, *, device: object) -> CuteTensorLike:
        out: CuteTensorLike = self._base.arange(start, end, device=device)
        return out

    def current_stream(self, stream: CuteStreamLike | None) -> CuteStreamLike:
        out: CuteStreamLike = self._base.current_stream(stream)
        return out

    def launch_hippo_update(
        self,
        kernel: object,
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
        return self._base.launch_hippo_update(
            kernel,
            compiled_cache,
            y,
            lam,
            s,
            z,
            mu,
            dy,
            dlam,
            ds,
            dz,
            alpha_p,
            alpha_d,
            comp_gap,
            batch_size,
            ny,
            ne,
            ni,
            stream,
        )


class StructuredBlockOps(ContractBase):
    """Structure-aware block operations dispatching on ``BlockStructure`` tags."""

    @staticmethod
    def bmm(
        backend: Any,
        a: Any,
        b: Any,
        *,
        structure: str = BlockStructure.GENERAL,
    ) -> Any:
        """Compute ``A @ B`` via ``ScheduleOptimizer.plan_block_op`` lowering."""
        action = ScheduleOptimizer.plan_block_op(structure)
        if action == "passthrough_identity":
            return b
        a_fn = getattr(a, "unwrap", None)
        b_fn = getattr(b, "unwrap", None)
        a_t: Any = a_fn() if callable(a_fn) else a
        b_t: Any = b_fn() if callable(b_fn) else b
        if action == "skip_zero":
            out_shape = (int(a_t.shape[0]), int(a_t.shape[1]), int(b_t.shape[2]))
            res_z = a_t.new_zeros(out_shape)
            return type(b)(res_z) if callable(b_fn) else res_z
        if action == "diag_scale":
            diag = a_t.diagonal(dim1=-2, dim2=-1).unsqueeze(-1)
            res_d = diag * b_t
            return type(b)(res_d) if callable(b_fn) else res_d
        return backend.bmm(a, b)

    @staticmethod
    def solve(
        backend: Any,
        a: Any,
        b: Any,
        *,
        structure: str = BlockStructure.GENERAL,
    ) -> Any:
        """Solve ``A x = b`` via ``ScheduleOptimizer.plan_block_op`` lowering."""
        action = ScheduleOptimizer.plan_block_op(structure)
        if action == "passthrough_identity":
            return b
        if action == "skip_zero":
            raise ValueError("Cannot solve singular ZERO-structured block.")
        if action == "diag_scale":
            a_fn = getattr(a, "unwrap", None)
            b_fn = getattr(b, "unwrap", None)
            a_t: Any = a_fn() if callable(a_fn) else a
            b_t: Any = b_fn() if callable(b_fn) else b
            diag = a_t.diagonal(dim1=-2, dim2=-1)
            if b_t.ndim == 3:
                diag = diag.unsqueeze(-1)
            res_d = b_t / diag
            return type(b)(res_d) if callable(b_fn) else res_d
        return backend.solve(a, b)


__all__ = [
    "FusedPipelineSpec",
    "FusedSolveAdapter",
    "HardwareSpec",
    "ScheduleOptimizer",
    "StructuredBlockOps",
    "TileSchedulePlan",
]
