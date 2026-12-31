"""Shared non-assignable component helpers for the fused/persistent CuTe DSL kernels."""

from __future__ import annotations

from cutlass._mlir import ir as mlir_ir
from cutlass._mlir.dialects import llvm
from kCuteDSL.core import KernelComponent
from kCuteDSL.dsl import cute, cutlass

from moto_cutedsl.optimizers.fused.spec import FusedPipelineSpec


class FusedMathComponent(KernelComponent[FusedPipelineSpec]):
    """Pure device-side barrier/positivity helpers (auto-frozen after ``__init__``)."""

    def __init__(self, spec: FusedPipelineSpec) -> None:
        super().__init__(spec)

    @cute.jit
    def positive_update(
        self,
        val: float,
        alpha: float,
        step: float,
    ) -> float:
        eps = cutlass.Float32(1e-12)
        updated = val + alpha * step
        return eps if updated < eps else updated

    @cute.jit
    def adaptive_barrier_next(
        self,
        mu: float,
        gap: float,
    ) -> float:
        floor_v = cutlass.Float32(self.spec.mu_min)
        shrunk = cutlass.Float32(self.spec.mu_shrink) * mu
        scaled_gap = cutlass.Float32(self.spec.barrier_factor) * (
            gap if gap > cutlass.Float32(0.0) else cutlass.Float32(0.0)
        )
        cand = shrunk if shrunk < scaled_gap else scaled_gap
        return floor_v if cand < floor_v else cand

    @staticmethod
    @cute.jit
    def tf32_split_f32(val: float) -> tuple[object, object]:
        tf32_mask = cutlass.Int32(-8192).ir_value()
        rnd = cutlass.Int32(4096).ir_value()
        vi = llvm.bitcast(cutlass.Int32.mlir_type, val.ir_value())  # pyright: ignore[reportAttributeAccessIssue]
        vr = llvm.add(vi, rnd, overflow_flags=llvm.IntegerOverflowFlags.none)
        hi_i = llvm.and_(vr, tf32_mask)
        hi_f = cutlass.Float32(llvm.bitcast(cutlass.Float32.mlir_type, hi_i))
        lo_raw = val - hi_f
        li = llvm.bitcast(cutlass.Int32.mlir_type, lo_raw.ir_value())
        lr = llvm.add(li, rnd, overflow_flags=llvm.IntegerOverflowFlags.none)
        lo_i = llvm.and_(lr, tf32_mask)
        return hi_i, lo_i

    @staticmethod
    @cute.jit
    def mma_m16n8k8_tf32(
        a0: object,
        a1: object,
        a2: object,
        a3: object,
        b0: object,
        b1: object,
        c0: float,
        c1: float,
        c2: float,
        c3: float,
    ) -> tuple[float, float, float, float]:
        f32 = cutlass.Float32.mlir_type
        ret_ty = mlir_ir.Type.parse("!llvm.struct<(f32, f32, f32, f32)>")  # pyright: ignore[reportAttributeAccessIssue]
        res = llvm.inline_asm(
            ret_ty,
            [
                a0,
                a1,
                a2,
                a3,
                b0,
                b1,
                c0.ir_value(),  # pyright: ignore[reportAttributeAccessIssue]
                c1.ir_value(),  # pyright: ignore[reportAttributeAccessIssue]
                c2.ir_value(),  # pyright: ignore[reportAttributeAccessIssue]
                c3.ir_value(),  # pyright: ignore[reportAttributeAccessIssue]
            ],
            "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
            "{$0,$1,$2,$3},{$4,$5,$6,$7},{$8,$9},{$10,$11,$12,$13};",
            "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f",
            has_side_effects=False,
        )
        return (
            cutlass.Float32(llvm.extractvalue(f32, res, [0])),
            cutlass.Float32(llvm.extractvalue(f32, res, [1])),
            cutlass.Float32(llvm.extractvalue(f32, res, [2])),
            cutlass.Float32(llvm.extractvalue(f32, res, [3])),
        )


__all__ = ["FusedMathComponent"]
