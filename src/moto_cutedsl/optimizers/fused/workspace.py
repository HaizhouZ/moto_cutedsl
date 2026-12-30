"""Move-only workspace owning buffers for the fused/persistent CuTe DSL pipeline."""

from __future__ import annotations

from kCuteDSL.core import GMemReadWrite, KernelWorkspace, public_access
from kCuteDSL.types import F32, CuteTensorLike

from moto_cutedsl.optimizers.fused.spec import FusedPipelineSpec


class FusedPipelineWorkspace(KernelWorkspace[FusedPipelineSpec]):
    """Owns private working buffers for the 3 unified fused/persistent kernels."""

    def __init__(
        self,
        spec: FusedPipelineSpec,
        work_matrix: CuteTensorLike,
        work_rhs: CuteTensorLike,
    ) -> None:
        super().__init__(spec)
        self._work_matrix = work_matrix
        self._work_rhs = work_rhs

    @public_access
    def work_matrix_view(self) -> GMemReadWrite[F32]:
        return GMemReadWrite(self._work_matrix, alignment_bytes=16)

    @public_access
    def work_rhs_view(self) -> GMemReadWrite[F32]:
        return GMemReadWrite(self._work_rhs, alignment_bytes=16)


__all__ = ["FusedPipelineWorkspace"]
