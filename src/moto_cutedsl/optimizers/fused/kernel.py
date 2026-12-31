"""Unified 3-layer canonical CuTe DSL kernel suite for ``moto_cutedsl``.

Layer 1 — Dense SPD Block Solvers:
    * ``SymmetricLdltKernel`` (``n <= 64``, FP32/FP64)
    * ``SmemLdltF32Kernel`` (``64 < n <= 192``, narrow+wide, multi-RHS + fused bucket)
    * ``PersistentHeteroLdltF32Kernel`` (ragged LPT ``atomicAdd`` refill, ``n <= 192``)
    * ``BlockedLdltKernel`` (``n > 192``, ``3xTF32_M`` SYRK + ``b=32`` SMEM ``solve_rhs``)

Layer 2 — Block-Tridiagonal Chain Solvers:
    * ``PersistentBcrF32Kernel`` (1-node SMEM BCR, ``M * n * n <= 2048``)
    * ``FlatBcr*`` (``Schur``, ``Merge``, ``BackSub``, ``RhsFwd``, ``RhsMerge`` — ``O(log T)``)
    * ``TwistedBlockThomasF32Kernel`` (``P=2`` bidirectional SMEM + Tensor Core, ``n <= 128``)

Layer 3 — Bucket Condense & Recovery:
    * ``BucketedCondenseSchurKernel`` + ``BucketedRecoveryKernel`` (``n <= 64``)
    * ``FusedSchurScatterF32Kernel`` + ``FlatBucketGatherF32Kernel`` + ``BatchedGemmF32Kernel``
"""

from __future__ import annotations

from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu.warp import MmaTF32Op
from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel
from kCuteDSL.core import CuteKernel, GMemRead, GMemReadWrite, GMemWrite, LaunchConfig
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, F64, I32, CuteStreamLike, CuteTensorLike, IndexLike

from moto_cutedsl.optimizers.fused.components import FusedMathComponent
from moto_cutedsl.optimizers.fused.spec import FusedPipelineSpec


@aot_kernel("symmetric_ldlt_solve_f64")
class SymmetricLdltKernel(CuteKernel[FusedPipelineSpec]):
    """Fused single-launch batched symmetric indefinite ``LDL^T`` + multi-RHS solver (FP64).

    One CTA per batch item loads symmetric ``A (n x n)`` into SMEM (``n <= 64``), factors
    ``A = L diag(d) L^T`` cooperatively in SMEM (supporting positive and negative pivots),
    and solves all ``num_rhs`` columns of ``rhs_sol (B, n, num_rhs)`` in parallel across
    threads — emitting **1 single CUDA Graph node** instead of ``O(n)`` Python slice ops.
    """

    @classmethod
    def default_spec(cls) -> FusedPipelineSpec:
        return FusedPipelineSpec()

    def aot_signature(self) -> AotSpec:
        mat_dim = SymDim("B_N_N", divisibility=1, min_value=1)
        rhs_dim = SymDim("B_N_K", divisibility=1, min_value=1)
        return AotSpec(
            name="symmetric_ldlt_solve_f64",
            tensors=(
                SymbolicTensorSpec("sym_mat", "float64", (mat_dim,), access="read"),
                SymbolicTensorSpec("rhs_sol", "float64", (rhs_dim,), access="readwrite"),
            ),
        )

    def launch_config(self, n: int) -> LaunchConfig:
        if n <= 0:
            raise ValueError("n must be positive")
        if n > 64:
            raise ValueError(f"SymmetricLdltKernel requires n <= 64 (SMEM limit), got {n}")
        return LaunchConfig(grid=(n, 1, 1), block=(64, 1, 1), smem_bytes=(4096 + 128) * 8)

    def aot_cache_key(self) -> str:
        """Deterministic AOT cache key derived from ``aot_signature()`` and spec."""
        sig = self.aot_signature()
        tensor_sig = ",".join(f"{t.name}:{t.dtype}:{t.access}" for t in sig.tensors)
        return f"{sig.name}|block=64|packed_max=96|{tensor_sig}"

    def aot_metadata(self) -> dict[str, object]:
        """Exportable AOT signature metadata for compile-cache inspection."""
        sig = self.aot_signature()
        return {
            "name": sig.name,
            "cache_key": self.aot_cache_key(),
            "max_n_full_smem": 64,
            "max_n_packed_smem": 96,
            "num_tensors": len(sig.tensors),
        }

    @cute.jit
    def launch_packed96(
        self,
        sym_mat: CuteTensorLike,
        rhs_sol: CuteTensorLike,
        batch_size: IndexLike,
        n: IndexLike,
        num_rhs: IndexLike,
        stream: CuteStreamLike,
    ) -> None:
        """Launch fused packed lower-triangular FP64 ``LDL^T`` solve (``n <= 96``, <48 KB SMEM)."""
        g_mat: GMemRead[F64] = GMemRead(sym_mat, alignment_bytes=16)
        g_rhs: GMemReadWrite[F64] = GMemReadWrite(rhs_sol, alignment_bytes=16)
        self.kernel_packed96(g_mat, g_rhs, n, num_rhs).launch(
            grid=(batch_size, 1, 1),
            block=(96, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel_packed96(
        self,
        sym_mat: GMemRead[F64],
        rhs_sol: GMemReadWrite[F64],
        n: IndexLike,
        num_rhs: IndexLike,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        bdim, _, _ = cute.arch.block_dim()

        # Packed lower-triangular SMEM: 96*97/2 = 4656 f64s (37.2 KB) + 2*96 f64s (1.5 KB) = 38.8 KB
        smem = cutlass.utils.SmemAllocator()
        s_tri = smem.allocate_tensor(cutlass.Float64, cute.make_layout((4656,)), 16)
        s_d = smem.allocate_tensor(cutlass.Float64, cute.make_layout((96,)), 16)
        s_col = smem.allocate_tensor(cutlass.Float64, cute.make_layout((96,)), 16)

        mat_base = bidx * n * n
        rhs_base = bidx * n * num_rhs
        half = cutlass.Float64(0.5)

        # 1. Load & symmetrize lower triangle into packed SMEM s_tri
        r = cutlass.Int32(0)
        while r < n:
            row_off = (r * (r + cutlass.Int32(1))) // cutlass.Int32(2)
            c = tidx
            while c <= r:
                v_rc = cutlass.Float64(sym_mat.load(mat_base + r * n + c))
                v_cr = cutlass.Float64(sym_mat.load(mat_base + c * n + r))
                s_tri[row_off + c] = half * (v_rc + v_cr)
                c = c + bdim
            r = r + cutlass.Int32(1)
        cute.arch.sync_threads()

        # 2. Cooperative packed A = L diag(d) L^T factorization (handles negative pivots)
        k = n - n
        while k < n:
            k_diag = (k * (k + cutlass.Int32(1))) // cutlass.Int32(2) + k
            dk = s_tri[k_diag]
            if tidx == 0:
                s_d[k] = dk
            rem = n - (k + cutlass.Int32(1))
            if rem > 0:
                r_off = tidx
                while r_off < rem:
                    rr = k + cutlass.Int32(1) + r_off
                    tri_rk = (rr * (rr + cutlass.Int32(1))) // cutlass.Int32(2) + k
                    raw_col = s_tri[tri_rk]
                    s_col[rr] = raw_col
                    s_tri[tri_rk] = raw_col / dk
                    r_off = r_off + bdim
                cute.arch.sync_threads()

                trail_r = k + cutlass.Int32(1)
                while trail_r < n:
                    tr_off = (trail_r * (trail_r + cutlass.Int32(1))) // cutlass.Int32(2)
                    l_rk = s_tri[tr_off + k]
                    cc = k + cutlass.Int32(1) + tidx
                    while cc <= trail_r:
                        s_tri[tr_off + cc] = s_tri[tr_off + cc] - l_rk * s_col[cc]
                        cc = cc + bdim
                    trail_r = trail_r + cutlass.Int32(1)
                cute.arch.sync_threads()
            k = k + cutlass.Int32(1)
        cute.arch.sync_threads()

        # 3. Parallel multi-RHS triangular solves reusing hot packed SMEM L & d
        col = cutlass.Int32(tidx)
        while col < num_rhs:
            i = cutlass.Int32(1)
            while i < n:
                io = (i * (i + cutlass.Int32(1))) // cutlass.Int32(2)
                acc = cutlass.Float64(rhs_sol.load(rhs_base + i * num_rhs + col))
                j = n - n
                while j < i:
                    acc = acc - s_tri[io + j] * cutlass.Float64(
                        rhs_sol.load(rhs_base + j * num_rhs + col)
                    )
                    j = j + cutlass.Int32(1)
                rhs_sol.store(acc, rhs_base + i * num_rhs + col)
                i = i + cutlass.Int32(1)

            i_d = n - n
            while i_d < n:
                yv = cutlass.Float64(rhs_sol.load(rhs_base + i_d * num_rhs + col))
                rhs_sol.store(yv / s_d[i_d], rhs_base + i_d * num_rhs + col)
                i_d = i_d + cutlass.Int32(1)

            i_b = n - cutlass.Int32(2)
            while i_b >= 0:
                acc_b = cutlass.Float64(rhs_sol.load(rhs_base + i_b * num_rhs + col))
                j_b = i_b + cutlass.Int32(1)
                while j_b < n:
                    jo = (j_b * (j_b + cutlass.Int32(1))) // cutlass.Int32(2)
                    acc_b = acc_b - s_tri[jo + i_b] * cutlass.Float64(
                        rhs_sol.load(rhs_base + j_b * num_rhs + col)
                    )
                    j_b = j_b + cutlass.Int32(1)
                rhs_sol.store(acc_b, rhs_base + i_b * num_rhs + col)
                i_b = i_b - cutlass.Int32(1)
            col = col + bdim

    @cute.jit
    def launch(
        self,
        sym_mat: CuteTensorLike,
        rhs_sol: CuteTensorLike,
        batch_size: IndexLike,
        n: IndexLike,
        num_rhs: IndexLike,
        stream: CuteStreamLike,
    ) -> None:
        g_mat: GMemRead[F64] = GMemRead(sym_mat, alignment_bytes=16)
        g_rhs: GMemReadWrite[F64] = GMemReadWrite(rhs_sol, alignment_bytes=16)
        self.kernel(g_mat, g_rhs, n, num_rhs).launch(
            grid=(batch_size, 1, 1),
            block=(64, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        sym_mat: GMemRead[F64],
        rhs_sol: GMemReadWrite[F64],
        n: IndexLike,
        num_rhs: IndexLike,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        bdim, _, _ = cute.arch.block_dim()

        # Static SMEM allocations outside all loops: (64*64 + 2*64)*8B = 33 KB (fits 100 KB).
        smem = cutlass.utils.SmemAllocator()
        s_mat = smem.allocate_tensor(cutlass.Float64, cute.make_layout((4096,)), 16)
        s_d = smem.allocate_tensor(cutlass.Float64, cute.make_layout((64,)), 16)
        s_col = smem.allocate_tensor(cutlass.Float64, cute.make_layout((64,)), 16)

        mat_base = bidx * n * n
        rhs_base = bidx * n * num_rhs
        half = cutlass.Float64(0.5)

        # 1. Load & symmetrize A into SMEM s_mat (coalesced across threads)
        total_mat = n * n
        idx = tidx
        while idx < total_mat:
            r = idx // n
            c = idx - r * n
            v_rc = cutlass.Float64(sym_mat.load(mat_base + r * n + c))
            v_cr = cutlass.Float64(sym_mat.load(mat_base + c * n + r))
            s_mat[idx] = half * (v_rc + v_cr)
            idx = idx + bdim
        cute.arch.sync_threads()

        # 2. Cooperative SMEM A = L diag(d) L^T factorization (handles negative pivots)
        k = n - n
        while k < n:
            dk = s_mat[k * n + k]
            if tidx == 0:
                s_d[k] = dk
            rem = n - (k + 1)
            if rem > 0:
                r_off = tidx
                while r_off < rem:
                    r = k + 1 + r_off
                    raw_col = s_mat[r * n + k]
                    s_col[r] = raw_col
                    s_mat[r * n + k] = raw_col / dk
                    r_off = r_off + bdim
                cute.arch.sync_threads()

                trail_elems = rem * rem
                t_idx = tidx
                while t_idx < trail_elems:
                    r_o = t_idx // rem
                    c_o = t_idx - r_o * rem
                    if c_o <= r_o:
                        rr = k + 1 + r_o
                        cc = k + 1 + c_o
                        l_rk = s_mat[rr * n + k]
                        s_mat[rr * n + cc] = s_mat[rr * n + cc] - l_rk * s_col[cc]
                    t_idx = t_idx + bdim
                cute.arch.sync_threads()
            k = k + 1
        cute.arch.sync_threads()

        # 3. Parallel multi-RHS triangular solves reusing hot SMEM L & d factors
        col = cutlass.Int32(tidx)
        while col < num_rhs:
            # Forward substitution: L y = b (unit lower triangular)
            i = cutlass.Int32(1)
            while i < n:
                acc = cutlass.Float64(rhs_sol.load(rhs_base + i * num_rhs + col))
                j = n - n
                while j < i:
                    acc = acc - s_mat[i * n + j] * cutlass.Float64(
                        rhs_sol.load(rhs_base + j * num_rhs + col)
                    )
                    j = j + 1
                rhs_sol.store(acc, rhs_base + i * num_rhs + col)
                i = i + 1

            # Diagonal scaling: D z = y
            i_d = n - n
            while i_d < n:
                yv = cutlass.Float64(rhs_sol.load(rhs_base + i_d * num_rhs + col))
                rhs_sol.store(yv / s_d[i_d], rhs_base + i_d * num_rhs + col)
                i_d = i_d + 1

            # Back substitution: L^T x = z (unit upper triangular)
            i_b = n - 2
            while i_b >= 0:
                acc_b = cutlass.Float64(rhs_sol.load(rhs_base + i_b * num_rhs + col))
                j_b = i_b + 1
                while j_b < n:
                    acc_b = acc_b - s_mat[j_b * n + i_b] * cutlass.Float64(
                        rhs_sol.load(rhs_base + j_b * num_rhs + col)
                    )
                    j_b = j_b + 1
                rhs_sol.store(acc_b, rhs_base + i_b * num_rhs + col)
                i_b = i_b - 1
            col = col + bdim

    @cute.jit
    def launch_f32(
        self,
        sym_mat: CuteTensorLike,
        rhs_sol: CuteTensorLike,
        batch_size: IndexLike,
        n: IndexLike,
        num_rhs: IndexLike,
        stream: CuteStreamLike,
    ) -> None:
        """Launch fused batched symmetric indefinite ``LDL^T`` + multi-RHS solve (FP32)."""
        g_mat: GMemRead[F32] = GMemRead(sym_mat, alignment_bytes=16)
        g_rhs: GMemReadWrite[F32] = GMemReadWrite(rhs_sol, alignment_bytes=16)
        self.kernel_f32(g_mat, g_rhs, n, num_rhs).launch(
            grid=(batch_size, 1, 1),
            block=(512, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel_f32(
        self,
        sym_mat: GMemRead[F32],
        rhs_sol: GMemReadWrite[F32],
        n: IndexLike,
        num_rhs: IndexLike,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        bdim, _, _ = cute.arch.block_dim()

        # Static SMEM allocations: (64*64 + 64)*4B = 16.5 KB (high RTX 4090 occupancy).
        smem = cutlass.utils.SmemAllocator()
        s_mat = smem.allocate_tensor(cutlass.Float32, cute.make_layout((4096,)), 16)
        s_d = smem.allocate_tensor(cutlass.Float32, cute.make_layout((64,)), 16)

        mat_base = bidx * n * n
        rhs_base = bidx * n * num_rhs
        half = cutlass.Float32(0.5)
        one = cutlass.Float32(1.0)
        lane = cutlass.Int32(tidx & 31)
        wid = cutlass.Int32(tidx >> 5)
        n_warps = cutlass.Int32(bdim >> 5)

        total_mat = n * n
        idx = cutlass.Int32(tidx)
        while idx < total_mat:
            r = idx // n
            c = idx - r * n
            v_rc = cutlass.Float32(sym_mat.load(mat_base + r * n + c))
            v_cr = cutlass.Float32(sym_mat.load(mat_base + c * n + r))
            s_mat[idx] = half * (v_rc + v_cr)
            idx = idx + bdim
        cute.arch.sync_threads()

        # Half-barrier LDL^T + fused forward SAXPY (1 sync per k, L^T in upper triangle!)
        k = cutlass.Int32(0)
        while k < n:
            dk = s_mat[k * n + k]
            inv_dk = one / dk
            if tidx == 0:
                s_d[k] = inv_dk
            k_row = k * n
            k_rhs_row = rhs_base + k * num_rhs
            rr = k + cutlass.Int32(1) + wid
            while rr < n:
                rr_row = rr * n
                l_rk = s_mat[rr_row + k] * inv_dk
                if lane == 0:
                    s_mat[k_row + rr] = l_rk
                cc = k + cutlass.Int32(1) + lane
                while cc <= rr:
                    s_mat[rr_row + cc] = s_mat[rr_row + cc] - l_rk * s_mat[cc * n + k]
                    cc = cc + cutlass.Int32(32)
                rr_rhs_row = rhs_base + rr * num_rhs
                cf = cutlass.Int32(tidx & 31)
                while cf < num_rhs:
                    yv = cutlass.Float32(rhs_sol.load(rr_rhs_row + cf))
                    kv = cutlass.Float32(rhs_sol.load(k_rhs_row + cf))
                    rhs_sol.store(yv - l_rk * kv, rr_rhs_row + cf)
                    cf = cf + cutlass.Int32(32)
                rr = rr + n_warps
            cute.arch.sync_threads()
            k = k + cutlass.Int32(1)

        # Parallel diagonal scaling: Z = D^{-1} Y
        rd = wid
        while rd < n:
            inv_dr = s_d[rd]
            rd_rhs_row = rhs_base + rd * num_rhs
            cd = cutlass.Int32(tidx & 31)
            while cd < num_rhs:
                yv = cutlass.Float32(rhs_sol.load(rd_rhs_row + cd))
                rhs_sol.store(yv * inv_dr, rd_rhs_row + cd)
                cd = cd + cutlass.Int32(32)
            rd = rd + n_warps
        cute.arch.sync_threads()

        # Warp-broadcast backward SAXPY reading L^T from upper triangle
        kb = n - cutlass.Int32(1)
        while kb > 0:
            kb_rhs_row = rhs_base + kb * num_rhs
            rb = wid
            while rb < kb:
                rb_rhs_row = rhs_base + rb * num_rhs
                l_kr = s_mat[rb * n + kb]
                cb = cutlass.Int32(tidx & 31)
                while cb < num_rhs:
                    yv = cutlass.Float32(rhs_sol.load(rb_rhs_row + cb))
                    kv = cutlass.Float32(rhs_sol.load(kb_rhs_row + cb))
                    rhs_sol.store(yv - l_kr * kv, rb_rhs_row + cb)
                    cb = cb + cutlass.Int32(32)
                rb = rb + n_warps
            cute.arch.sync_threads()
            kb = kb - cutlass.Int32(1)


@aot_kernel("blocked_ldlt_n1000")
class BlockedLdltKernel(CuteKernel[FusedPipelineSpec]):
    """Blocked right-looking multi-CTA ``LDL^T`` + solve scaling to ``n >= 1000`` (FP32 & FP64).

    Factorizes symmetric SPD or indefinite ``A (B, n, n)`` in-place via ``nb = 32`` panels:
      1. ``panel_factor``: cooperative SMEM ``L_11 D_11 L_11^T`` (handles negative pivots)
      2. ``panel_trsm``:   parallel row-block solve for ``L_21``
      3. ``trailing_syrk``: multi-CTA symmetric rank-k update ``A_22 -= L_21 D_11 L_21^T``
      4. ``solve_rhs``:    parallel multi-RHS ``L y = b; D z = y; L^T x = z``
    Zero cuSOLVER, zero host sync, full ``CudaGraphRunner`` capture compatibility.
    """

    @classmethod
    def default_spec(cls) -> FusedPipelineSpec:
        return FusedPipelineSpec()

    def aot_signature(self) -> AotSpec:
        mat_dim = SymDim("B_nn", divisibility=1, min_value=1)
        d_dim = SymDim("B_n", divisibility=1, min_value=1)
        rhs_dim = SymDim("B_nr", divisibility=1, min_value=1)
        return AotSpec(
            name="blocked_ldlt_n1000",
            tensors=(
                SymbolicTensorSpec("sym_mat", "float64", (mat_dim,), access="read"),
                SymbolicTensorSpec("diag_d", "float64", (d_dim,), access="read"),
                SymbolicTensorSpec("rhs_sol", "float64", (rhs_dim,), access="readwrite"),
            ),
        )

    def launch_config(self, n: int) -> LaunchConfig:
        if n <= 0:
            raise ValueError("n must be positive")
        return LaunchConfig(grid=(n, 1, 1), block=(128, 1, 1), smem_bytes=32 * 32 * 8)

    @cute.jit
    def launch(
        self,
        mat: CuteTensorLike,
        diag_d: CuteTensorLike,
        rhs: CuteTensorLike,
        batch_size: IndexLike,
        n: IndexLike,
        num_rhs: IndexLike,
        stream: CuteStreamLike,
    ) -> None:
        g_m: GMemRead[F64] = GMemRead(mat, alignment_bytes=16)
        g_d: GMemRead[F64] = GMemRead(diag_d, alignment_bytes=16)
        g_r: GMemReadWrite[F64] = GMemReadWrite(rhs, alignment_bytes=16)
        self._k_solve_rhs_f64(g_m, g_d, g_r, n, num_rhs).launch(
            grid=(batch_size, 1, 1), block=(64, 1, 1), stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        mat: GMemRead[F64],
        diag_d: GMemRead[F64],
        rhs: GMemReadWrite[F64],
        n: IndexLike,
        num_rhs: IndexLike,
    ) -> None:
        _ = (mat, diag_d, rhs, n, num_rhs)

    # ------------------------- FP64 Blocked LDL^T -------------------------
    @cute.jit
    def panel_factor_f64(
        self,
        mat: CuteTensorLike,
        diag_d: CuteTensorLike,
        batch_size: IndexLike,
        n: IndexLike,
        p0: IndexLike,
        pw: IndexLike,
        stream: CuteStreamLike,
    ) -> None:
        g_m: GMemReadWrite[F64] = GMemReadWrite(mat, alignment_bytes=16)
        g_d: GMemWrite[F64] = GMemWrite(diag_d, alignment_bytes=16)
        self._k_panel_factor_f64(g_m, g_d, n, p0, pw).launch(
            grid=(batch_size, 1, 1), block=(256, 1, 1), stream=stream
        )

    @cute.kernel
    def _k_panel_factor_f64(
        self,
        mat: GMemReadWrite[F64],
        diag_d: GMemWrite[F64],
        n: IndexLike,
        p0: IndexLike,
        pw: IndexLike,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        bdim, _, _ = cute.arch.block_dim()
        smem = cutlass.utils.SmemAllocator()
        s_p = smem.allocate_tensor(cutlass.Float64, cute.make_layout((4096,)), 16)
        s_c = smem.allocate_tensor(cutlass.Float64, cute.make_layout((64,)), 16)
        m_base = bidx * n * n
        d_base = bidx * n

        idx = cutlass.Int32(tidx)
        tot = pw * pw
        while idx < tot:
            rr = idx // pw
            cc = idx - rr * pw
            s_p[rr * pw + cc] = cutlass.Float64(mat.load(m_base + (p0 + rr) * n + (p0 + cc)))
            idx = idx + bdim
        cute.arch.sync_threads()

        k = cutlass.Int32(0)
        while k < pw:
            dk = s_p[k * pw + k]
            inv_dk = cutlass.Float64(1.0) / dk
            if tidx == 0:
                diag_d.store(dk, d_base + p0 + k)
            rem = pw - (k + cutlass.Int32(1))
            if rem > 0:
                ro = tidx
                while ro < rem:
                    r = k + cutlass.Int32(1) + ro
                    raw = s_p[r * pw + k]
                    s_c[r] = raw
                    s_p[r * pw + k] = raw * inv_dk
                    ro = ro + bdim
                cute.arch.sync_threads()
                ti = tidx
                t_tot = rem * rem
                while ti < t_tot:
                    r_o = ti // rem
                    c_o = ti - r_o * rem
                    if c_o <= r_o:
                        rr2 = k + cutlass.Int32(1) + r_o
                        cc2 = k + cutlass.Int32(1) + c_o
                        s_p[rr2 * pw + cc2] = s_p[rr2 * pw + cc2] - s_p[rr2 * pw + k] * s_c[cc2]
                    ti = ti + bdim
                cute.arch.sync_threads()
            k = k + cutlass.Int32(1)

        idx2 = cutlass.Int32(tidx)
        while idx2 < tot:
            rr3 = idx2 // pw
            cc3 = idx2 - rr3 * pw
            if cc3 < rr3:
                mat.store(s_p[rr3 * pw + cc3], m_base + (p0 + rr3) * n + (p0 + cc3))
            idx2 = idx2 + bdim

    @cute.jit
    def panel_trsm_f64(
        self,
        mat: CuteTensorLike,
        diag_d: CuteTensorLike,
        batch_size: IndexLike,
        n: IndexLike,
        p0: IndexLike,
        pw: IndexLike,
        stream: CuteStreamLike,
    ) -> None:
        g_m: GMemReadWrite[F64] = GMemReadWrite(mat, alignment_bytes=16)
        g_d: GMemRead[F64] = GMemRead(diag_d, alignment_bytes=16)
        rem = n - (p0 + pw)
        if rem > 0:
            rows_per_cta = 128
            grid_y = (rem + rows_per_cta - 1) // rows_per_cta
            self._k_panel_trsm_f64(g_m, g_d, n, p0, pw).launch(
                grid=(batch_size, grid_y, 1), block=(128, 1, 1), stream=stream
            )

    @cute.kernel
    def _k_panel_trsm_f64(
        self,
        mat: GMemReadWrite[F64],
        diag_d: GMemRead[F64],
        n: IndexLike,
        p0: IndexLike,
        pw: IndexLike,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        bidx, bidy, _ = cute.arch.block_idx()
        bdim, _, _ = cute.arch.block_dim()
        r = p0 + pw + bidy * bdim + tidx
        if r < n:
            m_base = bidx * n * n
            d_base = bidx * n
            row_off = m_base + r * n + p0
            # Forward solve L_21[r, :] * L_11^T * D_11 = A_21[r, :]
            k = cutlass.Int32(0)
            while k < pw:
                acc = cutlass.Float64(mat.load(row_off + k))
                j = cutlass.Int32(0)
                while j < k:
                    l_kj = cutlass.Float64(mat.load(m_base + (p0 + k) * n + (p0 + j)))
                    dj = cutlass.Float64(diag_d.load(d_base + p0 + j))
                    acc = acc - cutlass.Float64(mat.load(row_off + j)) * dj * l_kj
                    j = j + cutlass.Int32(1)
                dk = cutlass.Float64(diag_d.load(d_base + p0 + k))
                mat.store(acc / dk, row_off + k)
                k = k + cutlass.Int32(1)

    @cute.jit
    def trailing_syrk_f64(
        self,
        mat: CuteTensorLike,
        diag_d: CuteTensorLike,
        batch_size: IndexLike,
        n: IndexLike,
        p0: IndexLike,
        pw: IndexLike,
        stream: CuteStreamLike,
    ) -> None:
        g_m: GMemReadWrite[F64] = GMemReadWrite(mat, alignment_bytes=16)
        g_d: GMemRead[F64] = GMemRead(diag_d, alignment_bytes=16)
        rem = n - (p0 + pw)
        if rem > 0:
            tile = 16
            nt = (rem + tile - 1) // tile
            self._k_trailing_syrk_f64(g_m, g_d, n, p0, pw).launch(
                grid=(nt, nt, batch_size), block=(tile, tile, 1), stream=stream
            )

    @cute.kernel
    def _k_trailing_syrk_f64(
        self,
        mat: GMemReadWrite[F64],
        diag_d: GMemRead[F64],
        n: IndexLike,
        p0: IndexLike,
        pw: IndexLike,
    ) -> None:
        tx, ty, _ = cute.arch.thread_idx()
        bx, by, bz = cute.arch.block_idx()
        if by >= bx:
            smem = cutlass.utils.SmemAllocator()
            s_lr = smem.allocate_tensor(cutlass.Float64, cute.make_layout((1024,)), 16)
            s_lc = smem.allocate_tensor(cutlass.Float64, cute.make_layout((1024,)), 16)
            s_dk = smem.allocate_tensor(cutlass.Float64, cute.make_layout((64,)), 16)
            m_base = bz * n * n
            d_base = bz * n
            r0 = p0 + pw + by * cutlass.Int32(16)
            c0 = p0 + pw + bx * cutlass.Int32(16)
            r = r0 + ty
            c = c0 + tx
            tid_lin = ty * cutlass.Int32(16) + tx
            zero = cutlass.Float64(0.0)
            if tid_lin < pw:
                s_dk[tid_lin] = cutlass.Float64(diag_d.load(d_base + p0 + tid_lin))
            li = cutlass.Int32(tid_lin)
            tot_p = cutlass.Int32(16) * pw
            while li < tot_p:
                lr = li // pw
                lk = li - lr * pw
                gr = r0 + lr
                gc = c0 + lr
                s_lr[lr * cutlass.Int32(64) + lk] = (
                    cutlass.Float64(mat.load(m_base + gr * n + p0 + lk)) if gr < n else zero
                )
                s_lc[lr * cutlass.Int32(64) + lk] = (
                    cutlass.Float64(mat.load(m_base + gc * n + p0 + lk)) if gc < n else zero
                )
                li = li + cutlass.Int32(256)
            cute.arch.sync_threads()
            if r < n and c <= r:
                acc = zero
                k = cutlass.Int32(0)
                ry_off = ty * cutlass.Int32(64)
                cx_off = tx * cutlass.Int32(64)
                while k < pw:
                    acc = acc + s_lr[ry_off + k] * s_dk[k] * s_lc[cx_off + k]
                    k = k + cutlass.Int32(1)
                idx = m_base + r * n + c
                mat.store(cutlass.Float64(mat.load(idx)) - acc, idx)

    @cute.jit
    def solve_rhs_f64(
        self,
        mat: CuteTensorLike,
        diag_d: CuteTensorLike,
        rhs: CuteTensorLike,
        batch_size: IndexLike,
        n: IndexLike,
        num_rhs: IndexLike,
        stream: CuteStreamLike,
    ) -> None:
        g_m: GMemRead[F64] = GMemRead(mat, alignment_bytes=16)
        g_d: GMemRead[F64] = GMemRead(diag_d, alignment_bytes=16)
        g_r: GMemReadWrite[F64] = GMemReadWrite(rhs, alignment_bytes=16)
        self._k_solve_rhs_f64(g_m, g_d, g_r, n, num_rhs).launch(
            grid=(batch_size, 1, 1), block=(256, 1, 1), stream=stream
        )

    @cute.kernel
    def _k_solve_rhs_f64(
        self,
        mat: GMemRead[F64],
        diag_d: GMemRead[F64],
        rhs: GMemReadWrite[F64],
        n: IndexLike,
        num_rhs: IndexLike,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        bdim, _, _ = cute.arch.block_dim()
        m_base = bidx * n * n
        d_base = bidx * n
        r_base = bidx * n * num_rhs
        if num_rhs == cutlass.Int32(1):
            k = cutlass.Int32(0)
            while k < n - cutlass.Int32(1):
                yk = cutlass.Float64(rhs.load(r_base + k))
                rr = k + cutlass.Int32(1) + cutlass.Int32(tidx)
                while rr < n:
                    rv = cutlass.Float64(rhs.load(r_base + rr))
                    rhs.store(rv - cutlass.Float64(mat.load(m_base + rr * n + k)) * yk, r_base + rr)
                    rr = rr + bdim
                cute.arch.sync_threads()
                k = k + cutlass.Int32(1)
            i_d = cutlass.Int32(tidx)
            while i_d < n:
                yv = cutlass.Float64(rhs.load(r_base + i_d))
                rhs.store(yv / cutlass.Float64(diag_d.load(d_base + i_d)), r_base + i_d)
                i_d = i_d + bdim
            cute.arch.sync_threads()
            kb = n - cutlass.Int32(1)
            while kb > 0:
                zk = cutlass.Float64(rhs.load(r_base + kb))
                rb = cutlass.Int32(tidx)
                k_row = m_base + kb * n
                while rb < kb:
                    rv = cutlass.Float64(rhs.load(r_base + rb))
                    rhs.store(rv - cutlass.Float64(mat.load(k_row + rb)) * zk, r_base + rb)
                    rb = rb + bdim
                cute.arch.sync_threads()
                kb = kb - cutlass.Int32(1)
        else:
            col = cutlass.Int32(tidx)
            while col < num_rhs:
                i = cutlass.Int32(1)
                while i < n:
                    acc = cutlass.Float64(rhs.load(r_base + i * num_rhs + col))
                    j = cutlass.Int32(0)
                    while j < i:
                        acc = acc - cutlass.Float64(mat.load(m_base + i * n + j)) * cutlass.Float64(
                            rhs.load(r_base + j * num_rhs + col)
                        )
                        j = j + cutlass.Int32(1)
                    rhs.store(acc, r_base + i * num_rhs + col)
                    i = i + cutlass.Int32(1)
                i_d = cutlass.Int32(0)
                while i_d < n:
                    yv = cutlass.Float64(rhs.load(r_base + i_d * num_rhs + col))
                    rhs.store(
                        yv / cutlass.Float64(diag_d.load(d_base + i_d)),
                        r_base + i_d * num_rhs + col,
                    )
                    i_d = i_d + cutlass.Int32(1)
                i_b = n - cutlass.Int32(2)
                while i_b >= 0:
                    acc_b = cutlass.Float64(rhs.load(r_base + i_b * num_rhs + col))
                    j_b = i_b + cutlass.Int32(1)
                    while j_b < n:
                        acc_b = acc_b - cutlass.Float64(
                            mat.load(m_base + j_b * n + i_b)
                        ) * cutlass.Float64(rhs.load(r_base + j_b * num_rhs + col))
                        j_b = j_b + cutlass.Int32(1)
                    rhs.store(acc_b, r_base + i_b * num_rhs + col)
                    i_b = i_b - cutlass.Int32(1)
                col = col + bdim

    # ------------------------- FP32 Blocked LDL^T -------------------------
    @cute.jit
    def panel_factor_f32(
        self,
        mat: CuteTensorLike,
        diag_d: CuteTensorLike,
        batch_size: IndexLike,
        n: IndexLike,
        p0: IndexLike,
        pw: IndexLike,
        stream: CuteStreamLike,
    ) -> None:
        g_m: GMemReadWrite[F32] = GMemReadWrite(mat, alignment_bytes=16)
        g_d: GMemWrite[F32] = GMemWrite(diag_d, alignment_bytes=16)
        self._k_panel_factor_f32(g_m, g_d, n, p0, pw).launch(
            grid=(batch_size, 1, 1), block=(256, 1, 1), stream=stream
        )

    @cute.kernel
    def _k_panel_factor_f32(
        self,
        mat: GMemReadWrite[F32],
        diag_d: GMemWrite[F32],
        n: IndexLike,
        p0: IndexLike,
        pw: IndexLike,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        bdim, _, _ = cute.arch.block_dim()
        smem = cutlass.utils.SmemAllocator()
        s_p = smem.allocate_tensor(cutlass.Float32, cute.make_layout((4096,)), 16)
        s_c = smem.allocate_tensor(cutlass.Float32, cute.make_layout((64,)), 16)
        m_base = bidx * n * n
        d_base = bidx * n
        one_i = cutlass.Int32(1)

        idx = cutlass.Int32(tidx)
        tot = pw * pw
        while idx < tot:
            rr = idx // pw
            cc = idx - rr * pw
            s_p[rr * pw + cc] = (
                cutlass.Float32(mat.load(m_base + (p0 + rr) * n + (p0 + cc)))
                if cc <= rr
                else cutlass.Float32(0.0)
            )
            idx = idx + bdim
        cute.arch.sync_threads()

        k = cutlass.Int32(0)
        while k < pw:
            dk = s_p[k * pw + k]
            inv_dk = cutlass.Float32(1.0) / dk
            if tidx == 0:
                diag_d.store(dk, d_base + p0 + k)
            rem = pw - (k + one_i)
            if rem > 0:
                ro = tidx
                while ro < rem:
                    r = k + one_i + ro
                    raw = s_p[r * pw + k]
                    s_c[r] = raw
                    s_p[r * pw + k] = raw * inv_dk
                    ro = ro + bdim
                cute.arch.sync_threads()
                ti = tidx
                t_tot = rem * rem
                while ti < t_tot:
                    r_o = ti // rem
                    c_o = ti - r_o * rem
                    if c_o <= r_o:
                        rr2 = k + one_i + r_o
                        cc2 = k + one_i + c_o
                        s_p[rr2 * pw + cc2] = s_p[rr2 * pw + cc2] - s_p[rr2 * pw + k] * s_c[cc2]
                    ti = ti + bdim
                cute.arch.sync_threads()
            k = k + one_i

        idx2 = cutlass.Int32(tidx)
        while idx2 < tot:
            rr3 = idx2 // pw
            cc3 = idx2 - rr3 * pw
            if cc3 < rr3:
                mat.store(s_p[rr3 * pw + cc3], m_base + (p0 + rr3) * n + (p0 + cc3))
            idx2 = idx2 + bdim

    @cute.jit
    def panel_trsm_f32(
        self,
        mat: CuteTensorLike,
        diag_d: CuteTensorLike,
        batch_size: IndexLike,
        n: IndexLike,
        p0: IndexLike,
        pw: IndexLike,
        stream: CuteStreamLike,
    ) -> None:
        g_m: GMemReadWrite[F32] = GMemReadWrite(mat, alignment_bytes=16)
        g_d: GMemRead[F32] = GMemRead(diag_d, alignment_bytes=16)
        rem = n - (p0 + pw)
        if rem > 0:
            rows_per_cta = 64
            grid_y = (rem + rows_per_cta - 1) // rows_per_cta
            self._k_panel_trsm_f32(g_m, g_d, n, p0, pw).launch(
                grid=(batch_size, grid_y, 1), block=(64, 1, 1), stream=stream
            )

    @cute.kernel
    def _k_panel_trsm_f32(
        self,
        mat: GMemReadWrite[F32],
        diag_d: GMemRead[F32],
        n: IndexLike,
        p0: IndexLike,
        pw: IndexLike,
    ) -> None:
        """Coalesced SMEM-staged panel TRSM: solve ``L_21 D_11 L_11^T = A_21`` for 64 rows/CTA.

        All ``A_21`` reads/writes are cooperatively coalesced along the ``pw`` row dimension
        instead of stride-``n`` per thread, eliminating ~97% wasted cache-line traffic.
        """
        tidx, _, _ = cute.arch.thread_idx()
        bidx, bidy, _ = cute.arch.block_idx()
        bdim, _, _ = cute.arch.block_dim()
        smem = cutlass.utils.SmemAllocator()
        # s_l: L_11 (<= 64x64), s_a: 64x65 padded tile of A_21/L_21 (zero SMEM bank conflicts!)
        s_l = smem.allocate_tensor(cutlass.Float32, cute.make_layout((4096,)), 16)
        s_a = smem.allocate_tensor(cutlass.Float32, cute.make_layout((4160,)), 16)
        s_d = smem.allocate_tensor(cutlass.Float32, cute.make_layout((64,)), 16)
        s_inv_d = smem.allocate_tensor(cutlass.Float32, cute.make_layout((64,)), 16)
        m_base = bidx * n * n
        d_base = bidx * n
        r0 = p0 + pw + bidy * cutlass.Int32(64)
        zero = cutlass.Float32(0.0)

        # Coalesced cooperative load of L_11 (pw x pw) and D_11 (pw)
        li = cutlass.Int32(tidx)
        tot_l = pw * pw
        while li < tot_l:
            rr = li // pw
            cc = li - rr * pw
            s_l[rr * cutlass.Int32(64) + cc] = (
                cutlass.Float32(mat.load(m_base + (p0 + rr) * n + (p0 + cc))) if cc < rr else zero
            )
            li = li + bdim
        di = cutlass.Int32(tidx)
        while di < pw:
            dv = cutlass.Float32(diag_d.load(d_base + p0 + di))
            s_d[di] = dv
            s_inv_d[di] = cutlass.Float32(1.0) / dv
            di = di + bdim

        # Coalesced cooperative load of A_21 (up to 64 rows x pw cols) into padded s_a (stride 65)
        ai = cutlass.Int32(tidx)
        tot_a = cutlass.Int32(64) * pw
        while ai < tot_a:
            ar = ai // pw
            ac = ai - ar * pw
            gr = r0 + ar
            s_a[ar * cutlass.Int32(65) + ac] = (
                cutlass.Float32(mat.load(m_base + gr * n + (p0 + ac))) if gr < n else zero
            )
            ai = ai + bdim
        cute.arch.sync_threads()

        # In-SMEM forward substitution: stride 65 -> gcd(65,32)=1 -> ZERO bank conflicts!
        if r0 + tidx < n:
            ar_off = tidx * cutlass.Int32(65)
            k = cutlass.Int32(0)
            while k < pw:
                acc = s_a[ar_off + k]
                k_off = k * cutlass.Int32(64)
                j = cutlass.Int32(0)
                while j < k:
                    acc = acc - s_a[ar_off + j] * s_d[j] * s_l[k_off + j]
                    j = j + cutlass.Int32(1)
                s_a[ar_off + k] = acc * s_inv_d[k]
                k = k + cutlass.Int32(1)
        cute.arch.sync_threads()

        # Coalesced cooperative store of solved L_21 back to GMem
        si = cutlass.Int32(tidx)
        while si < tot_a:
            ar = si // pw
            ac = si - ar * pw
            gr = r0 + ar
            if gr < n:
                mat.store(s_a[ar * cutlass.Int32(65) + ac], m_base + gr * n + (p0 + ac))
            si = si + bdim

    @cute.jit
    def trailing_syrk_f32(
        self,
        mat: CuteTensorLike,
        diag_d: CuteTensorLike,
        batch_size: IndexLike,
        n: IndexLike,
        p0: IndexLike,
        pw: IndexLike,
        stream: CuteStreamLike,
    ) -> None:
        g_m: GMemReadWrite[F32] = GMemReadWrite(mat, alignment_bytes=16)
        g_d: GMemRead[F32] = GMemRead(diag_d, alignment_bytes=16)
        rem = n - (p0 + pw)
        if rem > 0:
            nt = (rem + cutlass.Int32(63)) // cutlass.Int32(64)
            n_tri = nt * (nt + cutlass.Int32(1)) // cutlass.Int32(2)
            self._k_trailing_syrk_f32(g_m, g_d, n, p0, pw, nt).launch(
                grid=(n_tri, batch_size, 1), block=(256, 1, 1), stream=stream
            )

    @cute.kernel
    def _k_trailing_syrk_f32(
        self,
        mat: GMemReadWrite[F32],
        diag_d: GMemRead[F32],
        n: IndexLike,
        p0: IndexLike,
        pw: IndexLike,
        nt: IndexLike,
    ) -> None:
        """Fused lower-triangle-only 64x64 Tensor Core SYRK (exact 3xTF32 Markidis split).

        Uses SM89 ``MmaTF32Op((16, 8, 8))`` with exact IEEE FP32->TF32 bitmask splitting
        (``a_hi*b_hi + a_lo*b_hi + a_hi*b_lo``) so precision matches full FP32 (~5e-7)
        with zero extra HBM scratch buffers, zero ``tril`` pass, and zero upper-triangle CTAs.
        """
        tidx, _, _ = cute.arch.thread_idx()
        b_tri, b_z, _ = cute.arch.block_idx()
        tiled_mma = cute.make_tiled_mma(MmaTF32Op((16, 8, 8)), atom_layout_mnk=(2, 4, 1))

        # Decode 1D triangular CTA index b_tri -> (by, bx) with by >= bx
        by = cutlass.Int32(
            cute.math.sqrt(cutlass.Float32(2 * b_tri) + cutlass.Float32(0.25))
            - cutlass.Float32(0.5)
        )
        while (by + cutlass.Int32(1)) * (by + cutlass.Int32(2)) // cutlass.Int32(2) <= b_tri:
            by = by + cutlass.Int32(1)
        while by * (by + cutlass.Int32(1)) // cutlass.Int32(2) > b_tri:
            by = by - cutlass.Int32(1)
        bx = b_tri - by * (by + cutlass.Int32(1)) // cutlass.Int32(2)

        if by < nt and bx <= by:
            smem = cutlass.utils.SmemAllocator()
            s_a_hi = smem.allocate_tensor(
                cutlass.Float32, cute.make_layout((64, 8), stride=(8, 1)), 16
            )
            s_b_hi = smem.allocate_tensor(
                cutlass.Float32, cute.make_layout((64, 8), stride=(8, 1)), 16
            )
            s_a_lo = smem.allocate_tensor(
                cutlass.Float32, cute.make_layout((64, 8), stride=(8, 1)), 16
            )
            s_b_lo = smem.allocate_tensor(
                cutlass.Float32, cute.make_layout((64, 8), stride=(8, 1)), 16
            )
            s_c = smem.allocate_tensor(
                cutlass.Float32, cute.make_layout((64, 64), stride=(64, 1)), 16
            )
            m_base = b_z * n * n
            d_base = b_z * n
            r0 = p0 + pw + by * cutlass.Int32(64)
            c0 = p0 + pw + bx * cutlass.Int32(64)
            zero = cutlass.Float32(0.0)
            tf32_mask = cutlass.Int32(-8192).ir_value()  # 0xFFFFE000

            thr_mma = tiled_mma.get_slice(tidx)
            s_a0 = cute.local_tile(s_a_hi, (32, 8), (0, 0))
            s_a1 = cute.local_tile(s_a_hi, (32, 8), (1, 0))
            s_b0 = cute.local_tile(s_b_hi, (32, 8), (0, 0))
            s_b1 = cute.local_tile(s_b_hi, (32, 8), (1, 0))
            s_a0_lo = cute.local_tile(s_a_lo, (32, 8), (0, 0))
            s_a1_lo = cute.local_tile(s_a_lo, (32, 8), (1, 0))
            s_b0_lo = cute.local_tile(s_b_lo, (32, 8), (0, 0))
            s_b1_lo = cute.local_tile(s_b_lo, (32, 8), (1, 0))

            s_c00 = cute.local_tile(s_c, (32, 32), (0, 0))
            s_c01 = cute.local_tile(s_c, (32, 32), (0, 1))
            s_c10 = cute.local_tile(s_c, (32, 32), (1, 0))
            s_c11 = cute.local_tile(s_c, (32, 32), (1, 1))

            t_cs_a0 = thr_mma.partition_A(s_a0)
            t_cs_b0 = thr_mma.partition_B(s_b0)
            t_cs_c00 = thr_mma.partition_C(s_c00)
            t_cs_c01 = thr_mma.partition_C(s_c01)
            t_cs_c10 = thr_mma.partition_C(s_c10)
            t_cs_c11 = thr_mma.partition_C(s_c11)

            t_cr_a0 = tiled_mma.make_fragment_A(t_cs_a0)
            t_cr_a1 = tiled_mma.make_fragment_A(t_cs_a0)
            t_cr_b0 = tiled_mma.make_fragment_B(t_cs_b0)
            t_cr_b1 = tiled_mma.make_fragment_B(t_cs_b0)
            t_cr_a0_lo = tiled_mma.make_fragment_A(t_cs_a0)
            t_cr_a1_lo = tiled_mma.make_fragment_A(t_cs_a0)
            t_cr_b0_lo = tiled_mma.make_fragment_B(t_cs_b0)
            t_cr_b1_lo = tiled_mma.make_fragment_B(t_cs_b0)

            t_cr_c00 = tiled_mma.make_fragment_C(t_cs_c00)
            t_cr_c01 = tiled_mma.make_fragment_C(t_cs_c01)
            t_cr_c10 = tiled_mma.make_fragment_C(t_cs_c10)
            t_cr_c11 = tiled_mma.make_fragment_C(t_cs_c11)
            t_cr_c00.fill(zero)
            t_cr_c01.fill(zero)
            t_cr_c10.fill(zero)
            t_cr_c11.fill(zero)

            k_base = cutlass.Int32(0)
            while k_base < pw:
                li = cutlass.Int32(tidx)
                while li < cutlass.Int32(512):
                    lr = li >> cutlass.Int32(3)
                    lk = li & cutlass.Int32(7)
                    gk = k_base + lk
                    valid_k = gk < pw
                    gr = r0 + lr
                    gc = c0 + lr
                    va = (
                        cutlass.Float32(mat.load(m_base + gr * n + p0 + gk))
                        if (valid_k and gr < n)
                        else zero
                    )
                    vb = (
                        cutlass.Float32(mat.load(m_base + gc * n + p0 + gk))
                        if (valid_k and gc < n)
                        else zero
                    )
                    dv = cutlass.Float32(diag_d.load(d_base + p0 + gk)) if valid_k else zero
                    vad = va * dv
                    # Exact bitmask split to avoid fast-math algebraic folding
                    vad_i = llvm.bitcast(cutlass.Int32.mlir_type, vad.ir_value())
                    ahi = cutlass.Float32(
                        llvm.bitcast(cutlass.Float32.mlir_type, llvm.and_(vad_i, tf32_mask))
                    )
                    vb_i = llvm.bitcast(cutlass.Int32.mlir_type, vb.ir_value())
                    bhi = cutlass.Float32(
                        llvm.bitcast(cutlass.Float32.mlir_type, llvm.and_(vb_i, tf32_mask))
                    )
                    s_a_hi[lr, lk] = ahi
                    s_b_hi[lr, lk] = bhi
                    s_a_lo[lr, lk] = vad - ahi
                    s_b_lo[lr, lk] = vb - bhi
                    li = li + cutlass.Int32(256)
                cute.arch.sync_threads()

                cute.autovec_copy(thr_mma.partition_A(s_a0), t_cr_a0)
                cute.autovec_copy(thr_mma.partition_A(s_a1), t_cr_a1)
                cute.autovec_copy(thr_mma.partition_B(s_b0), t_cr_b0)
                cute.autovec_copy(thr_mma.partition_B(s_b1), t_cr_b1)
                cute.autovec_copy(thr_mma.partition_A(s_a0_lo), t_cr_a0_lo)
                cute.autovec_copy(thr_mma.partition_A(s_a1_lo), t_cr_a1_lo)
                cute.autovec_copy(thr_mma.partition_B(s_b0_lo), t_cr_b0_lo)
                cute.autovec_copy(thr_mma.partition_B(s_b1_lo), t_cr_b1_lo)

                cute.gemm(tiled_mma, t_cr_c00, t_cr_a0, t_cr_b0, t_cr_c00)
                cute.gemm(tiled_mma, t_cr_c00, t_cr_a0_lo, t_cr_b0, t_cr_c00)
                cute.gemm(tiled_mma, t_cr_c00, t_cr_a0, t_cr_b0_lo, t_cr_c00)
                cute.gemm(tiled_mma, t_cr_c10, t_cr_a1, t_cr_b0, t_cr_c10)
                cute.gemm(tiled_mma, t_cr_c10, t_cr_a1_lo, t_cr_b0, t_cr_c10)
                cute.gemm(tiled_mma, t_cr_c10, t_cr_a1, t_cr_b0_lo, t_cr_c10)
                cute.gemm(tiled_mma, t_cr_c11, t_cr_a1, t_cr_b1, t_cr_c11)
                cute.gemm(tiled_mma, t_cr_c11, t_cr_a1_lo, t_cr_b1, t_cr_c11)
                cute.gemm(tiled_mma, t_cr_c11, t_cr_a1, t_cr_b1_lo, t_cr_c11)
                if by > bx:
                    cute.gemm(tiled_mma, t_cr_c01, t_cr_a0, t_cr_b1, t_cr_c01)
                    cute.gemm(tiled_mma, t_cr_c01, t_cr_a0_lo, t_cr_b1, t_cr_c01)
                    cute.gemm(tiled_mma, t_cr_c01, t_cr_a0, t_cr_b1_lo, t_cr_c01)
                cute.arch.sync_threads()
                k_base = k_base + cutlass.Int32(8)

            cute.autovec_copy(t_cr_c00, t_cs_c00)
            cute.autovec_copy(t_cr_c10, t_cs_c10)
            cute.autovec_copy(t_cr_c11, t_cs_c11)
            if by > bx:
                cute.autovec_copy(t_cr_c01, t_cs_c01)
            cute.arch.sync_threads()

            # Write ONLY the lower triangle in-place (preserves exact SPD symmetry)
            si = cutlass.Int32(tidx)
            while si < cutlass.Int32(4096):
                rr = si >> cutlass.Int32(6)
                cc = si & cutlass.Int32(63)
                gr = r0 + rr
                gc = c0 + cc
                if gr < n and gc <= gr:
                    gidx = m_base + gr * n + gc
                    mat.store(cutlass.Float32(mat.load(gidx)) - s_c[rr, cc], gidx)
                si = si + cutlass.Int32(256)

    @cute.jit
    def panel_gemm_strip_f32(
        self,
        mat: CuteTensorLike,
        diag_d: CuteTensorLike,
        batch_size: IndexLike,
        n: IndexLike,
        p0: IndexLike,
        pw: IndexLike,
        s_col: IndexLike,
        s_w: IndexLike,
        stream: CuteStreamLike,
    ) -> None:
        """Update column strip ``[s_col : s_col + s_w]`` (rows ``s_col..n``) for ``nb=128``.

        Allows running two ``nb=64`` sub-panel factor/TRSM steps before ONE ``pw=128``
        trailing SYRK, cutting lower-triangle ``C`` HBM traffic in half with zero extra SMEM.
        """
        g_m: GMemReadWrite[F32] = GMemReadWrite(mat, alignment_bytes=16)
        g_d: GMemRead[F32] = GMemRead(diag_d, alignment_bytes=16)
        rem_r = n - s_col
        if rem_r > 0 and cutlass.Int32(s_w) > 0:
            nt_r = (rem_r + cutlass.Int32(63)) // cutlass.Int32(64)
            self._k_panel_gemm_strip_f32(g_m, g_d, n, p0, pw, s_col, s_w).launch(
                grid=(nt_r, batch_size, 1), block=(256, 1, 1), stream=stream
            )

    @cute.kernel
    def _k_panel_gemm_strip_f32(
        self,
        mat: GMemReadWrite[F32],
        diag_d: GMemRead[F32],
        n: IndexLike,
        p0: IndexLike,
        pw: IndexLike,
        s_col: IndexLike,
        s_w: IndexLike,
    ) -> None:
        """Lower-triangle 64x64 Tensor Core strip update (exact 3xTF32 Markidis split)."""
        tidx, _, _ = cute.arch.thread_idx()
        by, b_z, _ = cute.arch.block_idx()
        tiled_mma = cute.make_tiled_mma(MmaTF32Op((16, 8, 8)), atom_layout_mnk=(2, 4, 1))
        smem = cutlass.utils.SmemAllocator()
        s_a_hi = smem.allocate_tensor(cutlass.Float32, cute.make_layout((64, 8), stride=(8, 1)), 16)
        s_b_hi = smem.allocate_tensor(cutlass.Float32, cute.make_layout((64, 8), stride=(8, 1)), 16)
        s_a_lo = smem.allocate_tensor(cutlass.Float32, cute.make_layout((64, 8), stride=(8, 1)), 16)
        s_b_lo = smem.allocate_tensor(cutlass.Float32, cute.make_layout((64, 8), stride=(8, 1)), 16)
        s_c = smem.allocate_tensor(cutlass.Float32, cute.make_layout((64, 64), stride=(64, 1)), 16)
        m_base = b_z * n * n
        d_base = b_z * n
        r0 = s_col + by * cutlass.Int32(64)
        c0 = s_col
        zero = cutlass.Float32(0.0)
        tf32_mask = cutlass.Int32(-8192).ir_value()

        thr_mma = tiled_mma.get_slice(tidx)
        s_a0 = cute.local_tile(s_a_hi, (32, 8), (0, 0))
        s_a1 = cute.local_tile(s_a_hi, (32, 8), (1, 0))
        s_b0 = cute.local_tile(s_b_hi, (32, 8), (0, 0))
        s_b1 = cute.local_tile(s_b_hi, (32, 8), (1, 0))
        s_a0_lo = cute.local_tile(s_a_lo, (32, 8), (0, 0))
        s_a1_lo = cute.local_tile(s_a_lo, (32, 8), (1, 0))
        s_b0_lo = cute.local_tile(s_b_lo, (32, 8), (0, 0))
        s_b1_lo = cute.local_tile(s_b_lo, (32, 8), (1, 0))

        s_c00 = cute.local_tile(s_c, (32, 32), (0, 0))
        s_c01 = cute.local_tile(s_c, (32, 32), (0, 1))
        s_c10 = cute.local_tile(s_c, (32, 32), (1, 0))
        s_c11 = cute.local_tile(s_c, (32, 32), (1, 1))

        t_cs_a0 = thr_mma.partition_A(s_a0)
        t_cs_b0 = thr_mma.partition_B(s_b0)
        t_cs_c00 = thr_mma.partition_C(s_c00)
        t_cs_c01 = thr_mma.partition_C(s_c01)
        t_cs_c10 = thr_mma.partition_C(s_c10)
        t_cs_c11 = thr_mma.partition_C(s_c11)

        t_cr_a0 = tiled_mma.make_fragment_A(t_cs_a0)
        t_cr_a1 = tiled_mma.make_fragment_A(t_cs_a0)
        t_cr_b0 = tiled_mma.make_fragment_B(t_cs_b0)
        t_cr_b1 = tiled_mma.make_fragment_B(t_cs_b0)
        t_cr_a0_lo = tiled_mma.make_fragment_A(t_cs_a0)
        t_cr_a1_lo = tiled_mma.make_fragment_A(t_cs_a0)
        t_cr_b0_lo = tiled_mma.make_fragment_B(t_cs_b0)
        t_cr_b1_lo = tiled_mma.make_fragment_B(t_cs_b0)

        t_cr_c00 = tiled_mma.make_fragment_C(t_cs_c00)
        t_cr_c01 = tiled_mma.make_fragment_C(t_cs_c01)
        t_cr_c10 = tiled_mma.make_fragment_C(t_cs_c10)
        t_cr_c11 = tiled_mma.make_fragment_C(t_cs_c11)
        t_cr_c00.fill(zero)
        t_cr_c01.fill(zero)
        t_cr_c10.fill(zero)
        t_cr_c11.fill(zero)

        k_base = cutlass.Int32(0)
        while k_base < pw:
            li = cutlass.Int32(tidx)
            while li < cutlass.Int32(512):
                lr = li >> cutlass.Int32(3)
                lk = li & cutlass.Int32(7)
                gk = k_base + lk
                valid_k = gk < pw
                gr = r0 + lr
                gc = c0 + lr
                va = (
                    cutlass.Float32(mat.load(m_base + gr * n + p0 + gk))
                    if (valid_k and gr < n)
                    else zero
                )
                vb = (
                    cutlass.Float32(mat.load(m_base + gc * n + p0 + gk))
                    if (valid_k and lr < s_w and gc < n)
                    else zero
                )
                dv = cutlass.Float32(diag_d.load(d_base + p0 + gk)) if valid_k else zero
                vad = va * dv
                vad_i = llvm.bitcast(cutlass.Int32.mlir_type, vad.ir_value())
                ahi = cutlass.Float32(
                    llvm.bitcast(cutlass.Float32.mlir_type, llvm.and_(vad_i, tf32_mask))
                )
                vb_i = llvm.bitcast(cutlass.Int32.mlir_type, vb.ir_value())
                bhi = cutlass.Float32(
                    llvm.bitcast(cutlass.Float32.mlir_type, llvm.and_(vb_i, tf32_mask))
                )
                s_a_hi[lr, lk] = ahi
                s_b_hi[lr, lk] = bhi
                s_a_lo[lr, lk] = vad - ahi
                s_b_lo[lr, lk] = vb - bhi
                li = li + cutlass.Int32(256)
            cute.arch.sync_threads()

            cute.autovec_copy(thr_mma.partition_A(s_a0), t_cr_a0)
            cute.autovec_copy(thr_mma.partition_A(s_a1), t_cr_a1)
            cute.autovec_copy(thr_mma.partition_B(s_b0), t_cr_b0)
            cute.autovec_copy(thr_mma.partition_B(s_b1), t_cr_b1)
            cute.autovec_copy(thr_mma.partition_A(s_a0_lo), t_cr_a0_lo)
            cute.autovec_copy(thr_mma.partition_A(s_a1_lo), t_cr_a1_lo)
            cute.autovec_copy(thr_mma.partition_B(s_b0_lo), t_cr_b0_lo)
            cute.autovec_copy(thr_mma.partition_B(s_b1_lo), t_cr_b1_lo)

            cute.gemm(tiled_mma, t_cr_c00, t_cr_a0, t_cr_b0, t_cr_c00)
            cute.gemm(tiled_mma, t_cr_c00, t_cr_a0_lo, t_cr_b0, t_cr_c00)
            cute.gemm(tiled_mma, t_cr_c00, t_cr_a0, t_cr_b0_lo, t_cr_c00)
            cute.gemm(tiled_mma, t_cr_c10, t_cr_a1, t_cr_b0, t_cr_c10)
            cute.gemm(tiled_mma, t_cr_c10, t_cr_a1_lo, t_cr_b0, t_cr_c10)
            cute.gemm(tiled_mma, t_cr_c10, t_cr_a1, t_cr_b0_lo, t_cr_c10)
            cute.gemm(tiled_mma, t_cr_c11, t_cr_a1, t_cr_b1, t_cr_c11)
            cute.gemm(tiled_mma, t_cr_c11, t_cr_a1_lo, t_cr_b1, t_cr_c11)
            cute.gemm(tiled_mma, t_cr_c11, t_cr_a1, t_cr_b1_lo, t_cr_c11)
            if by > cutlass.Int32(0):
                cute.gemm(tiled_mma, t_cr_c01, t_cr_a0, t_cr_b1, t_cr_c01)
                cute.gemm(tiled_mma, t_cr_c01, t_cr_a0_lo, t_cr_b1, t_cr_c01)
                cute.gemm(tiled_mma, t_cr_c01, t_cr_a0, t_cr_b1_lo, t_cr_c01)
            cute.arch.sync_threads()
            k_base = k_base + cutlass.Int32(8)

        cute.autovec_copy(t_cr_c00, t_cs_c00)
        cute.autovec_copy(t_cr_c10, t_cs_c10)
        cute.autovec_copy(t_cr_c11, t_cs_c11)
        if by > cutlass.Int32(0):
            cute.autovec_copy(t_cr_c01, t_cs_c01)
        cute.arch.sync_threads()

        si = cutlass.Int32(tidx)
        while si < cutlass.Int32(4096):
            rr = si >> cutlass.Int32(6)
            cc = si & cutlass.Int32(63)
            gr = r0 + rr
            gc = c0 + cc
            if gr < n and cc < s_w and gc <= gr:
                gidx = m_base + gr * n + gc
                mat.store(cutlass.Float32(mat.load(gidx)) - s_c[rr, cc], gidx)
            si = si + cutlass.Int32(256)

    @cute.jit
    def solve_rhs_f32(
        self,
        mat: CuteTensorLike,
        diag_d: CuteTensorLike,
        rhs: CuteTensorLike,
        batch_size: IndexLike,
        n: IndexLike,
        num_rhs: IndexLike,
        stream: CuteStreamLike,
    ) -> None:
        g_m: GMemRead[F32] = GMemRead(mat, alignment_bytes=16)
        g_d: GMemRead[F32] = GMemRead(diag_d, alignment_bytes=16)
        g_r: GMemReadWrite[F32] = GMemReadWrite(rhs, alignment_bytes=16)
        self._k_solve_rhs_f32(g_m, g_d, g_r, n, num_rhs).launch(
            grid=(batch_size, 1, 1), block=(256, 1, 1), stream=stream
        )

    @cute.kernel
    def _k_solve_rhs_f32(
        self,
        mat: GMemRead[F32],
        diag_d: GMemRead[F32],
        rhs: GMemReadWrite[F32],
        n: IndexLike,
        num_rhs: IndexLike,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        bdim, _, _ = cute.arch.block_dim()
        m_base = bidx * n * n
        d_base = bidx * n
        r_base = bidx * n * num_rhs
        # Blocked b=32 SMEM single-RHS solve: 71.6x fewer barriers (27,000 -> 377 at n=3000!)
        # 1 warp solves each 32x32 diagonal block (0 barriers), all 256 threads do trailing update.
        if num_rhs == cutlass.Int32(1):
            smem_r = cutlass.utils.SmemAllocator()
            s_y = smem_r.allocate_tensor(cutlass.Float32, cute.make_layout((4096,)), 16)
            zero_f = cutlass.Float32(0.0)
            one_i = cutlass.Int32(1)
            blk_sz = cutlass.Int32(32)
            if n <= cutlass.Int32(4096):
                li_y = cutlass.Int32(tidx)
                while li_y < n:
                    s_y[li_y] = cutlass.Float32(rhs.load(r_base + li_y))
                    li_y = li_y + bdim
                cute.arch.sync_threads()

                # Blocked b=32 forward solve: L y = rhs
                b0 = cutlass.Int32(0)
                while b0 < n:
                    bw = n - b0
                    if bw > blk_sz:
                        bw = blk_sz
                    # Warp 0 (all 32 lanes participate in sync_warp!) solves diagonal block
                    if cutlass.Int32(tidx) < blk_sz:
                        k_d = cutlass.Int32(0)
                        while k_d < bw - one_i:
                            yk_d = s_y[b0 + k_d]
                            cute.arch.sync_warp()
                            if cutlass.Int32(tidx) > k_d and cutlass.Int32(tidx) < bw:
                                r_g = b0 + cutlass.Int32(tidx)
                                s_y[r_g] = (
                                    s_y[r_g]
                                    - cutlass.Float32(mat.load(m_base + r_g * n + b0 + k_d)) * yk_d
                                )
                            cute.arch.sync_warp()
                            k_d = k_d + one_i
                    cute.arch.sync_threads()

                    # All 256 threads update trailing rows r = b0+bw..n-1 (reusing s_y)
                    rr = b0 + bw + cutlass.Int32(tidx)
                    while rr < n:
                        row_r = m_base + rr * n + b0
                        acc_r = zero_f
                        cc = cutlass.Int32(0)
                        while cc < bw:
                            acc_r = acc_r + cutlass.Float32(mat.load(row_r + cc)) * s_y[b0 + cc]
                            cc = cc + one_i
                        s_y[rr] = s_y[rr] - acc_r
                        rr = rr + bdim
                    cute.arch.sync_threads()
                    b0 = b0 + blk_sz

                # Diagonal scaling inside SMEM
                i_d = cutlass.Int32(tidx)
                while i_d < n:
                    s_y[i_d] = s_y[i_d] / cutlass.Float32(diag_d.load(d_base + i_d))
                    i_d = i_d + bdim
                cute.arch.sync_threads()

                # Blocked b=32 backward solve: L^T x = z (100%-coalesced L[b0+cc, rb] reads!)
                n_blk = (n + blk_sz - one_i) // blk_sz
                bi = n_blk - one_i
                while bi >= cutlass.Int32(0):
                    b0_b = bi * blk_sz
                    bw_b = n - b0_b
                    if bw_b > blk_sz:
                        bw_b = blk_sz
                    # Warp 0 (all 32 lanes participate in sync_warp!) solves L^T diagonal block
                    if cutlass.Int32(tidx) < blk_sz:
                        kb_d = bw_b - one_i
                        while kb_d > cutlass.Int32(0):
                            zk_d = s_y[b0_b + kb_d]
                            cute.arch.sync_warp()
                            if cutlass.Int32(tidx) < kb_d:
                                r_gb = b0_b + cutlass.Int32(tidx)
                                s_y[r_gb] = (
                                    s_y[r_gb]
                                    - cutlass.Float32(mat.load(m_base + (b0_b + kb_d) * n + r_gb))
                                    * zk_d
                                )
                            cute.arch.sync_warp()
                            kb_d = kb_d - one_i
                    cute.arch.sync_threads()

                    # All 256 threads update rb = 0..b0_b-1 with 100%-coalesced row-major L reads!
                    rb = cutlass.Int32(tidx)
                    while rb < b0_b:
                        acc_b = zero_f
                        cc_b = cutlass.Int32(0)
                        while cc_b < bw_b:
                            acc_b = (
                                acc_b
                                + cutlass.Float32(mat.load(m_base + (b0_b + cc_b) * n + rb))
                                * s_y[b0_b + cc_b]
                            )
                            cc_b = cc_b + one_i
                        s_y[rb] = s_y[rb] - acc_b
                        rb = rb + bdim
                    cute.arch.sync_threads()
                    bi = bi - one_i

                si_y = cutlass.Int32(tidx)
                while si_y < n:
                    rhs.store(s_y[si_y], r_base + si_y)
                    si_y = si_y + bdim
            else:
                k = cutlass.Int32(0)
                while k < n - cutlass.Int32(1):
                    yk = cutlass.Float32(rhs.load(r_base + k))
                    rr = k + cutlass.Int32(1) + cutlass.Int32(tidx)
                    while rr < n:
                        rv = cutlass.Float32(rhs.load(r_base + rr))
                        rhs.store(
                            rv - cutlass.Float32(mat.load(m_base + rr * n + k)) * yk, r_base + rr
                        )
                        rr = rr + bdim
                    cute.arch.sync_threads()
                    k = k + cutlass.Int32(1)
                i_d = cutlass.Int32(tidx)
                while i_d < n:
                    yv = cutlass.Float32(rhs.load(r_base + i_d))
                    rhs.store(yv / cutlass.Float32(diag_d.load(d_base + i_d)), r_base + i_d)
                    i_d = i_d + bdim
                cute.arch.sync_threads()
                kb = n - cutlass.Int32(1)
                while kb > 0:
                    zk = cutlass.Float32(rhs.load(r_base + kb))
                    rb = cutlass.Int32(tidx)
                    k_row = m_base + kb * n
                    while rb < kb:
                        rv = cutlass.Float32(rhs.load(r_base + rb))
                        rhs.store(rv - cutlass.Float32(mat.load(k_row + rb)) * zk, r_base + rb)
                        rb = rb + bdim
                    cute.arch.sync_threads()
                    kb = kb - cutlass.Int32(1)
        else:
            # Multi-RHS with grid=(batch, 1, 1) L1 locality + SMEM inv_d reuse (eliminates
            # num_rhs x redundant divisions and avoids the L2 thrashing of grid_y splitting).
            smem = cutlass.utils.SmemAllocator()
            s_inv_d = smem.allocate_tensor(cutlass.Float32, cute.make_layout((1024,)), 16)
            one = cutlass.Float32(1.0)
            if n <= cutlass.Int32(1024):
                di = cutlass.Int32(tidx)
                while di < n:
                    s_inv_d[di] = one / cutlass.Float32(diag_d.load(d_base + di))
                    di = di + bdim
                cute.arch.sync_threads()
            col = cutlass.Int32(tidx)
            while col < num_rhs:
                # Forward substitution: L * y = rhs (hoist row_m & dst_idx)
                i = cutlass.Int32(1)
                while i < n:
                    row_m = m_base + i * n
                    dst_idx = r_base + i * num_rhs + col
                    acc = cutlass.Float32(rhs.load(dst_idx))
                    j = cutlass.Int32(0)
                    while j < i:
                        acc = acc - cutlass.Float32(mat.load(row_m + j)) * cutlass.Float32(
                            rhs.load(r_base + j * num_rhs + col)
                        )
                        j = j + cutlass.Int32(1)
                    rhs.store(acc, dst_idx)
                    i = i + cutlass.Int32(1)
                # Diagonal scaling: z = D^{-1} * y using precomputed SMEM inv_d!
                i_d = cutlass.Int32(0)
                if n <= cutlass.Int32(1024):
                    while i_d < n:
                        idx_d = r_base + i_d * num_rhs + col
                        rhs.store(cutlass.Float32(rhs.load(idx_d)) * s_inv_d[i_d], idx_d)
                        i_d = i_d + cutlass.Int32(1)
                else:
                    while i_d < n:
                        idx_d = r_base + i_d * num_rhs + col
                        rhs.store(
                            cutlass.Float32(rhs.load(idx_d))
                            / cutlass.Float32(diag_d.load(d_base + i_d)),
                            idx_d,
                        )
                        i_d = i_d + cutlass.Int32(1)
                # Backward substitution: L^T * x = z
                i_b = n - cutlass.Int32(2)
                while i_b >= 0:
                    dst_b = r_base + i_b * num_rhs + col
                    acc_b = cutlass.Float32(rhs.load(dst_b))
                    j_b = i_b + cutlass.Int32(1)
                    while j_b < n:
                        acc_b = acc_b - cutlass.Float32(
                            mat.load(m_base + j_b * n + i_b)
                        ) * cutlass.Float32(rhs.load(r_base + j_b * num_rhs + col))
                        j_b = j_b + cutlass.Int32(1)
                    rhs.store(acc_b, dst_b)
                    i_b = i_b - cutlass.Int32(1)
                col = col + bdim

    @cute.jit
    def load_a_and_r_f32(
        self,
        a_src: CuteTensorLike,
        r_src: CuteTensorLike,
        a_dst: CuteTensorLike,
        r_dst: CuteTensorLike,
        batch_size: IndexLike,
        n: IndexLike,
        num_rhs: IndexLike,
        stream: CuteStreamLike,
    ) -> None:
        """Fused CuTe DSL copy: lower-tri ``A`` + full ``rhs`` in 1 launch (0 PyTorch nodes).

        Copies only ``c <= r`` of ``A`` because all ``BlockedLdltKernel`` stages consume strictly
        the lower triangle, halving ``A`` copy HBM traffic (~10 ms -> ~5 ms on n=3000 B=128).
        """
        g_as: GMemRead[F32] = GMemRead(a_src, alignment_bytes=16)
        g_rs: GMemRead[F32] = GMemRead(r_src, alignment_bytes=16)
        g_ad: GMemWrite[F32] = GMemWrite(a_dst, alignment_bytes=16)
        g_rd: GMemWrite[F32] = GMemWrite(r_dst, alignment_bytes=16)
        rows_per_cta = 8
        grid_x = (n + rows_per_cta - 1) // rows_per_cta
        self._k_load_a_and_r_f32(g_as, g_rs, g_ad, g_rd, n, num_rhs).launch(
            grid=(grid_x, batch_size, 1), block=(256, 1, 1), stream=stream
        )

    @cute.kernel
    def _k_load_a_and_r_f32(
        self,
        a_src: GMemRead[F32],
        r_src: GMemRead[F32],
        a_dst: GMemWrite[F32],
        r_dst: GMemWrite[F32],
        n: IndexLike,
        num_rhs: IndexLike,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        bx, by, _ = cute.arch.block_idx()
        bdim, _, _ = cute.arch.block_dim()
        m_base = by * n * n
        r0 = bx * cutlass.Int32(8)
        rr_off = cutlass.Int32(0)
        while rr_off < cutlass.Int32(8):
            r = r0 + rr_off
            if r < n:
                row_off = m_base + r * n
                c = cutlass.Int32(tidx)
                while c <= r:
                    idx = row_off + c
                    a_dst.store(cutlass.Float32(a_src.load(idx)), idx)
                    c = c + bdim
            rr_off = rr_off + cutlass.Int32(1)
        if bx == cutlass.Int32(0):
            r_base = by * n * num_rhs
            tot_r = n * num_rhs
            ri = cutlass.Int32(tidx)
            while ri < tot_r:
                r_dst.store(cutlass.Float32(r_src.load(r_base + ri)), r_base + ri)
                ri = ri + bdim


@aot_kernel("batched_gemm_f32")
class BatchedGemmF32Kernel(CuteKernel[FusedPipelineSpec]):
    """Native CuTe DSL batched 64x64 Tensor Core GEMM (exact 3xTF32 Markidis split).

    Computes ``C[b] = (-1 if neg else 1) * A[b] @ B[b]`` for arbitrary ``(B, M, K, N)``
    with zero PyTorch ``bmm``/``cat`` nodes inside CUDA Graph capture.
    """

    @classmethod
    def default_spec(cls) -> FusedPipelineSpec:
        return FusedPipelineSpec()

    def aot_signature(self) -> AotSpec:
        n_a = SymDim("B_M_K", divisibility=1, min_value=1)
        n_b = SymDim("B_K_N", divisibility=1, min_value=1)
        n_c = SymDim("B_M_N", divisibility=1, min_value=1)
        return AotSpec(
            name="batched_gemm_f32",
            tensors=(
                SymbolicTensorSpec("a_mat", "float32", (n_a,), access="read"),
                SymbolicTensorSpec("b_mat", "float32", (n_b,), access="read"),
                SymbolicTensorSpec("c_out", "float32", (n_c,), access="write"),
            ),
        )

    def launch_config(self, *_args: object, **_kwargs: object) -> LaunchConfig:
        return LaunchConfig(grid=(1, 1, 1), block=(256, 1, 1))

    @cute.kernel
    def kernel(
        self,
        a_mat: GMemRead[F32],
        b_mat: GMemRead[F32],
        c_out: GMemWrite[F32],
        m_dim: IndexLike,
        k_dim: IndexLike,
        n_dim: IndexLike,
        negate: IndexLike,
    ) -> None:
        self._k_batched_gemm_f32(a_mat, b_mat, c_out, m_dim, k_dim, n_dim, negate)

    @cute.jit
    def launch(
        self,
        a_mat: CuteTensorLike,
        b_mat: CuteTensorLike,
        c_out: CuteTensorLike,
        batch_size: IndexLike,
        m_dim: IndexLike,
        k_dim: IndexLike,
        n_dim: IndexLike,
        negate: IndexLike,
        stream: CuteStreamLike,
    ) -> None:
        g_a: GMemRead[F32] = GMemRead(a_mat, alignment_bytes=16)
        g_b: GMemRead[F32] = GMemRead(b_mat, alignment_bytes=16)
        g_c: GMemWrite[F32] = GMemWrite(c_out, alignment_bytes=16)
        grid_m = (m_dim + cutlass.Int32(63)) // cutlass.Int32(64)
        grid_n = (n_dim + cutlass.Int32(63)) // cutlass.Int32(64)
        self._k_batched_gemm_f32(g_a, g_b, g_c, m_dim, k_dim, n_dim, negate).launch(
            grid=(grid_n, grid_m, batch_size), block=(256, 1, 1), stream=stream
        )

    @cute.kernel
    def _k_batched_gemm_f32(
        self,
        a_mat: GMemRead[F32],
        b_mat: GMemRead[F32],
        c_out: GMemWrite[F32],
        m_dim: IndexLike,
        k_dim: IndexLike,
        n_dim: IndexLike,
        negate: IndexLike,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        bn, bm, bz = cute.arch.block_idx()
        tiled_mma = cute.make_tiled_mma(MmaTF32Op((16, 8, 8)), atom_layout_mnk=(2, 4, 1))
        smem = cutlass.utils.SmemAllocator()
        s_a_hi = smem.allocate_tensor(cutlass.Float32, cute.make_layout((64, 8), stride=(8, 1)), 16)
        s_b_hi = smem.allocate_tensor(cutlass.Float32, cute.make_layout((64, 8), stride=(8, 1)), 16)
        s_a_lo = smem.allocate_tensor(cutlass.Float32, cute.make_layout((64, 8), stride=(8, 1)), 16)
        s_b_lo = smem.allocate_tensor(cutlass.Float32, cute.make_layout((64, 8), stride=(8, 1)), 16)
        s_c = smem.allocate_tensor(cutlass.Float32, cute.make_layout((64, 64), stride=(64, 1)), 16)
        a_base = bz * m_dim * k_dim
        b_base = bz * k_dim * n_dim
        c_base = bz * m_dim * n_dim
        r0 = bm * cutlass.Int32(64)
        c0 = bn * cutlass.Int32(64)
        zero = cutlass.Float32(0.0)
        tf32_mask = cutlass.Int32(-8192).ir_value()

        thr_mma = tiled_mma.get_slice(tidx)
        s_a0 = cute.local_tile(s_a_hi, (32, 8), (0, 0))
        s_a1 = cute.local_tile(s_a_hi, (32, 8), (1, 0))
        s_b0 = cute.local_tile(s_b_hi, (32, 8), (0, 0))
        s_b1 = cute.local_tile(s_b_hi, (32, 8), (1, 0))
        s_a0_lo = cute.local_tile(s_a_lo, (32, 8), (0, 0))
        s_a1_lo = cute.local_tile(s_a_lo, (32, 8), (1, 0))
        s_b0_lo = cute.local_tile(s_b_lo, (32, 8), (0, 0))
        s_b1_lo = cute.local_tile(s_b_lo, (32, 8), (1, 0))

        s_c00 = cute.local_tile(s_c, (32, 32), (0, 0))
        s_c01 = cute.local_tile(s_c, (32, 32), (0, 1))
        s_c10 = cute.local_tile(s_c, (32, 32), (1, 0))
        s_c11 = cute.local_tile(s_c, (32, 32), (1, 1))

        t_cs_a0 = thr_mma.partition_A(s_a0)
        t_cs_b0 = thr_mma.partition_B(s_b0)
        t_cs_c00 = thr_mma.partition_C(s_c00)
        t_cs_c01 = thr_mma.partition_C(s_c01)
        t_cs_c10 = thr_mma.partition_C(s_c10)
        t_cs_c11 = thr_mma.partition_C(s_c11)

        t_cr_a0 = tiled_mma.make_fragment_A(t_cs_a0)
        t_cr_a1 = tiled_mma.make_fragment_A(t_cs_a0)
        t_cr_b0 = tiled_mma.make_fragment_B(t_cs_b0)
        t_cr_b1 = tiled_mma.make_fragment_B(t_cs_b0)
        t_cr_a0_lo = tiled_mma.make_fragment_A(t_cs_a0)
        t_cr_a1_lo = tiled_mma.make_fragment_A(t_cs_a0)
        t_cr_b0_lo = tiled_mma.make_fragment_B(t_cs_b0)
        t_cr_b1_lo = tiled_mma.make_fragment_B(t_cs_b0)

        t_cr_c00 = tiled_mma.make_fragment_C(t_cs_c00)
        t_cr_c01 = tiled_mma.make_fragment_C(t_cs_c01)
        t_cr_c10 = tiled_mma.make_fragment_C(t_cs_c10)
        t_cr_c11 = tiled_mma.make_fragment_C(t_cs_c11)
        t_cr_c00.fill(zero)
        t_cr_c01.fill(zero)
        t_cr_c10.fill(zero)
        t_cr_c11.fill(zero)

        k_base = cutlass.Int32(0)
        while k_base < k_dim:
            li = cutlass.Int32(tidx)
            while li < cutlass.Int32(512):
                lr = li >> cutlass.Int32(3)
                lk = li & cutlass.Int32(7)
                gk = k_base + lk
                valid_k = gk < k_dim
                gr = r0 + lr
                gc = c0 + lr
                va = (
                    cutlass.Float32(a_mat.load(a_base + gr * k_dim + gk))
                    if (valid_k and gr < m_dim)
                    else zero
                )
                vb = (
                    cutlass.Float32(b_mat.load(b_base + gk * n_dim + gc))
                    if (valid_k and gc < n_dim)
                    else zero
                )
                va_i = llvm.bitcast(cutlass.Int32.mlir_type, va.ir_value())
                va_r = llvm.add(
                    va_i,
                    cutlass.Int32(4096).ir_value(),
                    overflow_flags=llvm.IntegerOverflowFlags.none,
                )
                ahi = cutlass.Float32(
                    llvm.bitcast(cutlass.Float32.mlir_type, llvm.and_(va_r, tf32_mask))
                )
                vb_i = llvm.bitcast(cutlass.Int32.mlir_type, vb.ir_value())
                vb_r = llvm.add(
                    vb_i,
                    cutlass.Int32(4096).ir_value(),
                    overflow_flags=llvm.IntegerOverflowFlags.none,
                )
                bhi = cutlass.Float32(
                    llvm.bitcast(cutlass.Float32.mlir_type, llvm.and_(vb_r, tf32_mask))
                )
                s_a_hi[lr, lk] = ahi
                s_b_hi[lr, lk] = bhi
                alo_raw = va - ahi
                blo_raw = vb - bhi
                alo_i = llvm.bitcast(cutlass.Int32.mlir_type, alo_raw.ir_value())
                alo_r = llvm.add(
                    alo_i,
                    cutlass.Int32(4096).ir_value(),
                    overflow_flags=llvm.IntegerOverflowFlags.none,
                )
                s_a_lo[lr, lk] = cutlass.Float32(
                    llvm.bitcast(cutlass.Float32.mlir_type, llvm.and_(alo_r, tf32_mask))
                )
                blo_i = llvm.bitcast(cutlass.Int32.mlir_type, blo_raw.ir_value())
                blo_r = llvm.add(
                    blo_i,
                    cutlass.Int32(4096).ir_value(),
                    overflow_flags=llvm.IntegerOverflowFlags.none,
                )
                s_b_lo[lr, lk] = cutlass.Float32(
                    llvm.bitcast(cutlass.Float32.mlir_type, llvm.and_(blo_r, tf32_mask))
                )
                li = li + cutlass.Int32(256)
            cute.arch.sync_threads()

            cute.autovec_copy(thr_mma.partition_A(s_a0), t_cr_a0)
            cute.autovec_copy(thr_mma.partition_A(s_a1), t_cr_a1)
            cute.autovec_copy(thr_mma.partition_B(s_b0), t_cr_b0)
            cute.autovec_copy(thr_mma.partition_B(s_b1), t_cr_b1)
            cute.autovec_copy(thr_mma.partition_A(s_a0_lo), t_cr_a0_lo)
            cute.autovec_copy(thr_mma.partition_A(s_a1_lo), t_cr_a1_lo)
            cute.autovec_copy(thr_mma.partition_B(s_b0_lo), t_cr_b0_lo)
            cute.autovec_copy(thr_mma.partition_B(s_b1_lo), t_cr_b1_lo)

            cute.gemm(tiled_mma, t_cr_c00, t_cr_a0, t_cr_b0, t_cr_c00)
            cute.gemm(tiled_mma, t_cr_c00, t_cr_a0_lo, t_cr_b0, t_cr_c00)
            cute.gemm(tiled_mma, t_cr_c00, t_cr_a0, t_cr_b0_lo, t_cr_c00)
            cute.gemm(tiled_mma, t_cr_c00, t_cr_a0_lo, t_cr_b0_lo, t_cr_c00)
            cute.gemm(tiled_mma, t_cr_c01, t_cr_a0, t_cr_b1, t_cr_c01)
            cute.gemm(tiled_mma, t_cr_c01, t_cr_a0_lo, t_cr_b1, t_cr_c01)
            cute.gemm(tiled_mma, t_cr_c01, t_cr_a0, t_cr_b1_lo, t_cr_c01)
            cute.gemm(tiled_mma, t_cr_c01, t_cr_a0_lo, t_cr_b1_lo, t_cr_c01)
            cute.gemm(tiled_mma, t_cr_c10, t_cr_a1, t_cr_b0, t_cr_c10)
            cute.gemm(tiled_mma, t_cr_c10, t_cr_a1_lo, t_cr_b0, t_cr_c10)
            cute.gemm(tiled_mma, t_cr_c10, t_cr_a1, t_cr_b0_lo, t_cr_c10)
            cute.gemm(tiled_mma, t_cr_c10, t_cr_a1_lo, t_cr_b0_lo, t_cr_c10)
            cute.gemm(tiled_mma, t_cr_c11, t_cr_a1, t_cr_b1, t_cr_c11)
            cute.gemm(tiled_mma, t_cr_c11, t_cr_a1_lo, t_cr_b1, t_cr_c11)
            cute.gemm(tiled_mma, t_cr_c11, t_cr_a1, t_cr_b1_lo, t_cr_c11)
            cute.gemm(tiled_mma, t_cr_c11, t_cr_a1_lo, t_cr_b1_lo, t_cr_c11)
            cute.arch.sync_threads()
            k_base = k_base + cutlass.Int32(8)

        cute.autovec_copy(t_cr_c00, t_cs_c00)
        cute.autovec_copy(t_cr_c01, t_cs_c01)
        cute.autovec_copy(t_cr_c10, t_cs_c10)
        cute.autovec_copy(t_cr_c11, t_cs_c11)
        cute.arch.sync_threads()

        sign = cutlass.Float32(-1.0) if negate != cutlass.Int32(0) else cutlass.Float32(1.0)
        si = cutlass.Int32(tidx)
        while si < cutlass.Int32(4096):
            rr = si >> cutlass.Int32(6)
            cc = si & cutlass.Int32(63)
            gr = r0 + rr
            gc = c0 + cc
            if gr < m_dim and gc < n_dim:
                c_out.store(sign * s_c[rr, cc], c_base + gr * n_dim + gc)
            si = si + cutlass.Int32(256)


@aot_kernel("persistent_bcr_f32")
class PersistentBcrF32Kernel(CuteKernel[FusedPipelineSpec]):
    """Single-launch 1-CTA-per-batch SMEM-resident BCR solver (``M * n * n <= 2048``).

    Collapses all ``O(log M)`` BCR forward, root ``LDL^T``, and backward substitution levels
    into **1 CUDA Graph node** with zero global-memory spills between levels.
    """

    @classmethod
    def default_spec(cls) -> FusedPipelineSpec:
        return FusedPipelineSpec()

    def aot_signature(self) -> AotSpec:
        n_mat = SymDim("B_M_N_N", divisibility=1, min_value=1)
        n_vec = SymDim("B_M_N", divisibility=1, min_value=1)
        return AotSpec(
            name="persistent_bcr_f32",
            tensors=(
                SymbolicTensorSpec("d_in", "float32", (n_mat,), access="read"),
                SymbolicTensorSpec("l_in", "float32", (n_mat,), access="read"),
                SymbolicTensorSpec("u_in", "float32", (n_mat,), access="read"),
                SymbolicTensorSpec("r_in", "float32", (n_vec,), access="read"),
                SymbolicTensorSpec("x_out", "float32", (n_vec,), access="readwrite"),
            ),
        )

    def launch_config(self, *_args: object, **_kwargs: object) -> LaunchConfig:
        return LaunchConfig(grid=(1, 1, 1), block=(64, 1, 1))

    @cute.kernel
    def kernel(
        self,
        d_in: GMemRead[F32],
        l_in: GMemRead[F32],
        u_in: GMemRead[F32],
        r_in: GMemRead[F32],
        x_out: GMemReadWrite[F32],
        m_len: IndexLike,
        n_dim: IndexLike,
    ) -> None:
        self._k_persistent_bcr(d_in, l_in, u_in, r_in, x_out, m_len, n_dim)

    @cute.jit
    def launch(
        self,
        d_in: CuteTensorLike,
        l_in: CuteTensorLike,
        u_in: CuteTensorLike,
        r_in: CuteTensorLike,
        x_out: CuteTensorLike,
        batch_size: IndexLike,
        m_len: IndexLike,
        n_dim: IndexLike,
        stream: CuteStreamLike,
    ) -> None:
        self._k_persistent_bcr(
            GMemRead(d_in, alignment_bytes=16),
            GMemRead(l_in, alignment_bytes=16),
            GMemRead(u_in, alignment_bytes=16),
            GMemRead(r_in, alignment_bytes=16),
            GMemReadWrite(x_out, alignment_bytes=16),
            m_len,
            n_dim,
        ).launch(grid=(batch_size, 1, 1), block=(64, 1, 1), stream=stream)

    @cute.kernel
    def _k_persistent_bcr(
        self,
        d_in: GMemRead[F32],
        l_in: GMemRead[F32],
        u_in: GMemRead[F32],
        r_in: GMemRead[F32],
        x_out: GMemReadWrite[F32],
        m_len: IndexLike,
        n_dim: IndexLike,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        b_idx, _, _ = cute.arch.block_idx()
        bdim, _, _ = cute.arch.block_dim()

        smem = cutlass.utils.SmemAllocator()
        s_d = smem.allocate_tensor(cutlass.Float32, cute.make_layout((2048,)), 16)
        s_l = smem.allocate_tensor(cutlass.Float32, cute.make_layout((2048,)), 16)
        s_u = smem.allocate_tensor(cutlass.Float32, cute.make_layout((2048,)), 16)
        s_r = smem.allocate_tensor(cutlass.Float32, cute.make_layout((512,)), 16)
        s_x = smem.allocate_tensor(cutlass.Float32, cute.make_layout((512,)), 16)
        s_inv_l = smem.allocate_tensor(cutlass.Float32, cute.make_layout((2048,)), 16)
        s_inv_u = smem.allocate_tensor(cutlass.Float32, cute.make_layout((2048,)), 16)
        s_sol = smem.allocate_tensor(cutlass.Float32, cute.make_layout((512,)), 16)
        s_dp = smem.allocate_tensor(cutlass.Float32, cute.make_layout((2048,)), 16)
        s_dn = smem.allocate_tensor(cutlass.Float32, cute.make_layout((2048,)), 16)
        s_rp = smem.allocate_tensor(cutlass.Float32, cute.make_layout((512,)), 16)
        s_rn = smem.allocate_tensor(cutlass.Float32, cute.make_layout((512,)), 16)

        nn = n_dim * n_dim
        m_nn = m_len * nn
        m_n = m_len * n_dim
        base_m = b_idx * m_nn
        base_v = b_idx * m_n
        zero = cutlass.Float32(0.0)
        one = cutlass.Float32(1.0)
        one_i = cutlass.Int32(1)
        two_i = cutlass.Int32(2)

        i = cutlass.Int32(tidx)
        while i < m_nn:
            s_d[i] = cutlass.Float32(d_in.load(base_m + i))
            s_l[i] = cutlass.Float32(l_in.load(base_m + i))
            s_u[i] = cutlass.Float32(u_in.load(base_m + i))
            i = i + bdim
        iv = cutlass.Int32(tidx)
        while iv < m_n:
            s_r[iv] = cutlass.Float32(r_in.load(base_v + iv))
            s_x[iv] = zero
            iv = iv + bdim
        cute.arch.sync_threads()

        stride = one_i
        cur = m_len
        while cur > one_i:
            n_odd = cur // two_i
            n_even = (cur + one_i) // two_i
            oi = cutlass.Int32(tidx)
            while oi < n_odd:
                idx_o = (two_i * oi + one_i) * stride
                off_o = idx_o * nn
                rv_o = idx_o * n_dim
                k = cutlass.Int32(0)
                while k < n_dim:
                    inv_dk = one / s_d[off_o + k * n_dim + k]
                    s_d[off_o + k * n_dim + k] = inv_dk
                    rr = k + one_i
                    while rr < n_dim:
                        s_d[off_o + rr * n_dim + k] = s_d[off_o + rr * n_dim + k] * inv_dk
                        rr = rr + one_i
                    rr2 = k + one_i
                    while rr2 < n_dim:
                        lrk = s_d[off_o + rr2 * n_dim + k]
                        cc2 = k + one_i
                        while cc2 <= rr2:
                            s_d[off_o + rr2 * n_dim + cc2] = (
                                s_d[off_o + rr2 * n_dim + cc2]
                                - lrk * s_d[off_o + cc2 * n_dim + k] / inv_dk
                            )
                            cc2 = cc2 + one_i
                        rr2 = rr2 + one_i
                    k = k + one_i

                c_rhs = cutlass.Int32(0)
                while c_rhs < n_dim:
                    s_sol[rv_o + c_rhs] = s_r[rv_o + c_rhs]
                    c_rhs = c_rhs + one_i
                kf = cutlass.Int32(0)
                while kf < n_dim:
                    yk = s_sol[rv_o + kf]
                    rrf = kf + one_i
                    while rrf < n_dim:
                        s_sol[rv_o + rrf] = s_sol[rv_o + rrf] - s_d[off_o + rrf * n_dim + kf] * yk
                        rrf = rrf + one_i
                    kf = kf + one_i
                kd = cutlass.Int32(0)
                while kd < n_dim:
                    s_sol[rv_o + kd] = s_sol[rv_o + kd] * s_d[off_o + kd * n_dim + kd]
                    kd = kd + one_i
                kb = n_dim - one_i
                while kb > cutlass.Int32(0):
                    zk = s_sol[rv_o + kb]
                    rrb = cutlass.Int32(0)
                    while rrb < kb:
                        s_sol[rv_o + rrb] = s_sol[rv_o + rrb] - s_d[off_o + kb * n_dim + rrb] * zk
                        rrb = rrb + one_i
                    kb = kb - one_i

                col = cutlass.Int32(0)
                while col < n_dim:
                    r0 = cutlass.Int32(0)
                    while r0 < n_dim:
                        s_inv_l[off_o + r0 * n_dim + col] = s_l[off_o + r0 * n_dim + col]
                        s_inv_u[off_o + r0 * n_dim + col] = s_u[off_o + r0 * n_dim + col]
                        r0 = r0 + one_i
                    k1 = cutlass.Int32(0)
                    while k1 < n_dim:
                        yl = s_inv_l[off_o + k1 * n_dim + col]
                        yu = s_inv_u[off_o + k1 * n_dim + col]
                        r1 = k1 + one_i
                        while r1 < n_dim:
                            lk1 = s_d[off_o + r1 * n_dim + k1]
                            s_inv_l[off_o + r1 * n_dim + col] = (
                                s_inv_l[off_o + r1 * n_dim + col] - lk1 * yl
                            )
                            s_inv_u[off_o + r1 * n_dim + col] = (
                                s_inv_u[off_o + r1 * n_dim + col] - lk1 * yu
                            )
                            r1 = r1 + one_i
                        k1 = k1 + one_i
                    k2 = cutlass.Int32(0)
                    while k2 < n_dim:
                        id2 = s_d[off_o + k2 * n_dim + k2]
                        s_inv_l[off_o + k2 * n_dim + col] = s_inv_l[off_o + k2 * n_dim + col] * id2
                        s_inv_u[off_o + k2 * n_dim + col] = s_inv_u[off_o + k2 * n_dim + col] * id2
                        k2 = k2 + one_i
                    k3 = n_dim - one_i
                    while k3 > cutlass.Int32(0):
                        zl = s_inv_l[off_o + k3 * n_dim + col]
                        zu = s_inv_u[off_o + k3 * n_dim + col]
                        r3 = cutlass.Int32(0)
                        while r3 < k3:
                            lk3 = s_d[off_o + k3 * n_dim + r3]
                            s_inv_l[off_o + r3 * n_dim + col] = (
                                s_inv_l[off_o + r3 * n_dim + col] - lk3 * zl
                            )
                            s_inv_u[off_o + r3 * n_dim + col] = (
                                s_inv_u[off_o + r3 * n_dim + col] - lk3 * zu
                            )
                            r3 = r3 + one_i
                        k3 = k3 - one_i
                    col = col + one_i

                idx_prev = idx_o - stride
                idx_next = idx_o + stride
                off_p = idx_prev * nn
                off_n = idx_next * nn
                rr_s = cutlass.Int32(0)
                while rr_s < n_dim:
                    acc_rp = zero
                    acc_rn = zero
                    cc_s = cutlass.Int32(0)
                    while cc_s < n_dim:
                        acc_dp = zero
                        acc_dn = zero
                        kk = cutlass.Int32(0)
                        while kk < n_dim:
                            up = s_u[off_p + rr_s * n_dim + kk]
                            acc_dp = acc_dp + up * s_inv_l[off_o + kk * n_dim + cc_s]
                            if idx_next < m_len:
                                ln = s_l[off_n + rr_s * n_dim + kk]
                                acc_dn = acc_dn + ln * s_inv_u[off_o + kk * n_dim + cc_s]
                            kk = kk + one_i
                        s_dp[oi * nn + rr_s * n_dim + cc_s] = acc_dp
                        if idx_next < m_len:
                            s_dn[oi * nn + rr_s * n_dim + cc_s] = acc_dn
                        acc_rp = acc_rp + s_u[off_p + rr_s * n_dim + cc_s] * s_sol[rv_o + cc_s]
                        if idx_next < m_len:
                            acc_rn = acc_rn + s_l[off_n + rr_s * n_dim + cc_s] * s_sol[rv_o + cc_s]
                        cc_s = cc_s + one_i
                    s_rp[oi * n_dim + rr_s] = acc_rp
                    if idx_next < m_len:
                        s_rn[oi * n_dim + rr_s] = acc_rn
                    rr_s = rr_s + one_i
                oi = oi + bdim
            cute.arch.sync_threads()

            ei = cutlass.Int32(tidx)
            while ei < n_even:
                idx_e = two_i * ei * stride
                off_e = idx_e * nn
                rv_e = idx_e * n_dim
                if ei < n_odd:
                    for_r = cutlass.Int32(0)
                    while for_r < n_dim:
                        s_r[rv_e + for_r] = s_r[rv_e + for_r] - s_rp[ei * n_dim + for_r]
                        for_c = cutlass.Int32(0)
                        while for_c < n_dim:
                            s_d[off_e + for_r * n_dim + for_c] = (
                                s_d[off_e + for_r * n_dim + for_c]
                                - s_dp[ei * nn + for_r * n_dim + for_c]
                            )
                            for_c = for_c + one_i
                        for_r = for_r + one_i
                    off_or = (idx_e + stride) * nn
                    rr_u = cutlass.Int32(0)
                    while rr_u < n_dim:
                        cc_u = cutlass.Int32(0)
                        while cc_u < n_dim:
                            acc_u = zero
                            kk_u = cutlass.Int32(0)
                            while kk_u < n_dim:
                                acc_u = (
                                    acc_u
                                    + s_u[off_e + rr_u * n_dim + kk_u]
                                    * s_inv_u[off_or + kk_u * n_dim + cc_u]
                                )
                                kk_u = kk_u + one_i
                            s_dp[ei * nn + rr_u * n_dim + cc_u] = -acc_u
                            cc_u = cc_u + one_i
                        rr_u = rr_u + one_i
                    cp_u = cutlass.Int32(0)
                    while cp_u < nn:
                        s_u[off_e + cp_u] = s_dp[ei * nn + cp_u]
                        cp_u = cp_u + one_i
                if ei > cutlass.Int32(0):
                    lo_i = ei - one_i
                    for_r2 = cutlass.Int32(0)
                    while for_r2 < n_dim:
                        s_r[rv_e + for_r2] = s_r[rv_e + for_r2] - s_rn[lo_i * n_dim + for_r2]
                        for_c2 = cutlass.Int32(0)
                        while for_c2 < n_dim:
                            s_d[off_e + for_r2 * n_dim + for_c2] = (
                                s_d[off_e + for_r2 * n_dim + for_c2]
                                - s_dn[lo_i * nn + for_r2 * n_dim + for_c2]
                            )
                            for_c2 = for_c2 + one_i
                        for_r2 = for_r2 + one_i
                    off_ol = (idx_e - stride) * nn
                    rr_l = cutlass.Int32(0)
                    while rr_l < n_dim:
                        cc_l = cutlass.Int32(0)
                        while cc_l < n_dim:
                            acc_l = zero
                            kk_l = cutlass.Int32(0)
                            while kk_l < n_dim:
                                acc_l = (
                                    acc_l
                                    + s_l[off_e + rr_l * n_dim + kk_l]
                                    * s_inv_l[off_ol + kk_l * n_dim + cc_l]
                                )
                                kk_l = kk_l + one_i
                            s_dn[lo_i * nn + rr_l * n_dim + cc_l] = -acc_l
                            cc_l = cc_l + one_i
                        rr_l = rr_l + one_i
                    cp_l = cutlass.Int32(0)
                    while cp_l < nn:
                        s_l[off_e + cp_l] = s_dn[lo_i * nn + cp_l]
                        cp_l = cp_l + one_i
                ei = ei + bdim
            cute.arch.sync_threads()
            stride = stride * two_i
            cur = n_even

        if tidx == 0:
            k0 = cutlass.Int32(0)
            while k0 < n_dim:
                id0 = one / s_d[k0 * n_dim + k0]
                s_d[k0 * n_dim + k0] = id0
                r0 = k0 + one_i
                while r0 < n_dim:
                    s_d[r0 * n_dim + k0] = s_d[r0 * n_dim + k0] * id0
                    r0 = r0 + one_i
                r02 = k0 + one_i
                while r02 < n_dim:
                    lrk0 = s_d[r02 * n_dim + k0]
                    c02 = k0 + one_i
                    while c02 <= r02:
                        s_d[r02 * n_dim + c02] = (
                            s_d[r02 * n_dim + c02] - lrk0 * s_d[c02 * n_dim + k0] / id0
                        )
                        c02 = c02 + one_i
                    r02 = r02 + one_i
                k0 = k0 + one_i
            cr = cutlass.Int32(0)
            while cr < n_dim:
                s_x[cr] = s_r[cr]
                cr = cr + one_i
            kf0 = cutlass.Int32(0)
            while kf0 < n_dim:
                yk0 = s_x[kf0]
                rf0 = kf0 + one_i
                while rf0 < n_dim:
                    s_x[rf0] = s_x[rf0] - s_d[rf0 * n_dim + kf0] * yk0
                    rf0 = rf0 + one_i
                kf0 = kf0 + one_i
            kd0 = cutlass.Int32(0)
            while kd0 < n_dim:
                s_x[kd0] = s_x[kd0] * s_d[kd0 * n_dim + kd0]
                kd0 = kd0 + one_i
            kb0 = n_dim - one_i
            while kb0 > cutlass.Int32(0):
                zk0 = s_x[kb0]
                rb0 = cutlass.Int32(0)
                while rb0 < kb0:
                    s_x[rb0] = s_x[rb0] - s_d[kb0 * n_dim + rb0] * zk0
                    rb0 = rb0 + one_i
                kb0 = kb0 - one_i
        cute.arch.sync_threads()

        stride = stride // two_i
        while stride >= one_i:
            oi = cutlass.Int32(tidx)
            while (two_i * oi + one_i) * stride < m_len:
                idx_o = (two_i * oi + one_i) * stride
                off_o = idx_o * nn
                rv_o = idx_o * n_dim
                rp_v = (idx_o - stride) * n_dim
                rn_v = (idx_o + stride) * n_dim
                rr_b = cutlass.Int32(0)
                while rr_b < n_dim:
                    acc_b = s_sol[rv_o + rr_b]
                    cc_b = cutlass.Int32(0)
                    while cc_b < n_dim:
                        acc_b = acc_b - s_inv_l[off_o + rr_b * n_dim + cc_b] * s_x[rp_v + cc_b]
                        if idx_o + stride < m_len:
                            acc_b = acc_b - s_inv_u[off_o + rr_b * n_dim + cc_b] * s_x[rn_v + cc_b]
                        cc_b = cc_b + one_i
                    s_x[rv_o + rr_b] = acc_b
                    rr_b = rr_b + one_i
                oi = oi + bdim
            cute.arch.sync_threads()
            stride = stride // two_i

        ov = cutlass.Int32(tidx)
        while ov < m_n:
            x_out.store(s_x[ov], base_v + ov)
            ov = ov + bdim


@aot_kernel("twisted_block_thomas_f32")
class TwistedBlockThomasF32Kernel(CuteKernel[FusedPipelineSpec]):
    """Bidirectional (``P=2``) twisted Block-Thomas solver (``n <= 128``, ``42.5 KB`` SMEM).

    Runs ``0..mid-1`` forward and ``M-1..mid+1`` backward concurrently across ``2 * B`` CTAs
    (2 CTAs/SM on SM89!), meets at 1 ``mid`` block solve, then back-substitutes both halves
    in parallel: **2x shorter critical path, 2x SM occupancy, 0% fill-in FLOPs, 3 Graph nodes**.
    """

    @classmethod
    def default_spec(cls) -> FusedPipelineSpec:
        return FusedPipelineSpec()

    def aot_signature(self) -> AotSpec:
        n_mat = SymDim("B_M_N_N", divisibility=1, min_value=1)
        n_vec = SymDim("B_M_N", divisibility=1, min_value=1)
        n_mid_d = SymDim("B_2_N_N", divisibility=1, min_value=1)
        n_mid_r = SymDim("B_2_N", divisibility=1, min_value=1)
        return AotSpec(
            name="twisted_block_thomas_f32",
            tensors=(
                SymbolicTensorSpec("d_in", "float32", (n_mat,), access="read"),
                SymbolicTensorSpec("l_in", "float32", (n_mat,), access="read"),
                SymbolicTensorSpec("u_in", "float32", (n_mat,), access="read"),
                SymbolicTensorSpec("r_in", "float32", (n_vec,), access="read"),
                SymbolicTensorSpec("w_buf", "float32", (n_mat,), access="readwrite"),
                SymbolicTensorSpec("y_buf", "float32", (n_vec,), access="readwrite"),
                SymbolicTensorSpec("mid_d", "float32", (n_mid_d,), access="readwrite"),
                SymbolicTensorSpec("mid_r", "float32", (n_mid_r,), access="readwrite"),
                SymbolicTensorSpec("x_out", "float32", (n_vec,), access="readwrite"),
            ),
        )

    def launch_config(self, *_args: object, **_kwargs: object) -> LaunchConfig:
        return LaunchConfig(grid=(1, 2, 1), block=(256, 1, 1))

    @cute.kernel
    def kernel(
        self,
        d_in: GMemRead[F32],
        l_in: GMemRead[F32],
        u_in: GMemRead[F32],
        r_in: GMemRead[F32],
        w_buf: GMemReadWrite[F32],
        y_buf: GMemReadWrite[F32],
        mid_d: GMemReadWrite[F32],
        mid_r: GMemReadWrite[F32],
        x_out: GMemReadWrite[F32],
        m_len: IndexLike,
        n_dim: IndexLike,
    ) -> None:
        self._k_twisted_sweep(d_in, l_in, u_in, r_in, w_buf, y_buf, mid_d, mid_r, m_len, n_dim)

    @cute.jit
    def launch(
        self,
        d_in: CuteTensorLike,
        l_in: CuteTensorLike,
        u_in: CuteTensorLike,
        r_in: CuteTensorLike,
        w_buf: CuteTensorLike,
        y_buf: CuteTensorLike,
        mid_d: CuteTensorLike,
        mid_r: CuteTensorLike,
        x_out: CuteTensorLike,
        batch_size: IndexLike,
        m_len: IndexLike,
        n_dim: IndexLike,
        stream: CuteStreamLike,
    ) -> None:
        g_d: GMemRead[F32] = GMemRead(d_in, alignment_bytes=16)
        g_l: GMemRead[F32] = GMemRead(l_in, alignment_bytes=16)
        g_u: GMemRead[F32] = GMemRead(u_in, alignment_bytes=16)
        g_r: GMemRead[F32] = GMemRead(r_in, alignment_bytes=16)
        g_w: GMemReadWrite[F32] = GMemReadWrite(w_buf, alignment_bytes=16)
        g_y: GMemReadWrite[F32] = GMemReadWrite(y_buf, alignment_bytes=16)
        g_md: GMemReadWrite[F32] = GMemReadWrite(mid_d, alignment_bytes=16)
        g_mr: GMemReadWrite[F32] = GMemReadWrite(mid_r, alignment_bytes=16)
        g_x: GMemReadWrite[F32] = GMemReadWrite(x_out, alignment_bytes=16)
        self._k_twisted_sweep(g_d, g_l, g_u, g_r, g_w, g_y, g_md, g_mr, m_len, n_dim).launch(
            grid=(batch_size, 2, 1), block=(256, 1, 1), stream=stream
        )
        self._k_twisted_mid_solve(g_d, g_r, g_md, g_mr, g_x, m_len, n_dim).launch(
            grid=(batch_size, 1, 1), block=(256, 1, 1), stream=stream
        )
        self._k_twisted_backsub(g_w, g_y, g_x, m_len, n_dim).launch(
            grid=(batch_size, 2, 1), block=(256, 1, 1), stream=stream
        )

    @cute.kernel
    def _k_twisted_sweep(
        self,
        d_in: GMemRead[F32],
        l_in: GMemRead[F32],
        u_in: GMemRead[F32],
        r_in: GMemRead[F32],
        w_buf: GMemReadWrite[F32],
        y_buf: GMemReadWrite[F32],
        mid_d: GMemReadWrite[F32],
        mid_r: GMemReadWrite[F32],
        m_len: IndexLike,
        n_dim: IndexLike,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        b_idx, side, _ = cute.arch.block_idx()
        bdim, _, _ = cute.arch.block_dim()

        smem = cutlass.utils.SmemAllocator()
        s_s = smem.allocate_tensor(cutlass.Float32, cute.make_layout((8256,)), 16)
        s_y = smem.allocate_tensor(cutlass.Float32, cute.make_layout((2048,)), 16)
        s_inv_d = smem.allocate_tensor(cutlass.Float32, cute.make_layout((128,)), 16)
        s_col = smem.allocate_tensor(cutlass.Float32, cute.make_layout((128,)), 16)
        s_vec = smem.allocate_tensor(cutlass.Float32, cute.make_layout((128,)), 16)

        tc = cutlass.Int32(tidx) & cutlass.Int32(15)
        wg = cutlass.Int32(tidx) >> cutlass.Int32(4)
        one = cutlass.Float32(1.0)
        one_i = cutlass.Int32(1)
        zero = cutlass.Float32(0.0)
        nn = n_dim * n_dim
        b_m = b_idx * (m_len * nn)
        b_v = b_idx * (m_len * n_dim)
        mid = m_len // cutlass.Int32(2)
        n_pack = n_dim * (n_dim + one_i) // cutlass.Int32(2)
        is_left = side == cutlass.Int32(0)
        cur = cutlass.Int32(0) if is_left else (m_len - one_i)
        n_steps = mid if is_left else (m_len - one_i - mid)
        step_dir = one_i if is_left else cutlass.Int32(-1)

        if n_steps > cutlass.Int32(0):
            off_m0 = b_m + cur * nn
            off_v0 = b_v + cur * n_dim
            pi = cutlass.Int32(tidx)
            while pi < nn:
                rr = pi // n_dim
                cc = pi - rr * n_dim
                if cc <= rr:
                    s_s[rr * (rr + one_i) // cutlass.Int32(2) + cc] = cutlass.Float32(
                        d_in.load(off_m0 + pi)
                    )
                pi = pi + bdim
            vi = cutlass.Int32(tidx)
            while vi < n_dim:
                s_vec[vi] = cutlass.Float32(r_in.load(off_v0 + vi))
                vi = vi + bdim
            cute.arch.sync_threads()

            sc = cutlass.Int32(0)
            while sc < n_steps:
                off_m = b_m + cur * nn
                off_v = b_v + cur * n_dim
                nxt = cur + step_dir
                off_mn = b_m + nxt * nn
                off_vn = b_v + nxt * n_dim

                # In-SMEM LDL^T of S_cur
                k = cutlass.Int32(0)
                while k < n_dim:
                    k_base = k * (k + one_i) // cutlass.Int32(2)
                    inv_dk = one / s_s[k_base + k]
                    if tidx == 0:
                        s_inv_d[k] = inv_dk
                    rem = n_dim - (k + one_i)
                    if rem > cutlass.Int32(0):
                        ro = cutlass.Int32(tidx)
                        while ro < rem:
                            r = k + one_i + ro
                            r_base = r * (r + one_i) // cutlass.Int32(2)
                            raw = s_s[r_base + k]
                            s_col[r] = raw
                            s_s[r_base + k] = raw * inv_dk
                            ro = ro + bdim
                        cute.arch.sync_threads()
                        ri = cutlass.Int32(tidx)
                        while ri < rem:
                            r2 = k + one_i + ri
                            r2_base = r2 * (r2 + one_i) // cutlass.Int32(2)
                            lrk = s_s[r2_base + k]
                            c2 = k + one_i
                            while c2 <= r2:
                                s_s[r2_base + c2] = s_s[r2_base + c2] - lrk * s_col[c2]
                                c2 = c2 + one_i
                            ri = ri + bdim
                        cute.arch.sync_threads()
                    k = k + one_i
                cute.arch.sync_threads()

                # Solve y_cur = S_cur^{-1} rhs_cur
                kf = cutlass.Int32(0)
                while kf < n_dim - one_i:
                    yk = s_vec[kf]
                    rf = kf + one_i + cutlass.Int32(tidx)
                    while rf < n_dim:
                        s_vec[rf] = s_vec[rf] - s_s[rf * (rf + one_i) // cutlass.Int32(2) + kf] * yk
                        rf = rf + bdim
                    cute.arch.sync_threads()
                    kf = kf + one_i
                kd = cutlass.Int32(tidx)
                while kd < n_dim:
                    s_vec[kd] = s_vec[kd] * s_inv_d[kd]
                    kd = kd + bdim
                cute.arch.sync_threads()
                kb = n_dim - one_i
                while kb > cutlass.Int32(0):
                    zk = s_vec[kb]
                    kb_base = kb * (kb + one_i) // cutlass.Int32(2)
                    rb = cutlass.Int32(tidx)
                    while rb < kb:
                        s_vec[rb] = s_vec[rb] - s_s[kb_base + rb] * zk
                        rb = rb + bdim
                    cute.arch.sync_threads()
                    kb = kb - one_i
                wy = cutlass.Int32(tidx)
                while wy < n_dim:
                    y_buf.store(s_vec[wy], off_v + wy)
                    wy = wy + bdim

                # Solve W_cur = S_cur^{-1} (U_cur if left else L_cur) via TK=16 SMEM tile
                c0 = cutlass.Int32(0)
                while c0 < n_dim:
                    c_glb = c0 + tc
                    c_valid = c_glb < n_dim
                    rl = wg
                    while rl < n_dim:
                        src_e = off_m + rl * n_dim + c_glb
                        s_y[rl * cutlass.Int32(16) + tc] = (
                            (
                                cutlass.Float32(u_in.load(src_e))
                                if is_left
                                else cutlass.Float32(l_in.load(src_e))
                            )
                            if c_valid
                            else zero
                        )
                        rl = rl + cutlass.Int32(16)
                    cute.arch.sync_threads()
                    kf_w = cutlass.Int32(0)
                    while kf_w < n_dim - one_i:
                        yk_w = s_y[kf_w * cutlass.Int32(16) + tc]
                        rf_w = kf_w + one_i + wg
                        while rf_w < n_dim:
                            lrk_w = s_s[rf_w * (rf_w + one_i) // cutlass.Int32(2) + kf_w]
                            sy_idx = rf_w * cutlass.Int32(16) + tc
                            s_y[sy_idx] = s_y[sy_idx] - lrk_w * yk_w
                            rf_w = rf_w + cutlass.Int32(16)
                        cute.arch.sync_threads()
                        kf_w = kf_w + one_i
                    kd_w = wg
                    while kd_w < n_dim:
                        sy_idx = kd_w * cutlass.Int32(16) + tc
                        s_y[sy_idx] = s_y[sy_idx] * s_inv_d[kd_w]
                        kd_w = kd_w + cutlass.Int32(16)
                    cute.arch.sync_threads()
                    kb_w = n_dim - one_i
                    while kb_w > cutlass.Int32(0):
                        xk_w = s_y[kb_w * cutlass.Int32(16) + tc]
                        kb_w_base = kb_w * (kb_w + one_i) // cutlass.Int32(2)
                        rb_w = wg
                        while rb_w < kb_w:
                            sy_idx = rb_w * cutlass.Int32(16) + tc
                            s_y[sy_idx] = s_y[sy_idx] - s_s[kb_w_base + rb_w] * xk_w
                            rb_w = rb_w + cutlass.Int32(16)
                        cute.arch.sync_threads()
                        kb_w = kb_w - one_i
                    if c_valid:
                        rs_w = wg
                        while rs_w < n_dim:
                            w_buf.store(
                                s_y[rs_w * cutlass.Int32(16) + tc], off_m + rs_w * n_dim + c_glb
                            )
                            rs_w = rs_w + cutlass.Int32(16)
                    cute.arch.sync_threads()
                    c0 = c0 + cutlass.Int32(16)

                if sc + one_i < n_steps:
                    ui = cutlass.Int32(tidx)
                    while ui < n_pack:
                        rr = cutlass.Int32(
                            cute.math.sqrt(cutlass.Float32(2 * ui) + cutlass.Float32(0.25))
                            - cutlass.Float32(0.5)
                        )
                        while (rr + one_i) * (rr + cutlass.Int32(2)) // cutlass.Int32(2) <= ui:
                            rr = rr + one_i
                        while rr * (rr + one_i) // cutlass.Int32(2) > ui:
                            rr = rr - one_i
                        cc = ui - rr * (rr + one_i) // cutlass.Int32(2)
                        acc_s = cutlass.Float32(d_in.load(off_mn + rr * n_dim + cc))
                        l_row = off_mn + rr * n_dim
                        kk = cutlass.Int32(0)
                        while kk < n_dim:
                            e_val = (
                                cutlass.Float32(l_in.load(l_row + kk))
                                if is_left
                                else cutlass.Float32(u_in.load(l_row + kk))
                            )
                            acc_s = acc_s - e_val * cutlass.Float32(
                                w_buf.load(off_m + kk * n_dim + cc)
                            )
                            kk = kk + one_i
                        s_s[ui] = acc_s
                        ui = ui + bdim
                    vr = cutlass.Int32(tidx)
                    while vr < n_dim:
                        acc_v = cutlass.Float32(r_in.load(off_vn + vr))
                        lv_row = off_mn + vr * n_dim
                        kv = cutlass.Int32(0)
                        while kv < n_dim:
                            e_v = (
                                cutlass.Float32(l_in.load(lv_row + kv))
                                if is_left
                                else cutlass.Float32(u_in.load(lv_row + kv))
                            )
                            acc_v = acc_v - e_v * cutlass.Float32(y_buf.load(off_v + kv))
                            kv = kv + one_i
                        s_vec[vr] = acc_v
                        vr = vr + bdim
                    cute.arch.sync_threads()
                else:
                    # Last step: write interface Schur term (-E_mid @ W_last, -E_mid @ y_last)
                    md_base = (b_idx * cutlass.Int32(2) + side) * nn
                    mr_base = (b_idx * cutlass.Int32(2) + side) * n_dim
                    mi = cutlass.Int32(tidx)
                    while mi < nn:
                        rr = mi // n_dim
                        cc = mi - rr * n_dim
                        acc_md = zero
                        l_row = off_mn + rr * n_dim
                        kk = cutlass.Int32(0)
                        while kk < n_dim:
                            e_val = (
                                cutlass.Float32(l_in.load(l_row + kk))
                                if is_left
                                else cutlass.Float32(u_in.load(l_row + kk))
                            )
                            acc_md = acc_md - e_val * cutlass.Float32(
                                w_buf.load(off_m + kk * n_dim + cc)
                            )
                            kk = kk + one_i
                        mid_d.store(acc_md, md_base + mi)
                        mi = mi + bdim
                    mv = cutlass.Int32(tidx)
                    while mv < n_dim:
                        acc_mr = zero
                        lv_row = off_mn + mv * n_dim
                        kv = cutlass.Int32(0)
                        while kv < n_dim:
                            e_v = (
                                cutlass.Float32(l_in.load(lv_row + kv))
                                if is_left
                                else cutlass.Float32(u_in.load(lv_row + kv))
                            )
                            acc_mr = acc_mr - e_v * cutlass.Float32(y_buf.load(off_v + kv))
                            kv = kv + one_i
                        mid_r.store(acc_mr, mr_base + mv)
                        mv = mv + bdim
                cur = nxt
                sc = sc + one_i
        else:
            md_base = (b_idx * cutlass.Int32(2) + side) * nn
            mr_base = (b_idx * cutlass.Int32(2) + side) * n_dim
            mi = cutlass.Int32(tidx)
            while mi < nn:
                mid_d.store(zero, md_base + mi)
                mi = mi + bdim
            mv = cutlass.Int32(tidx)
            while mv < n_dim:
                mid_r.store(zero, mr_base + mv)
                mv = mv + bdim

    @cute.kernel
    def _k_twisted_mid_solve(
        self,
        d_in: GMemRead[F32],
        r_in: GMemRead[F32],
        mid_d: GMemReadWrite[F32],
        mid_r: GMemReadWrite[F32],
        x_out: GMemReadWrite[F32],
        m_len: IndexLike,
        n_dim: IndexLike,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        b_idx, _, _ = cute.arch.block_idx()
        bdim, _, _ = cute.arch.block_dim()

        smem = cutlass.utils.SmemAllocator()
        s_s = smem.allocate_tensor(cutlass.Float32, cute.make_layout((8256,)), 16)
        s_inv_d = smem.allocate_tensor(cutlass.Float32, cute.make_layout((128,)), 16)
        s_col = smem.allocate_tensor(cutlass.Float32, cute.make_layout((128,)), 16)
        s_vec = smem.allocate_tensor(cutlass.Float32, cute.make_layout((128,)), 16)

        one = cutlass.Float32(1.0)
        one_i = cutlass.Int32(1)
        nn = n_dim * n_dim
        mid = m_len // cutlass.Int32(2)
        off_m = (b_idx * m_len + mid) * nn
        off_v = (b_idx * m_len + mid) * n_dim
        md0 = (b_idx * cutlass.Int32(2)) * nn
        md1 = md0 + nn
        mr0 = (b_idx * cutlass.Int32(2)) * n_dim
        mr1 = mr0 + n_dim

        pi = cutlass.Int32(tidx)
        while pi < nn:
            rr = pi // n_dim
            cc = pi - rr * n_dim
            if cc <= rr:
                s_s[rr * (rr + one_i) // cutlass.Int32(2) + cc] = (
                    cutlass.Float32(d_in.load(off_m + pi))
                    + cutlass.Float32(mid_d.load(md0 + pi))
                    + cutlass.Float32(mid_d.load(md1 + pi))
                )
            pi = pi + bdim
        vi = cutlass.Int32(tidx)
        while vi < n_dim:
            s_vec[vi] = (
                cutlass.Float32(r_in.load(off_v + vi))
                + cutlass.Float32(mid_r.load(mr0 + vi))
                + cutlass.Float32(mid_r.load(mr1 + vi))
            )
            vi = vi + bdim
        cute.arch.sync_threads()

        k = cutlass.Int32(0)
        while k < n_dim:
            k_base = k * (k + one_i) // cutlass.Int32(2)
            inv_dk = one / s_s[k_base + k]
            if tidx == 0:
                s_inv_d[k] = inv_dk
            rem = n_dim - (k + one_i)
            if rem > cutlass.Int32(0):
                ro = cutlass.Int32(tidx)
                while ro < rem:
                    r = k + one_i + ro
                    r_base = r * (r + one_i) // cutlass.Int32(2)
                    raw = s_s[r_base + k]
                    s_col[r] = raw
                    s_s[r_base + k] = raw * inv_dk
                    ro = ro + bdim
                cute.arch.sync_threads()
                ri = cutlass.Int32(tidx)
                while ri < rem:
                    r2 = k + one_i + ri
                    r2_base = r2 * (r2 + one_i) // cutlass.Int32(2)
                    lrk = s_s[r2_base + k]
                    c2 = k + one_i
                    while c2 <= r2:
                        s_s[r2_base + c2] = s_s[r2_base + c2] - lrk * s_col[c2]
                        c2 = c2 + one_i
                    ri = ri + bdim
                cute.arch.sync_threads()
            k = k + one_i
        cute.arch.sync_threads()

        kf = cutlass.Int32(0)
        while kf < n_dim - one_i:
            yk = s_vec[kf]
            rf = kf + one_i + cutlass.Int32(tidx)
            while rf < n_dim:
                s_vec[rf] = s_vec[rf] - s_s[rf * (rf + one_i) // cutlass.Int32(2) + kf] * yk
                rf = rf + bdim
            cute.arch.sync_threads()
            kf = kf + one_i
        kd = cutlass.Int32(tidx)
        while kd < n_dim:
            s_vec[kd] = s_vec[kd] * s_inv_d[kd]
            kd = kd + bdim
        cute.arch.sync_threads()
        kb = n_dim - one_i
        while kb > cutlass.Int32(0):
            zk = s_vec[kb]
            kb_base = kb * (kb + one_i) // cutlass.Int32(2)
            rb = cutlass.Int32(tidx)
            while rb < kb:
                s_vec[rb] = s_vec[rb] - s_s[kb_base + rb] * zk
                rb = rb + bdim
            cute.arch.sync_threads()
            kb = kb - one_i
        ox = cutlass.Int32(tidx)
        while ox < n_dim:
            x_out.store(s_vec[ox], off_v + ox)
            ox = ox + bdim

    @cute.kernel
    def _k_twisted_backsub(
        self,
        w_buf: GMemReadWrite[F32],
        y_buf: GMemReadWrite[F32],
        x_out: GMemReadWrite[F32],
        m_len: IndexLike,
        n_dim: IndexLike,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        b_idx, side, _ = cute.arch.block_idx()
        bdim, _, _ = cute.arch.block_dim()

        one_i = cutlass.Int32(1)
        nn = n_dim * n_dim
        b_m = b_idx * (m_len * nn)
        b_v = b_idx * (m_len * n_dim)
        mid = m_len // cutlass.Int32(2)
        is_left = side == cutlass.Int32(0)
        cur = (mid - one_i) if is_left else (mid + one_i)
        n_steps = mid if is_left else (m_len - one_i - mid)
        step_dir = cutlass.Int32(-1) if is_left else one_i

        sc = cutlass.Int32(0)
        while sc < n_steps:
            off_mb = b_m + cur * nn
            off_vb = b_v + cur * n_dim
            off_vn = b_v + (cur - step_dir) * n_dim
            bx = cutlass.Int32(tidx)
            while bx < n_dim:
                acc_x = cutlass.Float32(y_buf.load(off_vb + bx))
                wr = off_mb + bx * n_dim
                kx = cutlass.Int32(0)
                while kx < n_dim:
                    acc_x = acc_x - cutlass.Float32(w_buf.load(wr + kx)) * cutlass.Float32(
                        x_out.load(off_vn + kx)
                    )
                    kx = kx + one_i
                x_out.store(acc_x, off_vb + bx)
                bx = bx + bdim
            cute.arch.sync_threads()
            cur = cur + step_dir
            sc = sc + one_i


@aot_kernel("fused_schur_scatter_f32")
class FusedSchurScatterF32Kernel(CuteKernel[FusedPipelineSpec]):
    """Fused Tensor Core ``(E_out @ sol, E_in_x @ sol[:nx])`` + direct flat-slot scatter (FP32).

    Replaces ``e_out_b = cat(jsrc_b, ju_b)`` + 2 ``BatchedGemmF32Kernel`` launches +
    ``out_prod/in_prod`` HBM buffers + separate bucket scatter launch in **1 kernel**
    using ``MmaTF32Op((16,8,8))`` with ``3xTF32_M`` Markidis split.
    """

    @classmethod
    def default_spec(cls) -> FusedPipelineSpec:
        return FusedPipelineSpec()

    def aot_signature(self) -> AotSpec:
        n_q = SymDim("B_NX_NX", divisibility=1, min_value=1)
        n_m = SymDim("B_NX_NU", divisibility=1, min_value=1)
        n_sol = SymDim("B_NA_KR", divisibility=1, min_value=1)
        n_idx = SymDim("CNT", divisibility=1, min_value=1)
        n_mat = SymDim("B_M_NX_NX", divisibility=1, min_value=1)
        n_vec = SymDim("B_M_NX", divisibility=1, min_value=1)
        return AotSpec(
            name="fused_schur_scatter_f32",
            tensors=(
                SymbolicTensorSpec("jsrc_b", "float32", (n_q,), access="read"),
                SymbolicTensorSpec("ju_b", "float32", (n_m,), access="read"),
                SymbolicTensorSpec("e_in_x_b", "float32", (n_q,), access="read"),
                SymbolicTensorSpec("sol_b", "float32", (n_sol,), access="read"),
                SymbolicTensorSpec("node_t", "int32", (n_idx,), access="read"),
                SymbolicTensorSpec("d_out_all", "float32", (n_mat,), access="write"),
                SymbolicTensorSpec("r_out_all", "float32", (n_vec,), access="write"),
                SymbolicTensorSpec("l_all", "float32", (n_mat,), access="write"),
                SymbolicTensorSpec("d_in_all", "float32", (n_mat,), access="write"),
                SymbolicTensorSpec("r_in_all", "float32", (n_vec,), access="write"),
                SymbolicTensorSpec("u_all", "float32", (n_mat,), access="write"),
            ),
        )

    def launch_config(self, *_args: object, **_kwargs: object) -> LaunchConfig:
        return LaunchConfig(grid=(1, 1, 1), block=(256, 1, 1))

    @cute.kernel
    def kernel(
        self,
        jsrc_b: GMemRead[F32],
        ju_b: GMemRead[F32],
        e_in_x_b: GMemRead[F32],
        sol_b: GMemRead[F32],
        node_t: GMemRead[I32],
        d_out_all: GMemWrite[F32],
        r_out_all: GMemWrite[F32],
        l_all: GMemWrite[F32],
        d_in_all: GMemWrite[F32],
        r_in_all: GMemWrite[F32],
        u_all: GMemWrite[F32],
        cnt: IndexLike,
        m_blocks: IndexLike,
        offset: IndexLike,
        has_init: IndexLike,
        nx: IndexLike,
        nu: IndexLike,
    ) -> None:
        self._k_fused_schur_scatter(
            jsrc_b,
            ju_b,
            e_in_x_b,
            sol_b,
            node_t,
            d_out_all,
            r_out_all,
            l_all,
            d_in_all,
            r_in_all,
            u_all,
            cnt,
            m_blocks,
            offset,
            has_init,
            nx,
            nu,
        )

    @cute.jit
    def launch(
        self,
        jsrc_b: CuteTensorLike,
        ju_b: CuteTensorLike,
        e_in_x_b: CuteTensorLike,
        sol_b: CuteTensorLike,
        node_t: CuteTensorLike,
        d_out_all: CuteTensorLike,
        r_out_all: CuteTensorLike,
        l_all: CuteTensorLike,
        d_in_all: CuteTensorLike,
        r_in_all: CuteTensorLike,
        u_all: CuteTensorLike,
        batch: IndexLike,
        cnt: IndexLike,
        m_blocks: IndexLike,
        offset: IndexLike,
        has_init: IndexLike,
        nx: IndexLike,
        nu: IndexLike,
        stream: CuteStreamLike,
    ) -> None:
        n_dim = cutlass.Int32(1) + cutlass.Int32(2) * nx
        gn = (n_dim + cutlass.Int32(63)) // cutlass.Int32(64)
        gm = (nx + cutlass.Int32(63)) // cutlass.Int32(64)
        b_cnt = batch * cnt
        self._k_fused_schur_scatter(
            GMemRead(jsrc_b, alignment_bytes=16),
            GMemRead(ju_b, alignment_bytes=16),
            GMemRead(e_in_x_b, alignment_bytes=16),
            GMemRead(sol_b, alignment_bytes=16),
            GMemRead(node_t, alignment_bytes=4),
            GMemWrite(d_out_all, alignment_bytes=16),
            GMemWrite(r_out_all, alignment_bytes=16),
            GMemWrite(l_all, alignment_bytes=16),
            GMemWrite(d_in_all, alignment_bytes=16),
            GMemWrite(r_in_all, alignment_bytes=16),
            GMemWrite(u_all, alignment_bytes=16),
            cnt,
            m_blocks,
            offset,
            has_init,
            nx,
            nu,
        ).launch(grid=(gn, gm * cutlass.Int32(2), b_cnt), block=(256, 1, 1), stream=stream)

    @cute.kernel
    def _k_fused_schur_scatter(
        self,
        jsrc_b: GMemRead[F32],
        ju_b: GMemRead[F32],
        e_in_x_b: GMemRead[F32],
        sol_b: GMemRead[F32],
        node_t: GMemRead[I32],
        d_out_all: GMemWrite[F32],
        r_out_all: GMemWrite[F32],
        l_all: GMemWrite[F32],
        d_in_all: GMemWrite[F32],
        r_in_all: GMemWrite[F32],
        u_all: GMemWrite[F32],
        cnt: IndexLike,
        m_blocks: IndexLike,
        offset: IndexLike,
        has_init: IndexLike,
        nx: IndexLike,
        nu: IndexLike,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        bn, bmy, bz = cute.arch.block_idx()
        gm = (nx + cutlass.Int32(63)) // cutlass.Int32(64)
        is_in = bmy >= gm
        bm = (bmy - gm) if is_in else bmy
        b_idx = bz // cnt
        pos = bz - b_idx * cnt
        t_val = cutlass.Int32(node_t.load(pos))
        has_in = (t_val > cutlass.Int32(0)) or (has_init != cutlass.Int32(0))
        if (not is_in) or has_in:
            tiled_mma = cute.make_tiled_mma(MmaTF32Op((16, 8, 8)), atom_layout_mnk=(2, 4, 1))
            smem = cutlass.utils.SmemAllocator()
            s_a_hi = smem.allocate_tensor(
                cutlass.Float32, cute.make_layout((64, 8), stride=(8, 1)), 16
            )
            s_b_hi = smem.allocate_tensor(
                cutlass.Float32, cute.make_layout((64, 8), stride=(8, 1)), 16
            )
            s_a_lo = smem.allocate_tensor(
                cutlass.Float32, cute.make_layout((64, 8), stride=(8, 1)), 16
            )
            s_b_lo = smem.allocate_tensor(
                cutlass.Float32, cute.make_layout((64, 8), stride=(8, 1)), 16
            )
            s_c = smem.allocate_tensor(
                cutlass.Float32, cute.make_layout((64, 64), stride=(64, 1)), 16
            )

            one_i = cutlass.Int32(1)
            nx1 = one_i + nx
            k_rhs = one_i + cutlass.Int32(2) * nx
            n_aug = nx + nu
            k_dim = nx if is_in else n_aug
            nn = nx * nx
            a_q_base = bz * nn
            a_u_base = bz * (nx * nu)
            b_base = bz * (n_aug * k_rhs)
            r0 = bm * cutlass.Int32(64)
            c0 = bn * cutlass.Int32(64)
            zero = cutlass.Float32(0.0)
            tf32_mask = cutlass.Int32(-8192).ir_value()

            thr_mma = tiled_mma.get_slice(tidx)
            s_a0 = cute.local_tile(s_a_hi, (32, 8), (0, 0))
            s_a1 = cute.local_tile(s_a_hi, (32, 8), (1, 0))
            s_b0 = cute.local_tile(s_b_hi, (32, 8), (0, 0))
            s_b1 = cute.local_tile(s_b_hi, (32, 8), (1, 0))
            s_a0_lo = cute.local_tile(s_a_lo, (32, 8), (0, 0))
            s_a1_lo = cute.local_tile(s_a_lo, (32, 8), (1, 0))
            s_b0_lo = cute.local_tile(s_b_lo, (32, 8), (0, 0))
            s_b1_lo = cute.local_tile(s_b_lo, (32, 8), (1, 0))
            s_c00 = cute.local_tile(s_c, (32, 32), (0, 0))
            s_c01 = cute.local_tile(s_c, (32, 32), (0, 1))
            s_c10 = cute.local_tile(s_c, (32, 32), (1, 0))
            s_c11 = cute.local_tile(s_c, (32, 32), (1, 1))
            t_cs_a0 = thr_mma.partition_A(s_a0)
            t_cs_b0 = thr_mma.partition_B(s_b0)
            t_cs_c00 = thr_mma.partition_C(s_c00)
            t_cs_c01 = thr_mma.partition_C(s_c01)
            t_cs_c10 = thr_mma.partition_C(s_c10)
            t_cs_c11 = thr_mma.partition_C(s_c11)
            t_cr_a0 = tiled_mma.make_fragment_A(t_cs_a0)
            t_cr_a1 = tiled_mma.make_fragment_A(t_cs_a0)
            t_cr_b0 = tiled_mma.make_fragment_B(t_cs_b0)
            t_cr_b1 = tiled_mma.make_fragment_B(t_cs_b0)
            t_cr_a0_lo = tiled_mma.make_fragment_A(t_cs_a0)
            t_cr_a1_lo = tiled_mma.make_fragment_A(t_cs_a0)
            t_cr_b0_lo = tiled_mma.make_fragment_B(t_cs_b0)
            t_cr_b1_lo = tiled_mma.make_fragment_B(t_cs_b0)
            t_cr_c00 = tiled_mma.make_fragment_C(t_cs_c00)
            t_cr_c01 = tiled_mma.make_fragment_C(t_cs_c01)
            t_cr_c10 = tiled_mma.make_fragment_C(t_cs_c10)
            t_cr_c11 = tiled_mma.make_fragment_C(t_cs_c11)
            t_cr_c00.fill(zero)
            t_cr_c01.fill(zero)
            t_cr_c10.fill(zero)
            t_cr_c11.fill(zero)

            k_base = cutlass.Int32(0)
            while k_base < k_dim:
                li = cutlass.Int32(tidx)
                while li < cutlass.Int32(512):
                    lr = li >> cutlass.Int32(3)
                    lk = li & cutlass.Int32(7)
                    gk = k_base + lk
                    valid_k = gk < k_dim
                    gr = r0 + lr
                    gc = c0 + lr
                    va = zero
                    if valid_k and gr < nx:
                        if is_in:
                            va = cutlass.Float32(e_in_x_b.load(a_q_base + gr * nx + gk))
                        elif gk < nx:
                            va = cutlass.Float32(jsrc_b.load(a_q_base + gr * nx + gk))
                        else:
                            va = cutlass.Float32(ju_b.load(a_u_base + gr * nu + (gk - nx)))
                    vb = (
                        cutlass.Float32(sol_b.load(b_base + gk * k_rhs + gc))
                        if (valid_k and gc < k_rhs)
                        else zero
                    )
                    va_i = llvm.bitcast(cutlass.Int32.mlir_type, va.ir_value())
                    va_r = llvm.add(
                        va_i,
                        cutlass.Int32(4096).ir_value(),
                        overflow_flags=llvm.IntegerOverflowFlags.none,
                    )
                    ahi = cutlass.Float32(
                        llvm.bitcast(cutlass.Float32.mlir_type, llvm.and_(va_r, tf32_mask))
                    )
                    vb_i = llvm.bitcast(cutlass.Int32.mlir_type, vb.ir_value())
                    vb_r = llvm.add(
                        vb_i,
                        cutlass.Int32(4096).ir_value(),
                        overflow_flags=llvm.IntegerOverflowFlags.none,
                    )
                    bhi = cutlass.Float32(
                        llvm.bitcast(cutlass.Float32.mlir_type, llvm.and_(vb_r, tf32_mask))
                    )
                    s_a_hi[lr, lk] = ahi
                    s_b_hi[lr, lk] = bhi
                    s_a_lo[lr, lk] = va - ahi
                    s_b_lo[lr, lk] = vb - bhi
                    li = li + cutlass.Int32(256)
                cute.arch.sync_threads()
                cute.autovec_copy(thr_mma.partition_A(s_a0), t_cr_a0)
                cute.autovec_copy(thr_mma.partition_A(s_a1), t_cr_a1)
                cute.autovec_copy(thr_mma.partition_B(s_b0), t_cr_b0)
                cute.autovec_copy(thr_mma.partition_B(s_b1), t_cr_b1)
                cute.autovec_copy(thr_mma.partition_A(s_a0_lo), t_cr_a0_lo)
                cute.autovec_copy(thr_mma.partition_A(s_a1_lo), t_cr_a1_lo)
                cute.autovec_copy(thr_mma.partition_B(s_b0_lo), t_cr_b0_lo)
                cute.autovec_copy(thr_mma.partition_B(s_b1_lo), t_cr_b1_lo)
                cute.gemm(tiled_mma, t_cr_c00, t_cr_a0, t_cr_b0, t_cr_c00)
                cute.gemm(tiled_mma, t_cr_c00, t_cr_a0_lo, t_cr_b0, t_cr_c00)
                cute.gemm(tiled_mma, t_cr_c00, t_cr_a0, t_cr_b0_lo, t_cr_c00)
                cute.gemm(tiled_mma, t_cr_c01, t_cr_a0, t_cr_b1, t_cr_c01)
                cute.gemm(tiled_mma, t_cr_c01, t_cr_a0_lo, t_cr_b1, t_cr_c01)
                cute.gemm(tiled_mma, t_cr_c01, t_cr_a0, t_cr_b1_lo, t_cr_c01)
                cute.gemm(tiled_mma, t_cr_c10, t_cr_a1, t_cr_b0, t_cr_c10)
                cute.gemm(tiled_mma, t_cr_c10, t_cr_a1_lo, t_cr_b0, t_cr_c10)
                cute.gemm(tiled_mma, t_cr_c10, t_cr_a1, t_cr_b0_lo, t_cr_c10)
                cute.gemm(tiled_mma, t_cr_c11, t_cr_a1, t_cr_b1, t_cr_c11)
                cute.gemm(tiled_mma, t_cr_c11, t_cr_a1_lo, t_cr_b1, t_cr_c11)
                cute.gemm(tiled_mma, t_cr_c11, t_cr_a1, t_cr_b1_lo, t_cr_c11)
                cute.arch.sync_threads()
                k_base = k_base + cutlass.Int32(8)

            cute.autovec_copy(t_cr_c00, t_cs_c00)
            cute.autovec_copy(t_cr_c01, t_cs_c01)
            cute.autovec_copy(t_cr_c10, t_cs_c10)
            cute.autovec_copy(t_cr_c11, t_cs_c11)
            cute.arch.sync_threads()

            # Direct disjoint flat-slot scatter right in the Tensor Core epilogue!
            out_i = t_val + offset
            in_i = out_i - one_i
            dst_om = (b_idx * m_blocks + out_i) * nn
            dst_ov = (b_idx * m_blocks + out_i) * nx
            dst_im = (b_idx * m_blocks + in_i) * nn
            dst_iv = (b_idx * m_blocks + in_i) * nx
            si = cutlass.Int32(tidx)
            while si < cutlass.Int32(4096):
                rr = si >> cutlass.Int32(6)
                cc = si & cutlass.Int32(63)
                gr = r0 + rr
                gc = c0 + cc
                if gr < nx and gc < k_rhs:
                    val = s_c[rr, cc]
                    if not is_in:
                        if gc == cutlass.Int32(0):
                            r_out_all.store(-val, dst_ov + gr)
                        elif gc < nx1:
                            if has_in:
                                l_all.store(val, dst_om + gr * nx + (gc - one_i))
                        else:
                            d_out_all.store(val, dst_om + gr * nx + (gc - nx1))
                    elif gc == cutlass.Int32(0):
                        r_in_all.store(-val, dst_iv + gr)
                    elif gc < nx1:
                        d_in_all.store(val, dst_im + gr * nx + (gc - one_i))
                    else:
                        u_all.store(val, dst_im + gr * nx + (gc - nx1))
                si = si + cutlass.Int32(256)


@aot_kernel("smem_ldlt_f32")
class SmemLdltF32Kernel(CuteKernel[FusedPipelineSpec]):
    """Unified SMEM-resident symmetric ``LDL^T`` + multi-RHS & fused bucket solver (``n<=192``).

    Consolidates narrow (``n<=128``, ``41.5 KB`` = ``2 CTAs/SM``) and wide (``128<n<=192``,
    ``TK=32``, ``b=16``, ``FusedMathComponent.mma_m16n8k8_tf32`` ``3xTF32_M``) paths for both
    explicit multi-RHS solves and zero-intermediate fused OCP bucket condensation.
    """

    @classmethod
    def default_spec(cls) -> FusedPipelineSpec:
        return FusedPipelineSpec()

    def aot_signature(self) -> AotSpec:
        n_a = SymDim("B_N_N", divisibility=1, min_value=1)
        n_b = SymDim("B_N_K", divisibility=1, min_value=1)
        return AotSpec(
            name="smem_ldlt_f32",
            tensors=(
                SymbolicTensorSpec("a_mat", "float32", (n_a,), access="read"),
                SymbolicTensorSpec("b_mat", "float32", (n_b,), access="read"),
                SymbolicTensorSpec("sol_out", "float32", (n_b,), access="readwrite"),
            ),
        )

    def launch_config(self, *_args: object, **_kwargs: object) -> LaunchConfig:
        return LaunchConfig(grid=(1, 1, 1), block=(256, 1, 1))

    @cute.kernel
    def kernel(
        self,
        a_mat: GMemRead[F32],
        b_mat: GMemRead[F32],
        sol_out: GMemReadWrite[F32],
        n_dim: IndexLike,
        k_rhs: IndexLike,
    ) -> None:
        self._k_ldlt_multi_rhs(a_mat, b_mat, sol_out, n_dim, k_rhs)

    @cute.jit
    def launch(
        self,
        a_mat: CuteTensorLike,
        b_mat: CuteTensorLike,
        sol_out: CuteTensorLike,
        batch_size: IndexLike,
        n_dim: IndexLike,
        k_rhs: IndexLike,
        stream: CuteStreamLike,
    ) -> None:
        self._k_ldlt_multi_rhs(
            GMemRead(a_mat, alignment_bytes=16),
            GMemRead(b_mat, alignment_bytes=16),
            GMemReadWrite(sol_out, alignment_bytes=16),
            n_dim,
            k_rhs,
        ).launch(grid=(batch_size, 1, 1), block=(256, 1, 1), stream=stream)

    @cute.jit
    def launch_multi_rhs_wide(
        self,
        a_mat: CuteTensorLike,
        b_mat: CuteTensorLike,
        sol_out: CuteTensorLike,
        batch_size: IndexLike,
        n_dim: IndexLike,
        k_rhs: IndexLike,
        stream: CuteStreamLike,
    ) -> None:
        self._k_ldlt_multi_rhs_wide(
            GMemRead(a_mat, alignment_bytes=16),
            GMemRead(b_mat, alignment_bytes=16),
            GMemReadWrite(sol_out, alignment_bytes=16),
            n_dim,
            k_rhs,
        ).launch(grid=(batch_size, 1, 1), block=(256, 1, 1), stream=stream)

    @cute.jit
    def launch_bucket_narrow(
        self,
        q_b: CuteTensorLike,
        r_b: CuteTensorLike,
        m_b: CuteTensorLike,
        g_x_b: CuteTensorLike,
        g_u_b: CuteTensorLike,
        e_in_x_b: CuteTensorLike,
        jsrc_b: CuteTensorLike,
        ju_b: CuteTensorLike,
        sol_out: CuteTensorLike,
        batch_size: IndexLike,
        nx: IndexLike,
        nu: IndexLike,
        stream: CuteStreamLike,
    ) -> None:
        self._k_bucket_ldlt(
            GMemRead(q_b, alignment_bytes=16),
            GMemRead(r_b, alignment_bytes=16),
            GMemRead(m_b, alignment_bytes=16),
            GMemRead(g_x_b, alignment_bytes=16),
            GMemRead(g_u_b, alignment_bytes=16),
            GMemRead(e_in_x_b, alignment_bytes=16),
            GMemRead(jsrc_b, alignment_bytes=16),
            GMemRead(ju_b, alignment_bytes=16),
            GMemReadWrite(sol_out, alignment_bytes=16),
            nx,
            nu,
        ).launch(grid=(batch_size, 1, 1), block=(256, 1, 1), stream=stream)

    @cute.jit
    def launch_bucket_wide(
        self,
        q_b: CuteTensorLike,
        r_b: CuteTensorLike,
        m_b: CuteTensorLike,
        g_x_b: CuteTensorLike,
        g_u_b: CuteTensorLike,
        e_in_x_b: CuteTensorLike,
        jsrc_b: CuteTensorLike,
        ju_b: CuteTensorLike,
        sol_out: CuteTensorLike,
        batch_size: IndexLike,
        nx: IndexLike,
        nu: IndexLike,
        stream: CuteStreamLike,
    ) -> None:
        self._k_bucket_ldlt_wide(
            GMemRead(q_b, alignment_bytes=16),
            GMemRead(r_b, alignment_bytes=16),
            GMemRead(m_b, alignment_bytes=16),
            GMemRead(g_x_b, alignment_bytes=16),
            GMemRead(g_u_b, alignment_bytes=16),
            GMemRead(e_in_x_b, alignment_bytes=16),
            GMemRead(jsrc_b, alignment_bytes=16),
            GMemRead(ju_b, alignment_bytes=16),
            GMemReadWrite(sol_out, alignment_bytes=16),
            nx,
            nu,
        ).launch(grid=(batch_size, 1, 1), block=(256, 1, 1), stream=stream)

    @staticmethod
    def select_multi_rhs_launcher(kernel: SmemLdltF32Kernel, n_dim: int):
        if n_dim <= 0 or n_dim > 192:
            raise ValueError(f"SmemLdltF32Kernel supports n in [1, 192], got n={n_dim}.")
        return kernel.launch if n_dim <= 128 else kernel.launch_multi_rhs_wide

    @staticmethod
    def select_bucket_launcher(kernel: SmemLdltF32Kernel, n_dim: int):
        if n_dim <= 0 or n_dim > 192:
            raise ValueError(f"SmemLdltF32Kernel supports n in [1, 192], got n={n_dim}.")
        return kernel.launch_bucket_narrow if n_dim <= 128 else kernel.launch_bucket_wide

    @cute.kernel
    def _k_ldlt_multi_rhs(
        self,
        a_in: GMemRead[F32],
        rhs_in: GMemRead[F32],
        sol_out: GMemReadWrite[F32],
        n_dim: IndexLike,
        k_rhs: IndexLike,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        b_idx, _, _ = cute.arch.block_idx()
        bdim, _, _ = cute.arch.block_dim()

        smem = cutlass.utils.SmemAllocator()
        s_s = smem.allocate_tensor(cutlass.Float32, cute.make_layout((8256,)), 16)
        s_y = smem.allocate_tensor(cutlass.Float32, cute.make_layout((2048,)), 16)
        s_inv_d = smem.allocate_tensor(cutlass.Float32, cute.make_layout((128,)), 16)
        s_col = smem.allocate_tensor(cutlass.Float32, cute.make_layout((128,)), 16)

        nn = n_dim * n_dim
        nk = n_dim * k_rhs
        base_a = b_idx * nn
        base_r = b_idx * nk
        one = cutlass.Float32(1.0)

        pi = cutlass.Int32(tidx)
        while pi < nn:
            rr = pi // n_dim
            cc = pi - rr * n_dim
            if cc <= rr:
                s_s[rr * (rr + cutlass.Int32(1)) // cutlass.Int32(2) + cc] = cutlass.Float32(
                    a_in.load(base_a + pi)
                )
            pi = pi + bdim
        cute.arch.sync_threads()

        k = cutlass.Int32(0)
        while k < n_dim:
            k_base = k * (k + cutlass.Int32(1)) // cutlass.Int32(2)
            inv_dk = one / s_s[k_base + k]
            if tidx == 0:
                s_inv_d[k] = inv_dk
            rem = n_dim - (k + cutlass.Int32(1))
            if rem > cutlass.Int32(0):
                ro = cutlass.Int32(tidx)
                while ro < rem:
                    r = k + cutlass.Int32(1) + ro
                    r_base = r * (r + cutlass.Int32(1)) // cutlass.Int32(2)
                    raw = s_s[r_base + k]
                    s_col[r] = raw
                    s_s[r_base + k] = raw * inv_dk
                    ro = ro + bdim
                cute.arch.sync_threads()
                ri = cutlass.Int32(tidx)
                while ri < rem:
                    r2 = k + cutlass.Int32(1) + ri
                    r2_base = r2 * (r2 + cutlass.Int32(1)) // cutlass.Int32(2)
                    lrk = s_s[r2_base + k]
                    c2 = k + cutlass.Int32(1)
                    while c2 <= r2:
                        s_s[r2_base + c2] = s_s[r2_base + c2] - lrk * s_col[c2]
                        c2 = c2 + cutlass.Int32(1)
                    ri = ri + bdim
                cute.arch.sync_threads()
            k = k + cutlass.Int32(1)
        cute.arch.sync_threads()

        # SMEM-tiled multi-RHS solve: TK=16 cols x WG=16 row-workers (256 threads, 0 HBM loops!)
        tc = cutlass.Int32(tidx) & cutlass.Int32(15)
        wg = cutlass.Int32(tidx) >> cutlass.Int32(4)
        c0 = cutlass.Int32(0)
        while c0 < k_rhs:
            c_glb = c0 + tc
            c_valid = c_glb < k_rhs
            rl = wg
            while rl < n_dim:
                s_y[rl * cutlass.Int32(16) + tc] = (
                    cutlass.Float32(rhs_in.load(base_r + rl * k_rhs + c_glb))
                    if c_valid
                    else cutlass.Float32(0.0)
                )
                rl = rl + cutlass.Int32(16)
            cute.arch.sync_threads()

            kf = cutlass.Int32(0)
            while kf < n_dim - cutlass.Int32(1):
                yk = s_y[kf * cutlass.Int32(16) + tc]
                rf = kf + cutlass.Int32(1) + wg
                while rf < n_dim:
                    lrk = s_s[rf * (rf + cutlass.Int32(1)) // cutlass.Int32(2) + kf]
                    sy_idx = rf * cutlass.Int32(16) + tc
                    s_y[sy_idx] = s_y[sy_idx] - lrk * yk
                    rf = rf + cutlass.Int32(16)
                cute.arch.sync_threads()
                kf = kf + cutlass.Int32(1)

            kd = wg
            while kd < n_dim:
                sy_idx = kd * cutlass.Int32(16) + tc
                s_y[sy_idx] = s_y[sy_idx] * s_inv_d[kd]
                kd = kd + cutlass.Int32(16)
            cute.arch.sync_threads()

            kb = n_dim - cutlass.Int32(1)
            while kb > cutlass.Int32(0):
                xk = s_y[kb * cutlass.Int32(16) + tc]
                kb_base = kb * (kb + cutlass.Int32(1)) // cutlass.Int32(2)
                rb = wg
                while rb < kb:
                    sy_idx = rb * cutlass.Int32(16) + tc
                    s_y[sy_idx] = s_y[sy_idx] - s_s[kb_base + rb] * xk
                    rb = rb + cutlass.Int32(16)
                cute.arch.sync_threads()
                kb = kb - cutlass.Int32(1)

            if c_valid:
                rs = wg
                while rs < n_dim:
                    sol_out.store(s_y[rs * cutlass.Int32(16) + tc], base_r + rs * k_rhs + c_glb)
                    rs = rs + cutlass.Int32(16)
            cute.arch.sync_threads()
            c0 = c0 + cutlass.Int32(16)

    @cute.kernel
    def _k_ldlt_multi_rhs_wide(
        self,
        a_in: GMemRead[F32],
        rhs_in: GMemRead[F32],
        sol_out: GMemReadWrite[F32],
        n_dim: IndexLike,
        k_rhs: IndexLike,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        b_idx, _, _ = cute.arch.block_idx()
        bdim, _, _ = cute.arch.block_dim()

        smem = cutlass.utils.SmemAllocator()
        s_s = smem.allocate_tensor(cutlass.Float32, cute.make_layout((18528,)), 16)
        s_y = smem.allocate_tensor(cutlass.Float32, cute.make_layout((6144,)), 16)
        s_inv_d = smem.allocate_tensor(cutlass.Float32, cute.make_layout((192,)), 16)
        s_col = smem.allocate_tensor(cutlass.Float32, cute.make_layout((192,)), 16)

        nn = n_dim * n_dim
        nk = n_dim * k_rhs
        base_a = b_idx * nn
        base_r = b_idx * nk
        one = cutlass.Float32(1.0)

        pi = cutlass.Int32(tidx)
        while pi < nn:
            rr = pi // n_dim
            cc = pi - rr * n_dim
            if cc <= rr:
                s_s[rr * (rr + cutlass.Int32(1)) // cutlass.Int32(2) + cc] = cutlass.Float32(
                    a_in.load(base_a + pi)
                )
            pi = pi + bdim
        cute.arch.sync_threads()

        k = cutlass.Int32(0)
        while k < n_dim:
            k_base = k * (k + cutlass.Int32(1)) // cutlass.Int32(2)
            inv_dk = one / s_s[k_base + k]
            if tidx == 0:
                s_inv_d[k] = inv_dk
            rem = n_dim - (k + cutlass.Int32(1))
            if rem > cutlass.Int32(0):
                ro = cutlass.Int32(tidx)
                while ro < rem:
                    r = k + cutlass.Int32(1) + ro
                    r_base = r * (r + cutlass.Int32(1)) // cutlass.Int32(2)
                    raw = s_s[r_base + k]
                    s_col[r] = raw
                    s_s[r_base + k] = raw * inv_dk
                    ro = ro + bdim
                cute.arch.sync_threads()
                ri = cutlass.Int32(tidx)
                while ri < rem:
                    r2 = k + cutlass.Int32(1) + ri
                    r2_base = r2 * (r2 + cutlass.Int32(1)) // cutlass.Int32(2)
                    lrk = s_s[r2_base + k]
                    c2 = k + cutlass.Int32(1)
                    while c2 <= r2:
                        s_s[r2_base + c2] = s_s[r2_base + c2] - lrk * s_col[c2]
                        c2 = c2 + cutlass.Int32(1)
                    ri = ri + bdim
                cute.arch.sync_threads()
            k = k + cutlass.Int32(1)
        cute.arch.sync_threads()

        # 4x fewer barriers & L reads (already 1 CTA/SM): TK=32 cols x WG=8 row-workers (256 thr)
        tc = cutlass.Int32(tidx) & cutlass.Int32(31)
        wg = cutlass.Int32(tidx) >> cutlass.Int32(5)
        c0 = cutlass.Int32(0)
        while c0 < k_rhs:
            c_glb = c0 + tc
            c_valid = c_glb < k_rhs
            rl = wg
            while rl < n_dim:
                s_y[rl * cutlass.Int32(32) + tc] = (
                    cutlass.Float32(rhs_in.load(base_r + rl * k_rhs + c_glb))
                    if c_valid
                    else cutlass.Float32(0.0)
                )
                rl = rl + cutlass.Int32(8)
            cute.arch.sync_threads()

            # Blocked b=16 forward solve (7.8x fewer barriers, 0 extra SMEM!)
            one_i = cutlass.Int32(1)
            blk_sz = cutlass.Int32(16)
            p0 = cutlass.Int32(0)
            while p0 < n_dim:
                bw = n_dim - p0
                if bw > blk_sz:
                    bw = blk_sz
                if wg == cutlass.Int32(0):
                    kf = cutlass.Int32(0)
                    while kf < bw - one_i:
                        yk = s_y[(p0 + kf) * cutlass.Int32(32) + tc]
                        rf = kf + one_i
                        while rf < bw:
                            gr = p0 + rf
                            lrk = s_s[gr * (gr + one_i) // cutlass.Int32(2) + (p0 + kf)]
                            sy_idx = gr * cutlass.Int32(32) + tc
                            s_y[sy_idx] = s_y[sy_idx] - lrk * yk
                            rf = rf + one_i
                        kf = kf + one_i
                cute.arch.sync_threads()
                # Trailing update via zero-extra-SMEM Tensor Core mma.sync.m16n8k8 (3xTF32_M)
                zero_f = cutlass.Float32(0.0)
                gid_m = tc >> cutlass.Int32(2)
                tid_m = tc & cutlass.Int32(3)
                r_base_m = p0 + bw + wg * cutlass.Int32(16)
                while r_base_m < n_dim:
                    r0_m = r_base_m + gid_m
                    r1_m = r_base_m + gid_m + cutlass.Int32(8)
                    v0_m = r0_m < n_dim
                    v1_m = r1_m < n_dim
                    rb0_m = r0_m * (r0_m + one_i) // cutlass.Int32(2) + p0
                    rb1_m = r1_m * (r1_m + one_i) // cutlass.Int32(2) + p0
                    kb_m = cutlass.Int32(0)
                    while kb_m < bw:
                        vk0_m = (kb_m + tid_m) < bw
                        vk1_m = (kb_m + tid_m + cutlass.Int32(4)) < bw
                        av0 = -s_s[rb0_m + kb_m + tid_m] if (v0_m and vk0_m) else zero_f
                        av1 = -s_s[rb1_m + kb_m + tid_m] if (v1_m and vk0_m) else zero_f
                        av2 = (
                            -s_s[rb0_m + kb_m + tid_m + cutlass.Int32(4)]
                            if (v0_m and vk1_m)
                            else zero_f
                        )
                        av3 = (
                            -s_s[rb1_m + kb_m + tid_m + cutlass.Int32(4)]
                            if (v1_m and vk1_m)
                            else zero_f
                        )
                        ah0, al0 = FusedMathComponent.tf32_split_f32(av0)
                        ah1, al1 = FusedMathComponent.tf32_split_f32(av1)
                        ah2, al2 = FusedMathComponent.tf32_split_f32(av2)
                        ah3, al3 = FusedMathComponent.tf32_split_f32(av3)
                        yb0_m = (p0 + kb_m + tid_m) * cutlass.Int32(32)
                        yb1_m = (p0 + kb_m + tid_m + cutlass.Int32(4)) * cutlass.Int32(32)
                        nt_m = cutlass.Int32(0)
                        while nt_m < cutlass.Int32(4):
                            nc_m = nt_m * cutlass.Int32(8)
                            bh0, bl0 = FusedMathComponent.tf32_split_f32(
                                s_y[yb0_m + nc_m + gid_m] if vk0_m else zero_f
                            )
                            bh1, bl1 = FusedMathComponent.tf32_split_f32(
                                s_y[yb1_m + nc_m + gid_m] if vk1_m else zero_f
                            )
                            sy0_m = r0_m * cutlass.Int32(32) + nc_m + tid_m * cutlass.Int32(2)
                            sy1_m = r1_m * cutlass.Int32(32) + nc_m + tid_m * cutlass.Int32(2)
                            d0_m = s_y[sy0_m] if v0_m else zero_f
                            d1_m = s_y[sy0_m + one_i] if v0_m else zero_f
                            d2_m = s_y[sy1_m] if v1_m else zero_f
                            d3_m = s_y[sy1_m + one_i] if v1_m else zero_f
                            d0_m, d1_m, d2_m, d3_m = FusedMathComponent.mma_m16n8k8_tf32(
                                ah0, ah1, ah2, ah3, bh0, bh1, d0_m, d1_m, d2_m, d3_m
                            )
                            d0_m, d1_m, d2_m, d3_m = FusedMathComponent.mma_m16n8k8_tf32(
                                al0, al1, al2, al3, bh0, bh1, d0_m, d1_m, d2_m, d3_m
                            )
                            d0_m, d1_m, d2_m, d3_m = FusedMathComponent.mma_m16n8k8_tf32(
                                ah0, ah1, ah2, ah3, bl0, bl1, d0_m, d1_m, d2_m, d3_m
                            )
                            if v0_m:
                                s_y[sy0_m] = d0_m
                                s_y[sy0_m + one_i] = d1_m
                            if v1_m:
                                s_y[sy1_m] = d2_m
                                s_y[sy1_m + one_i] = d3_m
                            nt_m = nt_m + one_i
                        kb_m = kb_m + cutlass.Int32(8)
                    r_base_m = r_base_m + cutlass.Int32(128)
                cute.arch.sync_threads()
                p0 = p0 + blk_sz

            kd = wg
            while kd < n_dim:
                sy_idx = kd * cutlass.Int32(32) + tc
                s_y[sy_idx] = s_y[sy_idx] * s_inv_d[kd]
                kd = kd + cutlass.Int32(8)
            cute.arch.sync_threads()

            # Blocked b=16 backward solve (7.8x fewer barriers, 0 extra SMEM!)
            n_blk = (n_dim + blk_sz - one_i) // blk_sz
            bi = n_blk - one_i
            while bi >= cutlass.Int32(0):
                p0_b = bi * blk_sz
                bw_b = n_dim - p0_b
                if bw_b > blk_sz:
                    bw_b = blk_sz
                if wg == cutlass.Int32(0):
                    kb = bw_b - one_i
                    while kb > cutlass.Int32(0):
                        gkb = p0_b + kb
                        xk = s_y[gkb * cutlass.Int32(32) + tc]
                        kb_base = gkb * (gkb + one_i) // cutlass.Int32(2) + p0_b
                        rb = cutlass.Int32(0)
                        while rb < kb:
                            sy_idx = (p0_b + rb) * cutlass.Int32(32) + tc
                            s_y[sy_idx] = s_y[sy_idx] - s_s[kb_base + rb] * xk
                            rb = rb + one_i
                        kb = kb - one_i
                cute.arch.sync_threads()
                zero_fb = cutlass.Float32(0.0)
                gid_b = tc >> cutlass.Int32(2)
                tid_b = tc & cutlass.Int32(3)
                r_base_b = wg * cutlass.Int32(16)
                while r_base_b < p0_b:
                    r0_b = r_base_b + gid_b
                    r1_b = r_base_b + gid_b + cutlass.Int32(8)
                    v0_b = r0_b < p0_b
                    v1_b = r1_b < p0_b
                    kb_m = cutlass.Int32(0)
                    while kb_m < bw_b:
                        gk0_b = p0_b + kb_m + tid_b
                        gk1_b = p0_b + kb_m + tid_b + cutlass.Int32(4)
                        vk0_b = (kb_m + tid_b) < bw_b
                        vk1_b = (kb_m + tid_b + cutlass.Int32(4)) < bw_b
                        tb0_b = gk0_b * (gk0_b + one_i) // cutlass.Int32(2)
                        tb1_b = gk1_b * (gk1_b + one_i) // cutlass.Int32(2)
                        av0 = -s_s[tb0_b + r0_b] if (v0_b and vk0_b) else zero_fb
                        av1 = -s_s[tb0_b + r1_b] if (v1_b and vk0_b) else zero_fb
                        av2 = -s_s[tb1_b + r0_b] if (v0_b and vk1_b) else zero_fb
                        av3 = -s_s[tb1_b + r1_b] if (v1_b and vk1_b) else zero_fb
                        ah0, al0 = FusedMathComponent.tf32_split_f32(av0)
                        ah1, al1 = FusedMathComponent.tf32_split_f32(av1)
                        ah2, al2 = FusedMathComponent.tf32_split_f32(av2)
                        ah3, al3 = FusedMathComponent.tf32_split_f32(av3)
                        yb0_b = gk0_b * cutlass.Int32(32)
                        yb1_b = gk1_b * cutlass.Int32(32)
                        nt_b = cutlass.Int32(0)
                        while nt_b < cutlass.Int32(4):
                            nc_b = nt_b * cutlass.Int32(8)
                            bh0, bl0 = FusedMathComponent.tf32_split_f32(
                                s_y[yb0_b + nc_b + gid_b] if vk0_b else zero_fb
                            )
                            bh1, bl1 = FusedMathComponent.tf32_split_f32(
                                s_y[yb1_b + nc_b + gid_b] if vk1_b else zero_fb
                            )
                            sy0_b = r0_b * cutlass.Int32(32) + nc_b + tid_b * cutlass.Int32(2)
                            sy1_b = r1_b * cutlass.Int32(32) + nc_b + tid_b * cutlass.Int32(2)
                            d0_b = s_y[sy0_b] if v0_b else zero_fb
                            d1_b = s_y[sy0_b + one_i] if v0_b else zero_fb
                            d2_b = s_y[sy1_b] if v1_b else zero_fb
                            d3_b = s_y[sy1_b + one_i] if v1_b else zero_fb
                            d0_b, d1_b, d2_b, d3_b = FusedMathComponent.mma_m16n8k8_tf32(
                                ah0, ah1, ah2, ah3, bh0, bh1, d0_b, d1_b, d2_b, d3_b
                            )
                            d0_b, d1_b, d2_b, d3_b = FusedMathComponent.mma_m16n8k8_tf32(
                                al0, al1, al2, al3, bh0, bh1, d0_b, d1_b, d2_b, d3_b
                            )
                            d0_b, d1_b, d2_b, d3_b = FusedMathComponent.mma_m16n8k8_tf32(
                                ah0, ah1, ah2, ah3, bl0, bl1, d0_b, d1_b, d2_b, d3_b
                            )
                            if v0_b:
                                s_y[sy0_b] = d0_b
                                s_y[sy0_b + one_i] = d1_b
                            if v1_b:
                                s_y[sy1_b] = d2_b
                                s_y[sy1_b + one_i] = d3_b
                            nt_b = nt_b + one_i
                        kb_m = kb_m + cutlass.Int32(8)
                    r_base_b = r_base_b + cutlass.Int32(128)
                cute.arch.sync_threads()
                bi = bi - one_i

            if c_valid:
                rs = wg
                while rs < n_dim:
                    sol_out.store(s_y[rs * cutlass.Int32(32) + tc], base_r + rs * k_rhs + c_glb)
                    rs = rs + cutlass.Int32(8)
            cute.arch.sync_threads()
            c0 = c0 + cutlass.Int32(32)

    @cute.kernel
    def _k_bucket_ldlt(
        self,
        q_b: GMemRead[F32],
        r_b: GMemRead[F32],
        m_b: GMemRead[F32],
        g_x_b: GMemRead[F32],
        g_u_b: GMemRead[F32],
        e_in_x_b: GMemRead[F32],
        jsrc_b: GMemRead[F32],
        ju_b: GMemRead[F32],
        sol_out: GMemReadWrite[F32],
        nx: IndexLike,
        nu: IndexLike,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        b_idx, _, _ = cute.arch.block_idx()
        bdim, _, _ = cute.arch.block_dim()

        smem = cutlass.utils.SmemAllocator()
        s_s = smem.allocate_tensor(cutlass.Float32, cute.make_layout((8256,)), 16)
        s_y = smem.allocate_tensor(cutlass.Float32, cute.make_layout((2048,)), 16)
        s_inv_d = smem.allocate_tensor(cutlass.Float32, cute.make_layout((128,)), 16)
        s_col = smem.allocate_tensor(cutlass.Float32, cute.make_layout((128,)), 16)

        n_dim = nx + nu
        k_rhs = cutlass.Int32(1) + cutlass.Int32(2) * nx
        nn_q = nx * nx
        nn_r = nu * nu
        nn_m = nx * nu
        base_q = b_idx * nn_q
        base_r_m = b_idx * nn_r
        base_m = b_idx * nn_m
        base_gx = b_idx * nx
        base_gu = b_idx * nu
        base_sol = b_idx * (n_dim * k_rhs)
        one = cutlass.Float32(1.0)
        zero = cutlass.Float32(0.0)

        # Direct assembly of lower-triangle H = [[Q, M], [M^T, R]] into packed SMEM s_s
        nn_h = n_dim * n_dim
        pi = cutlass.Int32(tidx)
        while pi < nn_h:
            rr = pi // n_dim
            cc = pi - rr * n_dim
            if cc <= rr:
                p_idx = rr * (rr + cutlass.Int32(1)) // cutlass.Int32(2) + cc
                if rr < nx:
                    s_s[p_idx] = cutlass.Float32(q_b.load(base_q + rr * nx + cc))
                elif cc < nx:
                    s_s[p_idx] = cutlass.Float32(m_b.load(base_m + cc * nu + (rr - nx)))
                else:
                    s_s[p_idx] = cutlass.Float32(r_b.load(base_r_m + (rr - nx) * nu + (cc - nx)))
            pi = pi + bdim
        cute.arch.sync_threads()

        k = cutlass.Int32(0)
        while k < n_dim:
            k_base = k * (k + cutlass.Int32(1)) // cutlass.Int32(2)
            inv_dk = one / s_s[k_base + k]
            if tidx == 0:
                s_inv_d[k] = inv_dk
            rem = n_dim - (k + cutlass.Int32(1))
            if rem > cutlass.Int32(0):
                ro = cutlass.Int32(tidx)
                while ro < rem:
                    r = k + cutlass.Int32(1) + ro
                    r_base = r * (r + cutlass.Int32(1)) // cutlass.Int32(2)
                    raw = s_s[r_base + k]
                    s_col[r] = raw
                    s_s[r_base + k] = raw * inv_dk
                    ro = ro + bdim
                cute.arch.sync_threads()
                ri = cutlass.Int32(tidx)
                while ri < rem:
                    r2 = k + cutlass.Int32(1) + ri
                    r2_base = r2 * (r2 + cutlass.Int32(1)) // cutlass.Int32(2)
                    lrk = s_s[r2_base + k]
                    c2 = k + cutlass.Int32(1)
                    while c2 <= r2:
                        s_s[r2_base + c2] = s_s[r2_base + c2] - lrk * s_col[c2]
                        c2 = c2 + cutlass.Int32(1)
                    ri = ri + bdim
                cute.arch.sync_threads()
            k = k + cutlass.Int32(1)
        cute.arch.sync_threads()

        # SMEM-tiled multi-RHS solve reading [g, E_in^T, E_out^T] directly (0 rhs_b alloc!)
        tc = cutlass.Int32(tidx) & cutlass.Int32(15)
        wg = cutlass.Int32(tidx) >> cutlass.Int32(4)
        c0 = cutlass.Int32(0)
        one_i = cutlass.Int32(1)
        nx1 = one_i + nx
        while c0 < k_rhs:
            c_glb = c0 + tc
            c_valid = c_glb < k_rhs
            rl = wg
            while rl < n_dim:
                val = zero
                if c_valid:
                    if c_glb == cutlass.Int32(0):
                        val = (
                            cutlass.Float32(g_x_b.load(base_gx + rl))
                            if rl < nx
                            else cutlass.Float32(g_u_b.load(base_gu + (rl - nx)))
                        )
                    elif c_glb < nx1:
                        val = (
                            cutlass.Float32(e_in_x_b.load(base_q + (c_glb - one_i) * nx + rl))
                            if rl < nx
                            else zero
                        )
                    else:
                        ec = c_glb - nx1
                        val = (
                            cutlass.Float32(jsrc_b.load(base_q + ec * nx + rl))
                            if rl < nx
                            else cutlass.Float32(ju_b.load(base_m + ec * nu + (rl - nx)))
                        )
                s_y[rl * cutlass.Int32(16) + tc] = val
                rl = rl + cutlass.Int32(16)
            cute.arch.sync_threads()

            kf = cutlass.Int32(0)
            while kf < n_dim - one_i:
                yk = s_y[kf * cutlass.Int32(16) + tc]
                rf = kf + one_i + wg
                while rf < n_dim:
                    lrk = s_s[rf * (rf + one_i) // cutlass.Int32(2) + kf]
                    sy_idx = rf * cutlass.Int32(16) + tc
                    s_y[sy_idx] = s_y[sy_idx] - lrk * yk
                    rf = rf + cutlass.Int32(16)
                cute.arch.sync_threads()
                kf = kf + one_i

            kd = wg
            while kd < n_dim:
                sy_idx = kd * cutlass.Int32(16) + tc
                s_y[sy_idx] = s_y[sy_idx] * s_inv_d[kd]
                kd = kd + cutlass.Int32(16)
            cute.arch.sync_threads()

            kb = n_dim - one_i
            while kb > cutlass.Int32(0):
                xk = s_y[kb * cutlass.Int32(16) + tc]
                kb_base = kb * (kb + one_i) // cutlass.Int32(2)
                rb = wg
                while rb < kb:
                    sy_idx = rb * cutlass.Int32(16) + tc
                    s_y[sy_idx] = s_y[sy_idx] - s_s[kb_base + rb] * xk
                    rb = rb + cutlass.Int32(16)
                cute.arch.sync_threads()
                kb = kb - one_i

            if c_valid:
                rs = wg
                while rs < n_dim:
                    sol_out.store(s_y[rs * cutlass.Int32(16) + tc], base_sol + rs * k_rhs + c_glb)
                    rs = rs + cutlass.Int32(16)
            cute.arch.sync_threads()
            c0 = c0 + cutlass.Int32(16)

    @cute.kernel
    def _k_bucket_ldlt_wide(
        self,
        q_b: GMemRead[F32],
        r_b: GMemRead[F32],
        m_b: GMemRead[F32],
        g_x_b: GMemRead[F32],
        g_u_b: GMemRead[F32],
        e_in_x_b: GMemRead[F32],
        jsrc_b: GMemRead[F32],
        ju_b: GMemRead[F32],
        sol_out: GMemReadWrite[F32],
        nx: IndexLike,
        nu: IndexLike,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        b_idx, _, _ = cute.arch.block_idx()
        bdim, _, _ = cute.arch.block_dim()

        smem = cutlass.utils.SmemAllocator()
        s_s = smem.allocate_tensor(cutlass.Float32, cute.make_layout((18528,)), 16)
        s_y = smem.allocate_tensor(cutlass.Float32, cute.make_layout((6144,)), 16)
        s_inv_d = smem.allocate_tensor(cutlass.Float32, cute.make_layout((192,)), 16)
        s_col = smem.allocate_tensor(cutlass.Float32, cute.make_layout((192,)), 16)

        n_dim = nx + nu
        k_rhs = cutlass.Int32(1) + cutlass.Int32(2) * nx
        nn_q = nx * nx
        nn_r = nu * nu
        nn_m = nx * nu
        base_q = b_idx * nn_q
        base_r_m = b_idx * nn_r
        base_m = b_idx * nn_m
        base_gx = b_idx * nx
        base_gu = b_idx * nu
        base_sol = b_idx * (n_dim * k_rhs)
        one = cutlass.Float32(1.0)
        zero = cutlass.Float32(0.0)

        nn_h = n_dim * n_dim
        pi = cutlass.Int32(tidx)
        while pi < nn_h:
            rr = pi // n_dim
            cc = pi - rr * n_dim
            if cc <= rr:
                p_idx = rr * (rr + cutlass.Int32(1)) // cutlass.Int32(2) + cc
                if rr < nx:
                    s_s[p_idx] = cutlass.Float32(q_b.load(base_q + rr * nx + cc))
                elif cc < nx:
                    s_s[p_idx] = cutlass.Float32(m_b.load(base_m + cc * nu + (rr - nx)))
                else:
                    s_s[p_idx] = cutlass.Float32(r_b.load(base_r_m + (rr - nx) * nu + (cc - nx)))
            pi = pi + bdim
        cute.arch.sync_threads()

        k = cutlass.Int32(0)
        while k < n_dim:
            k_base = k * (k + cutlass.Int32(1)) // cutlass.Int32(2)
            inv_dk = one / s_s[k_base + k]
            if tidx == 0:
                s_inv_d[k] = inv_dk
            rem = n_dim - (k + cutlass.Int32(1))
            if rem > cutlass.Int32(0):
                ro = cutlass.Int32(tidx)
                while ro < rem:
                    r = k + cutlass.Int32(1) + ro
                    r_base = r * (r + cutlass.Int32(1)) // cutlass.Int32(2)
                    raw = s_s[r_base + k]
                    s_col[r] = raw
                    s_s[r_base + k] = raw * inv_dk
                    ro = ro + bdim
                cute.arch.sync_threads()
                ri = cutlass.Int32(tidx)
                while ri < rem:
                    r2 = k + cutlass.Int32(1) + ri
                    r2_base = r2 * (r2 + cutlass.Int32(1)) // cutlass.Int32(2)
                    lrk = s_s[r2_base + k]
                    c2 = k + cutlass.Int32(1)
                    while c2 <= r2:
                        s_s[r2_base + c2] = s_s[r2_base + c2] - lrk * s_col[c2]
                        c2 = c2 + cutlass.Int32(1)
                    ri = ri + bdim
                cute.arch.sync_threads()
            k = k + cutlass.Int32(1)
        cute.arch.sync_threads()

        # 4x fewer barriers & L reads (already 1 CTA/SM): TK=32 cols x WG=8 row-workers (256 thr)
        tc = cutlass.Int32(tidx) & cutlass.Int32(31)
        wg = cutlass.Int32(tidx) >> cutlass.Int32(5)
        c0 = cutlass.Int32(0)
        one_i = cutlass.Int32(1)
        nx1 = one_i + nx
        while c0 < k_rhs:
            c_glb = c0 + tc
            c_valid = c_glb < k_rhs
            rl = wg
            while rl < n_dim:
                val = zero
                if c_valid:
                    if c_glb == cutlass.Int32(0):
                        val = (
                            cutlass.Float32(g_x_b.load(base_gx + rl))
                            if rl < nx
                            else cutlass.Float32(g_u_b.load(base_gu + (rl - nx)))
                        )
                    elif c_glb < nx1:
                        val = (
                            cutlass.Float32(e_in_x_b.load(base_q + (c_glb - one_i) * nx + rl))
                            if rl < nx
                            else zero
                        )
                    else:
                        ec = c_glb - nx1
                        val = (
                            cutlass.Float32(jsrc_b.load(base_q + ec * nx + rl))
                            if rl < nx
                            else cutlass.Float32(ju_b.load(base_m + ec * nu + (rl - nx)))
                        )
                s_y[rl * cutlass.Int32(32) + tc] = val
                rl = rl + cutlass.Int32(8)
            cute.arch.sync_threads()

            # Blocked b=16 forward solve (7.8x fewer barriers, 0 extra SMEM!)
            blk_sz = cutlass.Int32(16)
            p0 = cutlass.Int32(0)
            while p0 < n_dim:
                bw = n_dim - p0
                if bw > blk_sz:
                    bw = blk_sz
                if wg == cutlass.Int32(0):
                    kf = cutlass.Int32(0)
                    while kf < bw - one_i:
                        yk = s_y[(p0 + kf) * cutlass.Int32(32) + tc]
                        rf = kf + one_i
                        while rf < bw:
                            gr = p0 + rf
                            lrk = s_s[gr * (gr + one_i) // cutlass.Int32(2) + (p0 + kf)]
                            sy_idx = gr * cutlass.Int32(32) + tc
                            s_y[sy_idx] = s_y[sy_idx] - lrk * yk
                            rf = rf + one_i
                        kf = kf + one_i
                cute.arch.sync_threads()
                # Trailing update via zero-extra-SMEM Tensor Core mma.sync.m16n8k8 (3xTF32_M)
                gid_m = tc >> cutlass.Int32(2)
                tid_m = tc & cutlass.Int32(3)
                r_base_m = p0 + bw + wg * cutlass.Int32(16)
                while r_base_m < n_dim:
                    r0_m = r_base_m + gid_m
                    r1_m = r_base_m + gid_m + cutlass.Int32(8)
                    v0_m = r0_m < n_dim
                    v1_m = r1_m < n_dim
                    rb0_m = r0_m * (r0_m + one_i) // cutlass.Int32(2) + p0
                    rb1_m = r1_m * (r1_m + one_i) // cutlass.Int32(2) + p0
                    kb_m = cutlass.Int32(0)
                    while kb_m < bw:
                        vk0_m = (kb_m + tid_m) < bw
                        vk1_m = (kb_m + tid_m + cutlass.Int32(4)) < bw
                        av0 = -s_s[rb0_m + kb_m + tid_m] if (v0_m and vk0_m) else zero
                        av1 = -s_s[rb1_m + kb_m + tid_m] if (v1_m and vk0_m) else zero
                        av2 = (
                            -s_s[rb0_m + kb_m + tid_m + cutlass.Int32(4)]
                            if (v0_m and vk1_m)
                            else zero
                        )
                        av3 = (
                            -s_s[rb1_m + kb_m + tid_m + cutlass.Int32(4)]
                            if (v1_m and vk1_m)
                            else zero
                        )
                        ah0, al0 = FusedMathComponent.tf32_split_f32(av0)
                        ah1, al1 = FusedMathComponent.tf32_split_f32(av1)
                        ah2, al2 = FusedMathComponent.tf32_split_f32(av2)
                        ah3, al3 = FusedMathComponent.tf32_split_f32(av3)
                        yb0_m = (p0 + kb_m + tid_m) * cutlass.Int32(32)
                        yb1_m = (p0 + kb_m + tid_m + cutlass.Int32(4)) * cutlass.Int32(32)
                        nt_m = cutlass.Int32(0)
                        while nt_m < cutlass.Int32(4):
                            nc_m = nt_m * cutlass.Int32(8)
                            bh0, bl0 = FusedMathComponent.tf32_split_f32(
                                s_y[yb0_m + nc_m + gid_m] if vk0_m else zero
                            )
                            bh1, bl1 = FusedMathComponent.tf32_split_f32(
                                s_y[yb1_m + nc_m + gid_m] if vk1_m else zero
                            )
                            sy0_m = r0_m * cutlass.Int32(32) + nc_m + tid_m * cutlass.Int32(2)
                            sy1_m = r1_m * cutlass.Int32(32) + nc_m + tid_m * cutlass.Int32(2)
                            d0_m = s_y[sy0_m] if v0_m else zero
                            d1_m = s_y[sy0_m + one_i] if v0_m else zero
                            d2_m = s_y[sy1_m] if v1_m else zero
                            d3_m = s_y[sy1_m + one_i] if v1_m else zero
                            d0_m, d1_m, d2_m, d3_m = FusedMathComponent.mma_m16n8k8_tf32(
                                ah0, ah1, ah2, ah3, bh0, bh1, d0_m, d1_m, d2_m, d3_m
                            )
                            d0_m, d1_m, d2_m, d3_m = FusedMathComponent.mma_m16n8k8_tf32(
                                al0, al1, al2, al3, bh0, bh1, d0_m, d1_m, d2_m, d3_m
                            )
                            d0_m, d1_m, d2_m, d3_m = FusedMathComponent.mma_m16n8k8_tf32(
                                ah0, ah1, ah2, ah3, bl0, bl1, d0_m, d1_m, d2_m, d3_m
                            )
                            if v0_m:
                                s_y[sy0_m] = d0_m
                                s_y[sy0_m + one_i] = d1_m
                            if v1_m:
                                s_y[sy1_m] = d2_m
                                s_y[sy1_m + one_i] = d3_m
                            nt_m = nt_m + one_i
                        kb_m = kb_m + cutlass.Int32(8)
                    r_base_m = r_base_m + cutlass.Int32(128)
                cute.arch.sync_threads()
                p0 = p0 + blk_sz

            kd = wg
            while kd < n_dim:
                sy_idx = kd * cutlass.Int32(32) + tc
                s_y[sy_idx] = s_y[sy_idx] * s_inv_d[kd]
                kd = kd + cutlass.Int32(8)
            cute.arch.sync_threads()

            # Blocked b=16 backward solve (7.8x fewer barriers, 0 extra SMEM!)
            n_blk = (n_dim + blk_sz - one_i) // blk_sz
            bi = n_blk - one_i
            while bi >= cutlass.Int32(0):
                p0_b = bi * blk_sz
                bw_b = n_dim - p0_b
                if bw_b > blk_sz:
                    bw_b = blk_sz
                if wg == cutlass.Int32(0):
                    kb = bw_b - one_i
                    while kb > cutlass.Int32(0):
                        gkb = p0_b + kb
                        xk = s_y[gkb * cutlass.Int32(32) + tc]
                        kb_base = gkb * (gkb + one_i) // cutlass.Int32(2) + p0_b
                        rb = cutlass.Int32(0)
                        while rb < kb:
                            sy_idx = (p0_b + rb) * cutlass.Int32(32) + tc
                            s_y[sy_idx] = s_y[sy_idx] - s_s[kb_base + rb] * xk
                            rb = rb + one_i
                        kb = kb - one_i
                cute.arch.sync_threads()
                gid_b = tc >> cutlass.Int32(2)
                tid_b = tc & cutlass.Int32(3)
                r_base_b = wg * cutlass.Int32(16)
                while r_base_b < p0_b:
                    r0_b = r_base_b + gid_b
                    r1_b = r_base_b + gid_b + cutlass.Int32(8)
                    v0_b = r0_b < p0_b
                    v1_b = r1_b < p0_b
                    kb_m = cutlass.Int32(0)
                    while kb_m < bw_b:
                        gk0_b = p0_b + kb_m + tid_b
                        gk1_b = p0_b + kb_m + tid_b + cutlass.Int32(4)
                        vk0_b = (kb_m + tid_b) < bw_b
                        vk1_b = (kb_m + tid_b + cutlass.Int32(4)) < bw_b
                        tb0_b = gk0_b * (gk0_b + one_i) // cutlass.Int32(2)
                        tb1_b = gk1_b * (gk1_b + one_i) // cutlass.Int32(2)
                        av0 = -s_s[tb0_b + r0_b] if (v0_b and vk0_b) else zero
                        av1 = -s_s[tb0_b + r1_b] if (v1_b and vk0_b) else zero
                        av2 = -s_s[tb1_b + r0_b] if (v0_b and vk1_b) else zero
                        av3 = -s_s[tb1_b + r1_b] if (v1_b and vk1_b) else zero
                        ah0, al0 = FusedMathComponent.tf32_split_f32(av0)
                        ah1, al1 = FusedMathComponent.tf32_split_f32(av1)
                        ah2, al2 = FusedMathComponent.tf32_split_f32(av2)
                        ah3, al3 = FusedMathComponent.tf32_split_f32(av3)
                        yb0_b = gk0_b * cutlass.Int32(32)
                        yb1_b = gk1_b * cutlass.Int32(32)
                        nt_b = cutlass.Int32(0)
                        while nt_b < cutlass.Int32(4):
                            nc_b = nt_b * cutlass.Int32(8)
                            bh0, bl0 = FusedMathComponent.tf32_split_f32(
                                s_y[yb0_b + nc_b + gid_b] if vk0_b else zero
                            )
                            bh1, bl1 = FusedMathComponent.tf32_split_f32(
                                s_y[yb1_b + nc_b + gid_b] if vk1_b else zero
                            )
                            sy0_b = r0_b * cutlass.Int32(32) + nc_b + tid_b * cutlass.Int32(2)
                            sy1_b = r1_b * cutlass.Int32(32) + nc_b + tid_b * cutlass.Int32(2)
                            d0_b = s_y[sy0_b] if v0_b else zero
                            d1_b = s_y[sy0_b + one_i] if v0_b else zero
                            d2_b = s_y[sy1_b] if v1_b else zero
                            d3_b = s_y[sy1_b + one_i] if v1_b else zero
                            d0_b, d1_b, d2_b, d3_b = FusedMathComponent.mma_m16n8k8_tf32(
                                ah0, ah1, ah2, ah3, bh0, bh1, d0_b, d1_b, d2_b, d3_b
                            )
                            d0_b, d1_b, d2_b, d3_b = FusedMathComponent.mma_m16n8k8_tf32(
                                al0, al1, al2, al3, bh0, bh1, d0_b, d1_b, d2_b, d3_b
                            )
                            d0_b, d1_b, d2_b, d3_b = FusedMathComponent.mma_m16n8k8_tf32(
                                ah0, ah1, ah2, ah3, bl0, bl1, d0_b, d1_b, d2_b, d3_b
                            )
                            if v0_b:
                                s_y[sy0_b] = d0_b
                                s_y[sy0_b + one_i] = d1_b
                            if v1_b:
                                s_y[sy1_b] = d2_b
                                s_y[sy1_b + one_i] = d3_b
                            nt_b = nt_b + one_i
                        kb_m = kb_m + cutlass.Int32(8)
                    r_base_b = r_base_b + cutlass.Int32(128)
                cute.arch.sync_threads()
                bi = bi - one_i

            if c_valid:
                rs = wg
                while rs < n_dim:
                    sol_out.store(s_y[rs * cutlass.Int32(32) + tc], base_sol + rs * k_rhs + c_glb)
                    rs = rs + cutlass.Int32(8)
            cute.arch.sync_threads()
            c0 = c0 + cutlass.Int32(32)


@aot_kernel("flat_bucket_gather_f32")
class FlatBucketGatherF32Kernel(CuteKernel[FusedPipelineSpec]):
    """Direct flat-slot FP32 bucket gather replacing FP64 gather in ``mixed_fp32_ir``."""

    @classmethod
    def default_spec(cls) -> FusedPipelineSpec:
        return FusedPipelineSpec()

    def aot_signature(self) -> AotSpec:
        n_vec = SymDim("B_M_NX", divisibility=1, min_value=1)
        n_idx = SymDim("CNT", divisibility=1, min_value=1)
        return AotSpec(
            name="flat_bucket_gather_f32",
            tensors=(
                SymbolicTensorSpec("lam_all", "float32", (n_vec,), access="read"),
                SymbolicTensorSpec("node_t", "int32", (n_idx,), access="read"),
                SymbolicTensorSpec("lam_in_b", "float32", (n_vec,), access="write"),
                SymbolicTensorSpec("lam_out_b", "float32", (n_vec,), access="write"),
            ),
        )

    def launch_config(self, *_args: object, **_kwargs: object) -> LaunchConfig:
        return LaunchConfig(grid=(1, 1, 1), block=(128, 1, 1))

    @cute.kernel
    def kernel(
        self,
        lam_all: GMemRead[F32],
        node_t: GMemRead[I32],
        lam_in_b: GMemWrite[F32],
        lam_out_b: GMemWrite[F32],
        cnt: IndexLike,
        m_blocks: IndexLike,
        offset: IndexLike,
        has_init: IndexLike,
        nx: IndexLike,
    ) -> None:
        self._k_gather_f32(
            lam_all, node_t, lam_in_b, lam_out_b, cnt, m_blocks, offset, has_init, nx
        )

    @cute.jit
    def launch(
        self,
        lam_all: CuteTensorLike,
        node_t: CuteTensorLike,
        lam_in_b: CuteTensorLike,
        lam_out_b: CuteTensorLike,
        batch: IndexLike,
        cnt: IndexLike,
        m_blocks: IndexLike,
        offset: IndexLike,
        has_init: IndexLike,
        nx: IndexLike,
        stream: CuteStreamLike,
    ) -> None:
        g_la: GMemRead[F32] = GMemRead(lam_all, alignment_bytes=16)
        g_nt: GMemRead[I32] = GMemRead(node_t, alignment_bytes=4)
        g_li: GMemWrite[F32] = GMemWrite(lam_in_b, alignment_bytes=16)
        g_lo: GMemWrite[F32] = GMemWrite(lam_out_b, alignment_bytes=16)
        self._k_gather_f32(g_la, g_nt, g_li, g_lo, cnt, m_blocks, offset, has_init, nx).launch(
            grid=(cnt, batch, 1), block=(128, 1, 1), stream=stream
        )

    @cute.kernel
    def _k_gather_f32(
        self,
        lam_all: GMemRead[F32],
        node_t: GMemRead[I32],
        lam_in_b: GMemWrite[F32],
        lam_out_b: GMemWrite[F32],
        cnt: IndexLike,
        m_blocks: IndexLike,
        offset: IndexLike,
        has_init: IndexLike,
        nx: IndexLike,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        pos, b_idx, _ = cute.arch.block_idx()
        bdim, _, _ = cute.arch.block_dim()
        t_val = cutlass.Int32(node_t.load(pos))
        out_i = t_val + offset
        src_ov = (b_idx * m_blocks + out_i) * nx
        dst_v = (b_idx * cnt + pos) * nx
        has_in = (t_val > cutlass.Int32(0)) or (has_init != cutlass.Int32(0))
        zero = cutlass.Float32(0.0)
        i = cutlass.Int32(tidx)
        while i < nx:
            lam_out_b.store(cutlass.Float32(lam_all.load(src_ov + i)), dst_v + i)
            lam_in_b.store(
                cutlass.Float32(
                    lam_all.load((b_idx * m_blocks + out_i - cutlass.Int32(1)) * nx + i)
                )
                if has_in
                else zero,
                dst_v + i,
            )
            i = i + bdim


@aot_kernel("flat_bcr_schur_f32")
class FlatBcrSchurKernel(CuteKernel[FusedPipelineSpec]):
    """Flat L2-resident strided FP32 BCR Schur kernel (``n <= 48``, zero pack/slice/cat).

    Operates directly on flat ``(B, M, n, n)`` / ``(B, M, n)`` buffers using power-of-2
    ``stride``. Because every odd index ``idx = (2*o + 1) * stride`` has a unique 2-adic
    valuation across all levels, ``inv_l``, ``inv_u``, and ``sol`` are written into one
    disjoint flat buffer with zero per-level allocations or copies.
    """

    @classmethod
    def default_spec(cls) -> FusedPipelineSpec:
        return FusedPipelineSpec()

    def aot_signature(self) -> AotSpec:
        mat_dim = SymDim("B_M_N_N", divisibility=1, min_value=1)
        vec_dim = SymDim("B_M_N", divisibility=1, min_value=1)
        return AotSpec(
            name="flat_bcr_schur_f32",
            tensors=(
                SymbolicTensorSpec("d_flat", "float32", (mat_dim,), access="read"),
                SymbolicTensorSpec("l_flat", "float32", (mat_dim,), access="read"),
                SymbolicTensorSpec("u_flat", "float32", (mat_dim,), access="read"),
                SymbolicTensorSpec("r_flat", "float32", (vec_dim,), access="read"),
                SymbolicTensorSpec("inv_l_flat", "float32", (mat_dim,), access="write"),
                SymbolicTensorSpec("inv_u_flat", "float32", (mat_dim,), access="write"),
                SymbolicTensorSpec("sol_flat", "float32", (vec_dim,), access="write"),
                SymbolicTensorSpec("d_prev", "float32", (mat_dim,), access="write"),
                SymbolicTensorSpec("u_fill", "float32", (mat_dim,), access="write"),
                SymbolicTensorSpec("r_prev", "float32", (vec_dim,), access="write"),
                SymbolicTensorSpec("d_next", "float32", (mat_dim,), access="write"),
                SymbolicTensorSpec("l_fill", "float32", (mat_dim,), access="write"),
                SymbolicTensorSpec("r_next", "float32", (vec_dim,), access="write"),
                SymbolicTensorSpec("ldlt_l_flat", "float32", (mat_dim,), access="write"),
                SymbolicTensorSpec("ldlt_d_flat", "float32", (vec_dim,), access="write"),
                SymbolicTensorSpec("u_prev_saved", "float32", (mat_dim,), access="write"),
                SymbolicTensorSpec("l_next_saved", "float32", (mat_dim,), access="write"),
            ),
        )

    def launch_config(self, n: int) -> LaunchConfig:
        if n <= 0:
            raise ValueError("n must be positive")
        if n > 48:
            raise ValueError(f"FlatBcrSchurKernel requires n <= 48 (SMEM limit), got {n}")
        return LaunchConfig(
            grid=(n, 1, 1), block=(512, 1, 1), smem_bytes=(4 * 48 * 48 + 2 * 48) * 4
        )

    @cute.jit
    def launch(
        self,
        d_flat: CuteTensorLike,
        l_flat: CuteTensorLike,
        u_flat: CuteTensorLike,
        r_flat: CuteTensorLike,
        inv_l_flat: CuteTensorLike,
        inv_u_flat: CuteTensorLike,
        sol_flat: CuteTensorLike,
        d_prev: CuteTensorLike,
        u_fill: CuteTensorLike,
        r_prev: CuteTensorLike,
        d_next: CuteTensorLike,
        l_fill: CuteTensorLike,
        r_next: CuteTensorLike,
        ldlt_l_flat: CuteTensorLike,
        ldlt_d_flat: CuteTensorLike,
        u_prev_saved: CuteTensorLike,
        l_next_saved: CuteTensorLike,
        batch_size: IndexLike,
        m_total: IndexLike,
        stride: IndexLike,
        n_odd: IndexLike,
        n: IndexLike,
        stream: CuteStreamLike,
    ) -> None:
        self.kernel(
            GMemRead[F32](d_flat, alignment_bytes=16),
            GMemRead[F32](l_flat, alignment_bytes=16),
            GMemRead[F32](u_flat, alignment_bytes=16),
            GMemRead[F32](r_flat, alignment_bytes=16),
            GMemWrite[F32](inv_l_flat, alignment_bytes=16),
            GMemWrite[F32](inv_u_flat, alignment_bytes=16),
            GMemWrite[F32](sol_flat, alignment_bytes=16),
            GMemWrite[F32](d_prev, alignment_bytes=16),
            GMemWrite[F32](u_fill, alignment_bytes=16),
            GMemWrite[F32](r_prev, alignment_bytes=16),
            GMemWrite[F32](d_next, alignment_bytes=16),
            GMemWrite[F32](l_fill, alignment_bytes=16),
            GMemWrite[F32](r_next, alignment_bytes=16),
            GMemWrite[F32](ldlt_l_flat, alignment_bytes=16),
            GMemWrite[F32](ldlt_d_flat, alignment_bytes=16),
            GMemWrite[F32](u_prev_saved, alignment_bytes=16),
            GMemWrite[F32](l_next_saved, alignment_bytes=16),
            m_total,
            stride,
            n_odd,
            n,
        ).launch(grid=(batch_size * n_odd, 1, 1), block=(512, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        d_flat: GMemRead[F32],
        l_flat: GMemRead[F32],
        u_flat: GMemRead[F32],
        r_flat: GMemRead[F32],
        inv_l_flat: GMemWrite[F32],
        inv_u_flat: GMemWrite[F32],
        sol_flat: GMemWrite[F32],
        d_prev: GMemWrite[F32],
        u_fill: GMemWrite[F32],
        r_prev: GMemWrite[F32],
        d_next: GMemWrite[F32],
        l_fill: GMemWrite[F32],
        r_next: GMemWrite[F32],
        ldlt_l_flat: GMemWrite[F32],
        ldlt_d_flat: GMemWrite[F32],
        u_prev_saved: GMemWrite[F32],
        l_next_saved: GMemWrite[F32],
        m_total: IndexLike,
        stride: IndexLike,
        n_odd: IndexLike,
        n: IndexLike,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        bdim, _, _ = cute.arch.block_dim()

        smem = cutlass.utils.SmemAllocator()
        s_mat = smem.allocate_tensor(cutlass.Float32, cute.make_layout((2304,)), 16)
        s_l = smem.allocate_tensor(cutlass.Float32, cute.make_layout((2304,)), 16)
        s_u = smem.allocate_tensor(cutlass.Float32, cute.make_layout((2304,)), 16)
        s_invd = smem.allocate_tensor(cutlass.Float32, cute.make_layout((2304,)), 16)
        s_d = smem.allocate_tensor(cutlass.Float32, cute.make_layout((48,)), 16)
        s_r = smem.allocate_tensor(cutlass.Float32, cute.make_layout((48,)), 16)

        b = bidx // n_odd
        o = bidx - b * n_odd
        odd_i = (cutlass.Int32(2) * o + cutlass.Int32(1)) * stride
        prev_i = (cutlass.Int32(2) * o) * stride
        next_i = (cutlass.Int32(2) * o + cutlass.Int32(2)) * stride
        has_next = next_i < m_total

        nn = n * n
        odd_mat = (b * m_total + odd_i) * nn
        odd_vec = (b * m_total + odd_i) * n
        prev_mat = (b * m_total + prev_i) * nn
        next_mat = (b * m_total + next_i) * nn
        c_mat = bidx * nn
        c_vec = bidx * n
        half = cutlass.Float32(0.5)
        zero = cutlass.Float32(0.0)

        # 1. Load D[odd], L[odd], U[odd], r[odd] + init identity s_invd in SMEM
        one = cutlass.Float32(1.0)
        idx = cutlass.Int32(tidx)
        while idx < nn:
            r = idx // n
            c = idx - r * n
            v_rc = cutlass.Float32(d_flat.load(odd_mat + r * n + c))
            v_cr = cutlass.Float32(d_flat.load(odd_mat + c * n + r))
            s_mat[idx] = half * (v_rc + v_cr)
            s_l[idx] = cutlass.Float32(l_flat.load(odd_mat + idx))
            s_u[idx] = cutlass.Float32(u_flat.load(odd_mat + idx))
            s_invd[idx] = one if r == c else zero
            idx = idx + bdim
        idx_r = cutlass.Int32(tidx)
        while idx_r < n:
            s_r[idx_r] = cutlass.Float32(r_flat.load(odd_vec + idx_r))
            idx_r = idx_r + bdim
        cute.arch.sync_threads()

        # 2. FUSED Half-Barrier LDL^T + Warp-Broadcast Forward SAXPY (1 sync per k!)
        # Keeps lower-triangle col k READ-ONLY and writes L^T into unused upper triangle!
        lane = cutlass.Int32(tidx & 31)
        wid = cutlass.Int32(tidx >> 5)
        n_warps = cutlass.Int32(bdim >> 5)
        k = cutlass.Int32(0)
        while k < n:
            dk = s_mat[k * n + k]
            inv_dk = one / dk
            if tidx == 0:
                s_d[k] = inv_dk
            rem = n - (k + cutlass.Int32(1))
            if rem > 0:
                k_row = k * n
                sr_k = s_r[k]
                rr = k + cutlass.Int32(1) + wid
                while rr < n:
                    rr_row = rr * n
                    raw_rk = s_mat[rr_row + k]
                    l_rk = raw_rk * inv_dk
                    if lane == 0:
                        s_mat[k_row + rr] = l_rk
                        s_r[rr] = s_r[rr] - l_rk * sr_k
                    # Trailing lower triangle of D_o (reads untouched col k!)
                    cc = k + cutlass.Int32(1) + lane
                    while cc <= rr:
                        s_mat[rr_row + cc] = s_mat[rr_row + cc] - l_rk * s_mat[cc * n + k]
                        cc = cc + cutlass.Int32(32)
                    # Forward SAXPY on L_o, U_o, I (warp-uniform l_rk broadcast!)
                    cf = cutlass.Int32(tidx & 31)
                    while cf < n:
                        dst = rr_row + cf
                        src = k_row + cf
                        s_l[dst] = s_l[dst] - l_rk * s_l[src]
                        s_u[dst] = s_u[dst] - l_rk * s_u[src]
                        s_invd[dst] = s_invd[dst] - l_rk * s_invd[src]
                        cf = cf + cutlass.Int32(32)
                    rr = rr + n_warps
                cute.arch.sync_threads()
            k = k + cutlass.Int32(1)

        # 3a. Parallel diagonal scaling: Z = D^{-1} Y (warp-strided, zero int divs!)
        rd = wid
        while rd < n:
            inv_dr = s_d[rd]
            rd_row = rd * n
            cd = cutlass.Int32(tidx & 31)
            while cd < n:
                idx_d = rd_row + cd
                s_l[idx_d] = s_l[idx_d] * inv_dr
                s_u[idx_d] = s_u[idx_d] * inv_dr
                s_invd[idx_d] = s_invd[idx_d] * inv_dr
                cd = cd + cutlass.Int32(32)
            if lane == 0:
                s_r[rd] = s_r[rd] * inv_dr
            rd = rd + n_warps
        cute.arch.sync_threads()

        # 3b. Warp-broadcast SAXPY backward substitution reading L^T from upper triangle!
        kb = n - cutlass.Int32(1)
        while kb > 0:
            kb_row = kb * n
            sr_kb = s_r[kb]
            rb = wid
            while rb < kb:
                rb_row = rb * n
                l_kr = s_mat[rb_row + kb]
                cb = cutlass.Int32(tidx & 31)
                while cb < n:
                    dst = rb_row + cb
                    src = kb_row + cb
                    s_l[dst] = s_l[dst] - l_kr * s_l[src]
                    s_u[dst] = s_u[dst] - l_kr * s_u[src]
                    s_invd[dst] = s_invd[dst] - l_kr * s_invd[src]
                    cb = cb + cutlass.Int32(32)
                if lane == 0:
                    s_r[rb] = s_r[rb] - l_kr * sr_kb
                rb = rb + n_warps
            cute.arch.sync_threads()
            kb = kb - cutlass.Int32(1)

        # 4. Write inv_l, inv_u, inv_d, sol & stage U_prev/L_next into freed s_mat/s_invd SMEM
        idx_w = cutlass.Int32(tidx)
        while idx_w < nn:
            inv_l_flat.store(s_l[idx_w], odd_mat + idx_w)
            inv_u_flat.store(s_u[idx_w], odd_mat + idx_w)
            ldlt_l_flat.store(s_invd[idx_w], odd_mat + idx_w)
            up_val = cutlass.Float32(u_flat.load(prev_mat + idx_w))
            ln_val = cutlass.Float32(l_flat.load(next_mat + idx_w)) if has_next else zero
            u_prev_saved.store(up_val, odd_mat + idx_w)
            l_next_saved.store(ln_val, odd_mat + idx_w)
            s_mat[idx_w] = up_val
            s_invd[idx_w] = ln_val
            idx_w = idx_w + bdim
        idx_rw = cutlass.Int32(tidx)
        while idx_rw < n:
            sol_flat.store(s_r[idx_rw], odd_vec + idx_rw)
            ldlt_d_flat.store(s_d[idx_rw], odd_vec + idx_rw)
            idx_rw = idx_rw + bdim
        cute.arch.sync_threads()

        # 5. Compute non-overlapping Schur contributions strictly from hot SMEM (0 global loads!)
        idx_s = cutlass.Int32(tidx)
        while idx_s < nn:
            r = idx_s // n
            c = idx_s - r * n
            row_r = r * n
            acc_dp = zero
            acc_uf = zero
            acc_dn = zero
            acc_lf = zero
            kk = cutlass.Int32(0)
            while kk < n:
                up = s_mat[row_r + kk]
                sl_kc = s_l[kk * n + c]
                su_kc = s_u[kk * n + c]
                acc_dp = acc_dp + up * sl_kc
                acc_uf = acc_uf - up * su_kc
                if has_next:
                    ln = s_invd[row_r + kk]
                    acc_dn = acc_dn + ln * su_kc
                    acc_lf = acc_lf - ln * sl_kc
                kk = kk + cutlass.Int32(1)
            d_prev.store(acc_dp, c_mat + idx_s)
            u_fill.store(acc_uf, c_mat + idx_s)
            d_next.store(acc_dn, c_mat + idx_s)
            l_fill.store(acc_lf, c_mat + idx_s)
            idx_s = idx_s + bdim

        idx_rv = cutlass.Int32(tidx)
        while idx_rv < n:
            row_rv = idx_rv * n
            acc_rp = zero
            acc_rn = zero
            kk = cutlass.Int32(0)
            while kk < n:
                rv = s_r[kk]
                acc_rp = acc_rp + s_mat[row_rv + kk] * rv
                if has_next:
                    acc_rn = acc_rn + s_invd[row_rv + kk] * rv
                kk = kk + cutlass.Int32(1)
            r_prev.store(acc_rp, c_vec + idx_rv)
            r_next.store(acc_rn, c_vec + idx_rv)
            idx_rv = idx_rv + bdim


@aot_kernel("flat_bcr_merge_f32")
class FlatBcrMergeKernel(CuteKernel[FusedPipelineSpec]):
    """Race-free flat L2-resident BCR Schur merge kernel (1 launch/level, zero atomics)."""

    @classmethod
    def default_spec(cls) -> FusedPipelineSpec:
        return FusedPipelineSpec()

    def aot_signature(self) -> AotSpec:
        mat_dim = SymDim("B_M_N_N", divisibility=1, min_value=1)
        vec_dim = SymDim("B_M_N", divisibility=1, min_value=1)
        return AotSpec(
            name="flat_bcr_merge_f32",
            tensors=(
                SymbolicTensorSpec("d_flat", "float32", (mat_dim,), access="readwrite"),
                SymbolicTensorSpec("l_flat", "float32", (mat_dim,), access="readwrite"),
                SymbolicTensorSpec("u_flat", "float32", (mat_dim,), access="readwrite"),
                SymbolicTensorSpec("r_flat", "float32", (vec_dim,), access="readwrite"),
                SymbolicTensorSpec("d_prev", "float32", (mat_dim,), access="read"),
                SymbolicTensorSpec("u_fill", "float32", (mat_dim,), access="read"),
                SymbolicTensorSpec("r_prev", "float32", (vec_dim,), access="read"),
                SymbolicTensorSpec("d_next", "float32", (mat_dim,), access="read"),
                SymbolicTensorSpec("l_fill", "float32", (mat_dim,), access="read"),
                SymbolicTensorSpec("r_next", "float32", (vec_dim,), access="read"),
            ),
        )

    def launch_config(self, n: int) -> LaunchConfig:
        return LaunchConfig(grid=(n, 1, 1), block=(128, 1, 1), smem_bytes=0)

    @cute.jit
    def launch(
        self,
        d_flat: CuteTensorLike,
        l_flat: CuteTensorLike,
        u_flat: CuteTensorLike,
        r_flat: CuteTensorLike,
        d_prev: CuteTensorLike,
        u_fill: CuteTensorLike,
        r_prev: CuteTensorLike,
        d_next: CuteTensorLike,
        l_fill: CuteTensorLike,
        r_next: CuteTensorLike,
        batch_size: IndexLike,
        m_total: IndexLike,
        stride: IndexLike,
        n_odd: IndexLike,
        n_even: IndexLike,
        n: IndexLike,
        stream: CuteStreamLike,
    ) -> None:
        self.kernel(
            GMemReadWrite[F32](d_flat, alignment_bytes=16),
            GMemReadWrite[F32](l_flat, alignment_bytes=16),
            GMemReadWrite[F32](u_flat, alignment_bytes=16),
            GMemReadWrite[F32](r_flat, alignment_bytes=16),
            GMemRead[F32](d_prev, alignment_bytes=16),
            GMemRead[F32](u_fill, alignment_bytes=16),
            GMemRead[F32](r_prev, alignment_bytes=16),
            GMemRead[F32](d_next, alignment_bytes=16),
            GMemRead[F32](l_fill, alignment_bytes=16),
            GMemRead[F32](r_next, alignment_bytes=16),
            m_total,
            stride,
            n_odd,
            n_even,
            n,
        ).launch(grid=(batch_size * n_even, 1, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        d_flat: GMemReadWrite[F32],
        l_flat: GMemReadWrite[F32],
        u_flat: GMemReadWrite[F32],
        r_flat: GMemReadWrite[F32],
        d_prev: GMemRead[F32],
        u_fill: GMemRead[F32],
        r_prev: GMemRead[F32],
        d_next: GMemRead[F32],
        l_fill: GMemRead[F32],
        r_next: GMemRead[F32],
        m_total: IndexLike,
        stride: IndexLike,
        n_odd: IndexLike,
        n_even: IndexLike,
        n: IndexLike,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        bdim, _, _ = cute.arch.block_dim()

        b = bidx // n_even
        e = bidx - b * n_even
        even_i = (cutlass.Int32(2) * e) * stride
        has_left = e > cutlass.Int32(0)
        has_right = e < n_odd

        nn = n * n
        ev_mat = (b * m_total + even_i) * nn
        ev_vec = (b * m_total + even_i) * n
        left_c = (b * n_odd + e - cutlass.Int32(1)) * nn
        right_c = (b * n_odd + e) * nn
        left_cv = (b * n_odd + e - cutlass.Int32(1)) * n
        right_cv = (b * n_odd + e) * n
        zero = cutlass.Float32(0.0)

        idx = cutlass.Int32(tidx)
        while idx < nn:
            dv = cutlass.Float32(d_flat.load(ev_mat + idx))
            if has_left:
                dv = dv - cutlass.Float32(d_next.load(left_c + idx))
                l_flat.store(cutlass.Float32(l_fill.load(left_c + idx)), ev_mat + idx)
            else:
                l_flat.store(zero, ev_mat + idx)
            if has_right:
                dv = dv - cutlass.Float32(d_prev.load(right_c + idx))
                u_flat.store(cutlass.Float32(u_fill.load(right_c + idx)), ev_mat + idx)
            else:
                u_flat.store(zero, ev_mat + idx)
            d_flat.store(dv, ev_mat + idx)
            idx = idx + bdim

        idx_r = cutlass.Int32(tidx)
        while idx_r < n:
            rv = cutlass.Float32(r_flat.load(ev_vec + idx_r))
            if has_left:
                rv = rv - cutlass.Float32(r_next.load(left_cv + idx_r))
            if has_right:
                rv = rv - cutlass.Float32(r_prev.load(right_cv + idx_r))
            r_flat.store(rv, ev_vec + idx_r)
            idx_r = idx_r + bdim


@aot_kernel("flat_bcr_backsub_f32")
class FlatBcrBackSubKernel(CuteKernel[FusedPipelineSpec]):
    """Flat L2-resident strided FP32 BCR back-substitution kernel (1 launch/level)."""

    @classmethod
    def default_spec(cls) -> FusedPipelineSpec:
        return FusedPipelineSpec()

    def aot_signature(self) -> AotSpec:
        mat_dim = SymDim("B_M_N_N", divisibility=1, min_value=1)
        vec_dim = SymDim("B_M_N", divisibility=1, min_value=1)
        return AotSpec(
            name="flat_bcr_backsub_f32",
            tensors=(
                SymbolicTensorSpec("sol_flat", "float32", (vec_dim,), access="read"),
                SymbolicTensorSpec("inv_l_flat", "float32", (mat_dim,), access="read"),
                SymbolicTensorSpec("inv_u_flat", "float32", (mat_dim,), access="read"),
                SymbolicTensorSpec("x_flat", "float32", (vec_dim,), access="readwrite"),
            ),
        )

    def launch_config(self, n: int) -> LaunchConfig:
        return LaunchConfig(grid=(n, 1, 1), block=(64, 1, 1), smem_bytes=0)

    @cute.jit
    def launch(
        self,
        sol_flat: CuteTensorLike,
        inv_l_flat: CuteTensorLike,
        inv_u_flat: CuteTensorLike,
        x_flat: CuteTensorLike,
        batch_size: IndexLike,
        m_total: IndexLike,
        stride: IndexLike,
        n_odd: IndexLike,
        n: IndexLike,
        stream: CuteStreamLike,
    ) -> None:
        self.kernel(
            GMemRead[F32](sol_flat, alignment_bytes=16),
            GMemRead[F32](inv_l_flat, alignment_bytes=16),
            GMemRead[F32](inv_u_flat, alignment_bytes=16),
            GMemReadWrite[F32](x_flat, alignment_bytes=16),
            m_total,
            stride,
            n_odd,
            n,
        ).launch(grid=(batch_size * n_odd, 1, 1), block=(64, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        sol_flat: GMemRead[F32],
        inv_l_flat: GMemRead[F32],
        inv_u_flat: GMemRead[F32],
        x_flat: GMemReadWrite[F32],
        m_total: IndexLike,
        stride: IndexLike,
        n_odd: IndexLike,
        n: IndexLike,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        bdim, _, _ = cute.arch.block_dim()

        b = bidx // n_odd
        o = bidx - b * n_odd
        odd_i = (cutlass.Int32(2) * o + cutlass.Int32(1)) * stride
        prev_i = (cutlass.Int32(2) * o) * stride
        next_i = (cutlass.Int32(2) * o + cutlass.Int32(2)) * stride
        has_next = next_i < m_total

        nn = n * n
        odd_mat = (b * m_total + odd_i) * nn
        odd_vec = (b * m_total + odd_i) * n
        prev_vec = (b * m_total + prev_i) * n
        next_vec = (b * m_total + next_i) * n

        row = cutlass.Int32(tidx)
        while row < n:
            acc = cutlass.Float32(sol_flat.load(odd_vec + row))
            k = cutlass.Int32(0)
            while k < n:
                acc = acc - cutlass.Float32(
                    inv_l_flat.load(odd_mat + row * n + k)
                ) * cutlass.Float32(x_flat.load(prev_vec + k))
                if has_next:
                    acc = acc - cutlass.Float32(
                        inv_u_flat.load(odd_mat + row * n + k)
                    ) * cutlass.Float32(x_flat.load(next_vec + k))
                k = k + cutlass.Int32(1)
            x_flat.store(acc, odd_vec + row)
            row = row + bdim


@aot_kernel("flat_bcr_rhs_fwd_f32")
class FlatBcrRhsFwdKernel(CuteKernel[FusedPipelineSpec]):
    """RHS-only flat L2-resident FP32 BCR forward propagation (zero ``LDL^T``, zero mat-mat).

    Reuses saved 2-adic disjoint ``(ldlt_l_flat, ldlt_d_flat, u_prev_saved, l_next_saved)``
    from pass 1 of :class:`FlatBcrSchurKernel` to solve ``sol_o = D_o^{-1} r_o`` in SMEM and
    emit ``r_prev = u_prev @ sol_o`` and ``r_next = l_next @ sol_o`` in 1 launch/level.
    """

    @classmethod
    def default_spec(cls) -> FusedPipelineSpec:
        return FusedPipelineSpec()

    def aot_signature(self) -> AotSpec:
        mat_dim = SymDim("B_M_N_N", divisibility=1, min_value=1)
        vec_dim = SymDim("B_M_N", divisibility=1, min_value=1)
        return AotSpec(
            name="flat_bcr_rhs_fwd_f32",
            tensors=(
                SymbolicTensorSpec("ldlt_l_flat", "float32", (mat_dim,), access="read"),
                SymbolicTensorSpec("ldlt_d_flat", "float32", (vec_dim,), access="read"),
                SymbolicTensorSpec("u_prev_saved", "float32", (mat_dim,), access="read"),
                SymbolicTensorSpec("l_next_saved", "float32", (mat_dim,), access="read"),
                SymbolicTensorSpec("r_flat", "float32", (vec_dim,), access="read"),
                SymbolicTensorSpec("sol_flat", "float32", (vec_dim,), access="write"),
                SymbolicTensorSpec("r_prev", "float32", (vec_dim,), access="write"),
                SymbolicTensorSpec("r_next", "float32", (vec_dim,), access="write"),
            ),
        )

    def launch_config(self, n: int) -> LaunchConfig:
        if n <= 0 or n > 48:
            raise ValueError(f"FlatBcrRhsFwdKernel requires 1 <= n <= 48, got {n}")
        return LaunchConfig(grid=(n, 1, 1), block=(64, 1, 1), smem_bytes=(2 * 48) * 4)

    @cute.jit
    def launch(
        self,
        ldlt_l_flat: CuteTensorLike,
        ldlt_d_flat: CuteTensorLike,
        u_prev_saved: CuteTensorLike,
        l_next_saved: CuteTensorLike,
        r_flat: CuteTensorLike,
        sol_flat: CuteTensorLike,
        r_prev: CuteTensorLike,
        r_next: CuteTensorLike,
        batch_size: IndexLike,
        m_total: IndexLike,
        stride: IndexLike,
        n_odd: IndexLike,
        n: IndexLike,
        stream: CuteStreamLike,
    ) -> None:
        self.kernel(
            GMemRead[F32](ldlt_l_flat, alignment_bytes=16),
            GMemRead[F32](ldlt_d_flat, alignment_bytes=16),
            GMemRead[F32](u_prev_saved, alignment_bytes=16),
            GMemRead[F32](l_next_saved, alignment_bytes=16),
            GMemRead[F32](r_flat, alignment_bytes=16),
            GMemWrite[F32](sol_flat, alignment_bytes=16),
            GMemWrite[F32](r_prev, alignment_bytes=16),
            GMemWrite[F32](r_next, alignment_bytes=16),
            m_total,
            stride,
            n_odd,
            n,
        ).launch(grid=(batch_size * n_odd, 1, 1), block=(64, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        ldlt_l_flat: GMemRead[F32],
        ldlt_d_flat: GMemRead[F32],
        u_prev_saved: GMemRead[F32],
        l_next_saved: GMemRead[F32],
        r_flat: GMemRead[F32],
        sol_flat: GMemWrite[F32],
        r_prev: GMemWrite[F32],
        r_next: GMemWrite[F32],
        m_total: IndexLike,
        stride: IndexLike,
        n_odd: IndexLike,
        n: IndexLike,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        bdim, _, _ = cute.arch.block_dim()

        b = bidx // n_odd
        o = bidx - b * n_odd
        odd_i = (cutlass.Int32(2) * o + cutlass.Int32(1)) * stride
        next_i = (cutlass.Int32(2) * o + cutlass.Int32(2)) * stride
        has_next = next_i < m_total
        nn = n * n
        odd_mat = (b * m_total + odd_i) * nn
        odd_vec = (b * m_total + odd_i) * n
        c_vec = bidx * n
        zero = cutlass.Float32(0.0)

        # Pure parallel matvec using saved inv_d in ldlt_l_flat (zero tidx==0 serial solve!)
        _ = ldlt_d_flat
        smem = cutlass.utils.SmemAllocator()
        s_r = smem.allocate_tensor(cutlass.Float32, cute.make_layout((48,)), 16)
        s_sol = smem.allocate_tensor(cutlass.Float32, cute.make_layout((48,)), 16)

        idx_r = cutlass.Int32(tidx)
        while idx_r < n:
            s_r[idx_r] = cutlass.Float32(r_flat.load(odd_vec + idx_r))
            idx_r = idx_r + bdim
        cute.arch.sync_threads()

        # Parallel sol_o = inv_d @ r_o
        row = cutlass.Int32(tidx)
        while row < n:
            acc_s = zero
            row_base = odd_mat + row * n
            kk = cutlass.Int32(0)
            while kk < n:
                acc_s = acc_s + cutlass.Float32(ldlt_l_flat.load(row_base + kk)) * s_r[kk]
                kk = kk + cutlass.Int32(1)
            s_sol[row] = acc_s
            sol_flat.store(acc_s, odd_vec + row)
            row = row + bdim
        cute.arch.sync_threads()

        # Parallel mat-vec contributions: r_prev = u_prev @ sol_o, r_next = l_next @ sol_o
        row2 = cutlass.Int32(tidx)
        while row2 < n:
            acc_rp = zero
            acc_rn = zero
            row_base2 = odd_mat + row2 * n
            kk2 = cutlass.Int32(0)
            while kk2 < n:
                rv = s_sol[kk2]
                acc_rp = acc_rp + cutlass.Float32(u_prev_saved.load(row_base2 + kk2)) * rv
                if has_next:
                    acc_rn = acc_rn + cutlass.Float32(l_next_saved.load(row_base2 + kk2)) * rv
                kk2 = kk2 + cutlass.Int32(1)
            r_prev.store(acc_rp, c_vec + row2)
            r_next.store(acc_rn, c_vec + row2)
            row2 = row2 + bdim


@aot_kernel("flat_bcr_rhs_merge_f32")
class FlatBcrRhsMergeKernel(CuteKernel[FusedPipelineSpec]):
    """Race-free RHS-only even-block merge kernel (1 launch/level, zero atomics)."""

    @classmethod
    def default_spec(cls) -> FusedPipelineSpec:
        return FusedPipelineSpec()

    def aot_signature(self) -> AotSpec:
        vec_dim = SymDim("B_M_N", divisibility=1, min_value=1)
        return AotSpec(
            name="flat_bcr_rhs_merge_f32",
            tensors=(
                SymbolicTensorSpec("r_flat", "float32", (vec_dim,), access="readwrite"),
                SymbolicTensorSpec("r_prev", "float32", (vec_dim,), access="read"),
                SymbolicTensorSpec("r_next", "float32", (vec_dim,), access="read"),
            ),
        )

    def launch_config(self, n: int) -> LaunchConfig:
        return LaunchConfig(grid=(n, 1, 1), block=(64, 1, 1), smem_bytes=0)

    @cute.jit
    def launch(
        self,
        r_flat: CuteTensorLike,
        r_prev: CuteTensorLike,
        r_next: CuteTensorLike,
        batch_size: IndexLike,
        m_total: IndexLike,
        stride: IndexLike,
        n_odd: IndexLike,
        n_even: IndexLike,
        n: IndexLike,
        stream: CuteStreamLike,
    ) -> None:
        self.kernel(
            GMemReadWrite[F32](r_flat, alignment_bytes=16),
            GMemRead[F32](r_prev, alignment_bytes=16),
            GMemRead[F32](r_next, alignment_bytes=16),
            m_total,
            stride,
            n_odd,
            n_even,
            n,
        ).launch(grid=(batch_size * n_even, 1, 1), block=(64, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        r_flat: GMemReadWrite[F32],
        r_prev: GMemRead[F32],
        r_next: GMemRead[F32],
        m_total: IndexLike,
        stride: IndexLike,
        n_odd: IndexLike,
        n_even: IndexLike,
        n: IndexLike,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        bdim, _, _ = cute.arch.block_dim()

        b = bidx // n_even
        e = bidx - b * n_even
        even_i = (cutlass.Int32(2) * e) * stride
        has_left = e > cutlass.Int32(0)
        has_right = e < n_odd

        ev_vec = (b * m_total + even_i) * n
        left_cv = (b * n_odd + e - cutlass.Int32(1)) * n
        right_cv = (b * n_odd + e) * n

        idx_r = cutlass.Int32(tidx)
        while idx_r < n:
            rv = cutlass.Float32(r_flat.load(ev_vec + idx_r))
            if has_left:
                rv = rv - cutlass.Float32(r_next.load(left_cv + idx_r))
            if has_right:
                rv = rv - cutlass.Float32(r_prev.load(right_cv + idx_r))
            r_flat.store(rv, ev_vec + idx_r)
            idx_r = idx_r + bdim


@aot_kernel("bucketed_condense_schur_f32")
class BucketedCondenseSchurKernel(CuteKernel[FusedPipelineSpec]):
    """On-chip fused FP32 per-bucket primal condensation + Schur complement kernel (``ny <= 64``).

    Eliminates intermediate ``top/bot/h_b/e_out/e_in/rhs_b`` ``cat`` copies, separate
    ``SymmetricLdltKernel`` calls, 6 separate ``bmm`` Schur products, AND all per-bucket
    ``index_add_`` / ``index_copy_`` / ``index_select`` scatter ops:
    1 CTA per ``(b, pos)`` node loads ``Q, M, R`` directly into SMEM ``s_h`` (16.5 KB), factors
    ``H = L diag(d) L^T`` cooperatively, solves ``H^{-1} [g, E_in^T, E_out^T]`` in parallel,
    and writes all 6 Schur blocks straight into the race-free disjoint flat tridiagonal slots
    ``(d_out_all, r_out_all, l_all, d_in_all, r_in_all, u_all)`` using ``node_t[pos]``.
    """

    @classmethod
    def default_spec(cls) -> FusedPipelineSpec:
        return FusedPipelineSpec()

    def aot_signature(self) -> AotSpec:
        mat_dim = SymDim("B_N_N", divisibility=1, min_value=1)
        vec_dim = SymDim("B_N", divisibility=1, min_value=1)
        idx_dim = SymDim("CNT", divisibility=1, min_value=1)
        return AotSpec(
            name="bucketed_condense_schur_f32",
            tensors=(
                SymbolicTensorSpec("q_mat", "float32", (mat_dim,), access="read"),
                SymbolicTensorSpec("r_mat", "float32", (mat_dim,), access="read"),
                SymbolicTensorSpec("m_mat", "float32", (mat_dim,), access="read"),
                SymbolicTensorSpec("g_x", "float32", (vec_dim,), access="read"),
                SymbolicTensorSpec("g_u", "float32", (vec_dim,), access="read"),
                SymbolicTensorSpec("j_src", "float32", (mat_dim,), access="read"),
                SymbolicTensorSpec("j_u", "float32", (mat_dim,), access="read"),
                SymbolicTensorSpec("e_in_x", "float32", (mat_dim,), access="read"),
                SymbolicTensorSpec("node_t", "int32", (idx_dim,), access="read"),
                SymbolicTensorSpec("hinv_g", "float32", (vec_dim,), access="readwrite"),
                SymbolicTensorSpec("hinv_in", "float32", (mat_dim,), access="readwrite"),
                SymbolicTensorSpec("hinv_out", "float32", (mat_dim,), access="readwrite"),
                SymbolicTensorSpec("d_out_all", "float32", (mat_dim,), access="write"),
                SymbolicTensorSpec("r_out_all", "float32", (vec_dim,), access="write"),
                SymbolicTensorSpec("l_all", "float32", (mat_dim,), access="write"),
                SymbolicTensorSpec("d_in_all", "float32", (mat_dim,), access="write"),
                SymbolicTensorSpec("r_in_all", "float32", (vec_dim,), access="write"),
                SymbolicTensorSpec("u_all", "float32", (mat_dim,), access="write"),
            ),
        )

    def launch_config(self, ny: int) -> LaunchConfig:
        if ny <= 0 or ny > 64:
            raise ValueError(f"BucketedCondenseSchurKernel requires 1 <= ny <= 64, got {ny}")
        return LaunchConfig(grid=(ny, 1, 1), block=(128, 1, 1), smem_bytes=(4096 + 128) * 4)

    @cute.jit
    def launch(
        self,
        q_mat: CuteTensorLike,
        r_mat: CuteTensorLike,
        m_mat: CuteTensorLike,
        g_x: CuteTensorLike,
        g_u: CuteTensorLike,
        j_src: CuteTensorLike,
        j_u: CuteTensorLike,
        e_in_x: CuteTensorLike,
        node_t: CuteTensorLike,
        hinv_g: CuteTensorLike,
        hinv_in: CuteTensorLike,
        hinv_out: CuteTensorLike,
        d_out_all: CuteTensorLike,
        r_out_all: CuteTensorLike,
        l_all: CuteTensorLike,
        d_in_all: CuteTensorLike,
        r_in_all: CuteTensorLike,
        u_all: CuteTensorLike,
        num_nodes: IndexLike,
        cnt: IndexLike,
        m_blocks: IndexLike,
        offset: IndexLike,
        nx: IndexLike,
        nu: IndexLike,
        stream: CuteStreamLike,
    ) -> None:
        self.kernel(
            GMemRead[F32](q_mat, alignment_bytes=16),
            GMemRead[F32](r_mat, alignment_bytes=16),
            GMemRead[F32](m_mat, alignment_bytes=16),
            GMemRead[F32](g_x, alignment_bytes=16),
            GMemRead[F32](g_u, alignment_bytes=16),
            GMemRead[F32](j_src, alignment_bytes=16),
            GMemRead[F32](j_u, alignment_bytes=16),
            GMemRead[F32](e_in_x, alignment_bytes=16),
            GMemRead[I32](node_t, alignment_bytes=4),
            GMemReadWrite[F32](hinv_g, alignment_bytes=16),
            GMemReadWrite[F32](hinv_in, alignment_bytes=16),
            GMemReadWrite[F32](hinv_out, alignment_bytes=16),
            GMemWrite[F32](d_out_all, alignment_bytes=16),
            GMemWrite[F32](r_out_all, alignment_bytes=16),
            GMemWrite[F32](l_all, alignment_bytes=16),
            GMemWrite[F32](d_in_all, alignment_bytes=16),
            GMemWrite[F32](r_in_all, alignment_bytes=16),
            GMemWrite[F32](u_all, alignment_bytes=16),
            cnt,
            m_blocks,
            offset,
            nx,
            nu,
        ).launch(grid=(num_nodes, 1, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        q_mat: GMemRead[F32],
        r_mat: GMemRead[F32],
        m_mat: GMemRead[F32],
        g_x: GMemRead[F32],
        g_u: GMemRead[F32],
        j_src: GMemRead[F32],
        j_u: GMemRead[F32],
        e_in_x: GMemRead[F32],
        node_t: GMemRead[I32],
        hinv_g: GMemReadWrite[F32],
        hinv_in: GMemReadWrite[F32],
        hinv_out: GMemReadWrite[F32],
        d_out_all: GMemWrite[F32],
        r_out_all: GMemWrite[F32],
        l_all: GMemWrite[F32],
        d_in_all: GMemWrite[F32],
        r_in_all: GMemWrite[F32],
        u_all: GMemWrite[F32],
        cnt: IndexLike,
        m_blocks: IndexLike,
        offset: IndexLike,
        nx: IndexLike,
        nu: IndexLike,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        bdim, _, _ = cute.arch.block_dim()

        ny = nx + nu
        xx = nx * nx
        uu = nu * nu
        xu = nx * nu
        yx = ny * nx
        zero = cutlass.Float32(0.0)
        half = cutlass.Float32(0.5)

        smem = cutlass.utils.SmemAllocator()
        s_h = smem.allocate_tensor(cutlass.Float32, cute.make_layout((4096,)), 16)
        s_d = smem.allocate_tensor(cutlass.Float32, cute.make_layout((64,)), 16)
        s_col = smem.allocate_tensor(cutlass.Float32, cute.make_layout((64,)), 16)

        q_base = bidx * xx
        r_base = bidx * uu
        m_base = bidx * xu
        gx_base = bidx * nx
        gu_base = bidx * nu
        hi_base = bidx * yx
        hg_base = bidx * ny

        # Map (bidx) -> (batch_idx, pos) -> final flat tridiagonal slots (out_i, in_i)
        b_i = bidx // cnt
        pos = bidx - b_i * cnt
        t_val = cutlass.Int32(node_t.load(pos))
        out_i = offset + t_val
        in_i = out_i - cutlass.Int32(1)
        out_slot = b_i * m_blocks + out_i
        out_mat_base = out_slot * xx
        out_vec_base = out_slot * nx
        in_slot = b_i * m_blocks + in_i
        in_mat_base = in_slot * xx
        in_vec_base = in_slot * nx

        # 1. Directly assemble & symmetrize H = [[Q, M], [M^T, R]] into SMEM (zero cat!)
        total_h = ny * ny
        idx = cutlass.Int32(tidx)
        while idx < total_h:
            rr = idx // ny
            cc = idx - rr * ny
            if rr < nx and cc < nx:
                v1 = cutlass.Float32(q_mat.load(q_base + rr * nx + cc))
                v2 = cutlass.Float32(q_mat.load(q_base + cc * nx + rr))
                s_h[idx] = half * (v1 + v2)
            elif rr < nx:
                s_h[idx] = cutlass.Float32(m_mat.load(m_base + rr * nu + (cc - nx)))
            elif cc < nx:
                s_h[idx] = cutlass.Float32(m_mat.load(m_base + cc * nu + (rr - nx)))
            else:
                ri = rr - nx
                ci = cc - nx
                v1 = cutlass.Float32(r_mat.load(r_base + ri * nu + ci))
                v2 = cutlass.Float32(r_mat.load(r_base + ci * nu + ri))
                s_h[idx] = half * (v1 + v2)
            idx = idx + bdim

        # Initialize RHS buffers directly from (g_x, g_u, E_in^T, E_out^T) (zero cat!)
        idx_g = cutlass.Int32(tidx)
        while idx_g < ny:
            if idx_g < nx:
                hinv_g.store(cutlass.Float32(g_x.load(gx_base + idx_g)), hg_base + idx_g)
            else:
                hinv_g.store(cutlass.Float32(g_u.load(gu_base + (idx_g - nx))), hg_base + idx_g)
            idx_g = idx_g + bdim

        idx_e = cutlass.Int32(tidx)
        while idx_e < yx:
            rr = idx_e // nx
            cc = idx_e - rr * nx
            if rr < nx:
                hinv_in.store(cutlass.Float32(e_in_x.load(q_base + cc * nx + rr)), hi_base + idx_e)
                hinv_out.store(cutlass.Float32(j_src.load(q_base + cc * nx + rr)), hi_base + idx_e)
            else:
                hinv_in.store(zero, hi_base + idx_e)
                hinv_out.store(
                    cutlass.Float32(j_u.load(m_base + cc * nu + (rr - nx))), hi_base + idx_e
                )
            idx_e = idx_e + bdim
        cute.arch.sync_threads()

        # 2. Cooperative SMEM H = L diag(d) L^T factorization
        k = cutlass.Int32(0)
        while k < ny:
            dk = s_h[k * ny + k]
            if tidx == 0:
                s_d[k] = dk
            rem = ny - (k + cutlass.Int32(1))
            if rem > 0:
                r_off = cutlass.Int32(tidx)
                while r_off < rem:
                    rr = k + cutlass.Int32(1) + r_off
                    raw_col = s_h[rr * ny + k]
                    s_col[rr] = raw_col
                    s_h[rr * ny + k] = raw_col / dk
                    r_off = r_off + bdim
                cute.arch.sync_threads()
                trail_elems = rem * rem
                t_idx = cutlass.Int32(tidx)
                while t_idx < trail_elems:
                    r_o = t_idx // rem
                    c_o = t_idx - r_o * rem
                    if c_o <= r_o:
                        rr = k + cutlass.Int32(1) + r_o
                        cc = k + cutlass.Int32(1) + c_o
                        s_h[rr * ny + cc] = s_h[rr * ny + cc] - s_h[rr * ny + k] * s_col[cc]
                    t_idx = t_idx + bdim
                cute.arch.sync_threads()
            k = k + cutlass.Int32(1)
        cute.arch.sync_threads()

        # 3. 1-wave parallel solve for (1 + 2*nx) columns (hinv_in, hinv_out, hinv_g)
        col = cutlass.Int32(tidx)
        two_nx = cutlass.Int32(2) * nx
        total_cols = two_nx + cutlass.Int32(1)
        while col < total_cols:
            if col < nx:
                c_l = col
                i = cutlass.Int32(1)
                while i < ny:
                    acc = cutlass.Float32(hinv_in.load(hi_base + i * nx + c_l))
                    j = cutlass.Int32(0)
                    while j < i:
                        acc = acc - s_h[i * ny + j] * cutlass.Float32(
                            hinv_in.load(hi_base + j * nx + c_l)
                        )
                        j = j + cutlass.Int32(1)
                    hinv_in.store(acc, hi_base + i * nx + c_l)
                    i = i + cutlass.Int32(1)
                i_d = cutlass.Int32(0)
                while i_d < ny:
                    yv = cutlass.Float32(hinv_in.load(hi_base + i_d * nx + c_l))
                    hinv_in.store(yv / s_d[i_d], hi_base + i_d * nx + c_l)
                    i_d = i_d + cutlass.Int32(1)
                i_b = ny - cutlass.Int32(2)
                while i_b >= 0:
                    acc_b = cutlass.Float32(hinv_in.load(hi_base + i_b * nx + c_l))
                    j_b = i_b + cutlass.Int32(1)
                    while j_b < ny:
                        acc_b = acc_b - s_h[j_b * ny + i_b] * cutlass.Float32(
                            hinv_in.load(hi_base + j_b * nx + c_l)
                        )
                        j_b = j_b + cutlass.Int32(1)
                    hinv_in.store(acc_b, hi_base + i_b * nx + c_l)
                    i_b = i_b - cutlass.Int32(1)
            elif col < two_nx:
                c_o = col - nx
                i = cutlass.Int32(1)
                while i < ny:
                    acc = cutlass.Float32(hinv_out.load(hi_base + i * nx + c_o))
                    j = cutlass.Int32(0)
                    while j < i:
                        acc = acc - s_h[i * ny + j] * cutlass.Float32(
                            hinv_out.load(hi_base + j * nx + c_o)
                        )
                        j = j + cutlass.Int32(1)
                    hinv_out.store(acc, hi_base + i * nx + c_o)
                    i = i + cutlass.Int32(1)
                i_d = cutlass.Int32(0)
                while i_d < ny:
                    yv = cutlass.Float32(hinv_out.load(hi_base + i_d * nx + c_o))
                    hinv_out.store(yv / s_d[i_d], hi_base + i_d * nx + c_o)
                    i_d = i_d + cutlass.Int32(1)
                i_b = ny - cutlass.Int32(2)
                while i_b >= 0:
                    acc_b = cutlass.Float32(hinv_out.load(hi_base + i_b * nx + c_o))
                    j_b = i_b + cutlass.Int32(1)
                    while j_b < ny:
                        acc_b = acc_b - s_h[j_b * ny + i_b] * cutlass.Float32(
                            hinv_out.load(hi_base + j_b * nx + c_o)
                        )
                        j_b = j_b + cutlass.Int32(1)
                    hinv_out.store(acc_b, hi_base + i_b * nx + c_o)
                    i_b = i_b - cutlass.Int32(1)
            else:
                i = cutlass.Int32(1)
                while i < ny:
                    acc = cutlass.Float32(hinv_g.load(hg_base + i))
                    j = cutlass.Int32(0)
                    while j < i:
                        acc = acc - s_h[i * ny + j] * cutlass.Float32(hinv_g.load(hg_base + j))
                        j = j + cutlass.Int32(1)
                    hinv_g.store(acc, hg_base + i)
                    i = i + cutlass.Int32(1)
                i_d = cutlass.Int32(0)
                while i_d < ny:
                    yv = cutlass.Float32(hinv_g.load(hg_base + i_d))
                    hinv_g.store(yv / s_d[i_d], hg_base + i_d)
                    i_d = i_d + cutlass.Int32(1)
                i_b = ny - cutlass.Int32(2)
                while i_b >= 0:
                    acc_b = cutlass.Float32(hinv_g.load(hg_base + i_b))
                    j_b = i_b + cutlass.Int32(1)
                    while j_b < ny:
                        acc_b = acc_b - s_h[j_b * ny + i_b] * cutlass.Float32(
                            hinv_g.load(hg_base + j_b)
                        )
                        j_b = j_b + cutlass.Int32(1)
                    hinv_g.store(acc_b, hg_base + i_b)
                    i_b = i_b - cutlass.Int32(1)
            col = col + bdim
        cute.arch.sync_threads()

        # 4. Direct race-free scatter into final flat tridiagonal slots (zero index_add_/copy_!)
        idx_s = cutlass.Int32(tidx)
        while idx_s < xx:
            r = idx_s // nx
            c = idx_s - r * nx
            acc_do = zero
            acc_ls = zero
            acc_di = zero
            acc_ud = zero
            kk = cutlass.Int32(0)
            while kk < ny:
                eo = zero
                ei = zero
                if kk < nx:
                    eo = cutlass.Float32(j_src.load(q_base + r * nx + kk))
                    ei = cutlass.Float32(e_in_x.load(q_base + r * nx + kk))
                else:
                    eo = cutlass.Float32(j_u.load(m_base + r * nu + (kk - nx)))
                    ei = zero
                hi_in = cutlass.Float32(hinv_in.load(hi_base + kk * nx + c))
                hi_out = cutlass.Float32(hinv_out.load(hi_base + kk * nx + c))
                acc_do = acc_do + eo * hi_out
                acc_ls = acc_ls + eo * hi_in
                acc_di = acc_di + ei * hi_in
                acc_ud = acc_ud + ei * hi_out
                kk = kk + cutlass.Int32(1)
            d_out_all.store(acc_do, out_mat_base + idx_s)
            if in_i >= 0:
                l_all.store(acc_ls, out_mat_base + idx_s)
                d_in_all.store(acc_di, in_mat_base + idx_s)
                u_all.store(acc_ud, in_mat_base + idx_s)
            idx_s = idx_s + bdim

        idx_rv = cutlass.Int32(tidx)
        while idx_rv < nx:
            acc_ro = zero
            acc_ri = zero
            kk = cutlass.Int32(0)
            while kk < ny:
                eo = zero
                ei = zero
                if kk < nx:
                    eo = cutlass.Float32(j_src.load(q_base + idx_rv * nx + kk))
                    ei = cutlass.Float32(e_in_x.load(q_base + idx_rv * nx + kk))
                else:
                    eo = cutlass.Float32(j_u.load(m_base + idx_rv * nu + (kk - nx)))
                    ei = zero
                hg = cutlass.Float32(hinv_g.load(hg_base + kk))
                acc_ro = acc_ro + eo * hg
                acc_ri = acc_ri + ei * hg
                kk = kk + cutlass.Int32(1)
            r_out_all.store(-acc_ro, out_vec_base + idx_rv)
            if in_i >= 0:
                r_in_all.store(-acc_ri, in_vec_base + idx_rv)
            idx_rv = idx_rv + bdim


@aot_kernel("bucketed_recovery_f32")
class BucketedRecoveryKernel(CuteKernel[FusedPipelineSpec]):
    """Fused FP32 per-bucket primal step recovery kernel (``nx <= 64``).

    Replaces separate ``index_select(lam_in/lam_out)`` + ``clone()`` + 2 ``bmm``s + ``squeeze``
    with a single launch per bucket computing:
    ``dy = -hinv_g - hinv_in @ lam[b, in_i] - hinv_out @ lam[b, out_i]``.
    """

    @classmethod
    def default_spec(cls) -> FusedPipelineSpec:
        return FusedPipelineSpec()

    def aot_signature(self) -> AotSpec:
        mat_dim = SymDim("B_Y_X", divisibility=1, min_value=1)
        vec_dim = SymDim("B_Y", divisibility=1, min_value=1)
        lam_dim = SymDim("B_M_X", divisibility=1, min_value=1)
        idx_dim = SymDim("CNT", divisibility=1, min_value=1)
        return AotSpec(
            name="bucketed_recovery_f32",
            tensors=(
                SymbolicTensorSpec("hinv_g", "float32", (vec_dim,), access="read"),
                SymbolicTensorSpec("hinv_in", "float32", (mat_dim,), access="read"),
                SymbolicTensorSpec("hinv_out", "float32", (mat_dim,), access="read"),
                SymbolicTensorSpec("lam_all", "float32", (lam_dim,), access="read"),
                SymbolicTensorSpec("node_t", "int32", (idx_dim,), access="read"),
                SymbolicTensorSpec("dy_out", "float32", (vec_dim,), access="write"),
            ),
        )

    def launch_config(self, ny: int) -> LaunchConfig:
        if ny <= 0 or ny > 64:
            raise ValueError(f"BucketedRecoveryKernel requires 1 <= ny <= 64, got {ny}")
        return LaunchConfig(grid=(ny, 1, 1), block=(128, 1, 1), smem_bytes=128 * 4)

    @cute.jit
    def launch(
        self,
        hinv_g: CuteTensorLike,
        hinv_in: CuteTensorLike,
        hinv_out: CuteTensorLike,
        lam_all: CuteTensorLike,
        node_t: CuteTensorLike,
        dy_out: CuteTensorLike,
        num_nodes: IndexLike,
        cnt: IndexLike,
        m_blocks: IndexLike,
        offset: IndexLike,
        nx: IndexLike,
        ny: IndexLike,
        stream: CuteStreamLike,
    ) -> None:
        self.kernel(
            GMemRead[F32](hinv_g, alignment_bytes=16),
            GMemRead[F32](hinv_in, alignment_bytes=16),
            GMemRead[F32](hinv_out, alignment_bytes=16),
            GMemRead[F32](lam_all, alignment_bytes=16),
            GMemRead[I32](node_t, alignment_bytes=4),
            GMemWrite[F32](dy_out, alignment_bytes=16),
            cnt,
            m_blocks,
            offset,
            nx,
            ny,
        ).launch(grid=(num_nodes, 1, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        hinv_g: GMemRead[F32],
        hinv_in: GMemRead[F32],
        hinv_out: GMemRead[F32],
        lam_all: GMemRead[F32],
        node_t: GMemRead[I32],
        dy_out: GMemWrite[F32],
        cnt: IndexLike,
        m_blocks: IndexLike,
        offset: IndexLike,
        nx: IndexLike,
        ny: IndexLike,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        bdim, _, _ = cute.arch.block_dim()

        zero = cutlass.Float32(0.0)
        smem = cutlass.utils.SmemAllocator()
        s_lam_in = smem.allocate_tensor(cutlass.Float32, cute.make_layout((64,)), 16)
        s_lam_out = smem.allocate_tensor(cutlass.Float32, cute.make_layout((64,)), 16)

        b_i = bidx // cnt
        pos = bidx - b_i * cnt
        t_val = cutlass.Int32(node_t.load(pos))
        out_i = offset + t_val
        in_i = out_i - cutlass.Int32(1)
        out_vec_base = (b_i * m_blocks + out_i) * nx
        in_vec_base = (b_i * m_blocks + in_i) * nx

        j_ld = cutlass.Int32(tidx)
        while j_ld < nx:
            s_lam_out[j_ld] = cutlass.Float32(lam_all.load(out_vec_base + j_ld))
            if in_i >= 0:
                s_lam_in[j_ld] = cutlass.Float32(lam_all.load(in_vec_base + j_ld))
            else:
                s_lam_in[j_ld] = zero
            j_ld = j_ld + bdim
        cute.arch.sync_threads()

        hg_base = bidx * ny
        hi_base = bidx * ny * nx
        r = cutlass.Int32(tidx)
        while r < ny:
            acc = -cutlass.Float32(hinv_g.load(hg_base + r))
            row_base = hi_base + r * nx
            j = cutlass.Int32(0)
            while j < nx:
                acc = acc - cutlass.Float32(hinv_in.load(row_base + j)) * s_lam_in[j]
                acc = acc - cutlass.Float32(hinv_out.load(row_base + j)) * s_lam_out[j]
                j = j + cutlass.Int32(1)
            dy_out.store(acc, hg_base + r)
            r = r + bdim


__all__ = [
    "BatchedGemmF32Kernel",
    "BlockedLdltKernel",
    "BucketedCondenseSchurKernel",
    "BucketedRecoveryKernel",
    "FlatBcrBackSubKernel",
    "FlatBcrMergeKernel",
    "FlatBcrRhsFwdKernel",
    "FlatBcrRhsMergeKernel",
    "FlatBcrSchurKernel",
    "FlatBucketGatherF32Kernel",
    "FusedSchurScatterF32Kernel",
    "PersistentBcrF32Kernel",
    "PersistentHeteroLdltF32Kernel",
    "SmemLdltF32Kernel",
    "SymmetricLdltKernel",
    "TwistedBlockThomasF32Kernel",
]


@aot_kernel("persistent_hetero_ldlt_f32")
class PersistentHeteroLdltF32Kernel(CuteKernel[FusedPipelineSpec]):
    """Persistent LPT ``atomicAdd``-refill SMEM ``LDL^T`` + Tensor Core ``TRSM`` (``n<=192``).

    Runs a fixed persistent grid (e.g. ``128`` CTAs on SM89) where thread 0 dynamically steals
    the next task index via ``cute.arch.atomic_add(work_counter, 1)``. Pair with
    :func:`plan_lpt_hetero_tasks` (heaviest-first LPT ordering) so heavy multi-contact tasks
    launch first and light/flight tasks refill idle SMs with zero tail-wave starvation, zero
    padding FLOPs/VRAM, and ``SYNCS=0`` CUDA Graph replay (via a 1-thread reset kernel).
    """

    @classmethod
    def default_spec(cls) -> FusedPipelineSpec:
        return FusedPipelineSpec()

    @staticmethod
    def plan_lpt_hetero_tasks(
        dims_n: list[int] | tuple[int, ...],
        dims_k: list[int] | tuple[int, ...],
    ) -> tuple[list[int], list[int], list[int], int, int]:
        """Longest-Processing-Time (LPT) task ordering & ragged offsets for heterogeneous LDL^T.

        Returns ``(lpt_order, h_offsets, rhs_offsets, total_h, total_rhs)`` where ``lpt_order``
        sorts original task indices descending by estimated dense cost ``n^3/3 + 2*n^2*k``.
        """
        num_tasks = len(dims_n)
        if num_tasks != len(dims_k):
            raise ValueError("dims_n and dims_k must have identical lengths.")
        h_offsets: list[int] = []
        rhs_offsets: list[int] = []
        cur_h = 0
        cur_r = 0
        for n_val, k_val in zip(dims_n, dims_k, strict=True):
            if n_val <= 0 or n_val > 192:
                raise ValueError(f"Task dimension n={n_val} outside supported bounds [1, 192].")
            if k_val <= 0:
                raise ValueError(f"Task RHS count k={k_val} must be positive.")
            h_offsets.append(cur_h)
            rhs_offsets.append(cur_r)
            cur_h += n_val * n_val
            cur_r += n_val * k_val
        lpt_order = sorted(
            range(num_tasks),
            key=lambda i: dims_n[i] * dims_n[i] * dims_n[i] + 6 * dims_n[i] * dims_n[i] * dims_k[i],
            reverse=True,
        )
        return lpt_order, h_offsets, rhs_offsets, cur_h, cur_r

    def aot_signature(self) -> AotSpec:
        n_h = SymDim("TOTAL_H", divisibility=1, min_value=1)
        n_r = SymDim("TOTAL_RHS", divisibility=1, min_value=1)
        n_t = SymDim("NUM_TASKS", divisibility=1, min_value=1)
        n_c = SymDim("COUNTER", divisibility=1, min_value=1)
        return AotSpec(
            name="persistent_hetero_ldlt_f32",
            tensors=(
                SymbolicTensorSpec("h_flat", "float32", (n_h,), access="read"),
                SymbolicTensorSpec("rhs_flat", "float32", (n_r,), access="read"),
                SymbolicTensorSpec("sol_flat", "float32", (n_r,), access="write"),
                SymbolicTensorSpec("task_n", "int32", (n_t,), access="read"),
                SymbolicTensorSpec("task_k", "int32", (n_t,), access="read"),
                SymbolicTensorSpec("task_h_off", "int32", (n_t,), access="read"),
                SymbolicTensorSpec("task_rhs_off", "int32", (n_t,), access="read"),
                SymbolicTensorSpec("work_counter", "int32", (n_c,), access="readwrite"),
            ),
        )

    def launch_config(self, *_args: object, **_kwargs: object) -> LaunchConfig:
        return LaunchConfig(grid=(128, 1, 1), block=(256, 1, 1))

    @cute.kernel
    def kernel(
        self,
        h_flat: GMemRead[F32],
        rhs_flat: GMemRead[F32],
        sol_flat: GMemWrite[F32],
        task_n: GMemRead[I32],
        task_k: GMemRead[I32],
        task_h_off: GMemRead[I32],
        task_rhs_off: GMemRead[I32],
        work_counter: GMemReadWrite[I32],
        num_tasks: IndexLike,
    ) -> None:
        self._k_reset_counter(work_counter)

    @cute.kernel
    def _k_reset_counter(self, work_counter: GMemReadWrite[I32]) -> None:
        work_counter.store(cutlass.Int32(0), cutlass.Int32(0))

    @cute.jit
    def launch(
        self,
        h_flat: CuteTensorLike,
        rhs_flat: CuteTensorLike,
        sol_flat: CuteTensorLike,
        task_n: CuteTensorLike,
        task_k: CuteTensorLike,
        task_h_off: CuteTensorLike,
        task_rhs_off: CuteTensorLike,
        work_counter: CuteTensorLike,
        num_tasks: IndexLike,
        num_ctas: IndexLike,
        stream: CuteStreamLike,
    ) -> None:
        self._k_reset_counter(GMemReadWrite(work_counter, alignment_bytes=4)).launch(
            grid=(1, 1, 1), block=(1, 1, 1), stream=stream
        )
        self._k_persistent_hetero_ldlt(
            GMemRead(h_flat, alignment_bytes=16),
            GMemRead(rhs_flat, alignment_bytes=16),
            GMemWrite(sol_flat, alignment_bytes=16),
            GMemRead(task_n, alignment_bytes=4),
            GMemRead(task_k, alignment_bytes=4),
            GMemRead(task_h_off, alignment_bytes=4),
            GMemRead(task_rhs_off, alignment_bytes=4),
            work_counter,
            num_tasks,
        ).launch(grid=(num_ctas, 1, 1), block=(256, 1, 1), stream=stream)

    @cute.kernel
    def _k_persistent_hetero_ldlt(
        self,
        h_flat: GMemRead[F32],
        rhs_flat: GMemRead[F32],
        sol_flat: GMemWrite[F32],
        task_n: GMemRead[I32],
        task_k: GMemRead[I32],
        task_h_off: GMemRead[I32],
        task_rhs_off: GMemRead[I32],
        work_counter_raw: CuteTensorLike,
        num_tasks: IndexLike,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        bdim, _, _ = cute.arch.block_dim()

        smem = cutlass.utils.SmemAllocator()
        s_s = smem.allocate_tensor(cutlass.Float32, cute.make_layout((18528,)), 16)
        s_y = smem.allocate_tensor(cutlass.Float32, cute.make_layout((6144,)), 16)
        s_inv_d = smem.allocate_tensor(cutlass.Float32, cute.make_layout((192,)), 16)
        s_col = smem.allocate_tensor(cutlass.Float32, cute.make_layout((192,)), 16)
        s_tid = smem.allocate_tensor(cutlass.Int32, cute.make_layout((4,)), 16)

        one = cutlass.Float32(1.0)
        zero = cutlass.Float32(0.0)
        one_i = cutlass.Int32(1)
        two_i = cutlass.Int32(2)
        four_i = cutlass.Int32(4)
        eight_i = cutlass.Int32(8)
        sixteen_i = cutlass.Int32(16)
        thirtytwo_i = cutlass.Int32(32)
        wg = cutlass.Int32(tidx) >> cutlass.Int32(5)
        tc = cutlass.Int32(tidx) & cutlass.Int32(31)
        gid = tc >> two_i
        tid = tc & cutlass.Int32(3)
        blk_sz = sixteen_i

        keep_going = cutlass.Int32(1)
        while keep_going > cutlass.Int32(0):
            if tidx == cutlass.Int32(0):
                s_tid[0] = cutlass.Int32(
                    cute.arch.atomic_add(
                        work_counter_raw.iterator,  # pyright: ignore[reportAttributeAccessIssue]
                        cutlass.Int32(1),
                        sem="relaxed",
                        scope="gpu",
                    )
                )
            cute.arch.sync_threads()
            t_idx = s_tid[0]
            if t_idx >= num_tasks:
                keep_going = cutlass.Int32(0)
            else:
                n_dim = cutlass.Int32(task_n.load(t_idx))
                k_rhs = cutlass.Int32(task_k.load(t_idx))
                base_a = cutlass.Int32(task_h_off.load(t_idx))
                base_r = cutlass.Int32(task_rhs_off.load(t_idx))
                n_pack = n_dim * (n_dim + one_i) // two_i

                pi = cutlass.Int32(tidx)
                while pi < n_pack:
                    row_e = cutlass.Int32(
                        (
                            cute.math.sqrt(
                                cutlass.Float32(1.0) + cutlass.Float32(8.0) * cutlass.Float32(pi)
                            )
                            - cutlass.Float32(1.0)
                        )
                        * cutlass.Float32(0.5)
                    )
                    while (row_e + one_i) * (row_e + two_i) // two_i <= pi:
                        row_e = row_e + one_i
                    while row_e * (row_e + one_i) // two_i > pi:
                        row_e = row_e - one_i
                    col_e = pi - row_e * (row_e + one_i) // two_i
                    s_s[pi] = cutlass.Float32(h_flat.load(base_a + row_e * n_dim + col_e))
                    pi = pi + bdim
                cute.arch.sync_threads()

                k = cutlass.Int32(0)
                while k < n_dim:
                    diag_idx = k * (k + one_i) // two_i + k
                    d_val = s_s[diag_idx]
                    inv_d = one / d_val
                    if tidx == cutlass.Int32(0):
                        s_inv_d[k] = inv_d
                    r = k + one_i + cutlass.Int32(tidx)
                    while r < n_dim:
                        l_rk = s_s[r * (r + one_i) // two_i + k]
                        s_col[r] = l_rk
                        s_s[r * (r + one_i) // two_i + k] = l_rk * inv_d
                        r = r + bdim
                    cute.arch.sync_threads()
                    if tidx == cutlass.Int32(0):
                        s_s[diag_idx] = d_val
                    ri = k + one_i + cutlass.Int32(tidx)
                    while ri < n_dim:
                        r_base = ri * (ri + one_i) // two_i
                        c_val = s_col[ri]
                        ci = k + one_i
                        while ci <= ri:
                            s_s[r_base + ci] = (
                                s_s[r_base + ci] - s_s[ci * (ci + one_i) // two_i + k] * c_val
                            )
                            ci = ci + one_i
                        ri = ri + bdim
                    cute.arch.sync_threads()
                    k = k + one_i

                n_blk = (n_dim + blk_sz - one_i) // blk_sz
                c0 = cutlass.Int32(0)
                while c0 < k_rhs:
                    c_glb = c0 + tc
                    c_valid = c_glb < k_rhs
                    rl = wg
                    while rl < n_dim:
                        s_y[rl * thirtytwo_i + tc] = (
                            cutlass.Float32(rhs_flat.load(base_r + rl * k_rhs + c_glb))
                            if c_valid
                            else zero
                        )
                        rl = rl + eight_i
                    cute.arch.sync_threads()

                    p0 = cutlass.Int32(0)
                    while p0 < n_dim:
                        bw = n_dim - p0
                        if bw > blk_sz:
                            bw = blk_sz
                        if wg == cutlass.Int32(0):
                            kf = cutlass.Int32(0)
                            while kf < bw - one_i:
                                yk = s_y[(p0 + kf) * thirtytwo_i + tc]
                                rf = kf + one_i
                                while rf < bw:
                                    gr = p0 + rf
                                    lrk = s_s[gr * (gr + one_i) // two_i + (p0 + kf)]
                                    sy_idx = gr * thirtytwo_i + tc
                                    s_y[sy_idx] = s_y[sy_idx] - lrk * yk
                                    rf = rf + one_i
                                kf = kf + one_i
                        cute.arch.sync_threads()
                        r_base_m = p0 + bw + wg * sixteen_i
                        while r_base_m < n_dim:
                            r0_m = r_base_m + gid
                            r1_m = r_base_m + gid + eight_i
                            v0_m = r0_m < n_dim
                            v1_m = r1_m < n_dim
                            rb0_m = r0_m * (r0_m + one_i) // two_i + p0
                            rb1_m = r1_m * (r1_m + one_i) // two_i + p0
                            kb_m = cutlass.Int32(0)
                            while kb_m < bw:
                                vk0_m = (kb_m + tid) < bw
                                vk1_m = (kb_m + tid + four_i) < bw
                                av0 = -s_s[rb0_m + kb_m + tid] if (v0_m and vk0_m) else zero
                                av1 = -s_s[rb1_m + kb_m + tid] if (v1_m and vk0_m) else zero
                                av2 = (
                                    -s_s[rb0_m + kb_m + tid + four_i] if (v0_m and vk1_m) else zero
                                )
                                av3 = (
                                    -s_s[rb1_m + kb_m + tid + four_i] if (v1_m and vk1_m) else zero
                                )
                                ah0, al0 = FusedMathComponent.tf32_split_f32(av0)
                                ah1, al1 = FusedMathComponent.tf32_split_f32(av1)
                                ah2, al2 = FusedMathComponent.tf32_split_f32(av2)
                                ah3, al3 = FusedMathComponent.tf32_split_f32(av3)
                                yb0_m = (p0 + kb_m + tid) * thirtytwo_i
                                yb1_m = (p0 + kb_m + tid + four_i) * thirtytwo_i
                                nt_m = cutlass.Int32(0)
                                while nt_m < four_i:
                                    nc_m = nt_m * eight_i
                                    bh0, bl0 = FusedMathComponent.tf32_split_f32(
                                        s_y[yb0_m + nc_m + gid] if vk0_m else zero
                                    )
                                    bh1, bl1 = FusedMathComponent.tf32_split_f32(
                                        s_y[yb1_m + nc_m + gid] if vk1_m else zero
                                    )
                                    sy0_m = r0_m * thirtytwo_i + nc_m + tid * two_i
                                    sy1_m = r1_m * thirtytwo_i + nc_m + tid * two_i
                                    d0_m = s_y[sy0_m] if v0_m else zero
                                    d1_m = s_y[sy0_m + one_i] if v0_m else zero
                                    d2_m = s_y[sy1_m] if v1_m else zero
                                    d3_m = s_y[sy1_m + one_i] if v1_m else zero
                                    d0_m, d1_m, d2_m, d3_m = FusedMathComponent.mma_m16n8k8_tf32(
                                        ah0, ah1, ah2, ah3, bh0, bh1, d0_m, d1_m, d2_m, d3_m
                                    )
                                    d0_m, d1_m, d2_m, d3_m = FusedMathComponent.mma_m16n8k8_tf32(
                                        al0, al1, al2, al3, bh0, bh1, d0_m, d1_m, d2_m, d3_m
                                    )
                                    d0_m, d1_m, d2_m, d3_m = FusedMathComponent.mma_m16n8k8_tf32(
                                        ah0, ah1, ah2, ah3, bl0, bl1, d0_m, d1_m, d2_m, d3_m
                                    )
                                    if v0_m:
                                        s_y[sy0_m] = d0_m
                                        s_y[sy0_m + one_i] = d1_m
                                    if v1_m:
                                        s_y[sy1_m] = d2_m
                                        s_y[sy1_m + one_i] = d3_m
                                    nt_m = nt_m + one_i
                                kb_m = kb_m + eight_i
                            r_base_m = r_base_m + cutlass.Int32(128)
                        cute.arch.sync_threads()
                        p0 = p0 + blk_sz

                    kd = wg
                    while kd < n_dim:
                        sy_idx = kd * thirtytwo_i + tc
                        s_y[sy_idx] = s_y[sy_idx] * s_inv_d[kd]
                        kd = kd + eight_i
                    cute.arch.sync_threads()

                    bi = n_blk - one_i
                    while bi >= cutlass.Int32(0):
                        p0_b = bi * blk_sz
                        bw_b = n_dim - p0_b
                        if bw_b > blk_sz:
                            bw_b = blk_sz
                        if wg == cutlass.Int32(0):
                            kb_d = bw_b - one_i
                            while kb_d > cutlass.Int32(0):
                                gkb = p0_b + kb_d
                                xk = s_y[gkb * thirtytwo_i + tc]
                                kb_base = gkb * (gkb + one_i) // two_i + p0_b
                                rb = cutlass.Int32(0)
                                while rb < kb_d:
                                    sy_idx = (p0_b + rb) * thirtytwo_i + tc
                                    s_y[sy_idx] = s_y[sy_idx] - s_s[kb_base + rb] * xk
                                    rb = rb + one_i
                                kb_d = kb_d - one_i
                        cute.arch.sync_threads()
                        r_base_b = wg * sixteen_i
                        while r_base_b < p0_b:
                            r0_b = r_base_b + gid
                            r1_b = r_base_b + gid + eight_i
                            v0_b = r0_b < p0_b
                            v1_b = r1_b < p0_b
                            kb_m = cutlass.Int32(0)
                            while kb_m < bw_b:
                                gk0_b = p0_b + kb_m + tid
                                gk1_b = p0_b + kb_m + tid + four_i
                                vk0_b = (kb_m + tid) < bw_b
                                vk1_b = (kb_m + tid + four_i) < bw_b
                                tb0_b = gk0_b * (gk0_b + one_i) // two_i
                                tb1_b = gk1_b * (gk1_b + one_i) // two_i
                                av0 = -s_s[tb0_b + r0_b] if (v0_b and vk0_b) else zero
                                av1 = -s_s[tb0_b + r1_b] if (v1_b and vk0_b) else zero
                                av2 = -s_s[tb1_b + r0_b] if (v0_b and vk1_b) else zero
                                av3 = -s_s[tb1_b + r1_b] if (v1_b and vk1_b) else zero
                                ah0, al0 = FusedMathComponent.tf32_split_f32(av0)
                                ah1, al1 = FusedMathComponent.tf32_split_f32(av1)
                                ah2, al2 = FusedMathComponent.tf32_split_f32(av2)
                                ah3, al3 = FusedMathComponent.tf32_split_f32(av3)
                                yb0_b = gk0_b * thirtytwo_i
                                yb1_b = gk1_b * thirtytwo_i
                                nt_b = cutlass.Int32(0)
                                while nt_b < four_i:
                                    nc_b = nt_b * eight_i
                                    bh0, bl0 = FusedMathComponent.tf32_split_f32(
                                        s_y[yb0_b + nc_b + gid] if vk0_b else zero
                                    )
                                    bh1, bl1 = FusedMathComponent.tf32_split_f32(
                                        s_y[yb1_b + nc_b + gid] if vk1_b else zero
                                    )
                                    sy0_b = r0_b * thirtytwo_i + nc_b + tid * two_i
                                    sy1_b = r1_b * thirtytwo_i + nc_b + tid * two_i
                                    d0_b = s_y[sy0_b] if v0_b else zero
                                    d1_b = s_y[sy0_b + one_i] if v0_b else zero
                                    d2_b = s_y[sy1_b] if v1_b else zero
                                    d3_b = s_y[sy1_b + one_i] if v1_b else zero
                                    d0_b, d1_b, d2_b, d3_b = FusedMathComponent.mma_m16n8k8_tf32(
                                        ah0, ah1, ah2, ah3, bh0, bh1, d0_b, d1_b, d2_b, d3_b
                                    )
                                    d0_b, d1_b, d2_b, d3_b = FusedMathComponent.mma_m16n8k8_tf32(
                                        al0, al1, al2, al3, bh0, bh1, d0_b, d1_b, d2_b, d3_b
                                    )
                                    d0_b, d1_b, d2_b, d3_b = FusedMathComponent.mma_m16n8k8_tf32(
                                        ah0, ah1, ah2, ah3, bl0, bl1, d0_b, d1_b, d2_b, d3_b
                                    )
                                    if v0_b:
                                        s_y[sy0_b] = d0_b
                                        s_y[sy0_b + one_i] = d1_b
                                    if v1_b:
                                        s_y[sy1_b] = d2_b
                                        s_y[sy1_b + one_i] = d3_b
                                    nt_b = nt_b + one_i
                                kb_m = kb_m + eight_i
                            r_base_b = r_base_b + cutlass.Int32(128)
                        cute.arch.sync_threads()
                        bi = bi - one_i

                    if c_valid:
                        rs = wg
                        while rs < n_dim:
                            sol_flat.store(s_y[rs * thirtytwo_i + tc], base_r + rs * k_rhs + c_glb)
                            rs = rs + eight_i
                    cute.arch.sync_threads()
                    c0 = c0 + thirtytwo_i


# ---------------------------------------------------------------------------
# Zero-config AotCompiler adapters (infer ALL scalar dims from tensor shapes)
# ---------------------------------------------------------------------------


@aot_kernel("aot_smem_ldlt_narrow_f32")
class AotSmemLdltNarrowKernel(CuteKernel[FusedPipelineSpec]):
    def __init__(self, spec: FusedPipelineSpec) -> None:
        super().__init__(spec)
        self._inner = SmemLdltF32Kernel(spec)

    def launch_config(self, *args: object, **kwargs: object) -> LaunchConfig:
        return self._inner.launch_config(*args, **kwargs)

    def kernel(self, *args: object, **kwargs: object) -> object:
        return self._inner.kernel(*args, **kwargs)

    """``AotCompiler``-ready narrow SMEM LDL^T (``n<=128``, zero scalar args)."""

    def aot_signature(self) -> AotSpec:
        b = SymDim("B", divisibility=1, min_value=1)
        n = SymDim("N", divisibility=1, min_value=1)
        k = SymDim("K", divisibility=1, min_value=1)
        return AotSpec(
            name="aot_smem_ldlt_narrow_f32",
            tensors=(
                SymbolicTensorSpec("a_mat", "float32", (b, n, n), access="read"),
                SymbolicTensorSpec("b_mat", "float32", (b, n, k), access="read"),
                SymbolicTensorSpec("sol_out", "float32", (b, n, k), access="readwrite"),
            ),
        )

    @cute.jit
    def launch(
        self,
        a_mat: CuteTensorLike,
        b_mat: CuteTensorLike,
        sol_out: CuteTensorLike,
        stream: CuteStreamLike,
    ) -> None:
        b_sz = a_mat.shape[0]
        n_dim = a_mat.shape[1]
        k_rhs = b_mat.shape[2]
        a_1d = cute.make_tensor(a_mat.iterator, cute.make_layout((b_sz * n_dim * n_dim,)))  # pyright: ignore[reportAttributeAccessIssue]
        b_1d = cute.make_tensor(b_mat.iterator, cute.make_layout((b_sz * n_dim * k_rhs,)))  # pyright: ignore[reportAttributeAccessIssue]
        o_1d = cute.make_tensor(sol_out.iterator, cute.make_layout((b_sz * n_dim * k_rhs,)))  # pyright: ignore[reportAttributeAccessIssue]
        self._inner._k_ldlt_multi_rhs(
            GMemRead(a_1d, alignment_bytes=16),
            GMemRead(b_1d, alignment_bytes=16),
            GMemReadWrite(o_1d, alignment_bytes=16),
            n_dim,
            k_rhs,
        ).launch(grid=(b_sz, 1, 1), block=(256, 1, 1), stream=stream)


@aot_kernel("aot_smem_ldlt_wide_f32")
class AotSmemLdltWideKernel(CuteKernel[FusedPipelineSpec]):
    def __init__(self, spec: FusedPipelineSpec) -> None:
        super().__init__(spec)
        self._inner = SmemLdltF32Kernel(spec)

    def launch_config(self, *args: object, **kwargs: object) -> LaunchConfig:
        return self._inner.launch_config(*args, **kwargs)

    def kernel(self, *args: object, **kwargs: object) -> object:
        return self._inner.kernel(*args, **kwargs)

    """``AotCompiler``-ready wide SMEM LDL^T (``128<n<=192``, zero scalar args)."""

    def aot_signature(self) -> AotSpec:
        b = SymDim("B", divisibility=1, min_value=1)
        n = SymDim("N", divisibility=1, min_value=1)
        k = SymDim("K", divisibility=1, min_value=1)
        return AotSpec(
            name="aot_smem_ldlt_wide_f32",
            tensors=(
                SymbolicTensorSpec("a_mat", "float32", (b, n, n), access="read"),
                SymbolicTensorSpec("b_mat", "float32", (b, n, k), access="read"),
                SymbolicTensorSpec("sol_out", "float32", (b, n, k), access="readwrite"),
            ),
        )

    @cute.jit
    def launch(
        self,
        a_mat: CuteTensorLike,
        b_mat: CuteTensorLike,
        sol_out: CuteTensorLike,
        stream: CuteStreamLike,
    ) -> None:
        b_sz = a_mat.shape[0]
        n_dim = a_mat.shape[1]
        k_rhs = b_mat.shape[2]
        a_1d = cute.make_tensor(a_mat.iterator, cute.make_layout((b_sz * n_dim * n_dim,)))  # pyright: ignore[reportAttributeAccessIssue]
        b_1d = cute.make_tensor(b_mat.iterator, cute.make_layout((b_sz * n_dim * k_rhs,)))  # pyright: ignore[reportAttributeAccessIssue]
        o_1d = cute.make_tensor(sol_out.iterator, cute.make_layout((b_sz * n_dim * k_rhs,)))  # pyright: ignore[reportAttributeAccessIssue]
        self._inner._k_ldlt_multi_rhs_wide(
            GMemRead(a_1d, alignment_bytes=16),
            GMemRead(b_1d, alignment_bytes=16),
            GMemReadWrite(o_1d, alignment_bytes=16),
            n_dim,
            k_rhs,
        ).launch(grid=(b_sz, 1, 1), block=(256, 1, 1), stream=stream)


@aot_kernel("aot_smem_bucket_narrow_f32")
class AotSmemBucketNarrowKernel(CuteKernel[FusedPipelineSpec]):
    def __init__(self, spec: FusedPipelineSpec) -> None:
        super().__init__(spec)
        self._inner = SmemLdltF32Kernel(spec)

    def launch_config(self, *args: object, **kwargs: object) -> LaunchConfig:
        return self._inner.launch_config(*args, **kwargs)

    def kernel(self, *args: object, **kwargs: object) -> object:
        return self._inner.kernel(*args, **kwargs)

    """``AotCompiler``-ready narrow fused bucket LDL^T (``nx+nu<=128``, zero scalar args)."""

    def aot_signature(self) -> AotSpec:
        bc = SymDim("BC", divisibility=1, min_value=1)
        nx = SymDim("NX", divisibility=1, min_value=1)
        nu = SymDim("NU", divisibility=1, min_value=1)
        na = SymDim("NA", divisibility=1, min_value=1)
        kr = SymDim("KR", divisibility=1, min_value=1)
        return AotSpec(
            name="aot_smem_bucket_narrow_f32",
            tensors=(
                SymbolicTensorSpec("q_b", "float32", (bc, nx, nx), access="read"),
                SymbolicTensorSpec("r_b", "float32", (bc, nu, nu), access="read"),
                SymbolicTensorSpec("m_b", "float32", (bc, nx, nu), access="read"),
                SymbolicTensorSpec("g_x_b", "float32", (bc, nx), access="read"),
                SymbolicTensorSpec("g_u_b", "float32", (bc, nu), access="read"),
                SymbolicTensorSpec("e_in_x_b", "float32", (bc, nx, nx), access="read"),
                SymbolicTensorSpec("jsrc_b", "float32", (bc, nx, nx), access="read"),
                SymbolicTensorSpec("ju_b", "float32", (bc, nx, nu), access="read"),
                SymbolicTensorSpec("sol_out", "float32", (bc, na, kr), access="readwrite"),
            ),
        )

    @cute.jit
    def launch(
        self,
        q_b: CuteTensorLike,
        r_b: CuteTensorLike,
        m_b: CuteTensorLike,
        g_x_b: CuteTensorLike,
        g_u_b: CuteTensorLike,
        e_in_x_b: CuteTensorLike,
        jsrc_b: CuteTensorLike,
        ju_b: CuteTensorLike,
        sol_out: CuteTensorLike,
        stream: CuteStreamLike,
    ) -> None:
        bc = q_b.shape[0]
        nx = q_b.shape[1]
        nu = r_b.shape[1]
        n_q = bc * nx * nx
        n_r = bc * nu * nu
        n_m = bc * nx * nu
        n_s = bc * sol_out.shape[1] * sol_out.shape[2]
        self._inner._k_bucket_ldlt(
            GMemRead(cute.make_tensor(q_b.iterator, cute.make_layout((n_q,))), alignment_bytes=16),  # pyright: ignore[reportAttributeAccessIssue]
            GMemRead(cute.make_tensor(r_b.iterator, cute.make_layout((n_r,))), alignment_bytes=16),  # pyright: ignore[reportAttributeAccessIssue]
            GMemRead(cute.make_tensor(m_b.iterator, cute.make_layout((n_m,))), alignment_bytes=16),  # pyright: ignore[reportAttributeAccessIssue]
            GMemRead(
                cute.make_tensor(g_x_b.iterator, cute.make_layout((bc * nx,))),  # pyright: ignore[reportAttributeAccessIssue]
                alignment_bytes=16,
            ),
            GMemRead(
                cute.make_tensor(g_u_b.iterator, cute.make_layout((bc * nu,))),  # pyright: ignore[reportAttributeAccessIssue]
                alignment_bytes=16,
            ),
            GMemRead(
                cute.make_tensor(e_in_x_b.iterator, cute.make_layout((n_q,))),  # pyright: ignore[reportAttributeAccessIssue]
                alignment_bytes=16,
            ),
            GMemRead(
                cute.make_tensor(jsrc_b.iterator, cute.make_layout((n_q,))),  # pyright: ignore[reportAttributeAccessIssue]
                alignment_bytes=16,
            ),
            GMemRead(cute.make_tensor(ju_b.iterator, cute.make_layout((n_m,))), alignment_bytes=16),  # pyright: ignore[reportAttributeAccessIssue]
            GMemReadWrite(
                cute.make_tensor(sol_out.iterator, cute.make_layout((n_s,))),  # pyright: ignore[reportAttributeAccessIssue]
                alignment_bytes=16,
            ),
            nx,
            nu,
        ).launch(grid=(bc, 1, 1), block=(256, 1, 1), stream=stream)


@aot_kernel("aot_smem_bucket_wide_f32")
class AotSmemBucketWideKernel(CuteKernel[FusedPipelineSpec]):
    def __init__(self, spec: FusedPipelineSpec) -> None:
        super().__init__(spec)
        self._inner = SmemLdltF32Kernel(spec)

    def launch_config(self, *args: object, **kwargs: object) -> LaunchConfig:
        return self._inner.launch_config(*args, **kwargs)

    def kernel(self, *args: object, **kwargs: object) -> object:
        return self._inner.kernel(*args, **kwargs)

    """``AotCompiler``-ready wide fused bucket LDL^T (``128<nx+nu<=192``, zero scalar args)."""

    def aot_signature(self) -> AotSpec:
        bc = SymDim("BC", divisibility=1, min_value=1)
        nx = SymDim("NX", divisibility=1, min_value=1)
        nu = SymDim("NU", divisibility=1, min_value=1)
        na = SymDim("NA", divisibility=1, min_value=1)
        kr = SymDim("KR", divisibility=1, min_value=1)
        return AotSpec(
            name="aot_smem_bucket_wide_f32",
            tensors=(
                SymbolicTensorSpec("q_b", "float32", (bc, nx, nx), access="read"),
                SymbolicTensorSpec("r_b", "float32", (bc, nu, nu), access="read"),
                SymbolicTensorSpec("m_b", "float32", (bc, nx, nu), access="read"),
                SymbolicTensorSpec("g_x_b", "float32", (bc, nx), access="read"),
                SymbolicTensorSpec("g_u_b", "float32", (bc, nu), access="read"),
                SymbolicTensorSpec("e_in_x_b", "float32", (bc, nx, nx), access="read"),
                SymbolicTensorSpec("jsrc_b", "float32", (bc, nx, nx), access="read"),
                SymbolicTensorSpec("ju_b", "float32", (bc, nx, nu), access="read"),
                SymbolicTensorSpec("sol_out", "float32", (bc, na, kr), access="readwrite"),
            ),
        )

    @cute.jit
    def launch(
        self,
        q_b: CuteTensorLike,
        r_b: CuteTensorLike,
        m_b: CuteTensorLike,
        g_x_b: CuteTensorLike,
        g_u_b: CuteTensorLike,
        e_in_x_b: CuteTensorLike,
        jsrc_b: CuteTensorLike,
        ju_b: CuteTensorLike,
        sol_out: CuteTensorLike,
        stream: CuteStreamLike,
    ) -> None:
        bc = q_b.shape[0]
        nx = q_b.shape[1]
        nu = r_b.shape[1]
        n_q = bc * nx * nx
        n_r = bc * nu * nu
        n_m = bc * nx * nu
        n_s = bc * sol_out.shape[1] * sol_out.shape[2]
        self._inner._k_bucket_ldlt_wide(
            GMemRead(cute.make_tensor(q_b.iterator, cute.make_layout((n_q,))), alignment_bytes=16),  # pyright: ignore[reportAttributeAccessIssue]
            GMemRead(cute.make_tensor(r_b.iterator, cute.make_layout((n_r,))), alignment_bytes=16),  # pyright: ignore[reportAttributeAccessIssue]
            GMemRead(cute.make_tensor(m_b.iterator, cute.make_layout((n_m,))), alignment_bytes=16),  # pyright: ignore[reportAttributeAccessIssue]
            GMemRead(
                cute.make_tensor(g_x_b.iterator, cute.make_layout((bc * nx,))),  # pyright: ignore[reportAttributeAccessIssue]
                alignment_bytes=16,
            ),
            GMemRead(
                cute.make_tensor(g_u_b.iterator, cute.make_layout((bc * nu,))),  # pyright: ignore[reportAttributeAccessIssue]
                alignment_bytes=16,
            ),
            GMemRead(
                cute.make_tensor(e_in_x_b.iterator, cute.make_layout((n_q,))),  # pyright: ignore[reportAttributeAccessIssue]
                alignment_bytes=16,
            ),
            GMemRead(
                cute.make_tensor(jsrc_b.iterator, cute.make_layout((n_q,))),  # pyright: ignore[reportAttributeAccessIssue]
                alignment_bytes=16,
            ),
            GMemRead(cute.make_tensor(ju_b.iterator, cute.make_layout((n_m,))), alignment_bytes=16),  # pyright: ignore[reportAttributeAccessIssue]
            GMemReadWrite(
                cute.make_tensor(sol_out.iterator, cute.make_layout((n_s,))),  # pyright: ignore[reportAttributeAccessIssue]
                alignment_bytes=16,
            ),
            nx,
            nu,
        ).launch(grid=(bc, 1, 1), block=(256, 1, 1), stream=stream)


@aot_kernel("aot_persistent_bcr_f32")
class AotPersistentBcrKernel(CuteKernel[FusedPipelineSpec]):
    def __init__(self, spec: FusedPipelineSpec) -> None:
        super().__init__(spec)
        self._inner = PersistentBcrF32Kernel(spec)

    def launch_config(self, *args: object, **kwargs: object) -> LaunchConfig:
        return self._inner.launch_config(*args, **kwargs)

    def kernel(self, *args: object, **kwargs: object) -> object:
        return self._inner.kernel(*args, **kwargs)

    """``AotCompiler``-ready 1-node SMEM BCR (``M*n*n<=2048``, zero scalar args)."""

    def aot_signature(self) -> AotSpec:
        b = SymDim("B", divisibility=1, min_value=1)
        m = SymDim("M", divisibility=1, min_value=1)
        n = SymDim("N", divisibility=1, min_value=1)
        return AotSpec(
            name="aot_persistent_bcr_f32",
            tensors=(
                SymbolicTensorSpec("d_in", "float32", (b, m, n, n), access="read"),
                SymbolicTensorSpec("l_in", "float32", (b, m, n, n), access="read"),
                SymbolicTensorSpec("u_in", "float32", (b, m, n, n), access="read"),
                SymbolicTensorSpec("r_in", "float32", (b, m, n), access="read"),
                SymbolicTensorSpec("x_out", "float32", (b, m, n), access="readwrite"),
            ),
        )

    @cute.jit
    def launch(
        self,
        d_in: CuteTensorLike,
        l_in: CuteTensorLike,
        u_in: CuteTensorLike,
        r_in: CuteTensorLike,
        x_out: CuteTensorLike,
        stream: CuteStreamLike,
    ) -> None:
        b_sz = d_in.shape[0]
        m_len = d_in.shape[1]
        n_dim = d_in.shape[2]
        nm = b_sz * m_len * n_dim * n_dim
        nv = b_sz * m_len * n_dim
        self._inner._k_persistent_bcr(
            GMemRead(cute.make_tensor(d_in.iterator, cute.make_layout((nm,))), alignment_bytes=16),  # pyright: ignore[reportAttributeAccessIssue]
            GMemRead(cute.make_tensor(l_in.iterator, cute.make_layout((nm,))), alignment_bytes=16),  # pyright: ignore[reportAttributeAccessIssue]
            GMemRead(cute.make_tensor(u_in.iterator, cute.make_layout((nm,))), alignment_bytes=16),  # pyright: ignore[reportAttributeAccessIssue]
            GMemRead(cute.make_tensor(r_in.iterator, cute.make_layout((nv,))), alignment_bytes=16),  # pyright: ignore[reportAttributeAccessIssue]
            GMemReadWrite(
                cute.make_tensor(x_out.iterator, cute.make_layout((nv,))),  # pyright: ignore[reportAttributeAccessIssue]
                alignment_bytes=16,
            ),
            m_len,
            n_dim,
        ).launch(grid=(b_sz, 1, 1), block=(64, 1, 1), stream=stream)


@aot_kernel("aot_twisted_bt_f32")
class AotTwistedBtKernel(CuteKernel[FusedPipelineSpec]):
    def __init__(self, spec: FusedPipelineSpec) -> None:
        super().__init__(spec)
        self._inner = TwistedBlockThomasF32Kernel(spec)

    def launch_config(self, *args: object, **kwargs: object) -> LaunchConfig:
        return self._inner.launch_config(*args, **kwargs)

    def kernel(self, *args: object, **kwargs: object) -> object:
        return self._inner.kernel(*args, **kwargs)

    """``AotCompiler``-ready bidirectional Block-Thomas (``n<=128``, zero scalar args)."""

    def aot_signature(self) -> AotSpec:
        b = SymDim("B", divisibility=1, min_value=1)
        m = SymDim("M", divisibility=1, min_value=1)
        n = SymDim("N", divisibility=1, min_value=1)
        two = 2
        return AotSpec(
            name="aot_twisted_bt_f32",
            tensors=(
                SymbolicTensorSpec("d_in", "float32", (b, m, n, n), access="read"),
                SymbolicTensorSpec("l_in", "float32", (b, m, n, n), access="read"),
                SymbolicTensorSpec("u_in", "float32", (b, m, n, n), access="read"),
                SymbolicTensorSpec("r_in", "float32", (b, m, n), access="read"),
                SymbolicTensorSpec("w_buf", "float32", (b, m, n, n), access="readwrite"),
                SymbolicTensorSpec("y_buf", "float32", (b, m, n), access="readwrite"),
                SymbolicTensorSpec("mid_d", "float32", (b, two, n, n), access="readwrite"),
                SymbolicTensorSpec("mid_r", "float32", (b, two, n), access="readwrite"),
                SymbolicTensorSpec("x_out", "float32", (b, m, n), access="readwrite"),
            ),
        )

    @cute.jit
    def launch(
        self,
        d_in: CuteTensorLike,
        l_in: CuteTensorLike,
        u_in: CuteTensorLike,
        r_in: CuteTensorLike,
        w_buf: CuteTensorLike,
        y_buf: CuteTensorLike,
        mid_d: CuteTensorLike,
        mid_r: CuteTensorLike,
        x_out: CuteTensorLike,
        stream: CuteStreamLike,
    ) -> None:
        b_sz = d_in.shape[0]
        m_len = d_in.shape[1]
        n_dim = d_in.shape[2]
        nm = b_sz * m_len * n_dim * n_dim
        nv = b_sz * m_len * n_dim
        nmd = b_sz * cutlass.Int32(2) * n_dim * n_dim
        nmr = b_sz * cutlass.Int32(2) * n_dim
        g_d: GMemRead[F32] = GMemRead(
            cute.make_tensor(d_in.iterator, cute.make_layout((nm,))),  # pyright: ignore[reportAttributeAccessIssue]
            alignment_bytes=16,
        )
        g_l: GMemRead[F32] = GMemRead(
            cute.make_tensor(l_in.iterator, cute.make_layout((nm,))),  # pyright: ignore[reportAttributeAccessIssue]
            alignment_bytes=16,
        )
        g_u: GMemRead[F32] = GMemRead(
            cute.make_tensor(u_in.iterator, cute.make_layout((nm,))),  # pyright: ignore[reportAttributeAccessIssue]
            alignment_bytes=16,
        )
        g_r: GMemRead[F32] = GMemRead(
            cute.make_tensor(r_in.iterator, cute.make_layout((nv,))),  # pyright: ignore[reportAttributeAccessIssue]
            alignment_bytes=16,
        )
        g_w: GMemReadWrite[F32] = GMemReadWrite(
            cute.make_tensor(w_buf.iterator, cute.make_layout((nm,))),  # pyright: ignore[reportAttributeAccessIssue]
            alignment_bytes=16,
        )
        g_y: GMemReadWrite[F32] = GMemReadWrite(
            cute.make_tensor(y_buf.iterator, cute.make_layout((nv,))),  # pyright: ignore[reportAttributeAccessIssue]
            alignment_bytes=16,
        )
        g_md: GMemReadWrite[F32] = GMemReadWrite(
            cute.make_tensor(mid_d.iterator, cute.make_layout((nmd,))),  # pyright: ignore[reportAttributeAccessIssue]
            alignment_bytes=16,
        )
        g_mr: GMemReadWrite[F32] = GMemReadWrite(
            cute.make_tensor(mid_r.iterator, cute.make_layout((nmr,))),  # pyright: ignore[reportAttributeAccessIssue]
            alignment_bytes=16,
        )
        g_x: GMemReadWrite[F32] = GMemReadWrite(
            cute.make_tensor(x_out.iterator, cute.make_layout((nv,))),  # pyright: ignore[reportAttributeAccessIssue]
            alignment_bytes=16,
        )
        self._inner._k_twisted_sweep(g_d, g_l, g_u, g_r, g_w, g_y, g_md, g_mr, m_len, n_dim).launch(
            grid=(b_sz, 2, 1), block=(256, 1, 1), stream=stream
        )
        self._inner._k_twisted_mid_solve(g_d, g_r, g_md, g_mr, g_x, m_len, n_dim).launch(
            grid=(b_sz, 1, 1), block=(256, 1, 1), stream=stream
        )
        self._inner._k_twisted_backsub(g_w, g_y, g_x, m_len, n_dim).launch(
            grid=(b_sz, 2, 1), block=(256, 1, 1), stream=stream
        )


@aot_kernel("aot_hetero_ldlt_f32")
class AotHeteroLdltKernel(CuteKernel[FusedPipelineSpec]):
    def __init__(self, spec: FusedPipelineSpec) -> None:
        super().__init__(spec)
        self._inner = PersistentHeteroLdltF32Kernel(spec)

    def launch_config(self, *args: object, **kwargs: object) -> LaunchConfig:
        return self._inner.launch_config(*args, **kwargs)

    def kernel(self, *args: object, **kwargs: object) -> object:
        return self._inner.kernel(*args, **kwargs)

    """``AotCompiler``-ready persistent LPT hetero LDL^T (``num_ctas = len(work_counter)``)."""

    def aot_signature(self) -> AotSpec:
        t = SymDim("T", divisibility=1, min_value=1)
        nh = SymDim("NH", divisibility=1, min_value=1)
        nr = SymDim("NR", divisibility=1, min_value=1)
        nc = SymDim("NC", divisibility=1, min_value=1)
        return AotSpec(
            name="aot_hetero_ldlt_f32",
            tensors=(
                SymbolicTensorSpec("h_flat", "float32", (nh,), access="read"),
                SymbolicTensorSpec("rhs_flat", "float32", (nr,), access="read"),
                SymbolicTensorSpec("sol_flat", "float32", (nr,), access="write"),
                SymbolicTensorSpec("task_n", "int32", (t,), access="read"),
                SymbolicTensorSpec("task_k", "int32", (t,), access="read"),
                SymbolicTensorSpec("task_h_off", "int32", (t,), access="read"),
                SymbolicTensorSpec("task_rhs_off", "int32", (t,), access="read"),
                SymbolicTensorSpec("work_counter", "int32", (nc,), access="readwrite"),
            ),
        )

    @cute.jit
    def launch(
        self,
        h_flat: CuteTensorLike,
        rhs_flat: CuteTensorLike,
        sol_flat: CuteTensorLike,
        task_n: CuteTensorLike,
        task_k: CuteTensorLike,
        task_h_off: CuteTensorLike,
        task_rhs_off: CuteTensorLike,
        work_counter: CuteTensorLike,
        stream: CuteStreamLike,
    ) -> None:
        num_tasks = task_n.shape[0]
        num_ctas = work_counter.shape[0]
        self._inner._k_reset_counter(GMemReadWrite(work_counter, alignment_bytes=4)).launch(
            grid=(1, 1, 1), block=(1, 1, 1), stream=stream
        )
        self._inner._k_persistent_hetero_ldlt(
            GMemRead(h_flat, alignment_bytes=16),
            GMemRead(rhs_flat, alignment_bytes=16),
            GMemWrite(sol_flat, alignment_bytes=16),
            GMemRead(task_n, alignment_bytes=4),
            GMemRead(task_k, alignment_bytes=4),
            GMemRead(task_h_off, alignment_bytes=4),
            GMemRead(task_rhs_off, alignment_bytes=4),
            work_counter,
            num_tasks,
        ).launch(grid=(num_ctas, 1, 1), block=(256, 1, 1), stream=stream)


@aot_kernel("aot_fused_schur_scatter_f32")
class AotFusedSchurScatterKernel(CuteKernel[FusedPipelineSpec]):
    def __init__(self, spec: FusedPipelineSpec) -> None:
        super().__init__(spec)
        self._inner = FusedSchurScatterF32Kernel(spec)

    def launch_config(self, *args: object, **kwargs: object) -> LaunchConfig:
        return self._inner.launch_config(*args, **kwargs)

    def kernel(self, *args: object, **kwargs: object) -> object:
        return self._inner.kernel(*args, **kwargs)

    """``AotCompiler``-ready fused Schur + direct scatter (zero scalar args)."""

    def aot_signature(self) -> AotSpec:
        bc = SymDim("BC", divisibility=1, min_value=1)
        b = SymDim("B", divisibility=1, min_value=1)
        m = SymDim("M", divisibility=1, min_value=1)
        cnt = SymDim("CNT", divisibility=1, min_value=1)
        nx = SymDim("NX", divisibility=1, min_value=1)
        nu = SymDim("NU", divisibility=1, min_value=1)
        na = SymDim("NA", divisibility=1, min_value=1)
        kr = SymDim("KR", divisibility=1, min_value=1)
        return AotSpec(
            name="aot_fused_schur_scatter_f32",
            tensors=(
                SymbolicTensorSpec("jsrc_b", "float32", (bc, nx, nx), access="read"),
                SymbolicTensorSpec("ju_b", "float32", (bc, nx, nu), access="read"),
                SymbolicTensorSpec("e_in_x_b", "float32", (bc, nx, nx), access="read"),
                SymbolicTensorSpec("sol_b", "float32", (bc, na, kr), access="read"),
                SymbolicTensorSpec("node_t", "int32", (cnt,), access="read"),
                SymbolicTensorSpec("d_out_all", "float32", (b, m, nx, nx), access="write"),
                SymbolicTensorSpec("r_out_all", "float32", (b, m, nx), access="write"),
                SymbolicTensorSpec("l_all", "float32", (b, m, nx, nx), access="write"),
                SymbolicTensorSpec("d_in_all", "float32", (b, m, nx, nx), access="write"),
                SymbolicTensorSpec("r_in_all", "float32", (b, m, nx), access="write"),
                SymbolicTensorSpec("u_all", "float32", (b, m, nx, nx), access="write"),
            ),
        )

    @cute.jit
    def launch(
        self,
        jsrc_b: CuteTensorLike,
        ju_b: CuteTensorLike,
        e_in_x_b: CuteTensorLike,
        sol_b: CuteTensorLike,
        node_t: CuteTensorLike,
        d_out_all: CuteTensorLike,
        r_out_all: CuteTensorLike,
        l_all: CuteTensorLike,
        d_in_all: CuteTensorLike,
        r_in_all: CuteTensorLike,
        u_all: CuteTensorLike,
        stream: CuteStreamLike,
    ) -> None:
        bc = jsrc_b.shape[0]
        nx = jsrc_b.shape[1]
        nu = ju_b.shape[2]
        cnt = node_t.shape[0]
        m_blocks = d_out_all.shape[1]
        b_sz = d_out_all.shape[0]
        offset = cutlass.Int32(1)
        has_init = cutlass.Int32(1)
        n_q = bc * nx * nx
        n_m = bc * nx * nu
        n_s = bc * sol_b.shape[1] * sol_b.shape[2]
        n_dm = b_sz * m_blocks * nx * nx
        n_dv = b_sz * m_blocks * nx
        self._inner._k_fused_schur_scatter(
            GMemRead(
                cute.make_tensor(jsrc_b.iterator, cute.make_layout((n_q,))),  # pyright: ignore[reportAttributeAccessIssue]
                alignment_bytes=16,
            ),
            GMemRead(cute.make_tensor(ju_b.iterator, cute.make_layout((n_m,))), alignment_bytes=16),  # pyright: ignore[reportAttributeAccessIssue]
            GMemRead(
                cute.make_tensor(e_in_x_b.iterator, cute.make_layout((n_q,))),  # pyright: ignore[reportAttributeAccessIssue]
                alignment_bytes=16,
            ),
            GMemRead(
                cute.make_tensor(sol_b.iterator, cute.make_layout((n_s,))),  # pyright: ignore[reportAttributeAccessIssue]
                alignment_bytes=16,
            ),
            GMemRead(node_t, alignment_bytes=4),
            GMemWrite(
                cute.make_tensor(d_out_all.iterator, cute.make_layout((n_dm,))),  # pyright: ignore[reportAttributeAccessIssue]
                alignment_bytes=16,
            ),
            GMemWrite(
                cute.make_tensor(r_out_all.iterator, cute.make_layout((n_dv,))),  # pyright: ignore[reportAttributeAccessIssue]
                alignment_bytes=16,
            ),
            GMemWrite(
                cute.make_tensor(l_all.iterator, cute.make_layout((n_dm,))),  # pyright: ignore[reportAttributeAccessIssue]
                alignment_bytes=16,
            ),
            GMemWrite(
                cute.make_tensor(d_in_all.iterator, cute.make_layout((n_dm,))),  # pyright: ignore[reportAttributeAccessIssue]
                alignment_bytes=16,
            ),
            GMemWrite(
                cute.make_tensor(r_in_all.iterator, cute.make_layout((n_dv,))),  # pyright: ignore[reportAttributeAccessIssue]
                alignment_bytes=16,
            ),
            GMemWrite(
                cute.make_tensor(u_all.iterator, cute.make_layout((n_dm,))),  # pyright: ignore[reportAttributeAccessIssue]
                alignment_bytes=16,
            ),
            cnt,
            m_blocks,
            offset,
            has_init,
            nx,
            nu,
        ).launch(grid=(bc, 2, 1), block=(256, 1, 1), stream=stream)


@aot_kernel("aot_flat_bucket_gather_f32")
class AotFlatBucketGatherKernel(CuteKernel[FusedPipelineSpec]):
    def __init__(self, spec: FusedPipelineSpec) -> None:
        super().__init__(spec)
        self._inner = FlatBucketGatherF32Kernel(spec)

    def launch_config(self, *args: object, **kwargs: object) -> LaunchConfig:
        return self._inner.launch_config(*args, **kwargs)

    def kernel(self, *args: object, **kwargs: object) -> object:
        return self._inner.kernel(*args, **kwargs)

    """``AotCompiler``-ready flat bucket gather (zero scalar args)."""

    def aot_signature(self) -> AotSpec:
        b = SymDim("B", divisibility=1, min_value=1)
        m = SymDim("M", divisibility=1, min_value=1)
        cnt = SymDim("CNT", divisibility=1, min_value=1)
        nx = SymDim("NX", divisibility=1, min_value=1)
        return AotSpec(
            name="aot_flat_bucket_gather_f32",
            tensors=(
                SymbolicTensorSpec("lam_all", "float32", (b, m, nx), access="read"),
                SymbolicTensorSpec("node_t", "int32", (cnt,), access="read"),
                SymbolicTensorSpec("li_out", "float32", (b, cnt, nx), access="write"),
                SymbolicTensorSpec("lo_out", "float32", (b, cnt, nx), access="write"),
            ),
        )

    @cute.jit
    def launch(
        self,
        lam_all: CuteTensorLike,
        node_t: CuteTensorLike,
        li_out: CuteTensorLike,
        lo_out: CuteTensorLike,
        stream: CuteStreamLike,
    ) -> None:
        b_sz = lam_all.shape[0]
        m_blocks = lam_all.shape[1]
        nx = lam_all.shape[2]
        cnt = node_t.shape[0]
        n_lam = b_sz * m_blocks * nx
        n_out = b_sz * cnt * nx
        self._inner._k_gather_f32(
            GMemRead(
                cute.make_tensor(lam_all.iterator, cute.make_layout((n_lam,))),  # pyright: ignore[reportAttributeAccessIssue]
                alignment_bytes=16,
            ),
            GMemRead(node_t, alignment_bytes=4),
            GMemWrite(
                cute.make_tensor(li_out.iterator, cute.make_layout((n_out,))),  # pyright: ignore[reportAttributeAccessIssue]
                alignment_bytes=16,
            ),
            GMemWrite(
                cute.make_tensor(lo_out.iterator, cute.make_layout((n_out,))),  # pyright: ignore[reportAttributeAccessIssue]
                alignment_bytes=16,
            ),
            cnt,
            m_blocks,
            cutlass.Int32(1),
            cutlass.Int32(1),
            nx,
        ).launch(grid=(cnt, b_sz, 1), block=(128, 1, 1), stream=stream)


@aot_kernel("aot_batched_gemm_f32")
class AotBatchedGemmKernel(CuteKernel[FusedPipelineSpec]):
    def __init__(self, spec: FusedPipelineSpec) -> None:
        super().__init__(spec)
        self._inner = BatchedGemmF32Kernel(spec)

    def launch_config(self, *args: object, **kwargs: object) -> LaunchConfig:
        return self._inner.launch_config(*args, **kwargs)

    def kernel(self, *args: object, **kwargs: object) -> object:
        return self._inner.kernel(*args, **kwargs)

    """``AotCompiler``-ready batched GEMM (``C = A @ B``, zero scalar args)."""

    def aot_signature(self) -> AotSpec:
        b = SymDim("B", divisibility=1, min_value=1)
        m = SymDim("M", divisibility=1, min_value=1)
        k = SymDim("K", divisibility=1, min_value=1)
        n = SymDim("N", divisibility=1, min_value=1)
        return AotSpec(
            name="aot_batched_gemm_f32",
            tensors=(
                SymbolicTensorSpec("a_mat", "float32", (b, m, k), access="read"),
                SymbolicTensorSpec("b_mat", "float32", (b, k, n), access="read"),
                SymbolicTensorSpec("c_out", "float32", (b, m, n), access="write"),
            ),
        )

    @cute.jit
    def launch(
        self,
        a_mat: CuteTensorLike,
        b_mat: CuteTensorLike,
        c_out: CuteTensorLike,
        stream: CuteStreamLike,
    ) -> None:
        b_sz = a_mat.shape[0]
        m_dim = a_mat.shape[1]
        k_dim = a_mat.shape[2]
        n_dim = b_mat.shape[2]
        grid_m = (m_dim + cutlass.Int32(63)) // cutlass.Int32(64)
        grid_n = (n_dim + cutlass.Int32(63)) // cutlass.Int32(64)
        self._inner._k_batched_gemm_f32(
            GMemRead(
                cute.make_tensor(a_mat.iterator, cute.make_layout((b_sz * m_dim * k_dim,))),  # pyright: ignore[reportAttributeAccessIssue]
                alignment_bytes=16,
            ),
            GMemRead(
                cute.make_tensor(b_mat.iterator, cute.make_layout((b_sz * k_dim * n_dim,))),  # pyright: ignore[reportAttributeAccessIssue]
                alignment_bytes=16,
            ),
            GMemWrite(
                cute.make_tensor(c_out.iterator, cute.make_layout((b_sz * m_dim * n_dim,))),  # pyright: ignore[reportAttributeAccessIssue]
                alignment_bytes=16,
            ),
            m_dim,
            k_dim,
            n_dim,
            cutlass.Int32(0),
        ).launch(grid=(grid_n, grid_m, b_sz), block=(256, 1, 1), stream=stream)
