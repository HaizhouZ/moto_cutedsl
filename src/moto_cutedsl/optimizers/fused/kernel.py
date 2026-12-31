"""Three unified fused/persistent CuTe DSL kernels (ZERO size-based specialization).

1. ``NodeParallelFusedKernel`` — fused node/edge residuals, complementarity, & condensation.
2. ``PersistentBcrFactorSolveKernel`` — unified single-kernel batched ``LU -> Forward -> Back``
   solver in ``FP32`` (paired with fixed-iteration ``IterativeRefinement`` on the host/graph).
3. ``TailStateMachineFusedKernel`` — fused masked in-place ``(y, lam, s, z, mu)`` update
   + branchless device ``status_flag`` transition (``0=run, 1=conv, 2=resto, 3=infeas``).
"""

from __future__ import annotations

from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel
from kCuteDSL.core import CuteKernel, GMemRead, GMemReadWrite, GMemWrite, LaunchConfig
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, F64, I32, CuteStreamLike, CuteTensorLike, IndexLike

from moto_cutedsl.optimizers.fused.components import FusedMathComponent
from moto_cutedsl.optimizers.fused.spec import FusedPipelineSpec


@aot_kernel("node_parallel_fused")
class NodeParallelFusedKernel(CuteKernel[FusedPipelineSpec]):
    """Kernel #1: Fused per-element inequality residual, barrier, and condensation prep."""

    @classmethod
    def default_spec(cls) -> FusedPipelineSpec:
        return FusedPipelineSpec()

    def aot_signature(self) -> AotSpec:
        n_ineq = SymDim("B_N_ineq", divisibility=1, min_value=1)
        batch = SymDim("B", divisibility=1, min_value=1)
        return AotSpec(
            name="node_parallel_fused",
            tensors=(
                SymbolicTensorSpec("c_ineq", "float32", (n_ineq,), access="read"),
                SymbolicTensorSpec("slacks", "float32", (n_ineq,), access="read"),
                SymbolicTensorSpec("duals_ineq", "float32", (n_ineq,), access="read"),
                SymbolicTensorSpec("barrier_mu", "float32", (batch,), access="read"),
                SymbolicTensorSpec("out_rp", "float32", (n_ineq,), access="write"),
                SymbolicTensorSpec("out_rc", "float32", (n_ineq,), access="write"),
                SymbolicTensorSpec("out_sigma", "float32", (n_ineq,), access="write"),
                SymbolicTensorSpec("out_rhs_in", "float32", (n_ineq,), access="write"),
            ),
        )

    def launch_config(self, n: int) -> LaunchConfig:
        if n <= 0:
            raise ValueError("n must be positive")
        threads = self.spec.block_size
        blocks = (n + threads - 1) // threads
        return LaunchConfig(grid=(blocks, 1, 1), block=(threads, 1, 1), smem_bytes=0)

    @cute.jit
    def launch(
        self,
        c_ineq: CuteTensorLike,
        slacks: CuteTensorLike,
        duals_ineq: CuteTensorLike,
        barrier_mu: CuteTensorLike,
        out_rp: CuteTensorLike,
        out_rc: CuteTensorLike,
        out_sigma: CuteTensorLike,
        out_rhs_in: CuteTensorLike,
        batch_size: IndexLike,
        n_ineq: IndexLike,
        stream: CuteStreamLike,
    ) -> None:
        g_c: GMemRead[F32] = GMemRead(c_ineq, alignment_bytes=16)
        g_s: GMemRead[F32] = GMemRead(slacks, alignment_bytes=16)
        g_z: GMemRead[F32] = GMemRead(duals_ineq, alignment_bytes=16)
        g_mu: GMemRead[F32] = GMemRead(barrier_mu, alignment_bytes=16)
        g_rp: GMemWrite[F32] = GMemWrite(out_rp, alignment_bytes=16)
        g_rc: GMemWrite[F32] = GMemWrite(out_rc, alignment_bytes=16)
        g_sig: GMemWrite[F32] = GMemWrite(out_sigma, alignment_bytes=16)
        g_rhs: GMemWrite[F32] = GMemWrite(out_rhs_in, alignment_bytes=16)

        total = batch_size * n_ineq
        threads = self.spec.block_size
        blocks = (total + threads - 1) // threads
        self.kernel(g_c, g_s, g_z, g_mu, g_rp, g_rc, g_sig, g_rhs, total, n_ineq).launch(
            grid=(blocks, 1, 1),
            block=(threads, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        c_ineq: GMemRead[F32],
        slacks: GMemRead[F32],
        duals_ineq: GMemRead[F32],
        barrier_mu: GMemRead[F32],
        out_rp: GMemWrite[F32],
        out_rc: GMemWrite[F32],
        out_sigma: GMemWrite[F32],
        out_rhs_in: GMemWrite[F32],
        total: IndexLike,
        n_ineq: IndexLike,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        bdim, _, _ = cute.arch.block_dim()
        gid = bidx * bdim + tidx

        if gid < total:
            b_idx = gid // n_ineq
            eps = cutlass.Float32(1e-12)
            c_v = cutlass.Float32(c_ineq.load(gid))
            s_raw = cutlass.Float32(slacks.load(gid))
            s_v = s_raw
            if s_v < eps:
                s_v = eps
            z_raw = cutlass.Float32(duals_ineq.load(gid))
            z_v = z_raw
            if z_v < eps:
                z_v = eps
            mu_v = cutlass.Float32(barrier_mu.load(b_idx))

            rp = c_v + s_v
            rc = s_v * z_v - mu_v
            sigma = z_v / s_v
            rhs_in = (z_v * rp - rc) / s_v

            out_rp.store(rp, gid)
            out_rc.store(rc, gid)
            out_sigma.store(sigma, gid)
            out_rhs_in.store(rhs_in, gid)


@aot_kernel("persistent_bcr_factor_solve")
class PersistentBcrFactorSolveKernel(CuteKernel[FusedPipelineSpec]):
    """Kernel #2: Unified **blocked right-looking** (`nb = plan.bm`) LU + Solve kernel (FP32).

    Directly consumes ``TileSchedulePlan`` fields from ``self.spec``:
    - ``nb = self.spec.bm`` (panel width — 1 panel for ``nx <= 32``, 2 for ``64``, 4 for ``100``)
    - ``threads = self.spec.num_warps * 32``
    - ``smem_bytes = (stages * (bm * bk + bk * bn) + bm * bn) * 4``
    Executes SMEM-resident diagonal panel LU, parallel TRSM (``L[21], U[12]``),
    **register-accumulated rank-``nb`` Trailing GEMM** (``A[22] -= L[21] @ U[12]``),
    and SMEM-resident column-parallel forward/back substitution with **zero size branches**.
    """

    @classmethod
    def default_spec(cls) -> FusedPipelineSpec:
        return FusedPipelineSpec()

    def aot_signature(self) -> AotSpec:
        mat_dim = SymDim("B_N_N", divisibility=1, min_value=1)
        vec_dim = SymDim("B_N", divisibility=1, min_value=1)
        return AotSpec(
            name="persistent_bcr_factor_solve",
            tensors=(
                SymbolicTensorSpec("lu_mat", "float32", (mat_dim,), access="readwrite"),
                SymbolicTensorSpec("rhs_sol", "float32", (vec_dim,), access="readwrite"),
            ),
        )

    def launch_config(self, n: int) -> LaunchConfig:
        if n <= 0:
            raise ValueError("n must be positive")
        threads = self.spec.num_warps * 32
        smem_bytes = (
            self.spec.stages * (self.spec.bm * self.spec.bk + self.spec.bk * self.spec.bn)
            + self.spec.bm * self.spec.bn
        ) * 4
        return LaunchConfig(grid=(n, 1, 1), block=(threads, 1, 1), smem_bytes=smem_bytes)

    @cute.jit
    def launch(
        self,
        lu_mat: CuteTensorLike,
        rhs_sol: CuteTensorLike,
        batch_size: IndexLike,
        n: IndexLike,
        stream: CuteStreamLike,
    ) -> None:
        g_mat: GMemReadWrite[F32] = GMemReadWrite(lu_mat, alignment_bytes=16)
        g_rhs: GMemReadWrite[F32] = GMemReadWrite(rhs_sol, alignment_bytes=16)
        threads = self.spec.num_warps * 32
        self.kernel(g_mat, g_rhs, n).launch(
            grid=(batch_size, 1, 1),
            block=(threads, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        lu_mat: GMemReadWrite[F32],
        rhs_sol: GMemReadWrite[F32],
        n: IndexLike,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        bdim, _, _ = cute.arch.block_dim()

        # Plan-derived SMEM buffers via SmemAllocator (outside all dynamic loops).
        nb = self.spec.bm
        smem_cap = self.spec.bm * self.spec.bn
        rhs_cap = 2048 if smem_cap < 2048 else smem_cap
        smem = cutlass.utils.SmemAllocator()
        smem_layout = cute.make_layout((smem_cap,))
        rhs_layout = cute.make_layout((rhs_cap,))
        s_panel = smem.allocate_tensor(cutlass.Float32, smem_layout, 16)
        s_rhs = smem.allocate_tensor(cutlass.Float32, rhs_layout, 16)

        mat_base = bidx * n * n
        vec_base = bidx * n
        eps = cutlass.Float32(1e-12)

        # 1. Blocked right-looking LU factorization: p = 0, nb, 2*nb, ...
        p = n - n
        while p < n:
            pb = n - p
            if pb > nb:
                pb = nb

            # 1a. Cooperatively load diagonal panel A[p:p+pb, p:p+pb] into SMEM s_panel
            panel_elems = pb * pb
            ld_idx = tidx
            while ld_idx < panel_elems:
                r0 = ld_idx // pb
                c0 = ld_idx - r0 * pb
                s_panel[r0 * nb + c0] = cutlass.Float32(
                    lu_mat.load(mat_base + (p + r0) * n + (p + c0))
                )
                ld_idx = ld_idx + bdim
            cute.arch.sync_threads()

            # 1b. Factorize diagonal panel completely inside SMEM (zero global memory traffic)
            for kk in cutlass.range(pb):
                piv = s_panel[kk * nb + kk]
                if piv >= cutlass.Float32(0.0) and piv < eps:
                    piv = eps
                if piv < cutlass.Float32(0.0) and piv > -eps:
                    piv = -eps
                inv_piv = cutlass.Float32(1.0) / piv

                pi = kk + 1 + tidx
                while pi < pb:
                    s_panel[pi * nb + kk] = s_panel[pi * nb + kk] * inv_piv
                    pi = pi + bdim
                cute.arch.sync_threads()

                pr = pb - (kk + 1)
                pr_tot = pr * pr
                pu = tidx
                while pu < pr_tot:
                    di = pu // pr
                    dj = pu - di * pr
                    ii = kk + 1 + di
                    jj = kk + 1 + dj
                    s_panel[ii * nb + jj] = (
                        s_panel[ii * nb + jj] - s_panel[ii * nb + kk] * s_panel[kk * nb + jj]
                    )
                    pu = pu + bdim
                cute.arch.sync_threads()

            # 1c. Store factorized diagonal panel back to global memory
            st_idx = tidx
            while st_idx < panel_elems:
                r0 = st_idx // pb
                c0 = st_idx - r0 * pb
                lu_mat.store(s_panel[r0 * nb + c0], mat_base + (p + r0) * n + (p + c0))
                st_idx = st_idx + bdim
            cute.arch.sync_threads()

            # 1d. Parallel TRSM (U[12], L[21]) + register-accumulated rank-nb Trailing GEMM
            rem = n - (p + pb)
            if rem > 0:
                # TRSM U[12]: each thread solves one or more columns using SMEM L[11]
                tc = tidx
                while tc < rem:
                    col = p + pb + tc
                    for rr in cutlass.range(pb):
                        acc = cutlass.Float32(lu_mat.load(mat_base + (p + rr) * n + col))
                        for kk in cutlass.range(rr):
                            uk = cutlass.Float32(lu_mat.load(mat_base + (p + kk) * n + col))
                            acc = acc - s_panel[rr * nb + kk] * uk
                        lu_mat.store(acc, mat_base + (p + rr) * n + col)
                    tc = tc + bdim

                # TRSM L[21]: each thread solves one or more rows using SMEM U[11]
                tr = tidx
                while tr < rem:
                    row = p + pb + tr
                    for cc in cutlass.range(pb):
                        acc = cutlass.Float32(lu_mat.load(mat_base + row * n + (p + cc)))
                        for kk in cutlass.range(cc):
                            lk = cutlass.Float32(lu_mat.load(mat_base + row * n + (p + kk)))
                            acc = acc - lk * s_panel[kk * nb + cc]
                        ucc = s_panel[cc * nb + cc]
                        if ucc >= cutlass.Float32(0.0) and ucc < eps:
                            ucc = eps
                        if ucc < cutlass.Float32(0.0) and ucc > -eps:
                            ucc = -eps
                        lu_mat.store(acc / ucc, mat_base + row * n + (p + cc))
                    tr = tr + bdim
                cute.arch.sync_threads()

                # Rank-nb Trailing GEMM: A[22] -= L[21] @ U[12] (1 load + 1 store per panel!)
                tot_tr = rem * rem
                tg = tidx
                while tg < tot_tr:
                    di = tg // rem
                    dj = tg - di * rem
                    gi = p + pb + di
                    gj = p + pb + dj
                    a_idx = mat_base + gi * n + gj
                    acc = cutlass.Float32(lu_mat.load(a_idx))
                    for kk in cutlass.range(pb):
                        lk = cutlass.Float32(lu_mat.load(mat_base + gi * n + (p + kk)))
                        uk = cutlass.Float32(lu_mat.load(mat_base + (p + kk) * n + gj))
                        acc = acc - lk * uk
                    lu_mat.store(acc, a_idx)
                    tg = tg + bdim
                cute.arch.sync_threads()

            p = p + nb

        # 2. Cooperatively load RHS into SMEM once
        r_load = tidx
        while r_load < n:
            s_rhs[r_load] = cutlass.Float32(rhs_sol.load(vec_base + r_load))
            r_load = r_load + bdim
        cute.arch.sync_threads()

        # 3. Column-parallel forward substitution (Ly = b) in SMEM
        for j in cutlass.range(n):
            yj = s_rhs[j]
            i = j + 1 + tidx
            while i < n:
                lij = cutlass.Float32(lu_mat.load(mat_base + i * n + j))
                s_rhs[i] = s_rhs[i] - lij * yj
                i = i + bdim
            cute.arch.sync_threads()

        # 4. Column-parallel back substitution (Ux = y) in SMEM
        t_back = tidx
        for r in cutlass.range(n):
            j = n - 1 - r
            if tidx == 0:
                ujj = cutlass.Float32(lu_mat.load(mat_base + j * n + j))
                if ujj >= cutlass.Float32(0.0) and ujj < eps:
                    ujj = eps
                if ujj < cutlass.Float32(0.0) and ujj > -eps:
                    ujj = -eps
                s_rhs[j] = s_rhs[j] / ujj
            cute.arch.sync_threads()
            xj = s_rhs[j]
            ri = t_back
            while ri < j:
                uij = cutlass.Float32(lu_mat.load(mat_base + ri * n + j))
                s_rhs[ri] = s_rhs[ri] - uij * xj
                ri = ri + bdim
            cute.arch.sync_threads()

        # 5. Cooperatively store solution back to global memory once
        rs = t_back
        while rs < n:
            rhs_sol.store(s_rhs[rs], vec_base + rs)
            rs = rs + bdim


@aot_kernel("tail_state_machine_fused")
class TailStateMachineFusedKernel(CuteKernel[FusedPipelineSpec]):
    """Kernel #3: Fused masked in-place ``(y, lam, s, z, mu)`` update + ``status_flag``."""

    @classmethod
    def default_spec(cls) -> FusedPipelineSpec:
        return FusedPipelineSpec()

    def aot_signature(self) -> AotSpec:
        primal_dim = SymDim("B_N_primal", divisibility=1, min_value=1)
        eq_dim = SymDim("B_N_eq", divisibility=1, min_value=1)
        ineq_dim = SymDim("B_N_ineq", divisibility=1, min_value=1)
        batch = SymDim("B", divisibility=1, min_value=1)
        return AotSpec(
            name="tail_state_machine_fused",
            tensors=(
                SymbolicTensorSpec("primal", "float32", (primal_dim,), access="readwrite"),
                SymbolicTensorSpec("duals_eq", "float32", (eq_dim,), access="readwrite"),
                SymbolicTensorSpec("slacks", "float32", (ineq_dim,), access="readwrite"),
                SymbolicTensorSpec("duals_ineq", "float32", (ineq_dim,), access="readwrite"),
                SymbolicTensorSpec("barrier_mu", "float32", (batch,), access="readwrite"),
                SymbolicTensorSpec("step_primal", "float32", (primal_dim,), access="read"),
                SymbolicTensorSpec("step_duals_eq", "float32", (eq_dim,), access="read"),
                SymbolicTensorSpec("step_slacks", "float32", (ineq_dim,), access="read"),
                SymbolicTensorSpec("step_duals_ineq", "float32", (ineq_dim,), access="read"),
                SymbolicTensorSpec("alpha_p", "float32", (batch,), access="read"),
                SymbolicTensorSpec("alpha_d", "float32", (batch,), access="read"),
                SymbolicTensorSpec("comp_gap", "float32", (batch,), access="read"),
                SymbolicTensorSpec("status_flag", "int32", (batch,), access="readwrite"),
                SymbolicTensorSpec("res_eq", "float32", (batch,), access="read"),
                SymbolicTensorSpec("res_ineq", "float32", (batch,), access="read"),
                SymbolicTensorSpec("res_compl", "float32", (batch,), access="read"),
                SymbolicTensorSpec("res_stat", "float32", (batch,), access="read"),
            ),
        )

    def launch_config(self, n: int) -> LaunchConfig:
        if n <= 0:
            raise ValueError("n must be positive")
        threads = self.spec.block_size
        blocks = (n + threads - 1) // threads
        return LaunchConfig(grid=(blocks, 1, 1), block=(threads, 1, 1), smem_bytes=0)

    @cute.jit
    def launch(
        self,
        primal: CuteTensorLike,
        duals_eq: CuteTensorLike,
        slacks: CuteTensorLike,
        duals_ineq: CuteTensorLike,
        barrier_mu: CuteTensorLike,
        step_primal: CuteTensorLike,
        step_duals_eq: CuteTensorLike,
        step_slacks: CuteTensorLike,
        step_duals_ineq: CuteTensorLike,
        alpha_p: CuteTensorLike,
        alpha_d: CuteTensorLike,
        comp_gap: CuteTensorLike,
        status_flag: CuteTensorLike,
        res_eq: CuteTensorLike,
        res_ineq: CuteTensorLike,
        res_compl: CuteTensorLike,
        res_stat: CuteTensorLike,
        batch_size: IndexLike,
        n_primal: IndexLike,
        n_eq: IndexLike,
        n_ineq: IndexLike,
        stream: CuteStreamLike,
    ) -> None:
        g_y: GMemReadWrite[F32] = GMemReadWrite(primal, alignment_bytes=16)
        g_lam: GMemReadWrite[F32] = GMemReadWrite(duals_eq, alignment_bytes=16)
        g_s: GMemReadWrite[F32] = GMemReadWrite(slacks, alignment_bytes=16)
        g_z: GMemReadWrite[F32] = GMemReadWrite(duals_ineq, alignment_bytes=16)
        g_mu: GMemReadWrite[F32] = GMemReadWrite(barrier_mu, alignment_bytes=16)
        g_dy: GMemRead[F32] = GMemRead(step_primal, alignment_bytes=16)
        g_dlam: GMemRead[F32] = GMemRead(step_duals_eq, alignment_bytes=16)
        g_ds: GMemRead[F32] = GMemRead(step_slacks, alignment_bytes=16)
        g_dz: GMemRead[F32] = GMemRead(step_duals_ineq, alignment_bytes=16)
        g_ap: GMemRead[F32] = GMemRead(alpha_p, alignment_bytes=16)
        g_ad: GMemRead[F32] = GMemRead(alpha_d, alignment_bytes=16)
        g_gap: GMemRead[F32] = GMemRead(comp_gap, alignment_bytes=16)
        g_st: GMemReadWrite[I32] = GMemReadWrite(status_flag, alignment_bytes=16)
        g_req: GMemRead[F32] = GMemRead(res_eq, alignment_bytes=16)
        g_rineq: GMemRead[F32] = GMemRead(res_ineq, alignment_bytes=16)
        g_rcmp: GMemRead[F32] = GMemRead(res_compl, alignment_bytes=16)
        g_rst: GMemRead[F32] = GMemRead(res_stat, alignment_bytes=16)

        max_dim = n_primal
        if n_eq > max_dim:
            max_dim = n_eq
        if n_ineq > max_dim:
            max_dim = n_ineq
        total = batch_size * max_dim
        threads = self.spec.block_size
        blocks = (total + threads - 1) // threads
        self.kernel(
            g_y,
            g_lam,
            g_s,
            g_z,
            g_mu,
            g_dy,
            g_dlam,
            g_ds,
            g_dz,
            g_ap,
            g_ad,
            g_gap,
            g_st,
            g_req,
            g_rineq,
            g_rcmp,
            g_rst,
            batch_size,
            n_primal,
            n_eq,
            n_ineq,
        ).launch(
            grid=(blocks, 1, 1),
            block=(threads, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        primal: GMemReadWrite[F32],
        duals_eq: GMemReadWrite[F32],
        slacks: GMemReadWrite[F32],
        duals_ineq: GMemReadWrite[F32],
        barrier_mu: GMemReadWrite[F32],
        step_primal: GMemRead[F32],
        step_duals_eq: GMemRead[F32],
        step_slacks: GMemRead[F32],
        step_duals_ineq: GMemRead[F32],
        alpha_p: GMemRead[F32],
        alpha_d: GMemRead[F32],
        comp_gap: GMemRead[F32],
        status_flag: GMemReadWrite[I32],
        res_eq: GMemRead[F32],
        res_ineq: GMemRead[F32],
        res_compl: GMemRead[F32],
        res_stat: GMemRead[F32],
        batch_size: IndexLike,
        n_primal: IndexLike,
        n_eq: IndexLike,
        n_ineq: IndexLike,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        bdim, _, _ = cute.arch.block_dim()
        gid = bidx * bdim + tidx

        math_comp = FusedMathComponent(self.spec)

        if gid < batch_size * n_primal:
            b_p = gid // n_primal
            st_p = status_flag.load(b_p)
            if st_p == 0 or st_p == 2:
                ap_p = cutlass.Float32(alpha_p.load(b_p))
                primal.store(
                    cutlass.Float32(primal.load(gid))
                    + ap_p * cutlass.Float32(step_primal.load(gid)),
                    gid,
                )

        if gid < batch_size * n_eq:
            b_e = gid // n_eq
            st_e = status_flag.load(b_e)
            if st_e == 0 or st_e == 2:
                ad_e = cutlass.Float32(alpha_d.load(b_e))
                duals_eq.store(
                    cutlass.Float32(duals_eq.load(gid))
                    + ad_e * cutlass.Float32(step_duals_eq.load(gid)),
                    gid,
                )

        if gid < batch_size * n_ineq:
            b_i = gid // n_ineq
            st_i = status_flag.load(b_i)
            if st_i == 0 or st_i == 2:
                ap_i = cutlass.Float32(alpha_p.load(b_i))
                ad_i = cutlass.Float32(alpha_d.load(b_i))
                slacks.store(
                    math_comp.positive_update(
                        cutlass.Float32(slacks.load(gid)),
                        ap_i,
                        cutlass.Float32(step_slacks.load(gid)),
                    ),
                    gid,
                )
                duals_ineq.store(
                    math_comp.positive_update(
                        cutlass.Float32(duals_ineq.load(gid)),
                        ad_i,
                        cutlass.Float32(step_duals_ineq.load(gid)),
                    ),
                    gid,
                )

        if gid < batch_size:
            st_b = status_flag.load(gid)
            if st_b == 0 or st_b == 2:
                mu_v = cutlass.Float32(barrier_mu.load(gid))
                gap_v = cutlass.Float32(comp_gap.load(gid))
                barrier_mu.store(math_comp.adaptive_barrier_next(mu_v, gap_v), gid)
                eq_v = cutlass.Float32(res_eq.load(gid))
                ineq_v = cutlass.Float32(res_ineq.load(gid))
                cmp_v = cutlass.Float32(res_compl.load(gid))
                stat_v = cutlass.Float32(res_stat.load(gid))
                is_conv = (
                    eq_v < cutlass.Float32(self.spec.eq_tol)
                    and ineq_v <= cutlass.Float32(self.spec.ineq_tol)
                    and cmp_v < cutlass.Float32(self.spec.compl_tol)
                    and stat_v < cutlass.Float32(self.spec.stat_tol)
                )
                if is_conv:
                    status_flag.store(cutlass.Int32(1), gid)


@aot_kernel("multi_cta_trailing_gemm")
class MultiCtaTrailingGemmKernel(CuteKernel[FusedPipelineSpec]):
    """Unified Multi-CTA SMEM-tiled Trailing GEMM: ``A[22] -= L[21] @ U[12]``.

    Launches ``grid = (batch * tiles_m * tiles_n, 1, 1)`` CTAs with ``tile = (bm, bn)``
    to saturate all 128 RTX 4090 SMs for large ``nx`` (256, 512, 1000) while remaining
    100% unified (zero ``if nx <= ...:`` size specialization).
    """

    @classmethod
    def default_spec(cls) -> FusedPipelineSpec:
        return FusedPipelineSpec()

    def aot_signature(self) -> AotSpec:
        mat_dim = SymDim("B_N_N", divisibility=1, min_value=1)
        return AotSpec(
            name="multi_cta_trailing_gemm",
            tensors=(SymbolicTensorSpec("lu_mat", "float32", (mat_dim,), access="readwrite"),),
        )

    def launch_config(self, n: int) -> LaunchConfig:
        if n <= 0:
            raise ValueError("n must be positive")
        threads = self.spec.num_warps * 32
        smem_bytes = 2 * self.spec.bm * self.spec.bk * 4
        return LaunchConfig(grid=(n, 1, 1), block=(threads, 1, 1), smem_bytes=smem_bytes)

    @cute.jit
    def launch(
        self,
        lu_mat: CuteTensorLike,
        batch_size: IndexLike,
        n: IndexLike,
        p: IndexLike,
        pb: IndexLike,
        stream: CuteStreamLike,
    ) -> None:
        g_mat: GMemReadWrite[F32] = GMemReadWrite(lu_mat, alignment_bytes=16)
        bm = self.spec.bm
        bn = self.spec.bn
        rem = n - (p + pb)
        tiles_m = (rem + bm - 1) // bm
        tiles_n = (rem + bn - 1) // bn
        total_ctas = batch_size * tiles_m * tiles_n
        threads = self.spec.num_warps * 32
        self.kernel(g_mat, n, p, pb, tiles_m, tiles_n).launch(
            grid=(total_ctas, 1, 1),
            block=(threads, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        lu_mat: GMemReadWrite[F32],
        n: IndexLike,
        p: IndexLike,
        pb: IndexLike,
        tiles_m: IndexLike,
        tiles_n: IndexLike,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        bdim, _, _ = cute.arch.block_dim()

        bm = self.spec.bm
        bn = self.spec.bn
        smem = cutlass.utils.SmemAllocator()
        tile_l_layout = cute.make_layout((bm * bm,))
        tile_u_layout = cute.make_layout((bm * bn,))
        s_l = smem.allocate_tensor(cutlass.Float32, tile_l_layout, 16)
        s_u = smem.allocate_tensor(cutlass.Float32, tile_u_layout, 16)

        tiles_per_batch = tiles_m * tiles_n
        batch_id = bidx // tiles_per_batch
        rem_cta = bidx - batch_id * tiles_per_batch
        tm_id = rem_cta // tiles_n
        tn_id = rem_cta - tm_id * tiles_n

        start_i = p + pb + tm_id * bm
        start_j = p + pb + tn_id * bn
        mat_base = batch_id * n * n

        # Cooperatively load L[start_i:start_i+bm, p:p+pb] into SMEM s_l
        li = tidx
        while li < bm:
            gi = start_i + li
            for ck in cutlass.range(pb):
                if gi < n:
                    s_l[li * bm + ck] = cutlass.Float32(lu_mat.load(mat_base + gi * n + (p + ck)))
                else:
                    s_l[li * bm + ck] = cutlass.Float32(0.0)
            li = li + bdim

        # Cooperatively load U[p:p+pb, start_j:start_j+bn] into SMEM s_u
        ui = tidx
        while ui < bn:
            gj = start_j + ui
            for rk in cutlass.range(pb):
                if gj < n:
                    s_u[rk * bn + ui] = cutlass.Float32(lu_mat.load(mat_base + (p + rk) * n + gj))
                else:
                    s_u[rk * bn + ui] = cutlass.Float32(0.0)
            ui = ui + bdim
        cute.arch.sync_threads()

        # Register-accumulated rank-pb tile update across all threads in CTA
        c_elems = bm * bn
        ci = tidx
        while ci < c_elems:
            ri = ci // bn
            cj = ci - ri * bn
            gi = start_i + ri
            gj = start_j + cj
            if gi < n and gj < n:
                a_idx = mat_base + gi * n + gj
                acc = cutlass.Float32(lu_mat.load(a_idx))
                for kk in cutlass.range(pb):
                    acc = acc - s_l[ri * bm + kk] * s_u[kk * bn + cj]
                lu_mat.store(acc, a_idx)
            ci = ci + bdim


@aot_kernel("panel_lu_trsm")
class PanelLuTrsmKernel(CuteKernel[FusedPipelineSpec]):
    """Unified SMEM diagonal panel LU + parallel TRSM (``U[12]``, ``L[21]``) kernel."""

    @classmethod
    def default_spec(cls) -> FusedPipelineSpec:
        return FusedPipelineSpec()

    def aot_signature(self) -> AotSpec:
        mat_dim = SymDim("B_N_N", divisibility=1, min_value=1)
        return AotSpec(
            name="panel_lu_trsm",
            tensors=(SymbolicTensorSpec("lu_mat", "float32", (mat_dim,), access="readwrite"),),
        )

    def launch_config(self, n: int) -> LaunchConfig:
        if n <= 0:
            raise ValueError("n must be positive")
        threads = self.spec.num_warps * 32
        smem_bytes = self.spec.bm * self.spec.bn * 4
        return LaunchConfig(grid=(n, 1, 1), block=(threads, 1, 1), smem_bytes=smem_bytes)

    @cute.jit
    def launch(
        self,
        lu_mat: CuteTensorLike,
        batch_size: IndexLike,
        n: IndexLike,
        p: IndexLike,
        pb: IndexLike,
        stream: CuteStreamLike,
    ) -> None:
        g_mat: GMemReadWrite[F32] = GMemReadWrite(lu_mat, alignment_bytes=16)
        threads = self.spec.num_warps * 32
        self.kernel(g_mat, n, p, pb).launch(
            grid=(batch_size, 1, 1),
            block=(threads, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        lu_mat: GMemReadWrite[F32],
        n: IndexLike,
        p: IndexLike,
        pb: IndexLike,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        bdim, _, _ = cute.arch.block_dim()

        nb = self.spec.bm
        smem = cutlass.utils.SmemAllocator()
        s_panel = smem.allocate_tensor(cutlass.Float32, cute.make_layout((nb * nb,)), 16)
        mat_base = bidx * n * n
        eps = cutlass.Float32(1e-12)

        panel_elems = pb * pb
        ld_idx = tidx
        while ld_idx < panel_elems:
            r0 = ld_idx // pb
            c0 = ld_idx - r0 * pb
            s_panel[r0 * nb + c0] = cutlass.Float32(lu_mat.load(mat_base + (p + r0) * n + (p + c0)))
            ld_idx = ld_idx + bdim
        cute.arch.sync_threads()

        for kk in cutlass.range(pb):
            piv = s_panel[kk * nb + kk]
            if piv >= cutlass.Float32(0.0) and piv < eps:
                piv = eps
            if piv < cutlass.Float32(0.0) and piv > -eps:
                piv = -eps
            inv_piv = cutlass.Float32(1.0) / piv

            pi = kk + 1 + tidx
            while pi < pb:
                s_panel[pi * nb + kk] = s_panel[pi * nb + kk] * inv_piv
                pi = pi + bdim
            cute.arch.sync_threads()

            pr = pb - (kk + 1)
            pr_tot = pr * pr
            pu = tidx
            while pu < pr_tot:
                di = pu // pr
                dj = pu - di * pr
                ii = kk + 1 + di
                jj = kk + 1 + dj
                s_panel[ii * nb + jj] = (
                    s_panel[ii * nb + jj] - s_panel[ii * nb + kk] * s_panel[kk * nb + jj]
                )
                pu = pu + bdim
            cute.arch.sync_threads()

        st_idx = tidx
        while st_idx < panel_elems:
            r0 = st_idx // pb
            c0 = st_idx - r0 * pb
            lu_mat.store(s_panel[r0 * nb + c0], mat_base + (p + r0) * n + (p + c0))
            st_idx = st_idx + bdim
        cute.arch.sync_threads()

        rem = n - (p + pb)
        if rem > 0:
            tc = tidx
            while tc < rem:
                col = p + pb + tc
                for rr in cutlass.range(pb):
                    acc = cutlass.Float32(lu_mat.load(mat_base + (p + rr) * n + col))
                    for kk in cutlass.range(rr):
                        uk = cutlass.Float32(lu_mat.load(mat_base + (p + kk) * n + col))
                        acc = acc - s_panel[rr * nb + kk] * uk
                    lu_mat.store(acc, mat_base + (p + rr) * n + col)
                tc = tc + bdim

            tr = tidx
            while tr < rem:
                row = p + pb + tr
                for cc in cutlass.range(pb):
                    acc = cutlass.Float32(lu_mat.load(mat_base + row * n + (p + cc)))
                    for kk in cutlass.range(cc):
                        lk = cutlass.Float32(lu_mat.load(mat_base + row * n + (p + kk)))
                        acc = acc - lk * s_panel[kk * nb + cc]
                    ucc = s_panel[cc * nb + cc]
                    if ucc >= cutlass.Float32(0.0) and ucc < eps:
                        ucc = eps
                    if ucc < cutlass.Float32(0.0) and ucc > -eps:
                        ucc = -eps
                    lu_mat.store(acc / ucc, mat_base + row * n + (p + cc))
                tr = tr + bdim


@aot_kernel("tri_solve_smem")
class TriSolveKernel(CuteKernel[FusedPipelineSpec]):
    """Blocked ``nb = plan.bm`` SMEM-resident row-coalesced forward/back substitution."""

    @classmethod
    def default_spec(cls) -> FusedPipelineSpec:
        return FusedPipelineSpec()

    def aot_signature(self) -> AotSpec:
        mat_dim = SymDim("B_N_N", divisibility=1, min_value=1)
        vec_dim = SymDim("B_N", divisibility=1, min_value=1)
        return AotSpec(
            name="tri_solve_smem",
            tensors=(
                SymbolicTensorSpec("lu_mat", "float32", (mat_dim,), access="read"),
                SymbolicTensorSpec("rhs_sol", "float32", (vec_dim,), access="readwrite"),
            ),
        )

    def launch_config(self, n: int) -> LaunchConfig:
        if n <= 0:
            raise ValueError("n must be positive")
        threads = self.spec.num_warps * 32
        smem_bytes = 2 * self.spec.bm * self.spec.bn * 4
        return LaunchConfig(grid=(n, 1, 1), block=(threads, 1, 1), smem_bytes=smem_bytes)

    @cute.jit
    def launch(
        self,
        lu_mat: CuteTensorLike,
        rhs_sol: CuteTensorLike,
        batch_size: IndexLike,
        n: IndexLike,
        skip_fwd: IndexLike,
        stream: CuteStreamLike,
    ) -> None:
        g_mat: GMemRead[F32] = GMemRead(lu_mat, alignment_bytes=16)
        g_rhs: GMemReadWrite[F32] = GMemReadWrite(rhs_sol, alignment_bytes=16)
        threads = self.spec.num_warps * 32
        self.kernel(g_mat, g_rhs, n, skip_fwd).launch(
            grid=(batch_size, 1, 1),
            block=(threads, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        lu_mat: GMemRead[F32],
        rhs_sol: GMemReadWrite[F32],
        n: IndexLike,
        skip_fwd: IndexLike,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        bdim, _, _ = cute.arch.block_dim()

        nb = self.spec.bm
        smem_cap = self.spec.bm * self.spec.bn
        rhs_cap = 2048 if smem_cap < 2048 else smem_cap
        smem = cutlass.utils.SmemAllocator()
        s_rhs = smem.allocate_tensor(cutlass.Float32, cute.make_layout((rhs_cap,)), 16)
        s_diag = smem.allocate_tensor(cutlass.Float32, cute.make_layout((nb * nb,)), 16)
        mat_base = bidx * n * n
        vec_base = bidx * n
        eps = cutlass.Float32(1e-12)
        t_saved = tidx

        r_load = tidx
        while r_load < n:
            s_rhs[r_load] = cutlass.Float32(rhs_sol.load(vec_base + r_load))
            r_load = r_load + bdim
        cute.arch.sync_threads()

        # 1. Blocked forward substitution (Ly = b): skipped when fuse_fwd_into_lu != 0!
        if skip_fwd == cutlass.Int32(0):
            p = n - n
            while p < n:
                pb = n - p
                if pb > nb:
                    pb = nb
                pe = pb * pb
                li = t_saved
                while li < pe:
                    r0 = li // pb
                    c0 = li - r0 * pb
                    s_diag[r0 * nb + c0] = cutlass.Float32(
                        lu_mat.load(mat_base + (p + r0) * n + (p + c0))
                    )
                    li = li + bdim
                cute.arch.sync_threads()

                if tidx == 0:
                    for rr in cutlass.range(pb):
                        acc = s_rhs[p + rr]
                        for kk in cutlass.range(rr):
                            acc = acc - s_diag[rr * nb + kk] * s_rhs[p + kk]
                        s_rhs[p + rr] = acc
                cute.arch.sync_threads()

                ri = p + pb + t_saved
                while ri < n:
                    row_off = mat_base + ri * n + p
                    acc = s_rhs[ri]
                    for kk in cutlass.range(pb):
                        acc = acc - cutlass.Float32(lu_mat.load(row_off + kk)) * s_rhs[p + kk]
                    s_rhs[ri] = acc
                    ri = ri + bdim
                cute.arch.sync_threads()
                p = p + nb

        # 2. Blocked back substitution (Ux = y): ceil(n/nb) panels, coalesced row dots!
        num_panels = (n + nb - 1) // nb
        for pr_i in cutlass.range(num_panels):
            p_b = (num_panels - 1 - pr_i) * nb
            pb = n - p_b
            if pb > nb:
                pb = nb
            pe = pb * pb
            li = t_saved
            while li < pe:
                r0 = li // pb
                c0 = li - r0 * pb
                s_diag[r0 * nb + c0] = cutlass.Float32(
                    lu_mat.load(mat_base + (p_b + r0) * n + (p_b + c0))
                )
                li = li + bdim
            cute.arch.sync_threads()

            if tidx == 0:
                for r_rev in cutlass.range(pb):
                    rr = pb - 1 - r_rev
                    acc = s_rhs[p_b + rr]
                    for kk in cutlass.range(rr + 1, pb):
                        acc = acc - s_diag[rr * nb + kk] * s_rhs[p_b + kk]
                    urr = s_diag[rr * nb + rr]
                    if urr >= cutlass.Float32(0.0) and urr < eps:
                        urr = eps
                    if urr < cutlass.Float32(0.0) and urr > -eps:
                        urr = -eps
                    s_rhs[p_b + rr] = acc / urr
            cute.arch.sync_threads()

            ri = t_saved
            while ri < p_b:
                row_off = mat_base + ri * n + p_b
                acc = s_rhs[ri]
                for kk in cutlass.range(pb):
                    acc = acc - cutlass.Float32(lu_mat.load(row_off + kk)) * s_rhs[p_b + kk]
                s_rhs[ri] = acc
                ri = ri + bdim
            cute.arch.sync_threads()

        rs = t_saved
        while rs < n:
            rhs_sol.store(s_rhs[rs], vec_base + rs)
            rs = rs + bdim


@aot_kernel("panel_diag_lu")
class PanelDiagLuKernel(CuteKernel[FusedPipelineSpec]):
    """Factorizes the ``pb x pb`` diagonal panel ``A[p:p+pb, p:p+pb]`` completely in SMEM."""

    @classmethod
    def default_spec(cls) -> FusedPipelineSpec:
        return FusedPipelineSpec()

    def aot_signature(self) -> AotSpec:
        mat_dim = SymDim("B_N_N", divisibility=1, min_value=1)
        vec_dim = SymDim("B_N", divisibility=1, min_value=1)
        return AotSpec(
            name="panel_diag_lu",
            tensors=(
                SymbolicTensorSpec("lu_mat", "float32", (mat_dim,), access="readwrite"),
                SymbolicTensorSpec("rhs_sol", "float32", (vec_dim,), access="readwrite"),
            ),
        )

    def launch_config(self, n: int) -> LaunchConfig:
        if n <= 0:
            raise ValueError("n must be positive")
        return LaunchConfig(
            grid=(n, 1, 1),
            block=(self.spec.num_warps * 32, 1, 1),
            smem_bytes=self.spec.bm * self.spec.bn * 4,
        )

    @cute.jit
    def launch(
        self,
        lu_mat: CuteTensorLike,
        rhs_sol: CuteTensorLike,
        batch_size: IndexLike,
        n: IndexLike,
        p: IndexLike,
        pb: IndexLike,
        fuse_fwd: IndexLike,
        stream: CuteStreamLike,
    ) -> None:
        g_mat: GMemReadWrite[F32] = GMemReadWrite(lu_mat, alignment_bytes=16)
        g_rhs: GMemReadWrite[F32] = GMemReadWrite(rhs_sol, alignment_bytes=16)
        self.kernel(g_mat, g_rhs, n, p, pb, fuse_fwd).launch(
            grid=(batch_size, 1, 1),
            block=(self.spec.num_warps * 32, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        lu_mat: GMemReadWrite[F32],
        rhs_sol: GMemReadWrite[F32],
        n: IndexLike,
        p: IndexLike,
        pb: IndexLike,
        fuse_fwd: IndexLike,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        bdim, _, _ = cute.arch.block_dim()

        nb = self.spec.bm
        smem = cutlass.utils.SmemAllocator()
        s_panel = smem.allocate_tensor(cutlass.Float32, cute.make_layout((nb * nb,)), 16)
        s_rhs_p = smem.allocate_tensor(cutlass.Float32, cute.make_layout((nb,)), 16)
        mat_base = bidx * n * n
        vec_base = bidx * n
        eps = cutlass.Float32(1e-12)

        panel_elems = pb * pb
        ld_idx = tidx
        while ld_idx < panel_elems:
            r0 = ld_idx // pb
            c0 = ld_idx - r0 * pb
            s_panel[r0 * nb + c0] = cutlass.Float32(lu_mat.load(mat_base + (p + r0) * n + (p + c0)))
            ld_idx = ld_idx + bdim
        cute.arch.sync_threads()

        for kk in cutlass.range(pb):
            piv = s_panel[kk * nb + kk]
            if piv >= cutlass.Float32(0.0) and piv < eps:
                piv = eps
            if piv < cutlass.Float32(0.0) and piv > -eps:
                piv = -eps
            inv_piv = cutlass.Float32(1.0) / piv

            pi = kk + 1 + tidx
            while pi < pb:
                s_panel[pi * nb + kk] = s_panel[pi * nb + kk] * inv_piv
                pi = pi + bdim
            cute.arch.sync_threads()

            pr = pb - (kk + 1)
            pr_tot = pr * pr
            pu = tidx
            while pu < pr_tot:
                di = pu // pr
                dj = pu - di * pr
                ii = kk + 1 + di
                jj = kk + 1 + dj
                s_panel[ii * nb + jj] = (
                    s_panel[ii * nb + jj] - s_panel[ii * nb + kk] * s_panel[kk * nb + jj]
                )
                pu = pu + bdim
            cute.arch.sync_threads()

        st_idx = tidx
        while st_idx < panel_elems:
            r0 = st_idx // pb
            c0 = st_idx - r0 * pb
            lu_mat.store(s_panel[r0 * nb + c0], mat_base + (p + r0) * n + (p + c0))
            st_idx = st_idx + bdim

        if fuse_fwd != cutlass.Int32(0) and tidx == 0:
            for rr in cutlass.range(pb):
                s_rhs_p[rr] = cutlass.Float32(rhs_sol.load(vec_base + p + rr))
            for rr in cutlass.range(pb):
                acc = s_rhs_p[rr]
                for kk in cutlass.range(rr):
                    acc = acc - s_panel[rr * nb + kk] * s_rhs_p[kk]
                s_rhs_p[rr] = acc
                rhs_sol.store(acc, vec_base + p + rr)


@aot_kernel("multi_cta_panel_trsm")
class MultiCtaPanelTrsmKernel(CuteKernel[FusedPipelineSpec]):
    """Multi-CTA fused TRSM for BOTH ``U[12]`` and ``L[21]`` saturating all 128 SMs.

    All grid/tile dimensions come directly from ``self.spec`` (``ScheduleOptimizer.plan``).
    Caches ``s_diag`` (``pb x pb``) once in SMEM and stages each thread's active
    column/row vector inside SMEM ``s_vec`` so ``U[12]`` / ``L[21]`` experience **only
    1 global load + 1 global store per element** (eliminating 496x global reloads).
    """

    @classmethod
    def default_spec(cls) -> FusedPipelineSpec:
        return FusedPipelineSpec()

    def aot_signature(self) -> AotSpec:
        mat_dim = SymDim("B_N_N", divisibility=1, min_value=1)
        vec_dim = SymDim("B_N", divisibility=1, min_value=1)
        return AotSpec(
            name="multi_cta_panel_trsm",
            tensors=(
                SymbolicTensorSpec("lu_mat", "float32", (mat_dim,), access="readwrite"),
                SymbolicTensorSpec("rhs_sol", "float32", (vec_dim,), access="readwrite"),
            ),
        )

    def launch_config(self, n: int) -> LaunchConfig:
        if n <= 0:
            raise ValueError("n must be positive")
        threads = self.spec.num_warps * 32
        return LaunchConfig(
            grid=(n, 1, 1),
            block=(threads, 1, 1),
            smem_bytes=(self.spec.bm * self.spec.bm + threads * self.spec.bm) * 4,
        )

    @cute.jit
    def launch(
        self,
        lu_mat: CuteTensorLike,
        rhs_sol: CuteTensorLike,
        batch_size: IndexLike,
        n: IndexLike,
        p: IndexLike,
        pb: IndexLike,
        fuse_fwd: IndexLike,
        stream: CuteStreamLike,
    ) -> None:
        g_mat: GMemReadWrite[F32] = GMemReadWrite(lu_mat, alignment_bytes=16)
        g_rhs: GMemReadWrite[F32] = GMemReadWrite(rhs_sol, alignment_bytes=16)
        threads = self.spec.num_warps * 32
        rem = n - (p + pb)
        tiles = (rem + threads - 1) // threads
        total_ctas = batch_size * 2 * tiles
        self.kernel(g_mat, g_rhs, n, p, pb, tiles, fuse_fwd).launch(
            grid=(total_ctas, 1, 1),
            block=(threads, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        lu_mat: GMemReadWrite[F32],
        rhs_sol: GMemReadWrite[F32],
        n: IndexLike,
        p: IndexLike,
        pb: IndexLike,
        tiles: IndexLike,
        fuse_fwd: IndexLike,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        bdim, _, _ = cute.arch.block_dim()

        nb = self.spec.bm
        threads = self.spec.num_warps * 32
        smem = cutlass.utils.SmemAllocator()
        s_diag = smem.allocate_tensor(cutlass.Float32, cute.make_layout((nb * nb,)), 16)
        s_vec = smem.allocate_tensor(cutlass.Float32, cute.make_layout((threads * nb,)), 16)
        s_rhs_p = smem.allocate_tensor(cutlass.Float32, cute.make_layout((nb,)), 16)

        per_batch = tiles + tiles
        batch_id = bidx // per_batch
        local_cta = bidx - batch_id * per_batch
        side = local_cta // tiles  # 0 -> U[12] cols, 1 -> L[21] rows
        tile_id = local_cta - side * tiles

        mat_base = batch_id * n * n
        vec_base = batch_id * n
        eps = cutlass.Float32(1e-12)
        t_saved = tidx

        pe = pb * pb
        li = t_saved
        while li < pe:
            r0 = li // pb
            c0 = li - r0 * pb
            s_diag[r0 * nb + c0] = cutlass.Float32(lu_mat.load(mat_base + (p + r0) * n + (p + c0)))
            li = li + bdim
        if fuse_fwd != cutlass.Int32(0) and t_saved < pb:
            s_rhs_p[t_saved] = cutlass.Float32(rhs_sol.load(vec_base + p + t_saved))
        cute.arch.sync_threads()

        rem = n - (p + pb)
        idx = tile_id * bdim + t_saved
        v_base = t_saved * nb

        if idx < rem:
            if side == 0:
                col = p + pb + idx
                for rr in cutlass.range(pb):
                    s_vec[v_base + rr] = cutlass.Float32(lu_mat.load(mat_base + (p + rr) * n + col))
                for rr in cutlass.range(pb):
                    acc = s_vec[v_base + rr]
                    for kk in cutlass.range(rr):
                        acc = acc - s_diag[rr * nb + kk] * s_vec[v_base + kk]
                    s_vec[v_base + rr] = acc
                    lu_mat.store(acc, mat_base + (p + rr) * n + col)
            else:
                row = p + pb + idx
                row_off = mat_base + row * n + p
                for cc in cutlass.range(pb):
                    s_vec[v_base + cc] = cutlass.Float32(lu_mat.load(row_off + cc))
                for cc in cutlass.range(pb):
                    acc = s_vec[v_base + cc]
                    for kk in cutlass.range(cc):
                        acc = acc - s_vec[v_base + kk] * s_diag[kk * nb + cc]
                    ucc = s_diag[cc * nb + cc]
                    if ucc >= cutlass.Float32(0.0) and ucc < eps:
                        ucc = eps
                    if ucc < cutlass.Float32(0.0) and ucc > -eps:
                        ucc = -eps
                    val = acc / ucc
                    s_vec[v_base + cc] = val
                    lu_mat.store(val, row_off + cc)
                # ZERO extra global read of L: L[row, p:p+pb] is already hot in s_vec!
                if fuse_fwd != cutlass.Int32(0):
                    b_row = cutlass.Float32(rhs_sol.load(vec_base + row))
                    for cc in cutlass.range(pb):
                        b_row = b_row - s_vec[v_base + cc] * s_rhs_p[cc]
                    rhs_sol.store(b_row, vec_base + row)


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
            block=(64, 1, 1),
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

        # Static SMEM allocations: (64*64 + 2*64)*4B = 16.5 KB (high RTX 4090 occupancy).
        smem = cutlass.utils.SmemAllocator()
        s_mat = smem.allocate_tensor(cutlass.Float32, cute.make_layout((4096,)), 16)
        s_d = smem.allocate_tensor(cutlass.Float32, cute.make_layout((64,)), 16)
        s_col = smem.allocate_tensor(cutlass.Float32, cute.make_layout((64,)), 16)

        mat_base = bidx * n * n
        rhs_base = bidx * n * num_rhs
        half = cutlass.Float32(0.5)

        total_mat = n * n
        idx = tidx
        while idx < total_mat:
            r = idx // n
            c = idx - r * n
            v_rc = cutlass.Float32(sym_mat.load(mat_base + r * n + c))
            v_cr = cutlass.Float32(sym_mat.load(mat_base + c * n + r))
            s_mat[idx] = half * (v_rc + v_cr)
            idx = idx + bdim
        cute.arch.sync_threads()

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

        col = cutlass.Int32(tidx)
        while col < num_rhs:
            i = cutlass.Int32(1)
            while i < n:
                acc = cutlass.Float32(rhs_sol.load(rhs_base + i * num_rhs + col))
                j = n - n
                while j < i:
                    acc = acc - s_mat[i * n + j] * cutlass.Float32(
                        rhs_sol.load(rhs_base + j * num_rhs + col)
                    )
                    j = j + 1
                rhs_sol.store(acc, rhs_base + i * num_rhs + col)
                i = i + 1

            i_d = n - n
            while i_d < n:
                yv = cutlass.Float32(rhs_sol.load(rhs_base + i_d * num_rhs + col))
                rhs_sol.store(yv / s_d[i_d], rhs_base + i_d * num_rhs + col)
                i_d = i_d + 1

            i_b = n - 2
            while i_b >= 0:
                acc_b = cutlass.Float32(rhs_sol.load(rhs_base + i_b * num_rhs + col))
                j_b = i_b + 1
                while j_b < n:
                    acc_b = acc_b - s_mat[j_b * n + i_b] * cutlass.Float32(
                        rhs_sol.load(rhs_base + j_b * num_rhs + col)
                    )
                    j_b = j_b + 1
                rhs_sol.store(acc_b, rhs_base + i_b * num_rhs + col)
                i_b = i_b - 1
            col = col + bdim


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
            grid=(batch_size, 1, 1), block=(64, 1, 1), stream=stream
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
        s_p = smem.allocate_tensor(cutlass.Float64, cute.make_layout((1024,)), 16)
        s_c = smem.allocate_tensor(cutlass.Float64, cute.make_layout((32,)), 16)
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
            if tidx == 0:
                diag_d.store(dk, d_base + p0 + k)
            rem = pw - (k + cutlass.Int32(1))
            if rem > 0:
                ro = tidx
                while ro < rem:
                    r = k + cutlass.Int32(1) + ro
                    raw = s_p[r * pw + k]
                    s_c[r] = raw
                    s_p[r * pw + k] = raw / dk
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
            r = p0 + pw + by * cutlass.Int32(16) + ty
            c = p0 + pw + bx * cutlass.Int32(16) + tx
            if r < n and c <= r:
                m_base = bz * n * n
                d_base = bz * n
                acc = cutlass.Float64(0.0)
                k = cutlass.Int32(0)
                while k < pw:
                    l_rk = cutlass.Float64(mat.load(m_base + r * n + p0 + k))
                    l_ck = cutlass.Float64(mat.load(m_base + c * n + p0 + k))
                    dk = cutlass.Float64(diag_d.load(d_base + p0 + k))
                    acc = acc + l_rk * dk * l_ck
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
            grid=(batch_size, 1, 1), block=(64, 1, 1), stream=stream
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
        col = tidx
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
                    yv / cutlass.Float64(diag_d.load(d_base + i_d)), r_base + i_d * num_rhs + col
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
            grid=(batch_size, 1, 1), block=(64, 1, 1), stream=stream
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
        s_p = smem.allocate_tensor(cutlass.Float32, cute.make_layout((1024,)), 16)
        s_c = smem.allocate_tensor(cutlass.Float32, cute.make_layout((32,)), 16)
        m_base = bidx * n * n
        d_base = bidx * n

        idx = cutlass.Int32(tidx)
        tot = pw * pw
        while idx < tot:
            rr = idx // pw
            cc = idx - rr * pw
            s_p[rr * pw + cc] = cutlass.Float32(mat.load(m_base + (p0 + rr) * n + (p0 + cc)))
            idx = idx + bdim
        cute.arch.sync_threads()

        k = cutlass.Int32(0)
        while k < pw:
            dk = s_p[k * pw + k]
            if tidx == 0:
                diag_d.store(dk, d_base + p0 + k)
            rem = pw - (k + cutlass.Int32(1))
            if rem > 0:
                ro = tidx
                while ro < rem:
                    r = k + cutlass.Int32(1) + ro
                    raw = s_p[r * pw + k]
                    s_c[r] = raw
                    s_p[r * pw + k] = raw / dk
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
            rows_per_cta = 128
            grid_y = (rem + rows_per_cta - 1) // rows_per_cta
            self._k_panel_trsm_f32(g_m, g_d, n, p0, pw).launch(
                grid=(batch_size, grid_y, 1), block=(128, 1, 1), stream=stream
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
        tidx, _, _ = cute.arch.thread_idx()
        bidx, bidy, _ = cute.arch.block_idx()
        bdim, _, _ = cute.arch.block_dim()
        r = p0 + pw + bidy * bdim + tidx
        if r < n:
            m_base = bidx * n * n
            d_base = bidx * n
            row_off = m_base + r * n + p0
            k = cutlass.Int32(0)
            while k < pw:
                acc = cutlass.Float32(mat.load(row_off + k))
                j = cutlass.Int32(0)
                while j < k:
                    l_kj = cutlass.Float32(mat.load(m_base + (p0 + k) * n + (p0 + j)))
                    dj = cutlass.Float32(diag_d.load(d_base + p0 + j))
                    acc = acc - cutlass.Float32(mat.load(row_off + j)) * dj * l_kj
                    j = j + cutlass.Int32(1)
                dk = cutlass.Float32(diag_d.load(d_base + p0 + k))
                mat.store(acc / dk, row_off + k)
                k = k + cutlass.Int32(1)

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
            tile = 16
            nt = (rem + tile - 1) // tile
            self._k_trailing_syrk_f32(g_m, g_d, n, p0, pw).launch(
                grid=(nt, nt, batch_size), block=(tile, tile, 1), stream=stream
            )

    @cute.kernel
    def _k_trailing_syrk_f32(
        self,
        mat: GMemReadWrite[F32],
        diag_d: GMemRead[F32],
        n: IndexLike,
        p0: IndexLike,
        pw: IndexLike,
    ) -> None:
        tx, ty, _ = cute.arch.thread_idx()
        bx, by, bz = cute.arch.block_idx()
        if by >= bx:
            r = p0 + pw + by * cutlass.Int32(16) + ty
            c = p0 + pw + bx * cutlass.Int32(16) + tx
            if r < n and c <= r:
                m_base = bz * n * n
                d_base = bz * n
                acc = cutlass.Float32(0.0)
                k = cutlass.Int32(0)
                while k < pw:
                    l_rk = cutlass.Float32(mat.load(m_base + r * n + p0 + k))
                    l_ck = cutlass.Float32(mat.load(m_base + c * n + p0 + k))
                    dk = cutlass.Float32(diag_d.load(d_base + p0 + k))
                    acc = acc + l_rk * dk * l_ck
                    k = k + cutlass.Int32(1)
                idx = m_base + r * n + c
                mat.store(cutlass.Float32(mat.load(idx)) - acc, idx)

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
            grid=(batch_size, 1, 1), block=(64, 1, 1), stream=stream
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
        col = tidx
        while col < num_rhs:
            i = cutlass.Int32(1)
            while i < n:
                acc = cutlass.Float32(rhs.load(r_base + i * num_rhs + col))
                j = cutlass.Int32(0)
                while j < i:
                    acc = acc - cutlass.Float32(mat.load(m_base + i * n + j)) * cutlass.Float32(
                        rhs.load(r_base + j * num_rhs + col)
                    )
                    j = j + cutlass.Int32(1)
                rhs.store(acc, r_base + i * num_rhs + col)
                i = i + cutlass.Int32(1)
            i_d = cutlass.Int32(0)
            while i_d < n:
                yv = cutlass.Float32(rhs.load(r_base + i_d * num_rhs + col))
                rhs.store(
                    yv / cutlass.Float32(diag_d.load(d_base + i_d)), r_base + i_d * num_rhs + col
                )
                i_d = i_d + cutlass.Int32(1)
            i_b = n - cutlass.Int32(2)
            while i_b >= 0:
                acc_b = cutlass.Float32(rhs.load(r_base + i_b * num_rhs + col))
                j_b = i_b + cutlass.Int32(1)
                while j_b < n:
                    acc_b = acc_b - cutlass.Float32(
                        mat.load(m_base + j_b * n + i_b)
                    ) * cutlass.Float32(rhs.load(r_base + j_b * num_rhs + col))
                    j_b = j_b + cutlass.Int32(1)
                rhs.store(acc_b, r_base + i_b * num_rhs + col)
                i_b = i_b - cutlass.Int32(1)
            col = col + bdim


@aot_kernel("bcr_level_elim_f32")
class BcrLevelElimKernel(CuteKernel[FusedPipelineSpec]):
    """Fused FP32 per-level BCR odd-block elimination kernel (1 CTA per odd block, ``n <= 64``).

    Eliminates separate ``eye_o`` allocation, ``cat([r_o, I, L_o, U_o])`` copy, and output
    slicing per BCR level: loads ``D_o`` into SMEM (16.5 KB), factors symmetric indefinite
    ``D_o = L diag(d) L^T``, and solves ``inv_r``, ``inv_d``, ``inv_l``, ``inv_u`` directly
    in 1 single CUDA Graph node.
    """

    @classmethod
    def default_spec(cls) -> FusedPipelineSpec:
        return FusedPipelineSpec()

    def aot_signature(self) -> AotSpec:
        mat_dim = SymDim("B_N_N", divisibility=1, min_value=1)
        vec_dim = SymDim("B_N", divisibility=1, min_value=1)
        return AotSpec(
            name="bcr_level_elim_f32",
            tensors=(
                SymbolicTensorSpec("d_odd", "float32", (mat_dim,), access="read"),
                SymbolicTensorSpec("l_odd", "float32", (mat_dim,), access="read"),
                SymbolicTensorSpec("u_odd", "float32", (mat_dim,), access="read"),
                SymbolicTensorSpec("r_odd", "float32", (vec_dim,), access="read"),
                SymbolicTensorSpec("inv_r", "float32", (vec_dim,), access="write"),
                SymbolicTensorSpec("inv_d", "float32", (mat_dim,), access="readwrite"),
                SymbolicTensorSpec("inv_l", "float32", (mat_dim,), access="readwrite"),
                SymbolicTensorSpec("inv_u", "float32", (mat_dim,), access="readwrite"),
            ),
        )

    def launch_config(self, n: int) -> LaunchConfig:
        if n <= 0:
            raise ValueError("n must be positive")
        if n > 64:
            raise ValueError(f"BcrLevelElimKernel requires n <= 64 (SMEM limit), got {n}")
        return LaunchConfig(grid=(n, 1, 1), block=(64, 1, 1), smem_bytes=(4096 + 128) * 4)

    @cute.jit
    def launch(
        self,
        d_odd: CuteTensorLike,
        l_odd: CuteTensorLike,
        u_odd: CuteTensorLike,
        r_odd: CuteTensorLike,
        inv_r: CuteTensorLike,
        inv_d: CuteTensorLike,
        inv_l: CuteTensorLike,
        inv_u: CuteTensorLike,
        num_blocks: IndexLike,
        n: IndexLike,
        stream: CuteStreamLike,
    ) -> None:
        """Launch fused FP32 odd-block BCR elimination across ``num_blocks`` CTAs."""
        g_d: GMemRead[F32] = GMemRead(d_odd, alignment_bytes=16)
        g_l: GMemRead[F32] = GMemRead(l_odd, alignment_bytes=16)
        g_u: GMemRead[F32] = GMemRead(u_odd, alignment_bytes=16)
        g_r: GMemRead[F32] = GMemRead(r_odd, alignment_bytes=16)
        g_ir: GMemWrite[F32] = GMemWrite(inv_r, alignment_bytes=16)
        g_id: GMemReadWrite[F32] = GMemReadWrite(inv_d, alignment_bytes=16)
        g_il: GMemReadWrite[F32] = GMemReadWrite(inv_l, alignment_bytes=16)
        g_iu: GMemReadWrite[F32] = GMemReadWrite(inv_u, alignment_bytes=16)
        self.kernel(g_d, g_l, g_u, g_r, g_ir, g_id, g_il, g_iu, n).launch(
            grid=(num_blocks, 1, 1),
            block=(64, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        d_odd: GMemRead[F32],
        l_odd: GMemRead[F32],
        u_odd: GMemRead[F32],
        r_odd: GMemRead[F32],
        inv_r: GMemWrite[F32],
        inv_d: GMemReadWrite[F32],
        inv_l: GMemReadWrite[F32],
        inv_u: GMemReadWrite[F32],
        n: IndexLike,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        bdim, _, _ = cute.arch.block_dim()

        # Static SMEM: (64*64 + 2*64)*4B = 16.5 KB (fits RTX 4090 with high occupancy)
        smem = cutlass.utils.SmemAllocator()
        s_mat = smem.allocate_tensor(cutlass.Float32, cute.make_layout((4096,)), 16)
        s_d = smem.allocate_tensor(cutlass.Float32, cute.make_layout((64,)), 16)
        s_col = smem.allocate_tensor(cutlass.Float32, cute.make_layout((64,)), 16)

        mat_base = bidx * n * n
        vec_base = bidx * n
        half = cutlass.Float32(0.5)
        zero = cutlass.Float32(0.0)
        one = cutlass.Float32(1.0)

        # 1. Load & symmetrize D_o into SMEM s_mat
        total_mat = n * n
        idx = tidx
        while idx < total_mat:
            r = idx // n
            c = idx - r * n
            v_rc = cutlass.Float32(d_odd.load(mat_base + r * n + c))
            v_cr = cutlass.Float32(d_odd.load(mat_base + c * n + r))
            s_mat[idx] = half * (v_rc + v_cr)
            idx = idx + bdim
        cute.arch.sync_threads()

        # 2. Cooperative SMEM D_o = L diag(d) L^T factorization (handles negative pivots)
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

        # 3. Copy L_o -> inv_l and U_o -> inv_u; fill implicit I -> inv_d
        idx_c = cutlass.Int32(tidx)
        while idx_c < total_mat:
            r = idx_c // n
            c = idx_c - r * n
            inv_d.store(one if r == c else zero, mat_base + idx_c)
            inv_l.store(cutlass.Float32(l_odd.load(mat_base + idx_c)), mat_base + idx_c)
            inv_u.store(cutlass.Float32(u_odd.load(mat_base + idx_c)), mat_base + idx_c)
            idx_c = idx_c + bdim
        idx_r = cutlass.Int32(tidx)
        while idx_r < n:
            inv_r.store(cutlass.Float32(r_odd.load(vec_base + idx_r)), vec_base + idx_r)
            idx_r = idx_r + bdim
        cute.arch.sync_threads()

        # 4. Solve inv_d = D_o^{-1} I, inv_l = D_o^{-1} L_o, inv_u = D_o^{-1} U_o in parallel
        col = cutlass.Int32(tidx)
        total_cols = cutlass.Int32(3) * n
        while col < total_cols:
            is_id = col < n
            is_il = (col >= n) and (col < cutlass.Int32(2) * n)
            c_loc = col if is_id else (col - n if is_il else col - cutlass.Int32(2) * n)
            if is_id:
                i = cutlass.Int32(1)
                while i < n:
                    acc = cutlass.Float32(inv_d.load(mat_base + i * n + c_loc))
                    j = n - n
                    while j < i:
                        acc = acc - s_mat[i * n + j] * cutlass.Float32(
                            inv_d.load(mat_base + j * n + c_loc)
                        )
                        j = j + 1
                    inv_d.store(acc, mat_base + i * n + c_loc)
                    i = i + 1
                i_d = n - n
                while i_d < n:
                    yv = cutlass.Float32(inv_d.load(mat_base + i_d * n + c_loc))
                    inv_d.store(yv / s_d[i_d], mat_base + i_d * n + c_loc)
                    i_d = i_d + 1
                i_b = n - 2
                while i_b >= 0:
                    acc_b = cutlass.Float32(inv_d.load(mat_base + i_b * n + c_loc))
                    j_b = i_b + 1
                    while j_b < n:
                        acc_b = acc_b - s_mat[j_b * n + i_b] * cutlass.Float32(
                            inv_d.load(mat_base + j_b * n + c_loc)
                        )
                        j_b = j_b + 1
                    inv_d.store(acc_b, mat_base + i_b * n + c_loc)
                    i_b = i_b - 1
            elif is_il:
                i = cutlass.Int32(1)
                while i < n:
                    acc = cutlass.Float32(inv_l.load(mat_base + i * n + c_loc))
                    j = n - n
                    while j < i:
                        acc = acc - s_mat[i * n + j] * cutlass.Float32(
                            inv_l.load(mat_base + j * n + c_loc)
                        )
                        j = j + 1
                    inv_l.store(acc, mat_base + i * n + c_loc)
                    i = i + 1
                i_d = n - n
                while i_d < n:
                    yv = cutlass.Float32(inv_l.load(mat_base + i_d * n + c_loc))
                    inv_l.store(yv / s_d[i_d], mat_base + i_d * n + c_loc)
                    i_d = i_d + 1
                i_b = n - 2
                while i_b >= 0:
                    acc_b = cutlass.Float32(inv_l.load(mat_base + i_b * n + c_loc))
                    j_b = i_b + 1
                    while j_b < n:
                        acc_b = acc_b - s_mat[j_b * n + i_b] * cutlass.Float32(
                            inv_l.load(mat_base + j_b * n + c_loc)
                        )
                        j_b = j_b + 1
                    inv_l.store(acc_b, mat_base + i_b * n + c_loc)
                    i_b = i_b - 1
            else:
                i = cutlass.Int32(1)
                while i < n:
                    acc = cutlass.Float32(inv_u.load(mat_base + i * n + c_loc))
                    j = n - n
                    while j < i:
                        acc = acc - s_mat[i * n + j] * cutlass.Float32(
                            inv_u.load(mat_base + j * n + c_loc)
                        )
                        j = j + 1
                    inv_u.store(acc, mat_base + i * n + c_loc)
                    i = i + 1
                i_d = n - n
                while i_d < n:
                    yv = cutlass.Float32(inv_u.load(mat_base + i_d * n + c_loc))
                    inv_u.store(yv / s_d[i_d], mat_base + i_d * n + c_loc)
                    i_d = i_d + 1
                i_b = n - 2
                while i_b >= 0:
                    acc_b = cutlass.Float32(inv_u.load(mat_base + i_b * n + c_loc))
                    j_b = i_b + 1
                    while j_b < n:
                        acc_b = acc_b - s_mat[j_b * n + i_b] * cutlass.Float32(
                            inv_u.load(mat_base + j_b * n + c_loc)
                        )
                        j_b = j_b + 1
                    inv_u.store(acc_b, mat_base + i_b * n + c_loc)
                    i_b = i_b - 1
            col = col + bdim

        # 5. Thread 0 solves single RHS vector inv_r = D_o^{-1} r_o in SMEM
        cute.arch.sync_threads()
        if tidx == 0:
            i_rf = cutlass.Int32(0)
            while i_rf < n:
                s_col[i_rf] = cutlass.Float32(r_odd.load(vec_base + i_rf))
                i_rf = i_rf + 1
            i_f = cutlass.Int32(1)
            while i_f < n:
                acc_f = s_col[i_f]
                j_f = n - n
                while j_f < i_f:
                    acc_f = acc_f - s_mat[i_f * n + j_f] * s_col[j_f]
                    j_f = j_f + 1
                s_col[i_f] = acc_f
                i_f = i_f + 1
            i_df = n - n
            while i_df < n:
                s_col[i_df] = s_col[i_df] / s_d[i_df]
                i_df = i_df + 1
            i_bf = n - 2
            while i_bf >= 0:
                acc_bf = s_col[i_bf]
                j_bf = i_bf + 1
                while j_bf < n:
                    acc_bf = acc_bf - s_mat[j_bf * n + i_bf] * s_col[j_bf]
                    j_bf = j_bf + 1
                s_col[i_bf] = acc_bf
                i_bf = i_bf - 1
            i_rw = n - n
            while i_rw < n:
                inv_r.store(s_col[i_rw], vec_base + i_rw)
                i_rw = i_rw + 1


@aot_kernel("fused_bcr_schur_f32")
class FusedBcrSchurKernel(CuteKernel[FusedPipelineSpec]):
    """Universal fused FP32 per-level BCR factorization + solve + Schur update (``n <= 48``).

    Keeps ``D_o``, ``L_o``, ``U_o``, and ``r_o`` entirely in SMEM (~27.6 KB static) with
    ``block=128`` so all ``2*n + 1`` triangular solve columns execute in parallel in SMEM
    with zero global-memory roundtrips. Writes non-overlapping per-odd-block Schur updates
    (zero atomics, zero race conditions).
    """

    @classmethod
    def default_spec(cls) -> FusedPipelineSpec:
        return FusedPipelineSpec()

    def aot_signature(self) -> AotSpec:
        mat_dim = SymDim("B_N_N", divisibility=1, min_value=1)
        vec_dim = SymDim("B_N", divisibility=1, min_value=1)
        return AotSpec(
            name="fused_bcr_schur_f32",
            tensors=(
                SymbolicTensorSpec("d_odd", "float32", (mat_dim,), access="read"),
                SymbolicTensorSpec("l_odd", "float32", (mat_dim,), access="read"),
                SymbolicTensorSpec("u_odd", "float32", (mat_dim,), access="read"),
                SymbolicTensorSpec("r_odd", "float32", (vec_dim,), access="read"),
                SymbolicTensorSpec("u_even_prev", "float32", (mat_dim,), access="read"),
                SymbolicTensorSpec("l_even_next", "float32", (mat_dim,), access="read"),
                SymbolicTensorSpec("inv_l", "float32", (mat_dim,), access="write"),
                SymbolicTensorSpec("inv_u", "float32", (mat_dim,), access="write"),
                SymbolicTensorSpec("sol_o", "float32", (vec_dim,), access="write"),
                SymbolicTensorSpec("d_prev_out", "float32", (mat_dim,), access="write"),
                SymbolicTensorSpec("u_fill_out", "float32", (mat_dim,), access="write"),
                SymbolicTensorSpec("r_prev_out", "float32", (vec_dim,), access="write"),
                SymbolicTensorSpec("d_next_out", "float32", (mat_dim,), access="write"),
                SymbolicTensorSpec("l_fill_out", "float32", (mat_dim,), access="write"),
                SymbolicTensorSpec("r_next_out", "float32", (vec_dim,), access="write"),
            ),
        )

    def launch_config(self, n: int) -> LaunchConfig:
        if n <= 0:
            raise ValueError("n must be positive")
        if n > 48:
            raise ValueError(f"FusedBcrSchurKernel requires n <= 48 (SMEM limit), got {n}")
        return LaunchConfig(
            grid=(n, 1, 1), block=(128, 1, 1), smem_bytes=(3 * 48 * 48 + 3 * 48) * 4
        )

    @cute.jit
    def launch(
        self,
        d_odd: CuteTensorLike,
        l_odd: CuteTensorLike,
        u_odd: CuteTensorLike,
        r_odd: CuteTensorLike,
        u_even_prev: CuteTensorLike,
        l_even_next: CuteTensorLike,
        inv_l: CuteTensorLike,
        inv_u: CuteTensorLike,
        sol_o: CuteTensorLike,
        d_prev_out: CuteTensorLike,
        u_fill_out: CuteTensorLike,
        r_prev_out: CuteTensorLike,
        d_next_out: CuteTensorLike,
        l_fill_out: CuteTensorLike,
        r_next_out: CuteTensorLike,
        batch_size: IndexLike,
        n_odd: IndexLike,
        n_left: IndexLike,
        n: IndexLike,
        stream: CuteStreamLike,
    ) -> None:
        """Launch fused FP32 BCR factorization, SMEM solve, and Schur update."""
        self.kernel(
            GMemRead[F32](d_odd, alignment_bytes=16),
            GMemRead[F32](l_odd, alignment_bytes=16),
            GMemRead[F32](u_odd, alignment_bytes=16),
            GMemRead[F32](r_odd, alignment_bytes=16),
            GMemRead[F32](u_even_prev, alignment_bytes=16),
            GMemRead[F32](l_even_next, alignment_bytes=16),
            GMemWrite[F32](inv_l, alignment_bytes=16),
            GMemWrite[F32](inv_u, alignment_bytes=16),
            GMemWrite[F32](sol_o, alignment_bytes=16),
            GMemWrite[F32](d_prev_out, alignment_bytes=16),
            GMemWrite[F32](u_fill_out, alignment_bytes=16),
            GMemWrite[F32](r_prev_out, alignment_bytes=16),
            GMemWrite[F32](d_next_out, alignment_bytes=16),
            GMemWrite[F32](l_fill_out, alignment_bytes=16),
            GMemWrite[F32](r_next_out, alignment_bytes=16),
            n_odd,
            n_left,
            n,
        ).launch(
            grid=(batch_size * n_odd, 1, 1),
            block=(128, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        d_odd: GMemRead[F32],
        l_odd: GMemRead[F32],
        u_odd: GMemRead[F32],
        r_odd: GMemRead[F32],
        u_even_prev: GMemRead[F32],
        l_even_next: GMemRead[F32],
        inv_l: GMemWrite[F32],
        inv_u: GMemWrite[F32],
        sol_o: GMemWrite[F32],
        d_prev_out: GMemWrite[F32],
        u_fill_out: GMemWrite[F32],
        r_prev_out: GMemWrite[F32],
        d_next_out: GMemWrite[F32],
        l_fill_out: GMemWrite[F32],
        r_next_out: GMemWrite[F32],
        n_odd: IndexLike,
        n_left: IndexLike,
        n: IndexLike,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        bdim, _, _ = cute.arch.block_dim()

        # Static SMEM: (3*48*48 + 3*48)*4B = 28,224 B (~27.6 KB << 48 KB limit)
        smem = cutlass.utils.SmemAllocator()
        s_mat = smem.allocate_tensor(cutlass.Float32, cute.make_layout((2304,)), 16)
        s_l = smem.allocate_tensor(cutlass.Float32, cute.make_layout((2304,)), 16)
        s_u = smem.allocate_tensor(cutlass.Float32, cute.make_layout((2304,)), 16)
        s_d = smem.allocate_tensor(cutlass.Float32, cute.make_layout((48,)), 16)
        s_col = smem.allocate_tensor(cutlass.Float32, cute.make_layout((48,)), 16)
        s_r = smem.allocate_tensor(cutlass.Float32, cute.make_layout((48,)), 16)

        mat_base = bidx * n * n
        vec_base = bidx * n
        o_idx = bidx - (bidx // n_odd) * n_odd
        has_next = o_idx < n_left
        half = cutlass.Float32(0.5)
        zero = cutlass.Float32(0.0)

        # 1. Coalesced load of D_o (symmetrized), L_o, U_o, r_o into SMEM
        total_mat = n * n
        idx = cutlass.Int32(tidx)
        while idx < total_mat:
            r = idx // n
            c = idx - r * n
            v_rc = cutlass.Float32(d_odd.load(mat_base + r * n + c))
            v_cr = cutlass.Float32(d_odd.load(mat_base + c * n + r))
            s_mat[idx] = half * (v_rc + v_cr)
            s_l[idx] = cutlass.Float32(l_odd.load(mat_base + idx))
            s_u[idx] = cutlass.Float32(u_odd.load(mat_base + idx))
            idx = idx + bdim
        idx_r = cutlass.Int32(tidx)
        while idx_r < n:
            s_r[idx_r] = cutlass.Float32(r_odd.load(vec_base + idx_r))
            idx_r = idx_r + bdim
        cute.arch.sync_threads()

        # 2. Cooperative SMEM D_o = L diag(d) L^T factorization
        k = cutlass.Int32(0)
        while k < n:
            dk = s_mat[k * n + k]
            if tidx == 0:
                s_d[k] = dk
            rem = n - (k + cutlass.Int32(1))
            if rem > 0:
                r_off = cutlass.Int32(tidx)
                while r_off < rem:
                    rr = k + cutlass.Int32(1) + r_off
                    raw_col = s_mat[rr * n + k]
                    s_col[rr] = raw_col
                    s_mat[rr * n + k] = raw_col / dk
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
                        s_mat[rr * n + cc] = s_mat[rr * n + cc] - s_mat[rr * n + k] * s_col[cc]
                    t_idx = t_idx + bdim
                cute.arch.sync_threads()
            k = k + cutlass.Int32(1)
        cute.arch.sync_threads()

        # 3. 1-wave parallel SMEM solve for ALL (2*n + 1) columns (s_l, s_u, s_r)
        col = cutlass.Int32(tidx)
        two_n = cutlass.Int32(2) * n
        total_cols = two_n + cutlass.Int32(1)
        while col < total_cols:
            if col < n:
                c_l = col
                i = cutlass.Int32(1)
                while i < n:
                    acc = s_l[i * n + c_l]
                    j = cutlass.Int32(0)
                    while j < i:
                        acc = acc - s_mat[i * n + j] * s_l[j * n + c_l]
                        j = j + cutlass.Int32(1)
                    s_l[i * n + c_l] = acc
                    i = i + cutlass.Int32(1)
                i_d = cutlass.Int32(0)
                while i_d < n:
                    s_l[i_d * n + c_l] = s_l[i_d * n + c_l] / s_d[i_d]
                    i_d = i_d + cutlass.Int32(1)
                i_b = n - cutlass.Int32(2)
                while i_b >= 0:
                    acc_b = s_l[i_b * n + c_l]
                    j_b = i_b + cutlass.Int32(1)
                    while j_b < n:
                        acc_b = acc_b - s_mat[j_b * n + i_b] * s_l[j_b * n + c_l]
                        j_b = j_b + cutlass.Int32(1)
                    s_l[i_b * n + c_l] = acc_b
                    i_b = i_b - cutlass.Int32(1)
            elif col < two_n:
                c_u = col - n
                i = cutlass.Int32(1)
                while i < n:
                    acc = s_u[i * n + c_u]
                    j = cutlass.Int32(0)
                    while j < i:
                        acc = acc - s_mat[i * n + j] * s_u[j * n + c_u]
                        j = j + cutlass.Int32(1)
                    s_u[i * n + c_u] = acc
                    i = i + cutlass.Int32(1)
                i_d = cutlass.Int32(0)
                while i_d < n:
                    s_u[i_d * n + c_u] = s_u[i_d * n + c_u] / s_d[i_d]
                    i_d = i_d + cutlass.Int32(1)
                i_b = n - cutlass.Int32(2)
                while i_b >= 0:
                    acc_b = s_u[i_b * n + c_u]
                    j_b = i_b + cutlass.Int32(1)
                    while j_b < n:
                        acc_b = acc_b - s_mat[j_b * n + i_b] * s_u[j_b * n + c_u]
                        j_b = j_b + cutlass.Int32(1)
                    s_u[i_b * n + c_u] = acc_b
                    i_b = i_b - cutlass.Int32(1)
            else:
                i = cutlass.Int32(1)
                while i < n:
                    acc = s_r[i]
                    j = cutlass.Int32(0)
                    while j < i:
                        acc = acc - s_mat[i * n + j] * s_r[j]
                        j = j + cutlass.Int32(1)
                    s_r[i] = acc
                    i = i + cutlass.Int32(1)
                i_d = cutlass.Int32(0)
                while i_d < n:
                    s_r[i_d] = s_r[i_d] / s_d[i_d]
                    i_d = i_d + cutlass.Int32(1)
                i_b = n - cutlass.Int32(2)
                while i_b >= 0:
                    acc_b = s_r[i_b]
                    j_b = i_b + cutlass.Int32(1)
                    while j_b < n:
                        acc_b = acc_b - s_mat[j_b * n + i_b] * s_r[j_b]
                        j_b = j_b + cutlass.Int32(1)
                    s_r[i_b] = acc_b
                    i_b = i_b - cutlass.Int32(1)
            col = col + bdim
        cute.arch.sync_threads()

        # 4. Write inv_l, inv_u, sol_o for back-substitution
        idx_w = cutlass.Int32(tidx)
        while idx_w < total_mat:
            inv_l.store(s_l[idx_w], mat_base + idx_w)
            inv_u.store(s_u[idx_w], mat_base + idx_w)
            idx_w = idx_w + bdim
        idx_rw = cutlass.Int32(tidx)
        while idx_rw < n:
            sol_o.store(s_r[idx_rw], vec_base + idx_rw)
            idx_rw = idx_rw + bdim

        # 5. Direct in-CTA Schur complement products from hot SMEM s_l, s_u, s_r
        idx_s = cutlass.Int32(tidx)
        while idx_s < total_mat:
            r = idx_s // n
            c = idx_s - r * n
            acc_dp = zero
            acc_uf = zero
            acc_dn = zero
            acc_lf = zero
            kk = cutlass.Int32(0)
            while kk < n:
                up = cutlass.Float32(u_even_prev.load(mat_base + r * n + kk))
                acc_dp = acc_dp + up * s_l[kk * n + c]
                acc_uf = acc_uf - up * s_u[kk * n + c]
                if has_next:
                    ln = cutlass.Float32(l_even_next.load(mat_base + r * n + kk))
                    acc_dn = acc_dn + ln * s_u[kk * n + c]
                    acc_lf = acc_lf - ln * s_l[kk * n + c]
                kk = kk + cutlass.Int32(1)
            d_prev_out.store(acc_dp, mat_base + idx_s)
            u_fill_out.store(acc_uf, mat_base + idx_s)
            d_next_out.store(acc_dn, mat_base + idx_s)
            l_fill_out.store(acc_lf, mat_base + idx_s)
            idx_s = idx_s + bdim

        idx_rv = cutlass.Int32(tidx)
        while idx_rv < n:
            acc_rp = zero
            acc_rn = zero
            kk = cutlass.Int32(0)
            while kk < n:
                rv = s_r[kk]
                acc_rp = acc_rp + cutlass.Float32(u_even_prev.load(mat_base + idx_rv * n + kk)) * rv
                if has_next:
                    acc_rn = (
                        acc_rn + cutlass.Float32(l_even_next.load(mat_base + idx_rv * n + kk)) * rv
                    )
                kk = kk + cutlass.Int32(1)
            r_prev_out.store(acc_rp, vec_base + idx_rv)
            r_next_out.store(acc_rn, vec_base + idx_rv)
            idx_rv = idx_rv + bdim


@aot_kernel("fused_bcr_backsub_f32")
class FusedBcrBackSubKernel(CuteKernel[FusedPipelineSpec]):
    """Universal fused FP32 BCR odd-block back-substitution kernel (1 launch/level)."""

    @classmethod
    def default_spec(cls) -> FusedPipelineSpec:
        return FusedPipelineSpec()

    def aot_signature(self) -> AotSpec:
        mat_dim = SymDim("B_N_N", divisibility=1, min_value=1)
        vec_dim = SymDim("B_N", divisibility=1, min_value=1)
        return AotSpec(
            name="fused_bcr_backsub_f32",
            tensors=(
                SymbolicTensorSpec("sol_o", "float32", (vec_dim,), access="read"),
                SymbolicTensorSpec("inv_l", "float32", (mat_dim,), access="read"),
                SymbolicTensorSpec("inv_u", "float32", (mat_dim,), access="read"),
                SymbolicTensorSpec("x_even", "float32", (vec_dim,), access="read"),
                SymbolicTensorSpec("x_odd_out", "float32", (vec_dim,), access="write"),
            ),
        )

    def launch_config(self, n: int) -> LaunchConfig:
        if n <= 0:
            raise ValueError("n must be positive")
        return LaunchConfig(grid=(n, 1, 1), block=(64, 1, 1), smem_bytes=0)

    @cute.jit
    def launch(
        self,
        sol_o: CuteTensorLike,
        inv_l: CuteTensorLike,
        inv_u: CuteTensorLike,
        x_even: CuteTensorLike,
        x_odd_out: CuteTensorLike,
        batch_size: IndexLike,
        n_odd: IndexLike,
        n_even: IndexLike,
        n: IndexLike,
        stream: CuteStreamLike,
    ) -> None:
        """Compute ``x_odd = sol_o - inv_l @ x_even[o] - inv_u @ x_even[o+1]``."""
        self.kernel(
            GMemRead[F32](sol_o, alignment_bytes=16),
            GMemRead[F32](inv_l, alignment_bytes=16),
            GMemRead[F32](inv_u, alignment_bytes=16),
            GMemRead[F32](x_even, alignment_bytes=16),
            GMemWrite[F32](x_odd_out, alignment_bytes=16),
            n_odd,
            n_even,
            n,
        ).launch(
            grid=(batch_size * n_odd, 1, 1),
            block=(64, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        sol_o: GMemRead[F32],
        inv_l: GMemRead[F32],
        inv_u: GMemRead[F32],
        x_even: GMemRead[F32],
        x_odd_out: GMemWrite[F32],
        n_odd: IndexLike,
        n_even: IndexLike,
        n: IndexLike,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        bdim, _, _ = cute.arch.block_dim()

        b = bidx // n_odd
        o = bidx - b * n_odd
        has_next = (o + cutlass.Int32(1)) < n_even
        mat_base = bidx * n * n
        vec_base = bidx * n
        xp_base = (b * n_even + o) * n
        xn_base = (b * n_even + o + cutlass.Int32(1)) * n

        row = cutlass.Int32(tidx)
        while row < n:
            acc = cutlass.Float32(sol_o.load(vec_base + row))
            k = cutlass.Int32(0)
            while k < n:
                acc = acc - cutlass.Float32(inv_l.load(mat_base + row * n + k)) * cutlass.Float32(
                    x_even.load(xp_base + k)
                )
                if has_next:
                    acc = acc - cutlass.Float32(
                        inv_u.load(mat_base + row * n + k)
                    ) * cutlass.Float32(x_even.load(xn_base + k))
                k = k + cutlass.Int32(1)
            x_odd_out.store(acc, vec_base + row)
            row = row + bdim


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
            grid=(n, 1, 1), block=(128, 1, 1), smem_bytes=(3 * 48 * 48 + 3 * 48) * 4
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
        ).launch(grid=(batch_size * n_odd, 1, 1), block=(128, 1, 1), stream=stream)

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
        s_d = smem.allocate_tensor(cutlass.Float32, cute.make_layout((48,)), 16)
        s_col = smem.allocate_tensor(cutlass.Float32, cute.make_layout((48,)), 16)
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

        # 1. Load D[odd], L[odd], U[odd], r[odd] directly from flat L2 buffer
        idx = cutlass.Int32(tidx)
        while idx < nn:
            r = idx // n
            c = idx - r * n
            v_rc = cutlass.Float32(d_flat.load(odd_mat + r * n + c))
            v_cr = cutlass.Float32(d_flat.load(odd_mat + c * n + r))
            s_mat[idx] = half * (v_rc + v_cr)
            s_l[idx] = cutlass.Float32(l_flat.load(odd_mat + idx))
            s_u[idx] = cutlass.Float32(u_flat.load(odd_mat + idx))
            idx = idx + bdim
        idx_r = cutlass.Int32(tidx)
        while idx_r < n:
            s_r[idx_r] = cutlass.Float32(r_flat.load(odd_vec + idx_r))
            idx_r = idx_r + bdim
        cute.arch.sync_threads()

        # 2. Cooperative SMEM LDL^T factorization
        k = cutlass.Int32(0)
        while k < n:
            dk = s_mat[k * n + k]
            if tidx == 0:
                s_d[k] = dk
            rem = n - (k + cutlass.Int32(1))
            if rem > 0:
                r_off = cutlass.Int32(tidx)
                while r_off < rem:
                    rr = k + cutlass.Int32(1) + r_off
                    raw_col = s_mat[rr * n + k]
                    s_col[rr] = raw_col
                    s_mat[rr * n + k] = raw_col / dk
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
                        s_mat[rr * n + cc] = s_mat[rr * n + cc] - s_mat[rr * n + k] * s_col[cc]
                    t_idx = t_idx + bdim
                cute.arch.sync_threads()
            k = k + cutlass.Int32(1)
        cute.arch.sync_threads()

        # 3. 1-wave parallel SMEM solve for all (2*n + 1) columns
        col = cutlass.Int32(tidx)
        two_n = cutlass.Int32(2) * n
        total_cols = two_n + cutlass.Int32(1)
        while col < total_cols:
            if col < n:
                c_l = col
                i = cutlass.Int32(1)
                while i < n:
                    acc = s_l[i * n + c_l]
                    j = cutlass.Int32(0)
                    while j < i:
                        acc = acc - s_mat[i * n + j] * s_l[j * n + c_l]
                        j = j + cutlass.Int32(1)
                    s_l[i * n + c_l] = acc
                    i = i + cutlass.Int32(1)
                i_d = cutlass.Int32(0)
                while i_d < n:
                    s_l[i_d * n + c_l] = s_l[i_d * n + c_l] / s_d[i_d]
                    i_d = i_d + cutlass.Int32(1)
                i_b = n - cutlass.Int32(2)
                while i_b >= 0:
                    acc_b = s_l[i_b * n + c_l]
                    j_b = i_b + cutlass.Int32(1)
                    while j_b < n:
                        acc_b = acc_b - s_mat[j_b * n + i_b] * s_l[j_b * n + c_l]
                        j_b = j_b + cutlass.Int32(1)
                    s_l[i_b * n + c_l] = acc_b
                    i_b = i_b - cutlass.Int32(1)
            elif col < two_n:
                c_u = col - n
                i = cutlass.Int32(1)
                while i < n:
                    acc = s_u[i * n + c_u]
                    j = cutlass.Int32(0)
                    while j < i:
                        acc = acc - s_mat[i * n + j] * s_u[j * n + c_u]
                        j = j + cutlass.Int32(1)
                    s_u[i * n + c_u] = acc
                    i = i + cutlass.Int32(1)
                i_d = cutlass.Int32(0)
                while i_d < n:
                    s_u[i_d * n + c_u] = s_u[i_d * n + c_u] / s_d[i_d]
                    i_d = i_d + cutlass.Int32(1)
                i_b = n - cutlass.Int32(2)
                while i_b >= 0:
                    acc_b = s_u[i_b * n + c_u]
                    j_b = i_b + cutlass.Int32(1)
                    while j_b < n:
                        acc_b = acc_b - s_mat[j_b * n + i_b] * s_u[j_b * n + c_u]
                        j_b = j_b + cutlass.Int32(1)
                    s_u[i_b * n + c_u] = acc_b
                    i_b = i_b - cutlass.Int32(1)
            else:
                i = cutlass.Int32(1)
                while i < n:
                    acc = s_r[i]
                    j = cutlass.Int32(0)
                    while j < i:
                        acc = acc - s_mat[i * n + j] * s_r[j]
                        j = j + cutlass.Int32(1)
                    s_r[i] = acc
                    i = i + cutlass.Int32(1)
                i_d = cutlass.Int32(0)
                while i_d < n:
                    s_r[i_d] = s_r[i_d] / s_d[i_d]
                    i_d = i_d + cutlass.Int32(1)
                i_b = n - cutlass.Int32(2)
                while i_b >= 0:
                    acc_b = s_r[i_b]
                    j_b = i_b + cutlass.Int32(1)
                    while j_b < n:
                        acc_b = acc_b - s_mat[j_b * n + i_b] * s_r[j_b]
                        j_b = j_b + cutlass.Int32(1)
                    s_r[i_b] = acc_b
                    i_b = i_b - cutlass.Int32(1)
            col = col + bdim
        cute.arch.sync_threads()

        # 4. Write inv_l, inv_u, sol + saved LDL^T & coupling factors into disjoint slot `odd_i`
        idx_w = cutlass.Int32(tidx)
        while idx_w < nn:
            inv_l_flat.store(s_l[idx_w], odd_mat + idx_w)
            inv_u_flat.store(s_u[idx_w], odd_mat + idx_w)
            ldlt_l_flat.store(s_mat[idx_w], odd_mat + idx_w)
            u_prev_saved.store(cutlass.Float32(u_flat.load(prev_mat + idx_w)), odd_mat + idx_w)
            l_next_saved.store(
                cutlass.Float32(l_flat.load(next_mat + idx_w)) if has_next else zero,
                odd_mat + idx_w,
            )
            idx_w = idx_w + bdim
        idx_rw = cutlass.Int32(tidx)
        while idx_rw < n:
            sol_flat.store(s_r[idx_rw], odd_vec + idx_rw)
            ldlt_d_flat.store(s_d[idx_rw], odd_vec + idx_rw)
            idx_rw = idx_rw + bdim

        # 5. Compute non-overlapping Schur contributions from hot SMEM
        idx_s = cutlass.Int32(tidx)
        while idx_s < nn:
            r = idx_s // n
            c = idx_s - r * n
            acc_dp = zero
            acc_uf = zero
            acc_dn = zero
            acc_lf = zero
            kk = cutlass.Int32(0)
            while kk < n:
                up = cutlass.Float32(u_flat.load(prev_mat + r * n + kk))
                acc_dp = acc_dp + up * s_l[kk * n + c]
                acc_uf = acc_uf - up * s_u[kk * n + c]
                if has_next:
                    ln = cutlass.Float32(l_flat.load(next_mat + r * n + kk))
                    acc_dn = acc_dn + ln * s_u[kk * n + c]
                    acc_lf = acc_lf - ln * s_l[kk * n + c]
                kk = kk + cutlass.Int32(1)
            d_prev.store(acc_dp, c_mat + idx_s)
            u_fill.store(acc_uf, c_mat + idx_s)
            d_next.store(acc_dn, c_mat + idx_s)
            l_fill.store(acc_lf, c_mat + idx_s)
            idx_s = idx_s + bdim

        idx_rv = cutlass.Int32(tidx)
        while idx_rv < n:
            acc_rp = zero
            acc_rn = zero
            kk = cutlass.Int32(0)
            while kk < n:
                rv = s_r[kk]
                acc_rp = acc_rp + cutlass.Float32(u_flat.load(prev_mat + idx_rv * n + kk)) * rv
                if has_next:
                    acc_rn = acc_rn + cutlass.Float32(l_flat.load(next_mat + idx_rv * n + kk)) * rv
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
        return LaunchConfig(grid=(n, 1, 1), block=(64, 1, 1), smem_bytes=(48 * 48 + 2 * 48) * 4)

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

        # Static SMEM: (48*48 + 2*48)*4B = 9.6 KB
        smem = cutlass.utils.SmemAllocator()
        s_l = smem.allocate_tensor(cutlass.Float32, cute.make_layout((2304,)), 16)
        s_d = smem.allocate_tensor(cutlass.Float32, cute.make_layout((48,)), 16)
        s_r = smem.allocate_tensor(cutlass.Float32, cute.make_layout((48,)), 16)

        idx = cutlass.Int32(tidx)
        while idx < nn:
            s_l[idx] = cutlass.Float32(ldlt_l_flat.load(odd_mat + idx))
            idx = idx + bdim
        idx_r = cutlass.Int32(tidx)
        while idx_r < n:
            s_d[idx_r] = cutlass.Float32(ldlt_d_flat.load(odd_vec + idx_r))
            s_r[idx_r] = cutlass.Float32(r_flat.load(odd_vec + idx_r))
            idx_r = idx_r + bdim
        cute.arch.sync_threads()

        # Single-RHS triangular solve in hot SMEM (zero LDL^T factorization!)
        if tidx == 0:
            i_f = cutlass.Int32(1)
            while i_f < n:
                acc_f = s_r[i_f]
                j_f = cutlass.Int32(0)
                while j_f < i_f:
                    acc_f = acc_f - s_l[i_f * n + j_f] * s_r[j_f]
                    j_f = j_f + cutlass.Int32(1)
                s_r[i_f] = acc_f
                i_f = i_f + cutlass.Int32(1)
            i_d = cutlass.Int32(0)
            while i_d < n:
                s_r[i_d] = s_r[i_d] / s_d[i_d]
                i_d = i_d + cutlass.Int32(1)
            i_b = n - cutlass.Int32(2)
            while i_b >= 0:
                acc_b = s_r[i_b]
                j_b = i_b + cutlass.Int32(1)
                while j_b < n:
                    acc_b = acc_b - s_l[j_b * n + i_b] * s_r[j_b]
                    j_b = j_b + cutlass.Int32(1)
                s_r[i_b] = acc_b
                i_b = i_b - cutlass.Int32(1)
        cute.arch.sync_threads()

        # Parallel mat-vec contributions + store sol_o
        row = cutlass.Int32(tidx)
        while row < n:
            sol_flat.store(s_r[row], odd_vec + row)
            acc_rp = zero
            acc_rn = zero
            kk = cutlass.Int32(0)
            while kk < n:
                rv = s_r[kk]
                acc_rp = acc_rp + cutlass.Float32(u_prev_saved.load(odd_mat + row * n + kk)) * rv
                if has_next:
                    acc_rn = (
                        acc_rn + cutlass.Float32(l_next_saved.load(odd_mat + row * n + kk)) * rv
                    )
                kk = kk + cutlass.Int32(1)
            r_prev.store(acc_rp, c_vec + row)
            r_next.store(acc_rn, c_vec + row)
            row = row + bdim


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
    "BcrLevelElimKernel",
    "BlockedLdltKernel",
    "BucketedCondenseSchurKernel",
    "BucketedRecoveryKernel",
    "FlatBcrBackSubKernel",
    "FlatBcrMergeKernel",
    "FlatBcrRhsFwdKernel",
    "FlatBcrRhsMergeKernel",
    "FlatBcrSchurKernel",
    "FusedBcrBackSubKernel",
    "FusedBcrSchurKernel",
    "MultiCtaPanelTrsmKernel",
    "MultiCtaTrailingGemmKernel",
    "NodeParallelFusedKernel",
    "PanelDiagLuKernel",
    "PanelLuTrsmKernel",
    "PersistentBcrFactorSolveKernel",
    "SymmetricLdltKernel",
    "TailStateMachineFusedKernel",
    "TriSolveKernel",
]
