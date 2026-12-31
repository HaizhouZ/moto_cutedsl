"""Batched Hippo/Moto SQP+IPM+projection CuTe DSL kernel."""

from __future__ import annotations

from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel
from kCuteDSL.core import CuteKernel, GMemRead, GMemReadWrite, LaunchConfig
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F32, F64, I32, CuteStreamLike, CuteTensorLike, IndexLike

from moto_cutedsl.optimizers.sqp.components import IpmBarrierComponent
from moto_cutedsl.optimizers.sqp.spec import SqpIpmSpec


@aot_kernel("hippo_sqp_step")
class SqpIpmKernel(CuteKernel[SqpIpmSpec]):
    """Batched primal-dual IPM + fraction-to-boundary + adaptive barrier CuTe DSL kernel.

    Updates ``(primal, duals_eq, slacks, duals_ineq, barrier_mu)`` in-place across
    all ``batch_size`` problems sharing one ``ProblemFormulation`` structure using
    per-problem fraction-to-boundary step sizes ``(alpha_p, alpha_d)`` and
    complementarity gap ``s^T z / m``.
    """

    @classmethod
    def default_spec(cls) -> SqpIpmSpec:
        return SqpIpmSpec()

    def aot_signature(self) -> AotSpec:
        primal_dim = SymDim("B_N_primal", divisibility=1, min_value=1)
        eq_dim = SymDim("B_N_eq", divisibility=1, min_value=1)
        ineq_dim = SymDim("B_N_ineq", divisibility=1, min_value=1)
        batch = SymDim("B", divisibility=1, min_value=1)
        return AotSpec(
            name="hippo_sqp_step",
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
        batch_size: IndexLike,
        n_primal: IndexLike,
        n_eq: IndexLike,
        n_ineq: IndexLike,
        stream: CuteStreamLike,
    ) -> None:
        g_primal: GMemReadWrite[F32] = GMemReadWrite(primal, alignment_bytes=16)
        g_duals_eq: GMemReadWrite[F32] = GMemReadWrite(duals_eq, alignment_bytes=16)
        g_slacks: GMemReadWrite[F32] = GMemReadWrite(slacks, alignment_bytes=16)
        g_duals_ineq: GMemReadWrite[F32] = GMemReadWrite(duals_ineq, alignment_bytes=16)
        g_mu: GMemReadWrite[F32] = GMemReadWrite(barrier_mu, alignment_bytes=16)
        g_dp: GMemRead[F32] = GMemRead(step_primal, alignment_bytes=16)
        g_dlam: GMemRead[F32] = GMemRead(step_duals_eq, alignment_bytes=16)
        g_ds: GMemRead[F32] = GMemRead(step_slacks, alignment_bytes=16)
        g_dz: GMemRead[F32] = GMemRead(step_duals_ineq, alignment_bytes=16)
        g_ap: GMemRead[F32] = GMemRead(alpha_p, alignment_bytes=16)
        g_ad: GMemRead[F32] = GMemRead(alpha_d, alignment_bytes=16)
        g_gap: GMemRead[F32] = GMemRead(comp_gap, alignment_bytes=16)

        max_dim = n_primal
        if n_eq > max_dim:
            max_dim = n_eq
        if n_ineq > max_dim:
            max_dim = n_ineq
        total_work = batch_size * max_dim
        threads = self.spec.block_size
        blocks = (total_work + threads - 1) // threads

        self.kernel(
            g_primal,
            g_duals_eq,
            g_slacks,
            g_duals_ineq,
            g_mu,
            g_dp,
            g_dlam,
            g_ds,
            g_dz,
            g_ap,
            g_ad,
            g_gap,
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
        batch_size: IndexLike,
        n_primal: IndexLike,
        n_eq: IndexLike,
        n_ineq: IndexLike,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        bdim, _, _ = cute.arch.block_dim()
        gid = bidx * bdim + tidx

        barrier = IpmBarrierComponent(self.spec)

        # Primal variables: y <- y + alpha_p[b] * dy
        if gid < batch_size * n_primal:
            b_p = gid // n_primal
            ap_p = cutlass.Float32(alpha_p.load(b_p))
            y_val = cutlass.Float32(primal.load(gid))
            dy_val = cutlass.Float32(step_primal.load(gid))
            primal.store(y_val + ap_p * dy_val, gid)

        # Equality/dynamics multipliers: lam <- lam + alpha_d[b] * dlam
        if gid < batch_size * n_eq:
            b_e = gid // n_eq
            ad_e = cutlass.Float32(alpha_d.load(b_e))
            lam_val = cutlass.Float32(duals_eq.load(gid))
            dlam_val = cutlass.Float32(step_duals_eq.load(gid))
            duals_eq.store(lam_val + ad_e * dlam_val, gid)

        # Slacks & inequality duals with positivity guard
        if gid < batch_size * n_ineq:
            b_i = gid // n_ineq
            ap_i = cutlass.Float32(alpha_p.load(b_i))
            ad_i = cutlass.Float32(alpha_d.load(b_i))
            s_val = cutlass.Float32(slacks.load(gid))
            ds_val = cutlass.Float32(step_slacks.load(gid))
            z_val = cutlass.Float32(duals_ineq.load(gid))
            dz_val = cutlass.Float32(step_duals_ineq.load(gid))
            slacks.store(barrier.positive_update(s_val, ap_i, ds_val), gid)
            duals_ineq.store(barrier.positive_update(z_val, ad_i, dz_val), gid)

        # Per-problem adaptive barrier update: mu <- max(mu_min, min(shrink * mu, factor * gap))
        if gid < batch_size:
            mu_val = cutlass.Float32(barrier_mu.load(gid))
            gap_val = cutlass.Float32(comp_gap.load(gid))
            barrier_mu.store(barrier.adaptive_barrier_next(mu_val, gap_val), gid)


@aot_kernel("aot_sqp_ipm_f64")
class AotSqpIpmF64Kernel(CuteKernel[SqpIpmSpec]):
    """Full-FP64 batched primal-dual + SOCP-aware state update kernel (zero scalar args).

    Preserves negative transverse components on cone rows (``row_is_cone[k] != 0``) while
    clamping linear inequality slacks/duals to ``>= 1e-12``.
    """

    @classmethod
    def default_spec(cls) -> SqpIpmSpec:
        return SqpIpmSpec()

    def aot_signature(self) -> AotSpec:
        b = SymDim("B", divisibility=1, min_value=1)
        ny = SymDim("NY", divisibility=1, min_value=1)
        ne = SymDim("NE", divisibility=1, min_value=1)
        ni = SymDim("NI", divisibility=1, min_value=1)
        ni_st = SymDim("NI_ST", divisibility=1, min_value=1)
        return AotSpec(
            name="aot_sqp_ipm_f64",
            tensors=(
                SymbolicTensorSpec("primal", "float64", (b, ny), access="readwrite"),
                SymbolicTensorSpec("duals_eq", "float64", (b, ne), access="readwrite"),
                SymbolicTensorSpec("slacks", "float64", (b, ni), access="readwrite"),
                SymbolicTensorSpec("duals_ineq", "float64", (b, ni), access="readwrite"),
                SymbolicTensorSpec(
                    "barrier_mu", "float64", (b,), access="readwrite", assumed_align=8
                ),
                SymbolicTensorSpec("step_primal", "float64", (b, ny), access="read"),
                SymbolicTensorSpec("step_duals_eq", "float64", (b, ne), access="read"),
                SymbolicTensorSpec("step_slacks", "float64", (b, ni), access="read"),
                SymbolicTensorSpec("step_duals_ineq", "float64", (b, ni), access="read"),
                SymbolicTensorSpec("alpha_p", "float64", (b,), access="read", assumed_align=8),
                SymbolicTensorSpec("alpha_d", "float64", (b,), access="read", assumed_align=8),
                SymbolicTensorSpec("comp_gap", "float64", (b,), access="read", assumed_align=8),
                SymbolicTensorSpec("params_f64", "float64", (3,), access="read", assumed_align=8),
                SymbolicTensorSpec(
                    "row_is_cone", "int32", (ni_st,), access="read", assumed_align=4
                ),
            ),
        )

    def launch_config(self, n: int) -> LaunchConfig:
        if n <= 0:
            raise ValueError("n must be positive")
        threads = 128
        return LaunchConfig(grid=((n + threads - 1) // threads, 1, 1), block=(threads, 1, 1))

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
        params_f64: CuteTensorLike,
        row_is_cone: CuteTensorLike,
        stream: CuteStreamLike,
    ) -> None:
        b_sz = primal.shape[0]
        n_primal = primal.shape[1]
        n_eq = duals_eq.shape[1]
        n_ineq = slacks.shape[1]
        n_ist = row_is_cone.shape[0]

        n_bp = b_sz * n_primal
        n_be = b_sz * n_eq
        n_bi = b_sz * n_ineq

        max_dim = n_primal
        if n_eq > max_dim:
            max_dim = n_eq
        if n_ineq > max_dim:
            max_dim = n_ineq
        total_work = b_sz * max_dim
        if total_work < b_sz:
            total_work = b_sz
        threads = cutlass.Int32(128)
        blocks = (total_work + threads - cutlass.Int32(1)) // threads

        self.kernel(
            GMemReadWrite(
                cute.make_tensor(primal.iterator, cute.make_layout((n_bp,))),  # pyright: ignore[reportAttributeAccessIssue]
                alignment_bytes=16,
            ),
            GMemReadWrite(
                cute.make_tensor(duals_eq.iterator, cute.make_layout((n_be,))),  # pyright: ignore[reportAttributeAccessIssue]
                alignment_bytes=16,
            ),
            GMemReadWrite(
                cute.make_tensor(slacks.iterator, cute.make_layout((n_bi,))),  # pyright: ignore[reportAttributeAccessIssue]
                alignment_bytes=16,
            ),
            GMemReadWrite(
                cute.make_tensor(duals_ineq.iterator, cute.make_layout((n_bi,))),  # pyright: ignore[reportAttributeAccessIssue]
                alignment_bytes=16,
            ),
            GMemReadWrite(
                cute.make_tensor(barrier_mu.iterator, cute.make_layout((b_sz,))),  # pyright: ignore[reportAttributeAccessIssue]
                alignment_bytes=8,
            ),
            GMemRead(
                cute.make_tensor(step_primal.iterator, cute.make_layout((n_bp,))),  # pyright: ignore[reportAttributeAccessIssue]
                alignment_bytes=16,
            ),
            GMemRead(
                cute.make_tensor(step_duals_eq.iterator, cute.make_layout((n_be,))),  # pyright: ignore[reportAttributeAccessIssue]
                alignment_bytes=16,
            ),
            GMemRead(
                cute.make_tensor(step_slacks.iterator, cute.make_layout((n_bi,))),  # pyright: ignore[reportAttributeAccessIssue]
                alignment_bytes=16,
            ),
            GMemRead(
                cute.make_tensor(step_duals_ineq.iterator, cute.make_layout((n_bi,))),  # pyright: ignore[reportAttributeAccessIssue]
                alignment_bytes=16,
            ),
            GMemRead(
                cute.make_tensor(alpha_p.iterator, cute.make_layout((b_sz,))),  # pyright: ignore[reportAttributeAccessIssue]
                alignment_bytes=8,
            ),
            GMemRead(
                cute.make_tensor(alpha_d.iterator, cute.make_layout((b_sz,))),  # pyright: ignore[reportAttributeAccessIssue]
                alignment_bytes=8,
            ),
            GMemRead(
                cute.make_tensor(comp_gap.iterator, cute.make_layout((b_sz,))),  # pyright: ignore[reportAttributeAccessIssue]
                alignment_bytes=8,
            ),
            GMemRead(
                cute.make_tensor(params_f64.iterator, cute.make_layout((cutlass.Int32(3),))),  # pyright: ignore[reportAttributeAccessIssue]
                alignment_bytes=8,
            ),
            GMemRead[I32](
                cute.make_tensor(row_is_cone.iterator, cute.make_layout((n_ist,))),  # pyright: ignore[reportAttributeAccessIssue]
                alignment_bytes=4,
            ),
            b_sz,
            n_primal,
            n_eq,
            n_ineq,
            n_ist,
        ).launch(grid=(blocks, 1, 1), block=(128, 1, 1), stream=stream)

    @cute.kernel
    def kernel(
        self,
        primal: GMemReadWrite[F64],
        duals_eq: GMemReadWrite[F64],
        slacks: GMemReadWrite[F64],
        duals_ineq: GMemReadWrite[F64],
        barrier_mu: GMemReadWrite[F64],
        step_primal: GMemRead[F64],
        step_duals_eq: GMemRead[F64],
        step_slacks: GMemRead[F64],
        step_duals_ineq: GMemRead[F64],
        alpha_p: GMemRead[F64],
        alpha_d: GMemRead[F64],
        comp_gap: GMemRead[F64],
        params_f64: GMemRead[F64],
        row_is_cone: GMemRead[I32],
        batch_size: IndexLike,
        n_primal: IndexLike,
        n_eq: IndexLike,
        n_ineq: IndexLike,
        n_ist: IndexLike,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        bdim, _, _ = cute.arch.block_dim()
        gid = cutlass.Int32(bidx * bdim + tidx)
        zero_i = cutlass.Int32(0)
        eps = cutlass.Float64(1e-12)

        if gid < batch_size * n_primal:
            b_p = gid // n_primal
            ap_p = cutlass.Float64(alpha_p.load(b_p))
            y_val = cutlass.Float64(primal.load(gid))
            dy_val = cutlass.Float64(step_primal.load(gid))
            primal.store(y_val + ap_p * dy_val, gid)

        if n_eq > zero_i:  # noqa: SIM102
            if gid < batch_size * n_eq:
                b_e = gid // n_eq
                ad_e = cutlass.Float64(alpha_d.load(b_e))
                lam_val = cutlass.Float64(duals_eq.load(gid))
                dlam_val = cutlass.Float64(step_duals_eq.load(gid))
                duals_eq.store(lam_val + ad_e * dlam_val, gid)

        if n_ineq > zero_i:  # noqa: SIM102
            if gid < batch_size * n_ineq:
                b_i = gid // n_ineq
                local_i = gid - b_i * n_ineq
                st_k = local_i % n_ist
                is_cone = cutlass.Int32(row_is_cone.load(st_k))
                ap_i = cutlass.Float64(alpha_p.load(b_i))
                ad_i = cutlass.Float64(alpha_d.load(b_i))
                s_next = cutlass.Float64(slacks.load(gid)) + ap_i * cutlass.Float64(
                    step_slacks.load(gid)
                )
                z_next = cutlass.Float64(duals_ineq.load(gid)) + ad_i * cutlass.Float64(
                    step_duals_ineq.load(gid)
                )
                if is_cone == zero_i:
                    if s_next < eps:
                        s_next = eps
                    if z_next < eps:
                        z_next = eps
                slacks.store(s_next, gid)
                duals_ineq.store(z_next, gid)

        if gid < batch_size:
            mu_min = cutlass.Float64(params_f64.load(cutlass.Int32(0)))
            mu_shrink = cutlass.Float64(params_f64.load(cutlass.Int32(1)))
            b_factor = cutlass.Float64(params_f64.load(cutlass.Int32(2)))
            mu_val = cutlass.Float64(barrier_mu.load(gid))
            gap_val = cutlass.Float64(comp_gap.load(gid))
            cand_s = mu_val * mu_shrink
            cand_g = gap_val * b_factor
            mu_next = cand_s
            if cand_g < mu_next:
                mu_next = cand_g
            if mu_next < mu_min:
                mu_next = mu_min
            barrier_mu.store(mu_next, gid)
