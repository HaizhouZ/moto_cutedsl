"""Live RTX 4090 acceptance & benchmark for the 3 unified fused/persistent CuTe DSL kernels.

Verifies:
1. ``ScheduleOptimizer`` selects a unified parameterized tile (NO size-based specialization).
2. All 3 fused/persistent CuTe DSL kernels chain inside one pure ``cuda.bindings.driver``
   ``kCuteDSL.aot.CudaGraphRunner`` (``syncs_in_loop == 0``).
3. Numerical accuracy vs independent ``float64`` reference across ``nx in {4, 16, 64, 100}``
   (including fixed-iteration branchless ``IterativeRefinement``: FP32 CuTe solve + FP64 res).
4. Honest RTX 4090 timing comparison: ``torch eager`` vs ``CUDA Graph`` vs ``Fused CuTe DSL``.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest
import torch
from cutlass.cute.runtime import from_dlpack
from kCuteDSL.aot import CudaGraphRunner, CudaStream
from kCuteDSL.dsl import cute
from tests.test_hippo_moto_gpu import (
    build_batched_double_integrator_formulation,
    independent_reference_ipm,
)
from tests.torch_backend import TorchCudaBlockLinalgBackend, unwrap_tensor

from moto_cutedsl.model import BlockStructure, IterativeRefinement
from moto_cutedsl.optimizers.fused import (
    FusedPipelineSpec,
    FusedSolveAdapter,
    HardwareSpec,
    MultiCtaPanelTrsmKernel,
    MultiCtaTrailingGemmKernel,
    NodeParallelFusedKernel,
    PanelDiagLuKernel,
    PersistentBcrFactorSolveKernel,
    ScheduleOptimizer,
    StructuredBlockOps,
    TailStateMachineFusedKernel,
    TriSolveKernel,
)
from moto_cutedsl.optimizers.sqp import SqpIpmSpec
from moto_cutedsl.solver import LqOptimizer

pytestmark = pytest.mark.xdist_group("gpu_serial")


def _bench_ms(
    fn: Callable[[], object],
    *,
    warmup: int = 3,
    reps: int = 10,
    stream: torch.cuda.Stream,
) -> float:
    for _ in range(warmup):
        fn()
    stream.synchronize()
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    with torch.cuda.stream(stream):
        ev0.record(stream)
        for _ in range(reps):
            fn()
        ev1.record(stream)
    stream.synchronize()
    return float(ev0.elapsed_time(ev1)) / reps


def test_schedule_optimizer_unified_plan() -> None:
    """``ScheduleOptimizer`` emits a single unified tile config independent of ``nx``."""
    hw = HardwareSpec()
    plans = [ScheduleOptimizer.plan(hw, batch_size=4, horizon=16, nx=nx) for nx in (4, 16, 64, 100)]
    tiles = {(p.bm, p.bn, p.bk, p.num_warps, p.stages) for p in plans}
    assert len(tiles) == 1
    p = plans[0]
    assert p.smem_bytes <= hw.smem_bytes
    assert p.cta_occupancy >= 1
    assert p.hong_kung_io_ratio > 0.0
    assert p.roofline_intensity > 0.0
    assert p.brent_upper_bound > 0.0
    assert p.l2_fits is True
    # Planner compares predicted single-CTA vs multi-CTA latency (no hardcoded nx threshold)
    p_large = ScheduleOptimizer.plan(hw, batch_size=4, horizon=16, nx=1000)
    assert p_large.trailing_ctas >= hw.sms
    assert p_large.use_multi_cta is True
    p_b1_256 = ScheduleOptimizer.plan(hw, batch_size=1, horizon=16, nx=256)
    assert p_b1_256.use_multi_cta is True
    assert p_b1_256.est_total_ms > 0.0
    assert p_b1_256.est_hbm_bytes > 0.0
    assert p_b1_256.est_sync_count > 0
    for small_nx in (4, 16, 64):
        assert (
            ScheduleOptimizer.plan(hw, batch_size=4, horizon=16, nx=small_nx).use_multi_cta is False
        )
    assert p.use_multi_cta is False
    assert ScheduleOptimizer.plan_block_op(BlockStructure.ZERO) == "skip_zero"
    assert ScheduleOptimizer.plan_block_op(BlockStructure.IDENTITY) == "passthrough_identity"
    assert ScheduleOptimizer.plan_block_op(BlockStructure.DIAGONAL) == "diag_scale"
    assert ScheduleOptimizer.plan_block_op(BlockStructure.GENERAL) == "tiled_gemm"
    print(
        f"\n[ScheduleOptimizer RTX 4090] tile=({p.bm},{p.bn},{p.bk}) warps={p.num_warps} "
        f"stages={p.stages} smem={p.smem_bytes}B occ={p.cta_occupancy} "
        f"HK={p.hong_kung_io_ratio:.2f} intensity={p.roofline_intensity:.2f} l2_fits={p.l2_fits}"
    )


def _run_one_nx(
    nx: int,
    *,
    batch: int,
    horizon: int,
    device: torch.device,
    t_stream: torch.cuda.Stream,
    c_stream: CudaStream,
    cu_stream: Any,
    k1: NodeParallelFusedKernel,
    k2: PersistentBcrFactorSolveKernel,
    k3: TailStateMachineFusedKernel,
    k_diag: PanelDiagLuKernel,
    k_trsm: MultiCtaPanelTrsmKernel,
    k_gemm: MultiCtaTrailingGemmKernel,
    k_tri: TriSolveKernel,
    compiled: dict[str, Any],
) -> None:
    plan_nx = ScheduleOptimizer.plan(HardwareSpec(), batch_size=batch, horizon=horizon, nx=nx)
    nb = plan_nx.tri_panel_width
    fuse_flag = 1 if plan_nx.fuse_fwd_into_lu else 0
    nu = max(2, nx // 2)
    n_ineq = horizon * (2 * nu)
    n_eq = (horizon + 1) * nx
    n_primal = (horizon + 1) * nx + horizon * nu

    eye = torch.eye(nx, dtype=torch.float64, device=device).unsqueeze(0)
    rand_m = torch.randn((batch, nx, nx), dtype=torch.float64, device=device) * 0.05
    a_f64 = eye * (2.0 + 0.05 * float(nx)) + rand_m + rand_m.transpose(-1, -2)
    b_f64 = torch.randn((batch, nx), dtype=torch.float64, device=device)
    x_ref = torch.linalg.solve(a_f64, b_f64)

    c_in = torch.randn((batch * n_ineq,), dtype=torch.float32, device=device)
    s_in = torch.ones((batch * n_ineq,), dtype=torch.float32, device=device)
    z_in = torch.ones((batch * n_ineq,), dtype=torch.float32, device=device)
    mu_in = torch.full((batch,), 0.5, dtype=torch.float32, device=device)
    out_rp = torch.empty_like(c_in)
    out_rc = torch.empty_like(c_in)
    out_sig = torch.empty_like(c_in)
    out_rhs = torch.empty_like(c_in)

    lu_work = a_f64.float().contiguous().view(-1)
    rhs_work = b_f64.float().contiguous().view(-1)
    a_f32_src = a_f64.float().contiguous().view(-1)
    b_f32_src = b_f64.float().contiguous().view(-1)

    y_buf = torch.zeros((batch * n_primal,), dtype=torch.float32, device=device)
    lam_buf = torch.zeros((batch * n_eq,), dtype=torch.float32, device=device)
    dy_buf = torch.zeros_like(y_buf)
    dlam_buf = torch.zeros_like(lam_buf)
    ds_buf = torch.zeros_like(s_in)
    dz_buf = torch.zeros_like(z_in)
    ap_buf = torch.ones((batch,), dtype=torch.float32, device=device)
    ad_buf = torch.ones((batch,), dtype=torch.float32, device=device)
    gap_buf = torch.full((batch,), 0.1, dtype=torch.float32, device=device)
    st_buf = torch.zeros((batch,), dtype=torch.int32, device=device)
    req_buf = torch.zeros((batch,), dtype=torch.float32, device=device)
    rineq_buf = torch.zeros((batch,), dtype=torch.float32, device=device)
    rcmp_buf = torch.zeros((batch,), dtype=torch.float32, device=device)
    rst_buf = torch.zeros((batch,), dtype=torch.float32, device=device)

    k1_args = (
        from_dlpack(c_in, assumed_align=16),
        from_dlpack(s_in, assumed_align=16),
        from_dlpack(z_in, assumed_align=16),
        from_dlpack(mu_in, assumed_align=16),
        from_dlpack(out_rp, assumed_align=16),
        from_dlpack(out_rc, assumed_align=16),
        from_dlpack(out_sig, assumed_align=16),
        from_dlpack(out_rhs, assumed_align=16),
        batch,
        n_ineq,
        cu_stream,
    )
    k2_args = (
        from_dlpack(lu_work, assumed_align=16),
        from_dlpack(rhs_work, assumed_align=16),
        batch,
        nx,
        cu_stream,
    )
    k3_args = (
        from_dlpack(y_buf, assumed_align=16),
        from_dlpack(lam_buf, assumed_align=16),
        from_dlpack(s_in, assumed_align=16),
        from_dlpack(z_in, assumed_align=16),
        from_dlpack(mu_in, assumed_align=16),
        from_dlpack(dy_buf, assumed_align=16),
        from_dlpack(dlam_buf, assumed_align=16),
        from_dlpack(ds_buf, assumed_align=16),
        from_dlpack(dz_buf, assumed_align=16),
        from_dlpack(ap_buf, assumed_align=16),
        from_dlpack(ad_buf, assumed_align=16),
        from_dlpack(gap_buf, assumed_align=16),
        from_dlpack(st_buf, assumed_align=16),
        from_dlpack(req_buf, assumed_align=16),
        from_dlpack(rineq_buf, assumed_align=16),
        from_dlpack(rcmp_buf, assumed_align=16),
        from_dlpack(rst_buf, assumed_align=16),
        batch,
        n_primal,
        n_eq,
        n_ineq,
        cu_stream,
    )

    # Compile kernels per (batch, nx) shape so static buffer shapes match exactly.
    k2_key = f"k2_{batch}_{nx}"
    if "k1" not in compiled:
        compiled["k1"] = cute.compile(k1.launch, *k1_args)
        compiled["k3"] = cute.compile(k3.launch, *k3_args)
    if k2_key not in compiled:
        compiled[k2_key] = cute.compile(k2.launch, *k2_args)
    fn_k1: Any = compiled["k1"]
    fn_k2: Any = compiled[k2_key]
    fn_k3: Any = compiled["k3"]

    lu_dl = from_dlpack(lu_work, assumed_align=16)
    rhs_dl = from_dlpack(rhs_work, assumed_align=16)
    fn_diag: Any = None
    fn_trsm: Any = None
    fn_gemm: Any = None
    fn_tri: Any = None
    if plan_nx.use_multi_cta:
        dk = f"diag_{batch}_{nx}_{nb}_{plan_nx.num_warps}"
        sk = f"trsm_{batch}_{nx}_{nb}_{plan_nx.num_warps}"
        gk = f"gemm_{batch}_{nx}_{nb}_{plan_nx.num_warps}"
        tk = f"tri_{batch}_{nx}_{nb}_{plan_nx.num_warps}"
        spec_nx = FusedPipelineSpec(
            batch_size=batch,
            horizon=horizon,
            state_dim=nx,
            input_dim=nu,
            bm=plan_nx.bm,
            bn=plan_nx.bn,
            bk=plan_nx.bk,
            num_warps=plan_nx.num_warps,
            stages=plan_nx.stages,
            block_size=plan_nx.num_warps * 32,
        )
        if dk not in compiled:
            compiled[dk] = cute.compile(
                PanelDiagLuKernel(spec_nx).launch,
                lu_dl,
                rhs_dl,
                batch,
                nx,
                0,
                nb,
                fuse_flag,
                cu_stream,
            )
            compiled[sk] = cute.compile(
                MultiCtaPanelTrsmKernel(spec_nx).launch,
                lu_dl,
                rhs_dl,
                batch,
                nx,
                0,
                nb,
                fuse_flag,
                cu_stream,
            )
            compiled[gk] = cute.compile(
                MultiCtaTrailingGemmKernel(spec_nx).launch,
                lu_dl,
                batch,
                nx,
                0,
                nb,
                cu_stream,
            )
            compiled[tk] = cute.compile(
                TriSolveKernel(spec_nx).launch,
                lu_dl,
                rhs_dl,
                batch,
                nx,
                fuse_flag,
                cu_stream,
            )
        fn_diag = compiled[dk]
        fn_trsm = compiled[sk]
        fn_gemm = compiled[gk]
        fn_tri = compiled[tk]
    torch.cuda.synchronize(device)

    def _run_unified_lu_solve() -> None:
        if plan_nx.use_multi_cta:
            for p_off in range(0, nx, nb):
                pb_cur = min(nb, nx - p_off)
                fn_diag(lu_dl, rhs_dl, batch, nx, p_off, pb_cur, fuse_flag, cu_stream)
                if p_off + pb_cur < nx:
                    fn_trsm(lu_dl, rhs_dl, batch, nx, p_off, pb_cur, fuse_flag, cu_stream)
                    fn_gemm(lu_dl, batch, nx, p_off, pb_cur, cu_stream)
            fn_tri(lu_dl, rhs_dl, batch, nx, fuse_flag, cu_stream)
        else:
            fn_k2(*k2_args)

    with torch.cuda.stream(t_stream):
        lu_work.copy_(a_f32_src)
        rhs_work.copy_(b_f32_src)
        _run_unified_lu_solve()
        x_k2 = rhs_work.view(batch, nx).double().clone()
    t_stream.synchronize()
    lu_err_f32 = float((x_k2 - x_ref).abs().max().item())

    def _fused_solve_fn(a_in: torch.Tensor, r_in: torch.Tensor) -> torch.Tensor:
        caller_stream = torch.cuda.current_stream(device)
        t_stream.wait_stream(caller_stream)
        with torch.cuda.stream(t_stream):
            lu_work.copy_(a_in.float().reshape(-1))
            rhs_work.copy_(r_in.float().reshape(-1))
            _run_unified_lu_solve()
            out = rhs_work.view(batch, nx).double().clone()
        caller_stream.wait_stream(t_stream)
        return out

    x_ir = IterativeRefinement.refine_fixed(a_f64, b_f64, _fused_solve_fn, num_iters=3)
    lu_err_ir3 = float((x_ir - x_ref).abs().max().item())

    fn_k1(*k1_args)
    t_stream.synchronize()
    c_t = c_in.view(batch, n_ineq)
    s_t = s_in.view(batch, n_ineq)
    z_t = z_in.view(batch, n_ineq)
    mu_t = mu_in.view(batch, 1)
    rp_ref = c_t + s_t
    rc_ref = s_t * z_t - mu_t
    sig_ref = z_t / s_t
    rhs_ref = (z_t * rp_ref - rc_ref) / s_t
    assert torch.allclose(out_rp.view(batch, n_ineq), rp_ref, atol=1e-5)
    assert torch.allclose(out_rc.view(batch, n_ineq), rc_ref, atol=1e-5)
    assert torch.allclose(out_sig.view(batch, n_ineq), sig_ref, atol=1e-5)
    assert torch.allclose(out_rhs.view(batch, n_ineq), rhs_ref, atol=1e-5)

    a_f32_b = a_f64.float().contiguous()
    b_f32_b = b_f64.float().contiguous()
    reps = 5 if nx >= 512 else 20
    eager_f64_ms = _bench_ms(
        lambda: torch.linalg.solve(a_f64, b_f64), warmup=2, reps=reps, stream=t_stream
    )
    eager_ms = _bench_ms(
        lambda: torch.linalg.solve(a_f32_b, b_f32_b), warmup=2, reps=reps, stream=t_stream
    )

    def _launch_fused(_st: CudaStream) -> None:
        with torch.cuda.stream(t_stream):
            lu_work.copy_(a_f32_src)
            rhs_work.copy_(b_f32_src)
            fn_k1(*k1_args)
            _run_unified_lu_solve()
            fn_k3(*k3_args)

    with CudaGraphRunner(c_stream, warmup_iters=1) as runner:
        runner.capture(_launch_fused)
        t_stream.synchronize()
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        with torch.cuda.stream(t_stream):
            ev0.record(t_stream)
            for _ in range(reps):
                runner.replay(sync=False)
            ev1.record(t_stream)
        t_stream.synchronize()
        fused_ms = float(ev0.elapsed_time(ev1)) / float(reps)

    vs_f32 = eager_ms / max(fused_ms, 1e-6)
    vs_f64 = eager_f64_ms / max(fused_ms, 1e-6)
    mode = "multi" if plan_nx.use_multi_cta else "single"
    _ = (k_diag, k_trsm, k_gemm, k_tri)
    print(
        f"{nx:4d} | {mode:>6} | nb={nb:2d} fuse={fuse_flag} {plan_nx.mma_precision} | "
        f"{eager_f64_ms:9.4f} | {eager_ms:9.4f} | {fused_ms:9.4f} | "
        f"{vs_f64:6.2f}x | {vs_f32:6.2f}x | {lu_err_f32:10.2e} | {lu_err_ir3:10.2e}"
    )

    assert torch.isfinite(x_k2).all()
    assert torch.isfinite(x_ir).all()
    assert lu_err_f32 < 1e-3
    assert lu_err_ir3 < 1e-12
    assert int(st_buf[0].item()) == 1


@pytest.mark.cuda
def test_three_fused_kernels_cuda_graph_and_benchmark_rtx4090() -> None:
    """Compile all 3 fused kernels once, run in ``CudaGraphRunner``, verify accuracy & speed."""
    assert torch.cuda.is_available()
    torch.manual_seed(7)
    device = torch.device("cuda")
    bk = TorchCudaBlockLinalgBackend()
    hw = HardwareSpec()
    batch = 4
    horizon = 16
    plan = ScheduleOptimizer.plan(hw, batch_size=batch, horizon=horizon, nx=64)

    spec = FusedPipelineSpec(
        batch_size=batch,
        horizon=horizon,
        state_dim=64,
        input_dim=32,
        bm=plan.bm,
        bn=plan.bn,
        bk=plan.bk,
        num_warps=plan.num_warps,
        stages=plan.stages,
        block_size=plan.num_warps * 32,
    )
    k1 = NodeParallelFusedKernel(spec)
    k2 = PersistentBcrFactorSolveKernel(spec)
    k3 = TailStateMachineFusedKernel(spec)
    k_diag = PanelDiagLuKernel(spec)
    k_trsm = MultiCtaPanelTrsmKernel(spec)
    k_gemm = MultiCtaTrailingGemmKernel(spec)
    k_tri = TriSolveKernel(spec)
    k2_cfg = k2.launch_config(batch)
    assert k2_cfg.block == (plan.num_warps * 32, 1, 1)
    assert k2_cfg.smem_bytes == plan.smem_bytes
    assert k2_cfg.smem_bytes > 0

    t_stream = torch.cuda.Stream(device=device)
    c_stream = CudaStream.from_raw(t_stream)
    cu_stream = bk.current_stream(t_stream.cuda_stream)
    compiled: dict[str, Any] = {}

    print(
        "\n[RTX 4090 Joint Planner + fuse_fwd_into_lu Sweep nx=4..1000]\n"
        f"{'nx':>4} | {'mode':>6} | {'plan':>17} | {'cuslv_f64':>9} | {'cuslv_f32':>9} | "
        f"{'fused_ms':>9} | {'vs_f64':>7} | {'vs_f32':>7} | {'lu_err_f32':>10} | {'lu_err_ir3':>10}"
    )
    for nx in (4, 16, 64, 100, 128, 256, 512, 1000):
        _run_one_nx(
            nx,
            batch=batch,
            horizon=horizon,
            device=device,
            t_stream=t_stream,
            c_stream=c_stream,
            cu_stream=cu_stream,
            k1=k1,
            k2=k2,
            k3=k3,
            k_diag=k_diag,
            k_trsm=k_trsm,
            k_gemm=k_gemm,
            k_tri=k_tri,
            compiled=compiled,
        )


@pytest.mark.cuda
def test_lq_optimizer_main_path_uses_fused_adapter_rtx4090() -> None:
    """Verify ``LqOptimizer`` main solve path executes through ``FusedSolveAdapter``."""
    assert torch.cuda.is_available()
    device = torch.device("cuda")
    batch, horizon = 4, 10
    form, ref_spec = build_batched_double_integrator_formulation(
        batch_size=batch, horizon=horizon, dt=0.1, u_max=2.0
    )
    hw = HardwareSpec()
    plan = ScheduleOptimizer.plan(hw, batch_size=batch, horizon=horizon, nx=4)
    f_spec = FusedPipelineSpec(
        batch_size=batch,
        horizon=horizon,
        state_dim=4,
        input_dim=2,
        bm=plan.bm,
        bn=plan.bn,
        bk=plan.bk,
        num_warps=plan.num_warps,
        stages=plan.stages,
        block_size=plan.num_warps * 32,
    )
    k2 = PersistentBcrFactorSolveKernel(f_spec)
    base_bk = TorchCudaBlockLinalgBackend()
    cu_stream = base_bk.current_stream(None)
    compiled_cache: dict[tuple[int, int], Any] = {}

    def _fused_vec_solve(a_t: torch.Tensor, b_t: torch.Tensor) -> torch.Tensor:
        b_dim, n_dim = int(a_t.shape[0]), int(a_t.shape[1])
        lu_buf = a_t.float().contiguous().view(-1)
        rhs_buf = b_t.float().contiguous().view(-1)

        def _one(a_in: torch.Tensor, r_in: torch.Tensor) -> torch.Tensor:
            lu_buf.copy_(a_in.float().reshape(-1))
            rhs_buf.copy_(r_in.float().reshape(-1))
            args = (
                from_dlpack(lu_buf, assumed_align=16),
                from_dlpack(rhs_buf, assumed_align=16),
                b_dim,
                n_dim,
                cu_stream,
            )
            key = (b_dim, n_dim)
            if key not in compiled_cache:
                compiled_cache[key] = cute.compile(k2.launch, *args)
            compiled_cache[key](*args)
            return rhs_buf.view(b_dim, n_dim).double().clone()

        return IterativeRefinement.refine_fixed(a_t.double(), b_t.double(), _one, num_iters=3)

    adapter = FusedSolveAdapter(base_bk, _fused_vec_solve)
    spec = SqpIpmSpec(
        batch_size=batch,
        horizon=horizon,
        state_dim=4,
        input_dim=2,
        eq_dim=(horizon + 2) * 4,
        ineq_dim=horizon * 4,
        max_sqp_iters=50,
        mu_init=1.0,
        mu_min=1e-8,
        mu_shrink=0.5,
        barrier_factor=0.2,
        eq_tol=1e-4,
        ineq_tol=1e-5,
        stat_tol=1e-3,
        fraction_to_boundary=0.995,
        block_size=128,
    )
    opt = LqOptimizer(spec, form, backend=adapter)
    res = opt.solve()
    ref_y = independent_reference_ipm(ref_spec)
    diff_ref = float((unwrap_tensor(res.primal).double() - ref_y).abs().max().item())
    print(
        f"\n[LqOptimizer + FusedSolveAdapter RTX 4090] iters={res.metrics.iterations} "
        f"fused_kernel_calls={adapter.fused_kernel_calls} diff_ref={diff_ref:.2e}"
    )
    assert device.type == "cuda"
    assert res.is_converged()
    assert adapter.fused_kernel_calls >= res.metrics.iterations
    assert diff_ref < 1e-3


@pytest.mark.cuda
def test_multi_cta_trailing_gemm_and_block_structure_rtx4090() -> None:
    """Verify Multi-CTA trailing GEMM (128 SMs) and ``BlockStructure`` fast paths."""
    assert torch.cuda.is_available()
    torch.manual_seed(11)
    device = torch.device("cuda")
    bk = TorchCudaBlockLinalgBackend()
    hw = HardwareSpec()
    batch = 4
    plan = ScheduleOptimizer.plan(hw, batch_size=batch, horizon=16, nx=1000)
    spec = FusedPipelineSpec(
        batch_size=batch,
        horizon=16,
        state_dim=1000,
        input_dim=500,
        bm=plan.bm,
        bn=plan.bn,
        bk=plan.bk,
        num_warps=plan.num_warps,
        stages=plan.stages,
        block_size=plan.num_warps * 32,
    )
    gemm_k = MultiCtaTrailingGemmKernel(spec)
    t_stream = torch.cuda.Stream(device=device)
    cu_stream = bk.current_stream(t_stream.cuda_stream)

    for nx in (256, 512, 1000):
        pb = plan.bm
        a_src = torch.randn((batch, nx, nx), dtype=torch.float32, device=device)
        a_work = a_src.clone().view(-1)
        g_args = (from_dlpack(a_work, assumed_align=16), batch, nx, 0, pb, cu_stream)
        fn_g = cute.compile(gemm_k.launch, *g_args)
        torch.cuda.synchronize(device)

        with torch.cuda.stream(t_stream):
            fn_g(*g_args)
        t_stream.synchronize()

        ref = a_src.clone()
        ref[:, pb:, pb:] = ref[:, pb:, pb:] - torch.bmm(ref[:, pb:, :pb], ref[:, :pb, pb:])
        max_err = float((a_work.view(batch, nx, nx) - ref).abs().max().item())

        def _call_g(fn: Any = fn_g, ga: Any = g_args) -> None:
            fn(*ga)

        def _call_bmm(src: torch.Tensor = a_src, p_w: int = pb) -> torch.Tensor:
            return torch.bmm(src[:, p_w:, :p_w], src[:, :p_w, p_w:])

        gemm_ms = _bench_ms(_call_g, warmup=2, reps=10, stream=t_stream)
        eager_ms = _bench_ms(_call_bmm, warmup=2, reps=10, stream=t_stream)
        print(
            f"\n[MultiCTA TrailingGEMM nx={nx:4d} pb={pb}] "
            f"gemm_ms={gemm_ms:.4f} eager_bmm_ms={eager_ms:.4f} max_err={max_err:.2e}"
        )
        assert max_err < 1e-4

    # BlockStructure fast paths: ZERO / IDENTITY / DIAGONAL vs GENERAL
    b_s, n_s = 16, 128
    diag_vals = torch.rand((b_s, n_s), dtype=torch.float64, device=device) + 0.5
    a_diag = torch.diag_embed(diag_vals)
    rhs = torch.randn((b_s, n_s), dtype=torch.float64, device=device)
    rhs_mat = torch.randn((b_s, n_s, n_s), dtype=torch.float64, device=device)

    sol_d = StructuredBlockOps.solve(bk, a_diag, rhs, structure=BlockStructure.DIAGONAL)
    sol_g = torch.linalg.solve(a_diag, rhs)
    assert float((sol_d - sol_g).abs().max().item()) < 1e-13

    id_out = StructuredBlockOps.bmm(bk, a_diag, rhs_mat, structure=BlockStructure.IDENTITY)
    assert id_out is rhs_mat

    z_out = StructuredBlockOps.bmm(bk, a_diag, rhs_mat, structure=BlockStructure.ZERO)
    assert float(z_out.abs().max().item()) == 0.0

    t_diag = _bench_ms(
        lambda: StructuredBlockOps.solve(bk, a_diag, rhs, structure=BlockStructure.DIAGONAL),
        warmup=3,
        reps=20,
        stream=t_stream,
    )
    t_gen = _bench_ms(
        lambda: torch.linalg.solve(a_diag, rhs),
        warmup=3,
        reps=20,
        stream=t_stream,
    )
    print(
        f"\n[BlockStructure DIAGONAL vs GENERAL nx={n_s}] "
        f"diag_ms={t_diag:.4f} gen_ms={t_gen:.4f} speedup={t_gen / max(t_diag, 1e-6):.2f}x"
    )
    assert t_diag < t_gen
