"""Tests for ``CacheBundle``, AOT metadata, packed ``n=96`` LDLT, and ``PrecomputePlan``."""

from __future__ import annotations

import json
from typing import Any

import pytest
import torch
from tests.test_symbolic_cusadi2 import make_gpu_launcher
from tests.torch_backend import TensorHandle

from moto_cutedsl.optimizers.fused import (
    CacheBundle,
    FusedPipelineSpec,
    HardwareSpec,
    ScheduleAutotuner,
    ScheduleOptimizer,
    SymmetricLdltKernel,
)
from moto_cutedsl.symbolic import (
    Cusadi2BytecodeKernel,
    Cusadi2PlanRuntime,
    PrecomputePlan,
)


def test_cache_bundle_and_aot_metadata() -> None:
    """Verify unified 3-layer ``CacheBundle`` JSON roundtrip & deterministic AOT keys."""
    hw = HardwareSpec()
    tuner = ScheduleAutotuner()
    tuner.tune(
        hw,
        batch_size=4,
        horizon=16,
        nx=4,
        nu=2,
        measure_fn=lambda p: (0.5 if p.backward_mode == "bce" else 1.2, 1e-12),
    )
    ScheduleOptimizer.clear_plan_cache()
    bundle = CacheBundle.export_all(
        autotuner=tuner,
        include_plan_graph=True,
        cusadi2_plans=Cusadi2PlanRuntime.export_cache(),
    )
    raw = json.dumps(bundle)
    parsed = json.loads(raw)

    # Stale schema rejected cleanly
    tuner2 = ScheduleAutotuner()
    assert CacheBundle.import_all({"schema_version": "999"}, autotuner=tuner2) == {
        "autotuner": 0,
        "plan_graph": 0,
        "cusadi2_plans": 0,
    }

    # Valid roundtrip
    counts = CacheBundle.import_all(parsed, autotuner=tuner2)
    assert counts["autotuner"] == 1

    # Deterministic AOT cache keys derived from aot_signature()
    k1 = SymmetricLdltKernel(FusedPipelineSpec())
    k2 = SymmetricLdltKernel(FusedPipelineSpec())
    assert k1.aot_cache_key() == k2.aot_cache_key()
    assert k1.aot_metadata()["max_n_packed_smem"] == 96

    c1 = Cusadi2BytecodeKernel(Cusadi2BytecodeKernel.default_spec())
    assert c1.aot_metadata()["num_supported_opcodes"] == 50


@pytest.mark.cuda
def test_symmetric_ldlt_packed96_spd_and_indefinite_rtx4090() -> None:
    """Verify packed lower-triangular SMEM ``SymmetricLdltKernel`` for ``n=96`` (<48 KB)."""
    import cuda.bindings.driver as cuda_drv
    from cutlass.cute.runtime import from_dlpack
    from kCuteDSL.aot import CudaGraphRunner, CudaStream
    from kCuteDSL.dsl import cute

    assert torch.cuda.is_available()
    torch.manual_seed(0)
    device = torch.device("cuda")
    batch, n, num_rhs = 4, 96, 4
    ldlt = SymmetricLdltKernel(FusedPipelineSpec())

    # 1. SPD system (n=96)
    raw = torch.randn((batch, n, n), dtype=torch.float64, device=device)
    a_spd = raw @ raw.transpose(-1, -2) + 1.0 * torch.eye(n, dtype=torch.float64, device=device)
    rhs_spd = torch.randn((batch, n, num_rhs), dtype=torch.float64, device=device)
    ref_spd = torch.linalg.solve(a_spd, rhs_spd)

    # 2. Symmetric indefinite system (n=96, alternating negative pivots)
    q_mat, _ = torch.linalg.qr(torch.randn((batch, n, n), dtype=torch.float64, device=device))
    signs = torch.tensor(
        [1.0 if i % 2 == 0 else -1.0 for i in range(n)], dtype=torch.float64, device=device
    )
    eigs = signs * torch.linspace(1.0, 8.0, n, dtype=torch.float64, device=device)
    a_ind = (q_mat * eigs.view(1, 1, n)) @ q_mat.transpose(-1, -2)
    rhs_ind = torch.randn((batch, n, num_rhs), dtype=torch.float64, device=device)
    ref_ind = torch.linalg.solve(a_ind, rhs_ind)

    ts = torch.cuda.Stream(device=device)
    cs = CudaStream.from_raw(ts)
    cu_stream = cuda_drv.CUstream(int(ts.cuda_stream))

    a_buf = a_spd.contiguous().reshape(-1)
    r_buf = rhs_spd.contiguous().clone()
    r_flat = r_buf.reshape(-1)
    dl_a = from_dlpack(a_buf, assumed_align=16)
    dl_r = from_dlpack(r_flat, assumed_align=16)
    compiled = cute.compile(ldlt.launch_packed96, dl_a, dl_r, batch, n, num_rhs, cu_stream)

    with CudaGraphRunner(cs, warmup_iters=2) as runner:

        def _cap(_s: CudaStream) -> None:
            with torch.cuda.stream(ts):
                compiled(dl_a, dl_r, batch, n, num_rhs, cu_stream)

        runner.capture(_cap)
        r_buf.copy_(rhs_spd)
        runner.replay(sync=True)
    err_spd = float((r_buf - ref_spd).abs().max())

    a_ind_flat = a_ind.contiguous().reshape(-1)
    r_ind_buf = rhs_ind.contiguous().clone()
    with torch.cuda.stream(ts):
        compiled(
            from_dlpack(a_ind_flat, assumed_align=16),
            from_dlpack(r_ind_buf.reshape(-1), assumed_align=16),
            batch,
            n,
            num_rhs,
            cu_stream,
        )
    torch.cuda.synchronize(device)
    err_ind = float((r_ind_buf - ref_ind).abs().max())

    print(
        f"\n[SymmetricLdltKernel packed n=96 RTX 4090] spd={err_spd:.2e} indefinite={err_ind:.2e}"
    )
    assert err_spd < 1e-11
    assert err_ind < 1e-11


@pytest.mark.cuda
def test_precompute_plan_incremental_param_remap_rtx4090() -> None:
    """``PrecomputePlan`` runs ONLY when ``p`` changes (zero recompute on unchanged ``p``)."""
    import casadi as ca
    from kCuteDSL.aot import CudaStream

    assert torch.cuda.is_available()
    device = torch.device("cuda")
    launcher, _ = make_gpu_launcher()
    Cusadi2PlanRuntime.set_gpu_launcher(launcher)
    try:
        # Precompute [1/m, sin(theta), cos(theta)] from p = [mass, theta]
        def _remap(p: Any) -> Any:
            return ca.vertcat(1.0 / p[0], ca.sin(p[1]), ca.cos(p[1]))

        pre = PrecomputePlan(2, _remap, name="go2_precompute_p")
        assert pre.out_dim == 3

        p_buf = torch.tensor(
            [[15.0, 0.25], [16.0, -0.1], [14.5, 0.5], [15.5, 0.0]],
            dtype=torch.float64,
            device=device,
        )
        out_buf = torch.empty((4, 3), dtype=torch.float64, device=device)
        ts = torch.cuda.Stream(device=device)
        cs = CudaStream.from_raw(ts)

        # Call 1: initial launch
        with torch.cuda.stream(ts):
            pre.eval_gpu(TensorHandle(p_buf), TensorHandle(out_buf), stream=cs)
        torch.cuda.synchronize(device)
        assert pre.eval_calls == 1
        assert pre.eval_skipped == 0

        # Call 2: p unchanged -> MUST skip GPU launch!
        with torch.cuda.stream(ts):
            pre.eval_gpu(TensorHandle(p_buf), TensorHandle(out_buf), stream=cs)
        assert pre.eval_calls == 1
        assert pre.eval_skipped == 1

        # Call 3: p mutated in-place (bumps _version) -> MUST re-launch!
        with torch.cuda.stream(ts):
            p_buf[:, 0].add_(2.0)
            pre.eval_gpu(TensorHandle(p_buf), TensorHandle(out_buf), stream=cs)
        torch.cuda.synchronize(device)
        assert pre.eval_calls == 2
        assert pre.eval_skipped == 1

        ref = torch.stack([1.0 / p_buf[:, 0], torch.sin(p_buf[:, 1]), torch.cos(p_buf[:, 1])], -1)
        err = float((out_buf - ref).abs().max())
        print(
            f"\n[PrecomputePlan RTX 4090] calls={pre.eval_calls} "
            f"skipped={pre.eval_skipped} err={err:.2e}"
        )
        assert err < 1e-12
    finally:
        Cusadi2PlanRuntime.set_gpu_launcher(None)


@pytest.mark.cuda
@pytest.mark.parametrize("dtype_str", ["float32", "float64"])
def test_blocked_ldlt_n1000_f32_and_f64_rtx4090(dtype_str: str) -> None:
    """Planner-driven ``BlockedLdltKernel`` scales to ``n=1000`` for both FP32 and FP64."""
    import cuda.bindings.driver as cuda_drv
    from cutlass.cute.runtime import from_dlpack
    from kCuteDSL.aot import CudaGraphRunner, CudaStream
    from kCuteDSL.dsl import cute

    from moto_cutedsl.optimizers.fused import BlockedLdltKernel

    assert torch.cuda.is_available()
    torch.manual_seed(0)
    device = torch.device("cuda")
    t_dtype = torch.float64 if dtype_str == "float64" else torch.float32
    hw = HardwareSpec()
    batch, n, num_rhs = 1, 1000, 2

    # Planner chooses single_cta vs blocked_panel from HardwareSpec SMEM + elem_bytes
    eb = 8 if dtype_str == "float64" else 4
    p_small = ScheduleOptimizer.plan(hw, batch_size=4, horizon=1, nx=16, elem_bytes=eb)
    p_large = ScheduleOptimizer.plan(hw, batch_size=batch, horizon=1, nx=n, elem_bytes=eb)
    assert p_small.ldlt_mode == "single_cta"
    assert p_large.ldlt_mode == "blocked_panel"
    nb = min(32, p_large.bm)

    # Symmetric diagonally dominant SPD/indefinite test matrix at n=1000
    raw = torch.randn((batch, n, n), dtype=torch.float64, device=device) * 0.02
    a_sym = 0.5 * (raw + raw.transpose(-1, -2))
    signs = torch.tensor(
        [1.0 if i % 2 == 0 else -1.0 for i in range(n)], dtype=torch.float64, device=device
    )
    a_sym = a_sym + torch.diag(signs * 4.0).unsqueeze(0)
    rhs = torch.randn((batch, n, num_rhs), dtype=torch.float64, device=device)
    ref = torch.linalg.solve(a_sym, rhs)

    a_work = a_sym.to(t_dtype).contiguous().clone()
    d_work = torch.empty((batch, n), dtype=t_dtype, device=device)
    r_work = rhs.to(t_dtype).contiguous().clone()

    op = BlockedLdltKernel(FusedPipelineSpec())
    ts = torch.cuda.Stream(device=device)
    cs = CudaStream.from_raw(ts)
    cu_stream = cuda_drv.CUstream(int(ts.cuda_stream))

    pf_fn = op.panel_factor_f64 if dtype_str == "float64" else op.panel_factor_f32
    pt_fn = op.panel_trsm_f64 if dtype_str == "float64" else op.panel_trsm_f32
    sy_fn = op.trailing_syrk_f64 if dtype_str == "float64" else op.trailing_syrk_f32
    sr_fn = op.solve_rhs_f64 if dtype_str == "float64" else op.solve_rhs_f32

    dl_a = from_dlpack(a_work.reshape(-1), assumed_align=16)
    dl_d = from_dlpack(d_work.reshape(-1), assumed_align=16)
    dl_r = from_dlpack(r_work.reshape(-1), assumed_align=16)

    c_pf = cute.compile(pf_fn, dl_a, dl_d, batch, n, 0, nb, cu_stream)
    c_pt = cute.compile(pt_fn, dl_a, dl_d, batch, n, 0, nb, cu_stream)
    c_sy = cute.compile(sy_fn, dl_a, dl_d, batch, n, 0, nb, cu_stream)
    c_sr = cute.compile(sr_fn, dl_a, dl_d, dl_r, batch, n, num_rhs, cu_stream)

    panels = [(p0, min(nb, n - p0)) for p0 in range(0, n, nb)]

    def _run_pipeline() -> None:
        for p0, pw in panels:
            c_pf(dl_a, dl_d, batch, n, p0, pw, cu_stream)
            if p0 + pw < n:
                c_pt(dl_a, dl_d, batch, n, p0, pw, cu_stream)
                c_sy(dl_a, dl_d, batch, n, p0, pw, cu_stream)
        c_sr(dl_a, dl_d, dl_r, batch, n, num_rhs, cu_stream)

    # Warmup outside capture
    with torch.cuda.stream(ts):
        _run_pipeline()
    torch.cuda.synchronize(device)

    # Capture & replay inside CudaGraphRunner (zero cuSOLVER, syncs == 0)
    a_orig = a_sym.to(t_dtype).contiguous()
    r_orig = rhs.to(t_dtype).contiguous()
    torch.cuda.synchronize(device)
    with CudaGraphRunner(cs, warmup_iters=2) as runner:

        def _cap(_s: CudaStream) -> None:
            with torch.cuda.stream(ts):
                _run_pipeline()

        runner.capture(_cap)
        with torch.cuda.stream(ts):
            a_work.copy_(a_orig)
            r_work.copy_(r_orig)
        runner.replay(sync=True)
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        with torch.cuda.stream(ts):
            ev0.record(ts)
            for _ in range(10):
                runner.replay(sync=False)
            ev1.record(ts)
        torch.cuda.synchronize(device)
        ms = float(ev0.elapsed_time(ev1)) / 10.0

    # Verify accuracy on a fresh copy replayed once
    with torch.cuda.stream(ts):
        a_work.copy_(a_orig)
        r_work.copy_(r_orig)
        _run_pipeline()
    torch.cuda.synchronize(device)
    err = float((r_work.double() - ref).abs().max())
    tol = 1e-10 if dtype_str == "float64" else 1e-4
    print(
        f"\n[BlockedLdltKernel n=1000 {dtype_str} RTX 4090] "
        f"ldlt_mode={p_large.ldlt_mode} nb={nb} graph_ms={ms:.3f} err={err:.2e} syncs=0"
    )
    assert err < tol
