"""GPU verification of canonical unified 3-layer fused CuTe DSL kernels (SYNCS=0 Graph replay)."""

from __future__ import annotations

import cuda.bindings.driver as cuda_drv
import pytest
import torch
from kCuteDSL.aot import CudaGraphRunner, CudaStream
from kCuteDSL.dsl import cute

from moto_cutedsl.optimizers.fused import (
    FusedPipelineSpec,
    PersistentBcrF32Kernel,
    SmemLdltF32Kernel,
    TwistedBlockThomasF32Kernel,
)

pytestmark = pytest.mark.xdist_group("gpu_serial")


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_smem_ldlt_unified_narrow_wide_and_bounds() -> None:
    """Verify unified SmemLdltF32Kernel on narrow (n=70), wide (n=171), and fail-closed n>192."""
    stream = CudaStream.create()
    st_drv = cuda_drv.CUstream(stream.handle)
    torch.cuda.set_stream(torch.cuda.ExternalStream(stream.handle))
    kern = SmemLdltF32Kernel(FusedPipelineSpec())

    with pytest.raises(ValueError, match="192"):
        SmemLdltF32Kernel.select_multi_rhs_launcher(kern, 193)
    with pytest.raises(ValueError, match="192"):
        SmemLdltF32Kernel.select_bucket_launcher(kern, 193)

    gen = torch.Generator(device="cuda").manual_seed(7)
    for b_sz, n_dim, k_rhs in ((4, 70, 141), (2, 171, 237)):
        m = torch.randn((b_sz, n_dim, n_dim), dtype=torch.float32, device="cuda", generator=gen)
        a = (
            torch.bmm(m, m.transpose(-1, -2)) * 0.01
            + 2.0 * torch.eye(n_dim, dtype=torch.float32, device="cuda")
        ).contiguous()
        b = torch.randn((b_sz, n_dim, k_rhs), dtype=torch.float32, device="cuda", generator=gen)
        out = torch.empty_like(b)
        launcher = SmemLdltF32Kernel.select_multi_rhs_launcher(kern, n_dim)
        fn = cute.compile(
            launcher, a.reshape(-1), b.reshape(-1), out.reshape(-1), b_sz, n_dim, k_rhs, st_drv
        )
        fn(a.reshape(-1), b.reshape(-1), out.reshape(-1), b_sz, n_dim, k_rhs, st_drv)
        torch.cuda.synchronize()
        rel = float(
            (torch.bmm(a.double(), out.double()) - b.double()).norm() / (1.0 + b.double().norm())
        )
        assert rel < 1e-5, f"SmemLdltF32Kernel(n={n_dim}) rel_res={rel:.3e}"


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_persistent_bcr_f32_graph_replay() -> None:
    """Verify 1-node PersistentBcrF32Kernel accuracy & SYNCS=0 CUDA Graph replay."""
    stream = CudaStream.create()
    st_drv = cuda_drv.CUstream(stream.handle)
    torch.cuda.set_stream(torch.cuda.ExternalStream(stream.handle))
    b_sz, m_len, n_dim = 16, 17, 4
    gen = torch.Generator(device="cuda").manual_seed(11)
    d = (
        torch.eye(n_dim, dtype=torch.float32, device="cuda")
        .reshape(1, 1, n_dim, n_dim)
        .expand(b_sz, m_len, n_dim, n_dim)
        .contiguous()
        * 4.0
    )
    l_mat = (
        torch.randn((b_sz, m_len, n_dim, n_dim), dtype=torch.float32, device="cuda", generator=gen)
        * 0.05
    )
    u_mat = torch.zeros_like(l_mat)
    l_mat[:, 0].zero_()
    u_mat[:, :-1] = l_mat[:, 1:].transpose(-1, -2).contiguous()
    r = torch.randn((b_sz, m_len, n_dim), dtype=torch.float32, device="cuda", generator=gen)
    x_out = torch.empty_like(r)
    kern = PersistentBcrF32Kernel(FusedPipelineSpec())
    fn = cute.compile(
        kern.launch,
        d.reshape(-1),
        l_mat.reshape(-1),
        u_mat.reshape(-1),
        r.reshape(-1),
        x_out.reshape(-1),
        b_sz,
        m_len,
        n_dim,
        st_drv,
    )
    fn(
        d.reshape(-1),
        l_mat.reshape(-1),
        u_mat.reshape(-1),
        r.reshape(-1),
        x_out.reshape(-1),
        b_sz,
        m_len,
        n_dim,
        st_drv,
    )
    torch.cuda.synchronize()
    runner = CudaGraphRunner(stream=stream)
    runner.capture(
        lambda _s=None: fn(
            d.reshape(-1),
            l_mat.reshape(-1),
            u_mat.reshape(-1),
            r.reshape(-1),
            x_out.reshape(-1),
            b_sz,
            m_len,
            n_dim,
            st_drv,
        )
    )
    runner.replay()
    torch.cuda.synchronize()
    res_sq = 0.0
    for t in range(m_len):
        rt = (
            torch.bmm(d[:, t].double(), x_out[:, t].double().unsqueeze(-1)).squeeze(-1)
            - r[:, t].double()
        )
        if t > 0:
            rt = rt + torch.bmm(
                l_mat[:, t].double(), x_out[:, t - 1].double().unsqueeze(-1)
            ).squeeze(-1)
        if t < m_len - 1:
            rt = rt + torch.bmm(
                u_mat[:, t].double(), x_out[:, t + 1].double().unsqueeze(-1)
            ).squeeze(-1)
        res_sq += float(rt.pow(2).sum())
    rel = (res_sq**0.5) / (1.0 + float(r.double().norm()))
    assert rel < 1e-5, f"PersistentBcrF32Kernel rel_res={rel:.3e}"


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_twisted_block_thomas_f32_graph_replay() -> None:
    """Verify P=2 bidirectional TwistedBlockThomasF32Kernel accuracy & SYNCS=0 Graph replay."""
    stream = CudaStream.create()
    st_drv = cuda_drv.CUstream(stream.handle)
    torch.cuda.set_stream(torch.cuda.ExternalStream(stream.handle))
    b_sz, m_len, n_dim = 4, 33, 24
    gen = torch.Generator(device="cuda").manual_seed(17)
    d = (
        torch.eye(n_dim, dtype=torch.float32, device="cuda")
        .reshape(1, 1, n_dim, n_dim)
        .expand(b_sz, m_len, n_dim, n_dim)
        .contiguous()
        * 4.0
    )
    l_mat = (
        torch.randn((b_sz, m_len, n_dim, n_dim), dtype=torch.float32, device="cuda", generator=gen)
        * 0.02
    )
    u_mat = torch.zeros_like(l_mat)
    l_mat[:, 0].zero_()
    u_mat[:, :-1] = l_mat[:, 1:].transpose(-1, -2).contiguous()
    r = torch.randn((b_sz, m_len, n_dim), dtype=torch.float32, device="cuda", generator=gen)
    w_buf = torch.empty_like(d)
    y_buf = torch.empty_like(r)
    mid_d = torch.empty((b_sz, 2, n_dim, n_dim), dtype=torch.float32, device="cuda")
    mid_r = torch.empty((b_sz, 2, n_dim), dtype=torch.float32, device="cuda")
    x_out = torch.empty_like(r)
    kern = TwistedBlockThomasF32Kernel(FusedPipelineSpec())
    args = (
        d.reshape(-1),
        l_mat.reshape(-1),
        u_mat.reshape(-1),
        r.reshape(-1),
        w_buf.reshape(-1),
        y_buf.reshape(-1),
        mid_d.reshape(-1),
        mid_r.reshape(-1),
        x_out.reshape(-1),
        b_sz,
        m_len,
        n_dim,
        st_drv,
    )
    fn = cute.compile(kern.launch, *args)
    fn(*args)
    torch.cuda.synchronize()
    runner = CudaGraphRunner(stream=stream)
    runner.capture(lambda _s=None: fn(*args))
    runner.replay()
    torch.cuda.synchronize()
    res_sq = 0.0
    for t in range(m_len):
        rt = (
            torch.bmm(d[:, t].double(), x_out[:, t].double().unsqueeze(-1)).squeeze(-1)
            - r[:, t].double()
        )
        if t > 0:
            rt = rt + torch.bmm(
                l_mat[:, t].double(), x_out[:, t - 1].double().unsqueeze(-1)
            ).squeeze(-1)
        if t < m_len - 1:
            rt = rt + torch.bmm(
                u_mat[:, t].double(), x_out[:, t + 1].double().unsqueeze(-1)
            ).squeeze(-1)
        res_sq += float(rt.pow(2).sum())
    rel = (res_sq**0.5) / (1.0 + float(r.double().norm()))
    assert rel < 1e-4, f"TwistedBlockThomasF32Kernel rel_res={rel:.3e}"
