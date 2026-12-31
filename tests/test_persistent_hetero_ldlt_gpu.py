"""GPU test for PersistentHeteroLdltF32Kernel (LPT atomicAdd refill + SYNCS=0 Graph)."""

from __future__ import annotations

import cuda.bindings.driver as cuda_drv
import pytest
import torch
from kCuteDSL.aot import CudaGraphRunner, CudaStream
from kCuteDSL.dsl import cute

from moto_cutedsl.optimizers.fused import (
    PersistentHeteroLdltF32Kernel,
)

plan_lpt_hetero_tasks = PersistentHeteroLdltF32Kernel.plan_lpt_hetero_tasks

pytestmark = pytest.mark.xdist_group("gpu_serial")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_persistent_hetero_ldlt_lpt_accuracy_and_graph() -> None:
    stream = CudaStream.create()
    st_drv = cuda_drv.CUstream(stream.handle)
    torch.cuda.set_stream(torch.cuda.ExternalStream(stream.handle))

    dims_n = [70, 171, 99, 128, 70, 171, 99, 70, 128, 171, 70, 99] * 4
    dims_k = [141 if n <= 128 else 237 for n in dims_n]
    order, _, _, _, _ = plan_lpt_hetero_tasks(dims_n, dims_k)
    ord_n = [dims_n[i] for i in order]
    ord_k = [dims_k[i] for i in order]
    # Verify LPT ordering is monotonically non-increasing in cost
    costs = [n * n * n + 6 * n * n * k for n, k in zip(ord_n, ord_k, strict=True)]
    assert costs == sorted(costs, reverse=True)

    _, h_offs, r_offs, tot_h, tot_r = plan_lpt_hetero_tasks(ord_n, ord_k)
    gen = torch.Generator(device="cuda").manual_seed(123)
    h_flat = torch.empty(tot_h, dtype=torch.float32, device="cuda")
    rhs_flat = torch.empty(tot_r, dtype=torch.float32, device="cuda")
    sol_flat = torch.empty(tot_r, dtype=torch.float32, device="cuda")
    refs: list[tuple[torch.Tensor, torch.Tensor]] = []
    for pos, (n, k) in enumerate(zip(ord_n, ord_k, strict=True)):
        m = torch.randn((n, n), dtype=torch.float32, device="cuda", generator=gen) * 0.04
        a = (m @ m.T + 2.0 * torch.eye(n, dtype=torch.float32, device="cuda")).contiguous()
        b = torch.randn((n, k), dtype=torch.float32, device="cuda", generator=gen).contiguous()
        h_flat[h_offs[pos] : h_offs[pos] + n * n].copy_(a.reshape(-1))
        rhs_flat[r_offs[pos] : r_offs[pos] + n * k].copy_(b.reshape(-1))
        refs.append((a, b))

    t_n = torch.tensor(ord_n, dtype=torch.int32, device="cuda")
    t_k = torch.tensor(ord_k, dtype=torch.int32, device="cuda")
    t_ho = torch.tensor(h_offs, dtype=torch.int32, device="cuda")
    t_ro = torch.tensor(r_offs, dtype=torch.int32, device="cuda")
    ctr = torch.zeros(1, dtype=torch.int32, device="cuda")

    kern = PersistentHeteroLdltF32Kernel(PersistentHeteroLdltF32Kernel.default_spec())
    num_tasks = len(ord_n)
    fn = cute.compile(
        kern.launch, h_flat, rhs_flat, sol_flat, t_n, t_k, t_ho, t_ro, ctr, num_tasks, 16, st_drv
    )
    fn(h_flat, rhs_flat, sol_flat, t_n, t_k, t_ho, t_ro, ctr, num_tasks, 16, st_drv)
    torch.cuda.synchronize()

    runner = CudaGraphRunner(stream=stream)
    runner.capture(
        lambda _s=None: fn(
            h_flat, rhs_flat, sol_flat, t_n, t_k, t_ho, t_ro, ctr, num_tasks, 16, st_drv
        )
    )
    runner.replay()
    runner.replay()
    torch.cuda.synchronize()

    for pos, (n, k) in enumerate(zip(ord_n, ord_k, strict=True)):
        s = sol_flat[r_offs[pos] : r_offs[pos] + n * k].reshape(n, k).double()
        a, b = refs[pos]
        rel = float((a.double() @ s - b.double()).norm() / (1.0 + b.double().norm()))
        assert rel < 1e-5, f"task {pos} (n={n}, k={k}) rel_res={rel:.3e}"
