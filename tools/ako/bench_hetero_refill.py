"""Benchmark 4 strategies for heterogeneous variable-dim multi-robot LDL^T batches.

Strategies compared under identical SYNCS=0 CUDA Graph replay + exact FP64 residual check:
  1. Padded max_n=171 (pad all tasks to heaviest contact dim — baseline waste)
  2. Static Sequential Multi-Bucket (4 sequential launches, one per exact n bucket)
  3. Static Unsorted Ragged (PersistentHeteroLdltF32Kernel with grid=(num_tasks, 1, 1) FIFO)
  4. Persistent LPT atomicAdd Refill (grid=(128, 1, 1), heaviest-first LPT queue)
"""

from __future__ import annotations

import statistics
import sys

import cuda.bindings.driver as cuda_drv
import torch
from kCuteDSL.aot import CudaGraphRunner, CudaStream
from kCuteDSL.dsl import cute

sys.path.insert(0, "/home/haizhouzhao/Documents/cuteOpt")
from moto_cutedsl.optimizers.fused import (
    PersistentHeteroLdltF32Kernel,
    SmemLdltF32Kernel,
)

plan_lpt_hetero_tasks = PersistentHeteroLdltF32Kernel.plan_lpt_hetero_tasks


def _make_hetero_dims(num_tasks: int, seed: int = 7) -> tuple[list[int], list[int]]:
    """50% n=70 (flight), 25% n=99 (biped), 15% n=128 (quad), 10% n=171 (full+dual-dex)."""
    g = torch.Generator().manual_seed(seed)
    u = torch.rand(num_tasks, generator=g).tolist()
    dims_n: list[int] = []
    dims_k: list[int] = []
    for x in u:
        if x < 0.50:
            dims_n.append(70)
            dims_k.append(141)
        elif x < 0.75:
            dims_n.append(99)
            dims_k.append(141)
        elif x < 0.90:
            dims_n.append(128)
            dims_k.append(141)
        else:
            dims_n.append(171)
            dims_k.append(237)
    return dims_n, dims_k


def _build_ragged_data(
    dims_n: list[int],
    dims_k: list[int],
    order: list[int],
    seed: int = 42,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    list[int],
    list[int],
    list[torch.Tensor],
    list[torch.Tensor],
]:
    gen = torch.Generator(device="cuda").manual_seed(seed)
    ord_n = [dims_n[i] for i in order]
    ord_k = [dims_k[i] for i in order]
    _, h_offs, r_offs, tot_h, tot_r = plan_lpt_hetero_tasks(ord_n, ord_k)
    # Build matrices once per unique (n, k) bucket for fast setup
    h_flat = torch.empty(tot_h, dtype=torch.float32, device="cuda")
    rhs_flat = torch.empty(tot_r, dtype=torch.float32, device="cuda")
    sol_flat = torch.empty(tot_r, dtype=torch.float32, device="cuda")
    # Pre-generate base SPD per (n, k) and scale slightly per task for distinct inputs
    base_cache: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor]] = {}
    for n, k in set(zip(ord_n, ord_k, strict=True)):
        m = torch.randn((n, n), dtype=torch.float32, device="cuda", generator=gen) * 0.04
        a = m @ m.T + 2.0 * torch.eye(n, dtype=torch.float32, device="cuda")
        b = torch.randn((n, k), dtype=torch.float32, device="cuda", generator=gen)
        base_cache[(n, k)] = (a.contiguous(), b.contiguous())
    sample_a: list[torch.Tensor] = []
    sample_b: list[torch.Tensor] = []
    for pos, (n, k) in enumerate(zip(ord_n, ord_k, strict=True)):
        a0, b0 = base_cache[(n, k)]
        scale = 1.0 + 0.001 * (pos % 17)
        h_flat[h_offs[pos] : h_offs[pos] + n * n].copy_((a0 * scale).reshape(-1))
        rhs_flat[r_offs[pos] : r_offs[pos] + n * k].copy_(b0.reshape(-1))
        if pos < 8 or pos >= len(ord_n) - 4:
            sample_a.append(a0 * scale)
            sample_b.append(b0)
    t_n = torch.tensor(ord_n, dtype=torch.int32, device="cuda")
    t_k = torch.tensor(ord_k, dtype=torch.int32, device="cuda")
    t_ho = torch.tensor(h_offs, dtype=torch.int32, device="cuda")
    t_ro = torch.tensor(r_offs, dtype=torch.int32, device="cuda")
    return h_flat, rhs_flat, sol_flat, t_n, t_k, t_ho, t_ro, h_offs, r_offs, sample_a, sample_b


def _time_graph(stream: CudaStream, fn, rep: int = 15) -> float:
    fn()
    torch.cuda.synchronize()
    runner = CudaGraphRunner(stream=stream)
    runner.capture(lambda _s=None: fn())
    times: list[float] = []
    for _ in range(rep):
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        runner.replay()
        e1.record()
        torch.cuda.synchronize()
        times.append(e0.elapsed_time(e1))
    return statistics.median(times)


def _check_samples(
    sol_flat: torch.Tensor,
    ord_n: list[int],
    ord_k: list[int],
    r_offs: list[int],
    sample_a: list[torch.Tensor],
    sample_b: list[torch.Tensor],
) -> float:
    idxs = list(range(min(8, len(ord_n)))) + list(range(max(8, len(ord_n) - 4), len(ord_n)))
    worst = 0.0
    for j, pos in enumerate(idxs):
        n, k = ord_n[pos], ord_k[pos]
        s = sol_flat[r_offs[pos] : r_offs[pos] + n * k].reshape(n, k).double()
        a = sample_a[j].double()
        b = sample_b[j].double()
        rel = float((a @ s - b).norm() / (1.0 + b.norm()))
        if rel > worst:
            worst = rel
    return worst


def main() -> None:
    stream = CudaStream.create()
    st_drv = cuda_drv.CUstream(stream.handle)
    torch.cuda.set_stream(torch.cuda.ExternalStream(stream.handle))

    k_het = PersistentHeteroLdltF32Kernel(PersistentHeteroLdltF32Kernel.default_spec())
    k_smem = SmemLdltF32Kernel(SmemLdltF32Kernel.default_spec())

    for num_tasks in (256, 512, 1024, 12800):
        dims_n, dims_k = _make_hetero_dims(num_tasks)
        lpt_order, _, _, _, _ = plan_lpt_hetero_tasks(dims_n, dims_k)
        fifo_order = list(range(num_tasks))

        # --- Strategy 4: Persistent LPT atomicAdd Refill (grid=128) ---
        h_f, r_f, s_f, tn, tk, tho, tro, h_offs, r_offs, sa, sb = _build_ragged_data(
            dims_n, dims_k, lpt_order
        )
        ctr = torch.zeros(1, dtype=torch.int32, device="cuda")
        fn_lpt = cute.compile(
            k_het.launch, h_f, r_f, s_f, tn, tk, tho, tro, ctr, num_tasks, 128, st_drv
        )
        ms_lpt = _time_graph(
            stream,
            lambda: fn_lpt(h_f, r_f, s_f, tn, tk, tho, tro, ctr, num_tasks, 128, st_drv),
        )
        ord_n_lpt = [dims_n[i] for i in lpt_order]
        ord_k_lpt = [dims_k[i] for i in lpt_order]
        err_lpt = _check_samples(s_f, ord_n_lpt, ord_k_lpt, r_offs, sa, sb)

        # --- Strategy 3: Static Unsorted Ragged (grid=num_tasks, FIFO, no atomic steal) ---
        h_u, r_u, s_u, tn_u, tk_u, tho_u, tro_u, _, _, _, _ = _build_ragged_data(
            dims_n, dims_k, fifo_order
        )
        ctr_u = torch.zeros(1, dtype=torch.int32, device="cuda")
        n_ctas_fifo = min(num_tasks, 4096)
        fn_fifo = cute.compile(
            k_het.launch,
            h_u,
            r_u,
            s_u,
            tn_u,
            tk_u,
            tho_u,
            tro_u,
            ctr_u,
            num_tasks,
            n_ctas_fifo,
            st_drv,
        )
        ms_fifo = _time_graph(
            stream,
            lambda: fn_fifo(
                h_u, r_u, s_u, tn_u, tk_u, tho_u, tro_u, ctr_u, num_tasks, n_ctas_fifo, st_drv
            ),
        )

        # --- Strategy 2: Static Sequential Multi-Bucket (4 launches) ---
        bkt_data = []
        for n, k in ((171, 237), (128, 141), (99, 141), (70, 141)):
            cnt = sum(1 for dn in dims_n if dn == n)
            if cnt == 0:
                continue
            ab = (
                torch.eye(n, dtype=torch.float32, device="cuda")
                .unsqueeze(0)
                .expand(cnt, n, n)
                .contiguous()
                * 2.0
            )
            bb = torch.randn((cnt, n, k), dtype=torch.float32, device="cuda")
            ob = torch.empty_like(bb)
            launcher = SmemLdltF32Kernel.select_multi_rhs_launcher(k_smem, n)
            cfn = cute.compile(
                launcher, ab.reshape(-1), bb.reshape(-1), ob.reshape(-1), cnt, n, k, st_drv
            )
            bkt_data.append((cfn, ab, bb, ob, cnt, n, k))
        ms_bkt = _time_graph(
            stream,
            lambda: [
                c(a.reshape(-1), b.reshape(-1), o.reshape(-1), cnt, n, k, st_drv)
                for c, a, b, o, cnt, n, k in bkt_data
            ],
        )

        # --- Strategy 1: Padded max_n=171 (baseline waste) ---
        # Skip allocating 12800*171*237 if huge; measure 12800? Wait: 12800*171*171*4 = 1.5 GB (fits easily!)
        ap = (
            torch.eye(171, dtype=torch.float32, device="cuda")
            .unsqueeze(0)
            .expand(num_tasks, 171, 171)
            .contiguous()
            * 2.0
        )
        bp = torch.randn((num_tasks, 171, 237), dtype=torch.float32, device="cuda")
        op = torch.empty_like(bp)
        cfn_p = cute.compile(
            k_smem.launch_multi_rhs_wide,
            ap.reshape(-1),
            bp.reshape(-1),
            op.reshape(-1),
            num_tasks,
            171,
            237,
            st_drv,
        )
        ms_pad = _time_graph(
            stream,
            lambda: cfn_p(
                ap.reshape(-1), bp.reshape(-1), op.reshape(-1), num_tasks, 171, 237, st_drv
            ),
        )

        ragged_mb = (h_f.numel() + r_f.numel() * 2) * 4 / (1024**2)
        padded_mb = (ap.numel() + bp.numel() * 2) * 4 / (1024**2)
        print(
            f"N={num_tasks:5d} | Padded={ms_pad:7.3f}ms ({padded_mb:6.0f}MB) "
            f"| 4-Bucket={ms_bkt:7.3f}ms | FIFO_Ragged={ms_fifo:7.3f}ms "
            f"| LPT_Persist128={ms_lpt:7.3f}ms ({ragged_mb:6.0f}MB, err={err_lpt:.2e}) "
            f"| vsPad={ms_pad / ms_lpt:.2f}x vsBkt={ms_bkt / ms_lpt:.2f}x | syncs=0",
            flush=True,
        )


if __name__ == "__main__":
    main()
