"""RTX 4090 ``CudaGraphRunner`` sweep for vectorized BCE & ``HybridRiccatiBceBackwardPass``."""

from __future__ import annotations

from typing import Any

import pytest
import torch
from tests.torch_backend import TensorHandle, TorchCudaBlockLinalgBackend, unwrap_tensor

from moto_cutedsl.backward_pass import (
    HybridRiccatiBceBackwardPass,
    RiccatiBackwardPass,
)
from moto_cutedsl.model import EdgeBlock, NodeBlock
from moto_cutedsl.optimizers.fused import HardwareSpec, ScheduleOptimizer

pytestmark = pytest.mark.xdist_group("gpu_serial")


def _build_chain(
    *, batch: int, horizon: int, nx: int, nu: int, device: torch.device
) -> tuple[list[NodeBlock], list[EdgeBlock]]:
    torch.manual_seed(123)
    eye_x = torch.eye(nx, dtype=torch.float64, device=device).unsqueeze(0)
    eye_u = torch.eye(nu, dtype=torch.float64, device=device).unsqueeze(0)
    z_empty = torch.zeros((batch, 0), dtype=torch.float64, device=device)
    z_c = torch.zeros((batch, 0, nx), dtype=torch.float64, device=device)
    z_cu = torch.zeros((batch, 0, nu), dtype=torch.float64, device=device)
    Q = (2.0 * eye_x).expand(batch, nx, nx).contiguous()
    R = (0.5 * eye_u).expand(batch, nu, nu).contiguous()
    M = torch.zeros((batch, nx, nu), dtype=torch.float64, device=device)
    A = (
        (eye_x + 0.03 * torch.randn((1, nx, nx), dtype=torch.float64, device=device))
        .expand(batch, nx, nx)
        .contiguous()
    )
    B = (
        (0.1 * torch.randn((1, nx, nu), dtype=torch.float64, device=device))
        .expand(batch, nx, nu)
        .contiguous()
    )
    x0 = torch.randn((batch, nx), dtype=torch.float64, device=device)
    q = torch.randn((batch, nx), dtype=torch.float64, device=device)
    r = torch.randn((batch, nu), dtype=torch.float64, device=device)
    d = torch.randn((batch, nx), dtype=torch.float64, device=device)

    nodes: list[NodeBlock] = []
    edges: list[EdgeBlock] = []
    for t in range(horizon):
        nodes.append(
            NodeBlock(
                node_name=f"n_{t}",
                x=torch.zeros((batch, nx), dtype=torch.float64, device=device),
                u=torch.zeros((batch, nu), dtype=torch.float64, device=device),
                s=z_empty,
                z=z_empty,
                Q=Q,
                R=R,
                M=M,
                q=q,
                r=r,
                c_ineq=z_empty,
                C_x=z_c,
                C_u=z_cu,
                cost=torch.zeros((batch,), dtype=torch.float64, device=device),
                has_init_anchor=(t == 0),
                r_init=(-x0 if t == 0 else None),
            )
        )
        edges.append(
            EdgeBlock(
                src=f"n_{t}",
                dst=f"n_{t + 1}",
                lam=torch.zeros((batch, nx), dtype=torch.float64, device=device),
                res=-d,
                J_src=-A,
                J_u=-B,
                J_dst=eye_x.expand(batch, nx, nx).contiguous(),
            )
        )
    nodes.append(
        NodeBlock(
            node_name=f"n_{horizon}",
            x=torch.zeros((batch, nx), dtype=torch.float64, device=device),
            u=None,
            s=z_empty,
            z=z_empty,
            Q=(5.0 * eye_x).expand(batch, nx, nx).contiguous(),
            R=None,
            M=None,
            q=q,
            r=None,
            c_ineq=z_empty,
            C_x=z_c,
            C_u=torch.zeros((batch, 0, 0), dtype=torch.float64, device=device),
            cost=torch.zeros((batch,), dtype=torch.float64, device=device),
        )
    )
    return nodes, edges


def _solve_gauss_jordan_capture_safe(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Capture-safe batched Gauss-Jordan solve (zero cuSOLVER / zero host sync)."""
    n = int(a.shape[-1])
    b_vec = b.ndim == 2
    rhs = b.unsqueeze(-1) if b_vec else b
    aug = torch.cat([a, rhs], dim=-1).clone()
    for k in range(n):
        pivot = aug[:, k : k + 1, k : k + 1]
        row_k = aug[:, k : k + 1, :] / pivot
        aug[:, k : k + 1, :] = row_k
        if k > 0:
            aug[:, :k, :] = aug[:, :k, :] - aug[:, :k, k : k + 1] * row_k
        if k + 1 < n:
            aug[:, k + 1 :, :] = aug[:, k + 1 :, :] - aug[:, k + 1 :, k : k + 1] * row_k
    sol = aug[:, :, n:]
    return sol.squeeze(-1) if b_vec else sol


class _CountingBackend(TorchCudaBlockLinalgBackend):
    """Capture-safe backend counting total ``bmm``/``solve``/``cat`` calls."""

    def __init__(self) -> None:
        super().__init__()
        self.op_calls = 0

    def reset_counts(self) -> None:
        self.op_calls = 0

    def solve(self, a: Any, b: Any) -> Any:
        self.op_calls += 1
        return TensorHandle(_solve_gauss_jordan_capture_safe(unwrap_tensor(a), unwrap_tensor(b)))

    def bmm(self, a: Any, b: Any) -> Any:
        self.op_calls += 1
        return super().bmm(a, b)

    def cat(self, tensors: tuple[Any, ...], dim: int) -> Any:
        self.op_calls += 1
        return super().cat(tensors, dim=dim)


@pytest.mark.cuda
def test_vectorized_bce_and_hybrid_p_sweep_rtx4090() -> None:
    """Measure ``CudaGraphRunner`` replay for vectorized BCE & batched ``(B*P)`` Hybrid."""
    from kCuteDSL.aot import CudaGraphRunner, CudaStream

    assert torch.cuda.is_available()
    device = torch.device("cuda")
    hw = HardwareSpec()
    batch, nx, nu = 4, 8, 4
    replays = 30

    for horizon in (64, 128, 256):
        nodes, edges = _build_chain(batch=batch, horizon=horizon, nx=nx, nu=nu, device=device)
        bk_ref = TorchCudaBlockLinalgBackend()
        ref_ns, _, _, _ = RiccatiBackwardPass(bk_ref).solve_blocks(nodes, edges)
        ref_dx = torch.cat([dx for dx, _ in ref_ns], dim=-1)

        p_star = ScheduleOptimizer.plan_chunks(hw, batch_size=batch, horizon=horizon, nx=nx)
        p_vals = [1, 2, 4, 8, horizon]

        print(
            f"\n[RTX 4090 CudaGraphRunner Replay | Batched (B*P) HybridRiccatiBce | "
            f"T={horizon}, B={batch}, nx={nx}, P*={p_star}]"
        )
        print(
            f"{'P':>6} | {'ops':>6} | {'stage_lvls (s1,s2,s3)':>22} | "
            f"{'graph_ms':>9} | {'vs P=1':>7} | {'max_diff':>10}"
        )

        p1_ms = 0.0
        for p_val in p_vals:
            bk_p = _CountingBackend()
            solver = HybridRiccatiBceBackwardPass(bk_p, num_chunks=p_val, precision_mode="fp64")
            # Warmup on default stream & collect exactness/ops stats
            ns_p, _, _, _ = solver.solve_blocks(nodes, edges)
            ops = bk_p.op_calls
            diff = float((torch.cat([dx for dx, _ in ns_p], dim=-1) - ref_dx).abs().max().item())
            assert diff < 1e-9
            assert solver.last_plan is not None
            sl = solver.last_stage_levels

            # Capture inside kCuteDSL.aot.CudaGraphRunner on a non-default stream
            t_stream = torch.cuda.Stream(device=device)
            c_stream = CudaStream.from_raw(t_stream)
            out_buf = torch.zeros_like(ref_dx)

            def _launch(
                _st: CudaStream,
                s: HybridRiccatiBceBackwardPass = solver,
                ts: torch.cuda.Stream = t_stream,
                ns: list[NodeBlock] = nodes,
                es: list[EdgeBlock] = edges,
                ob: torch.Tensor = out_buf,
            ) -> None:
                with torch.cuda.stream(ts):
                    sol_ns, _, _, _ = s.solve_blocks(ns, es)
                    ob.copy_(torch.cat([dx for dx, _ in sol_ns], dim=-1))

            # Ensure default-stream warmup/allocations complete before capturing on t_stream.
            torch.cuda.synchronize(device)
            with CudaGraphRunner(c_stream, warmup_iters=2) as runner:
                runner.capture(_launch)
                # Warmup replay
                runner.replay(sync=True)
                ev0 = torch.cuda.Event(enable_timing=True)
                ev1 = torch.cuda.Event(enable_timing=True)
                with torch.cuda.stream(t_stream):
                    ev0.record(t_stream)
                    for _ in range(replays):
                        runner.replay(sync=False)
                    ev1.record(t_stream)
                torch.cuda.synchronize(device)
                graph_ms = float(ev0.elapsed_time(ev1)) / float(replays)

            graph_diff = float((out_buf - ref_dx).abs().max().item())
            assert graph_diff < 1e-9

            if p_val == 1:
                p1_ms = graph_ms
            speedup = p1_ms / graph_ms if graph_ms > 0.0 else 0.0
            label = (
                f"{p_val}(R)" if p_val == 1 else (f"{p_val}(B)" if p_val == horizon else str(p_val))
            )
            print(
                f"{label:>6} | {ops:6d} | {sl!s:>22} | {graph_ms:9.3f} | "
                f"{speedup:6.2f}x | {graph_diff:10.2e}"
            )
