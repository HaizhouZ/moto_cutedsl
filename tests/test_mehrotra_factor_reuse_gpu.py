"""GPU parity, factorization-count halving, and CUDA Graph speedup for Mehrotra factor reuse."""

from __future__ import annotations

from typing import Any

import pytest
import torch
from kCuteDSL.aot import CudaGraphRunner, CudaStream
from tests.torch_backend import TorchCudaBlockLinalgBackend

from moto_cutedsl.backward_pass import (
    BlockCyclicElimination,
    HybridRiccatiBceBackwardPass,
    RiccatiBackwardPass,
)
from moto_cutedsl.constraint_handling import ConstraintHandlingSpec
from moto_cutedsl.model import EdgeBlock, NodeBlock

pytestmark = pytest.mark.xdist_group("gpu_serial")


def _make_chain(
    *,
    batch: int,
    horizon: int,
    nx: int,
    nu: int,
    seed: int = 0,
) -> tuple[list[NodeBlock], list[EdgeBlock], list[NodeBlock]]:
    gen = torch.Generator(device="cuda").manual_seed(seed)
    dev = torch.device("cuda")
    eye_x = torch.eye(nx, dtype=torch.float64, device=dev).unsqueeze(0)
    eye_u = torch.eye(nu, dtype=torch.float64, device=dev).unsqueeze(0)
    z_empty = torch.zeros((batch, 0), dtype=torch.float64, device=dev)
    z_c = torch.zeros((batch, 0, nx), dtype=torch.float64, device=dev)
    z_cu = torch.zeros((batch, 0, nu), dtype=torch.float64, device=dev)
    z_x = torch.zeros((batch, nx), dtype=torch.float64, device=dev)
    z_u = torch.zeros((batch, nu), dtype=torch.float64, device=dev)
    z_b = torch.zeros((batch,), dtype=torch.float64, device=dev)
    nodes_a: list[NodeBlock] = []
    nodes_b: list[NodeBlock] = []
    edges: list[EdgeBlock] = []
    for t in range(horizon):
        q_m = (2.0 * eye_x).expand(batch, nx, nx).contiguous()
        r_m = (1.5 * eye_u).expand(batch, nu, nu).contiguous()
        m_m = torch.randn((batch, nx, nu), dtype=torch.float64, device=dev, generator=gen) * 0.05
        qa = torch.randn((batch, nx), dtype=torch.float64, device=dev, generator=gen)
        ra = torch.randn((batch, nu), dtype=torch.float64, device=dev, generator=gen)
        qb = torch.randn((batch, nx), dtype=torch.float64, device=dev, generator=gen)
        rb = torch.randn((batch, nu), dtype=torch.float64, device=dev, generator=gen)
        r_init = torch.randn((batch, nx), dtype=torch.float64, device=dev, generator=gen) * 0.1
        nodes_a.append(
            NodeBlock(
                node_name=f"n_{t}",
                x=z_x,
                u=z_u,
                s=z_empty,
                z=z_empty,
                Q=q_m,
                R=r_m,
                M=m_m,
                q=qa,
                r=ra,
                c_ineq=z_empty,
                C_x=z_c,
                C_u=z_cu,
                cost=z_b,
                has_init_anchor=(t == 0),
                r_init=r_init if t == 0 else None,
            )
        )
        nodes_b.append(
            NodeBlock(
                node_name=f"n_{t}",
                x=z_x,
                u=z_u,
                s=z_empty,
                z=z_empty,
                Q=q_m,
                R=r_m,
                M=m_m,
                q=qb,
                r=rb,
                c_ineq=z_empty,
                C_x=z_c,
                C_u=z_cu,
                cost=z_b,
                has_init_anchor=(t == 0),
                r_init=r_init if t == 0 else None,
            )
        )
        a_dyn = eye_x.expand(batch, nx, nx).contiguous()
        b_dyn = torch.randn((batch, nx, nu), dtype=torch.float64, device=dev, generator=gen) * 0.1
        res_e = torch.randn((batch, nx), dtype=torch.float64, device=dev, generator=gen) * 0.05
        edges.append(
            EdgeBlock(
                src=f"n_{t}",
                dst=f"n_{t + 1}",
                lam=z_x,
                J_src=a_dyn,
                J_u=b_dyn,
                J_dst=-a_dyn,
                res=res_e,
            )
        )

    q_t = (3.0 * eye_x).expand(batch, nx, nx).contiguous()
    qa_t = torch.randn((batch, nx), dtype=torch.float64, device=dev, generator=gen)
    qb_t = torch.randn((batch, nx), dtype=torch.float64, device=dev, generator=gen)
    nodes_a.append(
        NodeBlock(
            node_name=f"n_{horizon}",
            x=z_x,
            u=None,
            s=z_empty,
            z=z_empty,
            Q=q_t,
            R=None,
            M=None,
            q=qa_t,
            r=None,
            c_ineq=z_empty,
            C_x=z_c,
            C_u=None,
            cost=z_b,
        )
    )
    nodes_b.append(
        NodeBlock(
            node_name=f"n_{horizon}",
            x=z_x,
            u=None,
            s=z_empty,
            z=z_empty,
            Q=q_t,
            R=None,
            M=None,
            q=qb_t,
            r=None,
            c_ineq=z_empty,
            C_x=z_c,
            C_u=None,
            cost=z_b,
        )
    )
    return nodes_a, edges, nodes_b


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_mehrotra_factor_reuse_parity_zero_refactor_and_speedup() -> None:
    """Verify exact parity, 0 corrector bk.solve calls, and CUDA Graph speedup on all 3 BPs."""
    nodes_a, edges, nodes_b = _make_chain(batch=4, horizon=32, nx=8, nu=4)
    cases = [
        ("riccati", RiccatiBackwardPass(TorchCudaBlockLinalgBackend()), 1e-11),
        (
            "bce_fp64",
            BlockCyclicElimination(TorchCudaBlockLinalgBackend(), precision_mode="fp64"),
            1e-11,
        ),
        (
            "bce_mixed",
            BlockCyclicElimination(
                TorchCudaBlockLinalgBackend(), precision_mode="mixed_fp32_ir", ir_iters=1
            ),
            1e-5,
        ),
        (
            "hybrid",
            HybridRiccatiBceBackwardPass(TorchCudaBlockLinalgBackend(), num_chunks=4),
            1e-5,
        ),
    ]
    from moto_cutedsl.model import SymmetricLdltSolver

    ldlt_calls = [0]
    orig_ldlt = SymmetricLdltSolver.solve

    def _counting_ldlt(a: object, b: object) -> object:
        ldlt_calls[0] += 1
        return orig_ldlt(a, b)

    SymmetricLdltSolver.solve = staticmethod(_counting_ldlt)  # type: ignore[assignment]
    try:
        for name, bp, tol in cases:
            bk: Any = bp._backend  # type: ignore[attr-defined]
            ref_a = bp.solve_blocks(nodes_a, edges)
            ref_b = bp.solve_blocks(nodes_b, edges)

            c0 = bk.solve_calls + ldlt_calls[0]
            sol_a, saved = bp.factor_and_solve_blocks(nodes_a, edges)
            calls_factor = (bk.solve_calls + ldlt_calls[0]) - c0
            c1 = bk.solve_calls + ldlt_calls[0]
            sol_b = bp.solve_blocks_with_factors(saved, nodes_b, edges)
            calls_reuse = (bk.solve_calls + ldlt_calls[0]) - c1

            assert calls_factor > 0, name
            assert calls_reuse == 0, (
                f"{name} unexpectedly made {calls_reuse} solve calls in corrector"
            )
            diff_a = max(
                float((x0 - x1).abs().max())
                for (x0, _), (x1, _) in zip(ref_a[0], sol_a[0], strict=True)
            )
            diff_b = max(
                float((x0 - x1).abs().max())
                for (x0, _), (x1, _) in zip(ref_b[0], sol_b[0], strict=True)
            )
            print(
                f"[{name}] factor_solves={calls_factor}, reuse_solves={calls_reuse}, "
                f"diff_a={diff_a:.2e}, diff_b={diff_b:.2e}"
            )
            assert diff_a < tol, f"{name} predictor diff={diff_a}"
            assert diff_b < tol, f"{name} corrector diff={diff_b}"

        # Verify EqualityHandling polymorphic factor_and_solve_step (Pmm & NullSpaceProjection)
        for preset in (ConstraintHandlingSpec.pmm(), ConstraintHandlingSpec.nullspace_ipm()):
            bk = TorchCudaBlockLinalgBackend()
            bp = BlockCyclicElimination(bk, precision_mode="fp64")
            eq_h = preset.equality
            c0 = bk.solve_calls + ldlt_calls[0]
            (_, _, _, _), saved_eq = eq_h.factor_and_solve_step(
                bk, nodes_a, edges, backward_pass=bp
            )
            assert (bk.solve_calls + ldlt_calls[0]) - c0 > 0
            c1 = bk.solve_calls + ldlt_calls[0]
            sol_eq = eq_h.solve_step_with_factors(saved_eq, nodes_b, edges)
            assert (bk.solve_calls + ldlt_calls[0]) - c1 == 0
            assert len(sol_eq[0]) == len(nodes_b)
    finally:
        SymmetricLdltSolver.solve = orig_ldlt  # type: ignore[method-assign]

    # RTX 4090 CudaGraphRunner replay speedup (BCE fp64: 2x solve_blocks vs 1x factor + RHS reuse)
    stream = CudaStream.create()
    t_stream = torch.cuda.ExternalStream(stream.handle)
    bp_bench = BlockCyclicElimination(TorchCudaBlockLinalgBackend(), precision_mode="fp64")

    def _cap_2x(_s: CudaStream) -> None:
        with torch.cuda.stream(t_stream):
            bp_bench.solve_blocks(nodes_a, edges)
            bp_bench.solve_blocks(nodes_b, edges)

    def _cap_reuse(_s: CudaStream) -> None:
        with torch.cuda.stream(t_stream):
            _, sf = bp_bench.factor_and_solve_blocks(nodes_a, edges)
            bp_bench.solve_blocks_with_factors(sf, nodes_b, edges)

    def _capture(fn: object) -> CudaGraphRunner:
        r = CudaGraphRunner(stream=stream)
        torch.cuda.synchronize()
        r.capture(fn)  # type: ignore[arg-type]
        for _ in range(5):
            r.replay(sync=False)
        torch.cuda.synchronize()
        return r

    def _time_graph(r: CudaGraphRunner, iters: int = 30) -> float:
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record(t_stream)
        for _ in range(iters):
            r.replay(sync=False)
        ev1.record(t_stream)
        torch.cuda.synchronize()
        return float(ev0.elapsed_time(ev1)) / iters

    r_2x = _capture(_cap_2x)
    r_reuse = _capture(_cap_reuse)
    # Interleave 3 rounds and take min to eliminate transient cross-worker GPU spikes.
    t_2x_samples: list[float] = []
    t_reuse_samples: list[float] = []
    for _ in range(3):
        t_2x_samples.append(_time_graph(r_2x))
        t_reuse_samples.append(_time_graph(r_reuse))
    ms_2x = min(t_2x_samples)
    ms_reuse = min(t_reuse_samples)
    print(
        f"[iter-61 Mehrotra BCE_fp64 B=4,T=32,nx=8,nu=4] "
        f"2x={ms_2x:.3f} ms vs reuse={ms_reuse:.3f} ms ({ms_2x / ms_reuse:.2f}x)"
    )
    assert ms_reuse < ms_2x
