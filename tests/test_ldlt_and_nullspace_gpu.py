"""RTX 4090 acceptance tests for ``SymmetricLdltSolver`` & batched ``NullSpaceProjection``."""

from __future__ import annotations

import pytest
import torch
from tests.torch_backend import TorchCudaBlockLinalgBackend

from moto_cutedsl.constraint_handling import NullSpaceProjection
from moto_cutedsl.model import EdgeBlock, NodeBlock, SymmetricLdltSolver


@pytest.mark.cuda
def test_symmetric_ldlt_spd_indefinite_and_ill_cond_rtx4090() -> None:
    """Verify ``SymmetricLdltSolver`` handles SPD, symmetric indefinite, & ill-conditioned."""
    assert torch.cuda.is_available()
    device = torch.device("cuda")
    torch.manual_seed(7)
    batch, n = 8, 12

    # 1. SPD matrix
    raw = torch.randn((batch, n, n), dtype=torch.float64, device=device)
    a_spd = raw @ raw.transpose(-1, -2) + 0.5 * torch.eye(n, dtype=torch.float64, device=device)
    b_vec = torch.randn((batch, n), dtype=torch.float64, device=device)
    x_ref = torch.linalg.solve(a_spd, b_vec)
    x_ldlt = SymmetricLdltSolver.solve(a_spd, b_vec)
    err_spd = float((x_ldlt - x_ref).abs().max().item())
    assert err_spd < 1e-12

    # 2. Symmetric indefinite matrix (negative dual pivots — like KKT / BCR interface!)
    q_mat, _ = torch.linalg.qr(torch.randn((batch, n, n), dtype=torch.float64, device=device))
    signs = torch.tensor(
        [1.0 if i % 2 == 0 else -1.0 for i in range(n)], dtype=torch.float64, device=device
    )
    eigs = signs * torch.linspace(1.0, 10.0, n, dtype=torch.float64, device=device)
    a_ind = (q_mat * eigs.view(1, 1, n)) @ q_mat.transpose(-1, -2)
    b_mat = torch.randn((batch, n, 4), dtype=torch.float64, device=device)
    x_ind_ref = torch.linalg.solve(a_ind, b_mat)
    x_ind = SymmetricLdltSolver.solve(a_ind, b_mat)
    err_ind = float((x_ind - x_ind_ref).abs().max().item())
    assert err_ind < 1e-12

    # 3. Moderately ill-conditioned SPD (cond = 1e6)
    eigs_ill = torch.logspace(0.0, 6.0, n, dtype=torch.float64, device=device)
    a_ill = (q_mat * eigs_ill.view(1, 1, n)) @ q_mat.transpose(-1, -2)
    x_ill_ref = torch.linalg.solve(a_ill, b_vec)
    x_ill = SymmetricLdltSolver.solve(a_ill, b_vec)
    err_ill = float((x_ill - x_ill_ref).abs().max().item())
    assert err_ill < 1e-8

    print(
        f"\n[SymmetricLdltSolver RTX 4090] spd={err_spd:.2e} "
        f"indefinite={err_ind:.2e} ill_1e6={err_ill:.2e}"
    )


@pytest.mark.cuda
def test_nullspace_projection_batches_lu_solves_rtx4090() -> None:
    """Verify ``NullSpaceProjection`` uses only 2 batched LU solves (not ``2*T``)."""
    assert torch.cuda.is_available()
    device = torch.device("cuda")
    torch.manual_seed(11)
    batch, horizon, nx, nu = 4, 16, 6, 3
    eye_x = torch.eye(nx, dtype=torch.float64, device=device).unsqueeze(0)
    eye_u = torch.eye(nu, dtype=torch.float64, device=device).unsqueeze(0)
    z_empty = torch.zeros((batch, 0), dtype=torch.float64, device=device)
    z_c = torch.zeros((batch, 0, nx), dtype=torch.float64, device=device)
    z_cu = torch.zeros((batch, 0, nu), dtype=torch.float64, device=device)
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
                Q=(2.0 * eye_x).expand(batch, nx, nx).contiguous(),
                R=(0.5 * eye_u).expand(batch, nu, nu).contiguous(),
                M=torch.zeros((batch, nx, nu), dtype=torch.float64, device=device),
                q=torch.randn((batch, nx), dtype=torch.float64, device=device),
                r=torch.randn((batch, nu), dtype=torch.float64, device=device),
                c_ineq=z_empty,
                C_x=z_c,
                C_u=z_cu,
                cost=torch.zeros((batch,), dtype=torch.float64, device=device),
                has_init_anchor=(t == 0),
                r_init=(
                    torch.randn((batch, nx), dtype=torch.float64, device=device) if t == 0 else None
                ),
            )
        )
        edges.append(
            EdgeBlock(
                src=f"n_{t}",
                dst=f"n_{t + 1}",
                lam=torch.zeros((batch, nx), dtype=torch.float64, device=device),
                res=torch.randn((batch, nx), dtype=torch.float64, device=device),
                J_src=-eye_x.expand(batch, nx, nx).contiguous(),
                J_u=-0.1 * torch.randn((batch, nx, nu), dtype=torch.float64, device=device),
                J_dst=(1.1 * eye_x).expand(batch, nx, nx).contiguous(),
            )
        )
    nodes.append(
        NodeBlock(
            node_name=f"n_{horizon}",
            x=torch.zeros((batch, nx), dtype=torch.float64, device=device),
            u=None,
            s=z_empty,
            z=z_empty,
            Q=(3.0 * eye_x).expand(batch, nx, nx).contiguous(),
            R=None,
            M=None,
            q=torch.randn((batch, nx), dtype=torch.float64, device=device),
            r=None,
            c_ineq=z_empty,
            C_x=z_c,
            C_u=torch.zeros((batch, 0, 0), dtype=torch.float64, device=device),
            cost=torch.zeros((batch,), dtype=torch.float64, device=device),
        )
    )

    bk = TorchCudaBlockLinalgBackend()
    bk.reset_counters()
    ns = NullSpaceProjection()
    ns.solve_reduced_nullspace(bk, nodes, edges)
    # 1 batched normalize_edges solve + 1 batched J_dst^{-T} solve (symmetric solves use LDL^T!)
    assert bk.solve_calls == 2
    print(f"\n[NullSpaceProjection RTX 4090] horizon={horizon} backend_lu_calls={bk.solve_calls}")


@pytest.mark.cuda
def test_fused_symmetric_ldlt_kernel_and_graph_replay_rtx4090() -> None:
    """Compile fused CuTe DSL ``SymmetricLdltKernel`` (FP64) & verify accuracy + Graph replay."""
    from typing import Any

    import cuda.bindings.driver as cuda_drv
    from cutlass.cute.runtime import from_dlpack
    from kCuteDSL.aot import CudaGraphRunner, CudaStream
    from kCuteDSL.dsl import cute

    from moto_cutedsl.backward_pass import (
        BlockCyclicElimination,
        HybridRiccatiBceBackwardPass,
        RiccatiBackwardPass,
    )
    from moto_cutedsl.optimizers.fused import FusedPipelineSpec, SymmetricLdltKernel

    assert torch.cuda.is_available()
    device = torch.device("cuda")
    ldlt_op = SymmetricLdltKernel(FusedPipelineSpec())
    compiled_cache: dict[tuple[str, int, int, int], Any] = {}

    def _run_fused_ldlt(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        if a.dtype not in (torch.float64, torch.float32) or b.dtype != a.dtype:
            raise ValueError(
                f"SymmetricLdltKernel requires matching float64/float32, got {a.dtype}/{b.dtype}"
            )
        batch, n = int(a.shape[0]), int(a.shape[-1])
        if n > 64:
            raise ValueError(f"SymmetricLdltKernel requires n <= 64, got {n}")
        b_vec = b.ndim == 2
        rhs_in = b.unsqueeze(-1) if b_vec else b
        num_rhs = int(rhs_in.shape[-1])
        a_flat = a.contiguous().reshape(-1)
        rhs_buf = rhs_in.contiguous().clone()
        rhs_flat = rhs_buf.reshape(-1)
        t_stream = torch.cuda.current_stream(device)
        cu_stream = cuda_drv.CUstream(int(t_stream.cuda_stream))
        dl_a = from_dlpack(a_flat, assumed_align=16)
        dl_rhs = from_dlpack(rhs_flat, assumed_align=16)
        dt_tag = "f32" if a.dtype == torch.float32 else "f64"
        key = (dt_tag, batch, n, num_rhs)
        if key not in compiled_cache:
            fn = ldlt_op.launch_f32 if a.dtype == torch.float32 else ldlt_op.launch
            compiled_cache[key] = cute.compile(fn, dl_a, dl_rhs, batch, n, num_rhs, cu_stream)
        compiled_cache[key](dl_a, dl_rhs, batch, n, num_rhs, cu_stream)
        return rhs_buf.squeeze(-1) if b_vec else rhs_buf

    # 1. Fail-closed checks
    with pytest.raises(ValueError, match="float64/float32"):
        _run_fused_ldlt(
            torch.eye(4, dtype=torch.float16, device=device).unsqueeze(0),
            torch.ones((1, 4), dtype=torch.float16, device=device),
        )
    with pytest.raises(ValueError, match="n <= 64"):
        _run_fused_ldlt(
            torch.eye(65, dtype=torch.float64, device=device).unsqueeze(0),
            torch.ones((1, 65), dtype=torch.float64, device=device),
        )

    # 2. Accuracy on SPD, symmetric indefinite (negative pivots), & ill-conditioned cond=1e6
    torch.manual_seed(7)
    batch, n = 8, 12
    raw = torch.randn((batch, n, n), dtype=torch.float64, device=device)
    a_spd = raw @ raw.transpose(-1, -2) + 0.5 * torch.eye(n, dtype=torch.float64, device=device)
    b_vec = torch.randn((batch, n), dtype=torch.float64, device=device)
    err_spd = float(
        (_run_fused_ldlt(a_spd, b_vec) - torch.linalg.solve(a_spd, b_vec)).abs().max().item()
    )
    assert err_spd < 1e-12

    q_mat, _ = torch.linalg.qr(torch.randn((batch, n, n), dtype=torch.float64, device=device))
    signs = torch.tensor(
        [1.0 if i % 2 == 0 else -1.0 for i in range(n)], dtype=torch.float64, device=device
    )
    eigs = signs * torch.linspace(1.0, 10.0, n, dtype=torch.float64, device=device)
    a_ind = (q_mat * eigs.view(1, 1, n)) @ q_mat.transpose(-1, -2)
    b_mat = torch.randn((batch, n, 4), dtype=torch.float64, device=device)
    err_ind = float(
        (_run_fused_ldlt(a_ind, b_mat) - torch.linalg.solve(a_ind, b_mat)).abs().max().item()
    )
    assert err_ind < 1e-12

    eigs_ill = torch.logspace(0.0, 6.0, n, dtype=torch.float64, device=device)
    a_ill = (q_mat * eigs_ill.view(1, 1, n)) @ q_mat.transpose(-1, -2)
    err_ill = float(
        (_run_fused_ldlt(a_ill, b_vec) - torch.linalg.solve(a_ill, b_vec)).abs().max().item()
    )
    assert err_ill < 1e-8
    print(
        f"\n[Fused SymmetricLdltKernel RTX 4090] spd={err_spd:.2e} "
        f"indefinite={err_ind:.2e} ill_1e6={err_ill:.2e}"
    )

    # 3. CudaGraphRunner replay benchmark: HybridRiccatiBce (P=1 vs BCE) with fused LDL^T kernel
    SymmetricLdltSolver.set_fused_solver(_run_fused_ldlt)
    try:
        bk = TorchCudaBlockLinalgBackend()
        b_sz, nx, nu = 4, 8, 4
        print(
            f"\n[RTX 4090 CudaGraphRunner Replay | Fused SymmetricLdltKernel (FP64) | "
            f"B={b_sz}, nx={nx}, nu={nu}]"
        )
        print(f"{'T':>4} | {'mode':>8} | {'graph_ms':>9} | {'vs P=1':>7} | {'max_diff':>10}")
        for horizon in (64, 128, 256):
            eye_x = torch.eye(nx, dtype=torch.float64, device=device).unsqueeze(0)
            eye_u = torch.eye(nu, dtype=torch.float64, device=device).unsqueeze(0)
            z_e = torch.zeros((b_sz, 0), dtype=torch.float64, device=device)
            z_c = torch.zeros((b_sz, 0, nx), dtype=torch.float64, device=device)
            z_cu = torch.zeros((b_sz, 0, nu), dtype=torch.float64, device=device)
            q_m = (2.0 * eye_x).expand(b_sz, nx, nx).contiguous()
            r_m = (0.5 * eye_u).expand(b_sz, nu, nu).contiguous()
            m_m = torch.zeros((b_sz, nx, nu), dtype=torch.float64, device=device)
            a_m = (
                (eye_x + 0.03 * torch.randn((1, nx, nx), dtype=torch.float64, device=device))
                .expand(b_sz, nx, nx)
                .contiguous()
            )
            b_m = (
                (0.1 * torch.randn((1, nx, nu), dtype=torch.float64, device=device))
                .expand(b_sz, nx, nu)
                .contiguous()
            )
            x0 = torch.randn((b_sz, nx), dtype=torch.float64, device=device)
            q_v = torch.randn((b_sz, nx), dtype=torch.float64, device=device)
            r_v = torch.randn((b_sz, nu), dtype=torch.float64, device=device)
            d_v = torch.randn((b_sz, nx), dtype=torch.float64, device=device)
            nodes_h: list[NodeBlock] = []
            edges_h: list[EdgeBlock] = []
            for t in range(horizon):
                nodes_h.append(
                    NodeBlock(
                        node_name=f"n_{t}",
                        x=torch.zeros((b_sz, nx), dtype=torch.float64, device=device),
                        u=torch.zeros((b_sz, nu), dtype=torch.float64, device=device),
                        s=z_e,
                        z=z_e,
                        Q=q_m,
                        R=r_m,
                        M=m_m,
                        q=q_v,
                        r=r_v,
                        c_ineq=z_e,
                        C_x=z_c,
                        C_u=z_cu,
                        cost=torch.zeros((b_sz,), dtype=torch.float64, device=device),
                        has_init_anchor=(t == 0),
                        r_init=(-x0 if t == 0 else None),
                    )
                )
                edges_h.append(
                    EdgeBlock(
                        src=f"n_{t}",
                        dst=f"n_{t + 1}",
                        lam=torch.zeros((b_sz, nx), dtype=torch.float64, device=device),
                        res=-d_v,
                        J_src=-a_m,
                        J_u=-b_m,
                        J_dst=eye_x.expand(b_sz, nx, nx).contiguous(),
                    )
                )
            nodes_h.append(
                NodeBlock(
                    node_name=f"n_{horizon}",
                    x=torch.zeros((b_sz, nx), dtype=torch.float64, device=device),
                    u=None,
                    s=z_e,
                    z=z_e,
                    Q=(5.0 * eye_x).expand(b_sz, nx, nx).contiguous(),
                    R=None,
                    M=None,
                    q=q_v,
                    r=None,
                    c_ineq=z_e,
                    C_x=z_c,
                    C_u=torch.zeros((b_sz, 0, 0), dtype=torch.float64, device=device),
                    cost=torch.zeros((b_sz,), dtype=torch.float64, device=device),
                )
            )

            # Use capture-safe identity/GJ for the single non-symmetric J_dst normalize call
            class _NoCusolverBk(TorchCudaBlockLinalgBackend):
                def solve(self, a: Any, b: Any) -> Any:
                    return b  # J_dst is exact identity in this benchmark chain

            bk_ns = _NoCusolverBk()
            ref_ns, _, _, _ = RiccatiBackwardPass(bk_ns).solve_blocks(nodes_h, edges_h)
            ref_dx = torch.cat([dx for dx, _ in ref_ns], dim=-1)

            p1_ms = 0.0
            for mode_name, solver in (
                ("P=1(R)", RiccatiBackwardPass(bk_ns)),
                (
                    "P=8(H)",
                    HybridRiccatiBceBackwardPass(bk_ns, num_chunks=8, precision_mode="fp64"),
                ),
                ("BCE", BlockCyclicElimination(bk_ns, precision_mode="fp64")),
            ):
                # Warmup compile on default stream
                ns_w, _, _, _ = solver.solve_blocks(nodes_h, edges_h)
                torch.cuda.synchronize(device)
                diff = float(
                    (torch.cat([dx for dx, _ in ns_w], dim=-1) - ref_dx).abs().max().item()
                )
                assert diff < 1e-9

                t_stream = torch.cuda.Stream(device=device)
                c_stream = CudaStream.from_raw(t_stream)
                out_buf = torch.zeros_like(ref_dx)

                def _launch(
                    _st: CudaStream,
                    s: Any = solver,
                    ts: torch.cuda.Stream = t_stream,
                    nh: list[NodeBlock] = nodes_h,
                    eh: list[EdgeBlock] = edges_h,
                    ob: torch.Tensor = out_buf,
                ) -> None:
                    with torch.cuda.stream(ts):
                        sol_ns, _, _, _ = s.solve_blocks(nh, eh)
                        ob.copy_(torch.cat([dx for dx, _ in sol_ns], dim=-1))

                with CudaGraphRunner(c_stream, warmup_iters=2) as runner:
                    runner.capture(_launch)
                    runner.replay(sync=True)
                    ev0 = torch.cuda.Event(enable_timing=True)
                    ev1 = torch.cuda.Event(enable_timing=True)
                    with torch.cuda.stream(t_stream):
                        ev0.record(t_stream)
                        for _ in range(30):
                            runner.replay(sync=False)
                        ev1.record(t_stream)
                    torch.cuda.synchronize(device)
                    graph_ms = float(ev0.elapsed_time(ev1)) / 30.0

                g_diff = float((out_buf - ref_dx).abs().max().item())
                assert g_diff < 1e-9
                if mode_name == "P=1(R)":
                    p1_ms = graph_ms
                print(
                    f"{horizon:4d} | {mode_name:>8} | {graph_ms:9.3f} | "
                    f"{p1_ms / graph_ms:6.2f}x | {g_diff:10.2e}"
                )
        _ = bk
    finally:
        SymmetricLdltSolver.set_fused_solver(None)
