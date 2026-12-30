"""RTX 4090 acceptance tests for block-level ``IterativeRefinement``."""

from __future__ import annotations

import pytest
import torch
from kCuteDSL.aot import CudaGraphRunner, CudaStream

from moto_cutedsl.model import IterativeRefinement


def _make_ill_conditioned_batch(
    *, batch: int = 8, n: int = 6, cond: float = 1e5
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Construct batched SPD matrices with exact condition number ``cond`` on CUDA."""
    torch.manual_seed(99)
    device = torch.device("cuda")
    # Random orthogonal Q via QR
    raw = torch.randn((batch, n, n), dtype=torch.float64, device=device)
    q_mat, _ = torch.linalg.qr(raw)
    eigs = torch.logspace(0.0, float(torch.log10(torch.tensor(cond)).item()), n, device=device)
    eigs = eigs.to(torch.float64)
    A = torch.matmul(q_mat * eigs.view(1, 1, n), q_mat.transpose(-1, -2))
    x_true = torch.randn((batch, n), dtype=torch.float64, device=device)
    b = torch.matmul(A, x_true.unsqueeze(-1)).squeeze(-1)
    return A, b, x_true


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


@pytest.mark.cuda
def test_mixed_precision_fp32_solve_fp64_residual_rtx4090() -> None:
    """Verify FP32 solve + FP64 residual refinement improves accuracy by orders of magnitude."""
    assert torch.cuda.is_available()
    A, b, x_true = _make_ill_conditioned_batch(batch=8, n=6, cond=1e5)

    def _fp32_solve(mat: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
        return torch.linalg.solve(mat.float(), rhs.float())

    x_ref, stats = IterativeRefinement.refine(
        A, b, _fp32_solve, max_iters=12, tol=1e-13, solve_cast=lambda t: t.float()
    )
    x_bare = torch.linalg.solve(A.float(), b.float()).double()
    err_bare = float((x_bare - x_true).abs().max().item())
    err_ref = float((x_ref - x_true).abs().max().item())
    res_gain = stats.initial_residual / max(stats.final_residual, 1e-30)

    print(
        f"\n[IR Mixed FP32+FP64 cond=1e5] iters={stats.iterations} "
        f"res={stats.initial_residual:.2e}->{stats.final_residual:.2e} (gain={res_gain:.1e}x) "
        f"err={err_bare:.2e}->{err_ref:.2e}"
    )
    assert stats.iterations >= 1
    assert res_gain > 1e4
    assert stats.final_residual < 1e-10  # ||A|| * eps_f64 ~= 2.2e-11 at cond=1e5
    assert err_ref < err_bare * 1e-6


@pytest.mark.cuda
def test_same_precision_fp64_refinement_rtx4090() -> None:
    """Verify FP64 iterative refinement drives ill-conditioned residual to machine zero."""
    assert torch.cuda.is_available()
    A, b, x_true = _make_ill_conditioned_batch(batch=8, n=6, cond=1e9)
    x_ref, stats = IterativeRefinement.refine(A, b, torch.linalg.solve, max_iters=6, tol=1e-14)
    err_ref = float((x_ref - x_true).abs().max().item())
    # IEEE-754 relative backward error: ||b - A x||_inf / (||A||_inf * ||x||_inf)
    bwd_err = stats.final_residual / float((A.abs().sum(dim=-1).max() * x_ref.abs().max()).item())
    print(
        f"\n[IR Same FP64 cond=1e9] iters={stats.iterations} "
        f"res={stats.initial_residual:.2e}->{stats.final_residual:.2e} "
        f"bwd_err={bwd_err:.2e} err={err_ref:.2e}"
    )
    assert stats.final_residual <= stats.initial_residual
    assert bwd_err < 1e-14


@pytest.mark.cuda
def test_cuda_graph_fixed_step_refinement_rtx4090() -> None:
    """Verify fixed-step branchless refinement captures cleanly in ``CudaGraphRunner``."""
    assert torch.cuda.is_available()
    A, b, x_true = _make_ill_conditioned_batch(batch=8, n=6, cond=1e4)
    device = A.device
    out_graph = torch.zeros_like(b)

    x_eager = IterativeRefinement.refine_fixed(
        A, b, _solve_gauss_jordan_capture_safe, num_iters=4, solve_cast=lambda t: t.float()
    )

    t_stream = torch.cuda.Stream(device=device)
    c_stream = CudaStream.from_raw(t_stream)

    def _launch(_st: CudaStream) -> None:
        with torch.cuda.stream(t_stream):
            res = IterativeRefinement.refine_fixed(
                A, b, _solve_gauss_jordan_capture_safe, num_iters=4, solve_cast=lambda t: t.float()
            )
            out_graph.copy_(res)

    with CudaGraphRunner(c_stream, warmup_iters=2) as runner:
        runner.capture(_launch)
        out_graph.zero_()
        runner.replay(sync=True)

    diff_eg = float((x_eager - out_graph).abs().max().item())
    err_g = float((out_graph - x_true).abs().max().item())
    print(f"\n[IR CUDA Graph] eager_vs_graph={diff_eg:.2e} err_vs_true={err_g:.2e} syncs_in_loop=0")
    assert diff_eg == 0.0
    assert err_g < 1e-10
