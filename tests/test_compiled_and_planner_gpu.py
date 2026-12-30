"""Tests for ``CompiledStageFunc`` fail-closed guard & planner-driven ``BackwardPassFactory``."""

from __future__ import annotations

from typing import Any

import pytest
import torch
from kCuteDSL.aot import CudaStream
from kCuteDSL.types import CuteStreamLike, CuteTensorLike
from tests.torch_backend import TensorHandle, TorchCudaBlockLinalgBackend, unwrap_tensor

from moto_cutedsl.backward_pass import (
    BackwardPassFactory,
    BlockCyclicElimination,
    HybridRiccatiBceBackwardPass,
    RiccatiBackwardPass,
)
from moto_cutedsl.model import (
    CompiledPipelineGuard,
    CompiledStageFunc,
    EdgeBlock,
    NodeBlock,
    ViolationError,
)
from moto_cutedsl.optimizers.fused import HardwareSpec, ScheduleOptimizer
from moto_cutedsl.solver import LqOptimizer


def _solve_gauss_jordan(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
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


class _CaptureSafeBackend(TorchCudaBlockLinalgBackend):
    def solve(self, a: Any, b: Any) -> Any:
        return TensorHandle(_solve_gauss_jordan(unwrap_tensor(a), unwrap_tensor(b)))


def _make_chain(
    *, batch: int, horizon: int, nx: int, nu: int, device: torch.device
) -> tuple[list[NodeBlock], list[EdgeBlock]]:
    torch.manual_seed(123)
    eye_x = torch.eye(nx, dtype=torch.float64, device=device).unsqueeze(0)
    eye_u = torch.eye(nu, dtype=torch.float64, device=device).unsqueeze(0)
    z_empty = torch.zeros((batch, 0), dtype=torch.float64, device=device)
    z_c = torch.zeros((batch, 0, nx), dtype=torch.float64, device=device)
    z_cu = torch.zeros((batch, 0, nu), dtype=torch.float64, device=device)
    q_mat = (2.0 * eye_x).expand(batch, nx, nx).contiguous()
    r_mat = (0.5 * eye_u).expand(batch, nu, nu).contiguous()
    m_mat = torch.zeros((batch, nx, nu), dtype=torch.float64, device=device)
    a_mat = (
        (eye_x + 0.03 * torch.randn((1, nx, nx), dtype=torch.float64, device=device))
        .expand(batch, nx, nx)
        .contiguous()
    )
    b_mat = (
        (0.1 * torch.randn((1, nx, nu), dtype=torch.float64, device=device))
        .expand(batch, nx, nu)
        .contiguous()
    )
    x0 = torch.randn((batch, nx), dtype=torch.float64, device=device)
    q_vec = torch.randn((batch, nx), dtype=torch.float64, device=device)
    r_vec = torch.randn((batch, nu), dtype=torch.float64, device=device)
    d_vec = torch.randn((batch, nx), dtype=torch.float64, device=device)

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
                Q=q_mat,
                R=r_mat,
                M=m_mat,
                q=q_vec,
                r=r_vec,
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
                res=-d_vec,
                J_src=-a_mat,
                J_u=-b_mat,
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
            q=q_vec,
            r=None,
            c_ineq=z_empty,
            C_x=z_c,
            C_u=torch.zeros((batch, 0, 0), dtype=torch.float64, device=device),
            cost=torch.zeros((batch,), dtype=torch.float64, device=device),
        )
    )
    return nodes, edges


class _DummyCompiledFunc(CompiledStageFunc):
    def __init__(self, *, compiled: bool) -> None:
        self._compiled = compiled

    def is_compiled(self) -> bool:
        return self._compiled

    def batched_eval(
        self,
        inputs: CuteTensorLike,
        out: CuteTensorLike,
        *,
        stream: CuteStreamLike,
    ) -> None:
        _ = stream
        unwrap_tensor(out).copy_(unwrap_tensor(inputs))


def test_require_compiled_func_fails_closed() -> None:
    """Bare Python callbacks and uncompiled wrappers MUST raise ``ViolationError``."""
    with pytest.raises(ViolationError, match="CompiledStageFunc"):
        CompiledPipelineGuard.require_compiled_func(lambda x: x)

    with pytest.raises(ViolationError, match="CompiledStageFunc"):
        CompiledPipelineGuard.require_compiled_func(_DummyCompiledFunc(compiled=False))

    with pytest.raises(ViolationError, match="funcs\\['dyn'\\]"):
        CompiledPipelineGuard.validate_funcs({"dyn": lambda x: x})

    compiled = _DummyCompiledFunc(compiled=True)
    assert CompiledPipelineGuard.require_compiled_func(compiled) is compiled
    CompiledPipelineGuard.validate_funcs({"dyn": compiled})


def test_schedule_optimizer_plans_backward_mode_without_thresholds() -> None:
    """``ScheduleOptimizer.plan`` selects ``bce``/``hybrid`` for long horizons."""
    hw = HardwareSpec()
    for horizon in (64, 128, 256):
        plan = ScheduleOptimizer.plan(hw, batch_size=4, horizon=horizon, nx=8)
        assert plan.backward_mode in ("bce", "hybrid")
        assert plan.num_chunks > 1
        print(
            f"[Planner] T={horizon} -> backward_mode={plan.backward_mode!r}, "
            f"num_chunks={plan.num_chunks}"
        )

    ill_plan = ScheduleOptimizer.plan(hw, batch_size=4, horizon=128, nx=8, schur_cond=1e12)
    print(
        f"[Planner ill-cond 1e12] T=128 -> backward_mode={ill_plan.backward_mode!r}, "
        f"num_chunks={ill_plan.num_chunks}"
    )
    assert ill_plan.backward_mode in ("hybrid", "riccati")


@pytest.mark.cuda
def test_build_backward_pass_and_run_compiled_rtx4090() -> None:
    """``BackwardPassFactory.build(backend, plan)`` & ``LqOptimizer.run_compiled`` on RTX 4090."""
    assert torch.cuda.is_available()
    device = torch.device("cuda")
    hw = HardwareSpec()
    t_stream = torch.cuda.Stream(device=device)
    c_stream = CudaStream.from_raw(t_stream)

    with pytest.raises(ViolationError, match="CompiledStageFunc"):
        LqOptimizer.run_compiled(lambda x: x, c_stream, lambda _s: None, iters=1)

    nodes, edges = _make_chain(batch=4, horizon=64, nx=8, nu=4, device=device)
    bk_ref = _CaptureSafeBackend()
    ref_ns, _, _, _ = RiccatiBackwardPass(bk_ref).solve_blocks(nodes, edges)
    ref_dx = torch.cat([dx for dx, _ in ref_ns], dim=-1)

    plan = ScheduleOptimizer.plan(hw, batch_size=4, horizon=64, nx=8)
    bk = _CaptureSafeBackend()
    bp = BackwardPassFactory.build(bk, plan)
    if plan.backward_mode == "bce":
        assert isinstance(bp, BlockCyclicElimination)
    elif plan.backward_mode == "hybrid":
        assert isinstance(bp, HybridRiccatiBceBackwardPass)
    else:
        assert isinstance(bp, RiccatiBackwardPass)

    out_buf = torch.zeros_like(ref_dx)

    def _capture(_st: CudaStream) -> None:
        with torch.cuda.stream(t_stream):
            sol_ns, _, _, _ = bp.solve_blocks(nodes, edges)
            out_buf.copy_(torch.cat([dx for dx, _ in sol_ns], dim=-1))

    replays, syncs, _ = LqOptimizer.run_compiled(
        _DummyCompiledFunc(compiled=True),
        c_stream,
        _capture,
        iters=5,
        warmup_iters=2,
    )
    torch.cuda.synchronize(device)
    diff = float((out_buf - ref_dx).abs().max().item())
    assert replays == 5
    assert syncs == 0
    assert diff < 1e-9

    class _BadPlan:
        backward_mode = "unknown"
        num_chunks = 1

    with pytest.raises(ValueError, match="Unsupported backward_mode"):
        BackwardPassFactory.build(bk, _BadPlan())
