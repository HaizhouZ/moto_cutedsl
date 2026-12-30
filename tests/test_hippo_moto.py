"""Focused architecture tests for the Hippo/Moto SQP+IPM+projection operator."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from typing import Any

import pytest
from kCuteDSL.contracts import ViolationError
from kCuteDSL.core import (
    GMemRead,
    GMemReadWrite,
    WorkspaceLifetime,
    binding_change,
    require_lifetime,
)
from kCuteDSL.traits import ConceptError

from moto_cutedsl.optimizers.results import (
    ConvergenceMetrics,
    NodeLayoutEntry,
    OptimizationResult,
)
from moto_cutedsl.optimizers.sqp import (
    IpmBarrierComponent,
    SqpIpmKernel,
    SqpIpmSpec,
    SqpIpmWorkspace,
)


class _DummyBuffer:
    """Minimal ``CuteTensorLike`` buffer used strictly in host-side tests."""

    def __init__(self, shape: tuple[int, ...]) -> None:
        self._shape = shape
        self._data: dict[Any, Any] = {}

    @property
    def shape(self) -> tuple[int, ...]:
        return self._shape

    def __getitem__(self, idx: Any) -> Any:
        return self._data.get(idx, 0.0)

    def __setitem__(self, idx: Any, value: Any) -> None:
        self._data[idx] = value


def _make_workspace(spec: SqpIpmSpec) -> SqpIpmWorkspace:
    b = spec.batch_size
    return SqpIpmWorkspace(
        spec,
        primal=_DummyBuffer((b * 4,)),
        duals_eq=_DummyBuffer((b * 4,)),
        slacks=_DummyBuffer((b * 2,)),
        duals_ineq=_DummyBuffer((b * 2,)),
        barrier_mu=_DummyBuffer((b,)),
        step_primal=_DummyBuffer((b * 4,)),
        step_duals_eq=_DummyBuffer((b * 4,)),
        step_slacks=_DummyBuffer((b * 2,)),
        step_duals_ineq=_DummyBuffer((b * 2,)),
        alpha_p=_DummyBuffer((b,)),
        alpha_d=_DummyBuffer((b,)),
        comp_gap=_DummyBuffer((b,)),
        cost=_DummyBuffer((b,)),
    )


def test_hippo_sqp_spec_invariants() -> None:
    spec = SqpIpmSpec()
    spec.validate()
    assert spec.cache_key() == spec.cache_key()
    assert len(spec.cache_key()) == 64

    with pytest.raises(FrozenInstanceError):
        spec.mu_init = 0.5  # type: ignore[misc]

    with pytest.raises(ValueError, match="max_sqp_iters"):
        SqpIpmSpec(max_sqp_iters=0)

    with pytest.raises(ValueError, match="mu_min"):
        SqpIpmSpec(mu_init=1e-4, mu_min=1e-2)

    with pytest.raises(ValueError, match="mu_shrink"):
        SqpIpmSpec(mu_shrink=1.0)

    with pytest.raises(ValueError, match="fraction_to_boundary"):
        SqpIpmSpec(fraction_to_boundary=0.0)

    with pytest.raises(ValueError, match="eq_tol"):
        SqpIpmSpec(eq_tol=-1e-4)

    with pytest.raises(ValueError, match="ineq_tol"):
        SqpIpmSpec(ineq_tol=0.0)

    with pytest.raises(ValueError, match="stat_tol"):
        SqpIpmSpec(stat_tol=0.0)


def test_hippo_sqp_workspace_ownership_and_rollback() -> None:
    spec = SqpIpmSpec(batch_size=8)
    ws = _make_workspace(spec)
    require_lifetime(ws, WorkspaceLifetime.SOLVER)
    assert isinstance(ws.primal(), GMemReadWrite)
    assert isinstance(ws.duals_eq(), GMemReadWrite)
    assert isinstance(ws.slacks(), GMemReadWrite)
    assert isinstance(ws.duals_ineq(), GMemReadWrite)
    assert isinstance(ws.barrier_mu(), GMemReadWrite)
    assert isinstance(ws.step_primal(), GMemRead)
    assert isinstance(ws.step_duals_eq(), GMemRead)
    assert isinstance(ws.step_slacks(), GMemRead)
    assert isinstance(ws.step_duals_ineq(), GMemRead)
    assert isinstance(ws.alpha_p(), GMemRead)
    assert isinstance(ws.alpha_d(), GMemRead)
    assert isinstance(ws.comp_gap(), GMemRead)
    assert isinstance(ws.cost(), GMemRead)

    orig_primal = ws.primal_handle()
    new_primal = _DummyBuffer((32,))
    with binding_change(ws):
        ws.rebind("_primal", new_primal)
    assert ws.binding_version == 1
    assert ws.primal_handle() is new_primal

    def _invalid_unbind() -> None:
        with binding_change(ws):
            ws.rebind("_primal", orig_primal)
            ws.unbind("_slacks")

    with pytest.raises(ConceptError):
        _invalid_unbind()
    assert ws.binding_version == 1
    assert ws.primal_handle() is new_primal


def test_hippo_component_and_kernel_metadata() -> None:
    spec = SqpIpmKernel.default_spec()
    component = IpmBarrierComponent(spec)
    assert component.spec == spec

    with pytest.raises(ConceptError):
        component.extra = 123  # type: ignore[attr-defined]

    kernel = SqpIpmKernel(spec)
    aot_spec = kernel.aot_signature()
    assert aot_spec.name == "hippo_sqp_step"
    assert len(aot_spec.tensors) == 12

    cfg = kernel.launch_config(spec.batch_size)
    cfg.validate()
    assert cfg.threads_per_block == spec.block_size


def test_optimization_result_accessors() -> None:
    metrics = ConvergenceMetrics(
        iterations=5,
        gpu_kernel_launches=5,
        converged=True,
        max_eq_res=1e-7,
        max_ineq_viol=-1e-5,
        min_slack=1e-5,
        min_dual_ineq=1e-6,
        max_compl=1e-6,
        max_stat_res=1e-6,
    )
    res = OptimizationResult(
        formulation_name="test_graph",
        batch_size=2,
        primal=_DummyBuffer((2, 6)),
        duals_eq=_DummyBuffer((2, 4)),
        slacks=_DummyBuffer((2, 2)),
        duals_ineq=_DummyBuffer((2, 2)),
        barrier_mu=_DummyBuffer((2,)),
        cost=_DummyBuffer((2,)),
        metrics=metrics,
        node_layouts=(
            NodeLayoutEntry(
                node_name="s0",
                state_slice=slice(0, 4),
                input_slice=slice(4, 6),
                eq_slice=slice(0, 4),
                ineq_slice=slice(0, 2),
            ),
        ),
    )
    assert res.is_converged() is True
    assert res.node_names() == ("s0",)
    n0 = res.node("s0")
    assert n0.node_name == "s0"
    item = res.batch_item(1)
    assert item.batch_index == 1

    with pytest.raises(ViolationError):
        res.node("missing")

    with pytest.raises(ViolationError):
        res.batch_item(2)
