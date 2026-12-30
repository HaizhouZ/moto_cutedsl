"""Live RTX 4090 test for heterogeneous ``OCPGraph`` with cross-formulation coupling edges."""

from __future__ import annotations

import pytest
import torch
from kCuteDSL.contracts import ViolationError
from tests.test_hippo_moto_gpu import (
    build_batched_double_integrator_formulation,
    independent_reference_ipm,
)
from tests.test_implicit_dynamics_gpu import (
    build_implicit_damped_formulation,
    independent_reference_implicit_ipm,
)
from tests.torch_backend import TensorHandle, TorchCudaBlockLinalgBackend, unwrap_tensor

from cuteOpt.constraint_handling import ConstraintHandlingSpec
from cuteOpt.globalization import FilterLineSearchGlobalization
from cuteOpt.lqoc import SubBlockSolver
from cuteOpt.model import OCPGraph, OCPGraphEdge
from cuteOpt.optimizers.results import OCPGraphEdgeResult, OCPGraphResult
from cuteOpt.optimizers.sqp import SqpIpmSpec
from cuteOpt.solver import LqOptimizer


def test_ocp_graph_single_wrapper_and_validation() -> None:
    form_exp, _ = build_batched_double_integrator_formulation(
        batch_size=4, horizon=10, dt=0.1, u_max=2.0
    )
    single = OCPGraph.from_formulation(form_exp, node_name="main")
    assert single.node_names() == ("main",)
    assert single.get_node("main") is form_exp
    assert single.has_cycle() is False

    with pytest.raises(ViolationError):
        OCPGraph(
            name="bad_edge",
            nodes={"main": form_exp},
            edges=(OCPGraphEdge(src="main", dst="missing"),),
        )


@pytest.mark.cuda
def test_heterogeneous_ocp_graph_rtx4090() -> None:
    assert torch.cuda.is_available()
    form_exp, ref_exp = build_batched_double_integrator_formulation(
        batch_size=4, horizon=10, dt=0.1, u_max=2.0
    )
    form_imp, ref_imp = build_implicit_damped_formulation(
        batch_size=4, horizon=10, dt=0.1, stiffness=4.0, damping=2.0, u_max=1.6
    )

    fwd_edge = OCPGraphEdge(src="explicit_cart", dst="implicit_damper", label="fwd")
    fb_edge = OCPGraphEdge(src="implicit_damper", dst="explicit_cart", label="feedback")
    graph = OCPGraph(
        name="hybrid_coupled_ocp",
        nodes={
            "explicit_cart": form_exp,
            "implicit_damper": form_imp,
        },
        edges=(fwd_edge, fb_edge),
    )
    assert graph.node_names() == ("explicit_cart", "implicit_damper")
    assert graph.neighbors("explicit_cart") == ("implicit_damper",)
    assert graph.predecessors("explicit_cart") == ("implicit_damper",)
    assert graph.has_cycle() is True

    spec = SqpIpmSpec(
        batch_size=4,
        horizon=10,
        state_dim=4,
        input_dim=2,
        eq_dim=48,
        ineq_dim=40,
        max_sqp_iters=60,
        mu_init=1.0,
        mu_min=1e-8,
        mu_shrink=0.5,
        barrier_factor=0.2,
        eq_tol=1e-4,
        ineq_tol=1e-5,
        stat_tol=1e-3,
        fraction_to_boundary=0.995,
        block_size=128,
    )

    bk = TorchCudaBlockLinalgBackend()
    res_exp = LqOptimizer(spec, graph.get_node("explicit_cart"), backend=bk).solve()
    res_imp = LqOptimizer(
        spec,
        graph.get_node("implicit_damper"),
        lqoc_solver=SubBlockSolver(
            spec,
            graph.get_node("implicit_damper"),
            backend=bk,
            constraint_handling=ConstraintHandlingSpec.implicit_pdipm(),
            require_implicit=True,
        ),
        globalization=FilterLineSearchGlobalization(),
    ).solve()

    # Cross-formulation coupling residual on edge: x_T(explicit_cart) - x_0(implicit_damper)
    x_exp_end = unwrap_tensor(res_exp.node("stage_9").state)
    x_imp_start = unwrap_tensor(res_imp.node("stage_0").state)
    fwd_coupling = TensorHandle(x_exp_end - x_imp_start)
    fb_coupling = TensorHandle(x_imp_start - x_exp_end)

    graph_res = OCPGraphResult(
        graph_name=graph.name,
        node_results={
            "explicit_cart": res_exp,
            "implicit_damper": res_imp,
        },
        edge_results={
            fwd_edge.key: OCPGraphEdgeResult(
                edge_key=fwd_edge.key,
                src=fwd_edge.src,
                dst=fwd_edge.dst,
                coupling=fwd_coupling,
            ),
            fb_edge.key: OCPGraphEdgeResult(
                edge_key=fb_edge.key,
                src=fb_edge.src,
                dst=fb_edge.dst,
                coupling=fb_coupling,
            ),
        },
    )

    assert graph_res.is_converged() is True
    assert graph_res.node_names() == ("explicit_cart", "implicit_damper")
    assert graph_res.edge_keys() == (fwd_edge.key, fb_edge.key)
    assert graph_res.edge(fwd_edge.key).coupling is not None

    diff_exp = float(
        (unwrap_tensor(res_exp.primal).to(torch.float64) - independent_reference_ipm(ref_exp))
        .abs()
        .max()
        .item()
    )
    diff_imp = float(
        (
            unwrap_tensor(res_imp.primal).to(torch.float64)
            - independent_reference_implicit_ipm(ref_imp)
        )
        .abs()
        .max()
        .item()
    )
    print(
        f"\n[RTX 4090 OCPGraph] nodes={graph_res.node_names()} has_cycle={graph.has_cycle()} "
        f"exp_diff={diff_exp:.3e} imp_diff={diff_imp:.3e}"
    )
    assert diff_exp < 1e-3
    assert diff_imp < 1e-3
