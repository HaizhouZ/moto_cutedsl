"""Strongly-typed optimization result access models (sealed canonical ``spec.py``)."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field

from kCuteDSL.contracts import ContractBase, invariant, require
from kCuteDSL.types import CuteTensorLike


@invariant(lambda self: self.iterations >= 0, "iterations must be non-negative")
@invariant(lambda self: self.gpu_kernel_launches >= 0, "gpu_kernel_launches must be non-negative")
@dataclass(frozen=True)
class ConvergenceMetrics(ContractBase):
    """Immutable primal-dual KKT convergence diagnostics."""

    iterations: int
    gpu_kernel_launches: int
    converged: bool
    max_eq_res: float
    max_ineq_viol: float
    min_slack: float
    min_dual_ineq: float
    max_compl: float
    max_stat_res: float


@invariant(lambda self: len(self.node_name) > 0, "node_name must be non-empty")
@dataclass(frozen=True)
class NodeLayoutEntry(ContractBase):
    """Contiguous slice layout for one ``ProblemNode`` inside flattened batched buffers."""

    node_name: str
    state_slice: slice
    input_slice: slice
    eq_slice: slice
    ineq_slice: slice


@invariant(lambda self: len(self.node_name) > 0, "node_name must be non-empty")
@dataclass(frozen=True)
class NodeResult(ContractBase):
    """Batched primal-dual-slack solution view for a single ``ProblemNode``."""

    node_name: str
    state: CuteTensorLike
    control: CuteTensorLike
    dual_eq: CuteTensorLike
    slack: CuteTensorLike
    dual_ineq: CuteTensorLike


@invariant(lambda self: self.batch_index >= 0, "batch_index must be non-negative")
@dataclass(frozen=True)
class BatchItemResult(ContractBase):
    """Solution view for a single problem instance inside a batched solve."""

    batch_index: int
    primal: CuteTensorLike
    duals_eq: CuteTensorLike
    slacks: CuteTensorLike
    duals_ineq: CuteTensorLike
    barrier_mu: float
    cost: float


@invariant(lambda self: len(self.formulation_name) > 0, "formulation_name must be non-empty")
@invariant(lambda self: self.batch_size > 0, "batch_size must be positive")
@dataclass(frozen=True)
class OptimizationResult(ContractBase):
    """Unified immutable result returned by ``moto_cutedsl`` optimizers."""

    formulation_name: str
    batch_size: int
    primal: CuteTensorLike
    duals_eq: CuteTensorLike
    slacks: CuteTensorLike
    duals_ineq: CuteTensorLike
    barrier_mu: CuteTensorLike
    cost: CuteTensorLike
    metrics: ConvergenceMetrics
    node_layouts: tuple[NodeLayoutEntry, ...] = ()

    def node_names(self) -> tuple[str, ...]:
        return tuple(entry.node_name for entry in self.node_layouts)

    def _layout_map(self) -> dict[str, NodeLayoutEntry]:
        return {entry.node_name: entry for entry in self.node_layouts}

    @require(
        lambda self, node_name: node_name in {e.node_name for e in self.node_layouts},
        "node_name must exist in OptimizationResult.node_layouts",
    )
    def node(self, node_name: str) -> NodeResult:
        layout = self._layout_map()[node_name]
        return NodeResult(
            node_name=node_name,
            state=self.primal[:, layout.state_slice],
            control=self.primal[:, layout.input_slice],
            dual_eq=self.duals_eq[:, layout.eq_slice],
            slack=self.slacks[:, layout.ineq_slice],
            dual_ineq=self.duals_ineq[:, layout.ineq_slice],
        )

    @require(
        lambda self, batch_index: 0 <= batch_index < self.batch_size,
        "batch_index must be in [0, batch_size)",
    )
    def batch_item(self, batch_index: int) -> BatchItemResult:
        return BatchItemResult(
            batch_index=batch_index,
            primal=self.primal[batch_index],
            duals_eq=self.duals_eq[batch_index],
            slacks=self.slacks[batch_index],
            duals_ineq=self.duals_ineq[batch_index],
            barrier_mu=float(self.barrier_mu[batch_index]),
            cost=float(self.cost[batch_index]),
        )

    def is_converged(self) -> bool:
        return self.metrics.converged


@invariant(lambda self: len(self.edge_key) > 0, "edge_key must be non-empty")
@invariant(lambda self: len(self.src) > 0, "src must be non-empty")
@invariant(lambda self: len(self.dst) > 0, "dst must be non-empty")
@dataclass(frozen=True)
class OCPGraphEdgeResult(ContractBase):
    """Cross-formulation coupling result attached to an ``OCPGraph`` edge."""

    edge_key: str
    src: str
    dst: str
    coupling: CuteTensorLike | None = None


@invariant(lambda self: len(self.graph_name) > 0, "graph_name must be non-empty")
@invariant(lambda self: len(self.node_results) > 0, "node_results must be non-empty")
@dataclass(frozen=True)
class OCPGraphResult(ContractBase):
    """Unified result container organized by ``OCPGraph`` node and edge."""

    graph_name: str
    node_results: Mapping[str, OptimizationResult]
    edge_results: Mapping[str, OCPGraphEdgeResult] = field(default_factory=dict)

    def node_names(self) -> tuple[str, ...]:
        return tuple(self.node_results.keys())

    @require(
        lambda self, name: name in self.node_results,
        "node name must exist in OCPGraphResult.node_results",
    )
    def node(self, name: str) -> OptimizationResult:
        return self.node_results[name]

    def edge_keys(self) -> tuple[str, ...]:
        return tuple(self.edge_results.keys())

    @require(
        lambda self, key: key in self.edge_results,
        "edge key must exist in OCPGraphResult.edge_results",
    )
    def edge(self, key: str) -> OCPGraphEdgeResult:
        return self.edge_results[key]

    def is_converged(self) -> bool:
        return all(res.is_converged() for res in self.node_results.values())


__all__ = [
    "BatchItemResult",
    "ConvergenceMetrics",
    "NodeLayoutEntry",
    "NodeResult",
    "OCPGraphEdgeResult",
    "OCPGraphResult",
    "OptimizationResult",
]
