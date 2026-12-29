"""Core v1 architecture contracts for ``cuteOpt`` (Design by Contract).

Defines:
- Batched directed-graph problem representation (cycles explicitly ALLOWED):
  ``VariableSpec``, ``ProblemNode``, ``ProblemEdge``, ``ProblemFormulation``.
- Tiered ``Functions`` contracts (``dynamics``, ``constraints``, ``cost``):
  ``ZeroOrderFunctions`` -> ``FirstOrderFunctions`` -> ``SecondOrderFunctions``.
- Execution and solver contracts (the ``4 + 1`` model, with NO selector):
  ``RolloutBackend`` (no RNG / distribution updates),
  ``LinearAlgebraBackend`` (domain-unaware batched linalg / reduction / QP-PCG),
  ``Optimizer`` (unified narrow contract for sampling, grad, and SQP families).

Parallelism model:
  Every operator executes over a batch of distinct inputs sharing a single
  ``ProblemFormulation`` structure (``batch_size > 0``).
"""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Callable
from dataclasses import dataclass
from math import prod

from kCuteDSL.contracts import ContractBase, ViolationError, host_contract, invariant, require
from kCuteDSL.types import CuteStreamLike, CuteTensorLike, DType


@invariant(
    lambda self: len(self.name) > 0,
    "VariableSpec.name must be non-empty",
)
@invariant(
    lambda self: len(self.shape) > 0 and all(dim > 0 for dim in self.shape),
    "VariableSpec.shape must be a non-empty tuple of positive dimensions",
)
@dataclass(frozen=True)
class VariableSpec(ContractBase):
    """Immutable per-problem typed variable specification (shape + dtype)."""

    name: str
    shape: tuple[int, ...]
    dtype: DType = DType.FLOAT32

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ViolationError("VariableSpec.name must not be whitespace-only")

    @property
    def numel(self) -> int:
        """Return total number of elements per single problem instance."""
        return prod(self.shape)

    @require(lambda batch_size: batch_size > 0, "batch_size must be positive")
    @host_contract
    def batched_shape(self, batch_size: int) -> tuple[int, ...]:
        """Return the batched shape ``(batch_size, *self.shape)``."""
        return (batch_size, *self.shape)


@invariant(
    lambda self: len(self.src) > 0,
    "ProblemEdge.src must be non-empty",
)
@invariant(
    lambda self: len(self.dst) > 0,
    "ProblemEdge.dst must be non-empty",
)
@dataclass(frozen=True)
class ProblemEdge(ContractBase):
    """Directed edge ``src -> dst`` inside a ``ProblemFormulation`` graph.

    Self-loops (``src == dst``) and directed cycles are explicitly permitted to
    represent closed-loop feedback and recurrent stage transitions.
    """

    src: str
    dst: str
    label: str = ""

    def __post_init__(self) -> None:
        if not self.src.strip():
            raise ViolationError("ProblemEdge.src must not be whitespace-only")
        if not self.dst.strip():
            raise ViolationError("ProblemEdge.dst must not be whitespace-only")


class ZeroOrderFunctions(ContractBase):
    """0th-order problem functions contract covering ``dynamics``, ``constraints``, and ``cost``.

    All methods operate in batched form over inputs sharing one ``ProblemFormulation``
    and require an explicit ``stream: CuteStreamLike``.
    """

    @abstractmethod
    def state_spec(self) -> VariableSpec:
        """Return the per-problem state ``VariableSpec``."""

    @abstractmethod
    def input_spec(self) -> VariableSpec:
        """Return the per-problem control/input ``VariableSpec``."""

    @abstractmethod
    def dynamics(
        self,
        state: CuteTensorLike,
        control: CuteTensorLike,
        params: CuteTensorLike,
        out_next_state: CuteTensorLike,
        *,
        stream: CuteStreamLike,
    ) -> None:
        """Evaluate batched state transition dynamics into ``out_next_state``."""

    @abstractmethod
    def constraints(
        self,
        state: CuteTensorLike,
        control: CuteTensorLike,
        params: CuteTensorLike,
        out_residual: CuteTensorLike,
        *,
        stream: CuteStreamLike,
    ) -> None:
        """Evaluate batched constraint residuals into ``out_residual``."""

    @abstractmethod
    def cost(
        self,
        state: CuteTensorLike,
        control: CuteTensorLike,
        params: CuteTensorLike,
        out_cost: CuteTensorLike,
        *,
        stream: CuteStreamLike,
    ) -> None:
        """Evaluate batched objective costs into ``out_cost``."""


class FirstOrderFunctions(ZeroOrderFunctions):
    """1st-order problem functions contract adding ``vjp`` and ``grad``."""

    @abstractmethod
    def vjp(
        self,
        state: CuteTensorLike,
        control: CuteTensorLike,
        params: CuteTensorLike,
        cotangent: CuteTensorLike,
        out_vjp_state: CuteTensorLike,
        out_vjp_control: CuteTensorLike,
        *,
        stream: CuteStreamLike,
    ) -> None:
        """Compute batched vector-Jacobian product for state and control."""

    @abstractmethod
    def grad(
        self,
        state: CuteTensorLike,
        control: CuteTensorLike,
        params: CuteTensorLike,
        out_grad_state: CuteTensorLike,
        out_grad_control: CuteTensorLike,
        *,
        stream: CuteStreamLike,
    ) -> None:
        """Compute batched cost gradient with respect to state and control."""


class SecondOrderFunctions(FirstOrderFunctions):
    """2nd-order / Gauss-Newton functions contract adding ``linearize``, ``jvp``, and HVP."""

    @abstractmethod
    def linearize(
        self,
        state: CuteTensorLike,
        control: CuteTensorLike,
        params: CuteTensorLike,
        out_jac_state: CuteTensorLike,
        out_jac_control: CuteTensorLike,
        *,
        stream: CuteStreamLike,
    ) -> None:
        """Compute batched first-order linearization (Jacobians) at ``(state, control)``."""

    @abstractmethod
    def jvp(
        self,
        state: CuteTensorLike,
        control: CuteTensorLike,
        params: CuteTensorLike,
        tangent_state: CuteTensorLike,
        tangent_control: CuteTensorLike,
        out_jvp: CuteTensorLike,
        *,
        stream: CuteStreamLike,
    ) -> None:
        """Compute batched Jacobian-vector product along ``(tangent_state, tangent_control)``."""

    @abstractmethod
    def gauss_newton_hvp(
        self,
        state: CuteTensorLike,
        control: CuteTensorLike,
        params: CuteTensorLike,
        vec_state: CuteTensorLike,
        vec_control: CuteTensorLike,
        out_hvp_state: CuteTensorLike,
        out_hvp_control: CuteTensorLike,
        *,
        stream: CuteStreamLike,
    ) -> None:
        """Compute batched Gauss-Newton Hessian-vector product."""


@invariant(
    lambda self: len(self.name) > 0,
    "ProblemNode.name must be non-empty",
)
@invariant(
    lambda self: isinstance(self.funcs, ZeroOrderFunctions),
    "ProblemNode.funcs must implement ZeroOrderFunctions",
)
@dataclass(frozen=True)
class ProblemNode(ContractBase):
    """Typed node in a ``ProblemFormulation`` directed graph."""

    name: str
    state: VariableSpec
    input: VariableSpec
    funcs: ZeroOrderFunctions

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ViolationError("ProblemNode.name must not be whitespace-only")


def _has_duplicate_node_names(nodes: tuple[ProblemNode, ...]) -> bool:
    return len({node.name for node in nodes}) != len(nodes)


def _edges_reference_valid_nodes(
    nodes: tuple[ProblemNode, ...],
    edges: tuple[ProblemEdge, ...],
) -> bool:
    valid = {node.name for node in nodes}
    return all(edge.src in valid and edge.dst in valid for edge in edges)


@invariant(
    lambda self: len(self.name) > 0,
    "ProblemFormulation.name must be non-empty",
)
@invariant(
    lambda self: self.batch_size > 0,
    "ProblemFormulation.batch_size must be positive",
)
@invariant(
    lambda self: len(self.nodes) > 0,
    "ProblemFormulation.nodes must be non-empty",
)
@invariant(
    lambda self: not _has_duplicate_node_names(self.nodes),
    "ProblemFormulation.nodes must have unique node names",
)
@invariant(
    lambda self: _edges_reference_valid_nodes(self.nodes, self.edges),
    "Every ProblemEdge src and dst must reference an existing ProblemNode",
)
@dataclass(frozen=True)
class ProblemFormulation(ContractBase):
    """Directed-graph formulation shared across a batch of parallel inputs.

    Cycles (self-loops, feedback arcs, recurrent transitions) are **explicitly allowed**.
    Structural invariants enforce:
    - non-empty graph name and ``batch_size > 0``
    - at least one ``ProblemNode``
    - unique node names
    - every ``ProblemEdge`` endpoint exists in ``nodes``
    """

    name: str
    nodes: tuple[ProblemNode, ...]
    edges: tuple[ProblemEdge, ...] = ()
    batch_size: int = 1

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ViolationError("ProblemFormulation.name must not be whitespace-only")

    def node_names(self) -> tuple[str, ...]:
        """Return node names in declaration order."""
        return tuple(node.name for node in self.nodes)

    def node_map(self) -> dict[str, ProblemNode]:
        """Return a mapping from node name to ``ProblemNode``."""
        return {node.name: node for node in self.nodes}

    @require(
        lambda self, name: name in self.node_map(),
        "node name must exist in ProblemFormulation",
    )
    @host_contract
    def get_node(self, name: str) -> ProblemNode:
        """Look up a ``ProblemNode`` by name."""
        return self.node_map()[name]

    @require(
        lambda self, node_name: node_name in self.node_map(),
        "node_name must exist in ProblemFormulation",
    )
    @host_contract
    def neighbors(self, node_name: str) -> tuple[str, ...]:
        """Return outgoing neighbor names for ``node_name`` in edge declaration order."""
        return tuple(edge.dst for edge in self.edges if edge.src == node_name)

    @require(
        lambda self, node_name: node_name in self.node_map(),
        "node_name must exist in ProblemFormulation",
    )
    @host_contract
    def predecessors(self, node_name: str) -> tuple[str, ...]:
        """Return incoming predecessor names for ``node_name`` in edge declaration order."""
        return tuple(edge.src for edge in self.edges if edge.dst == node_name)

    def has_cycle(self) -> bool:
        """Return ``True`` if the directed graph contains any cycle (including self-loops)."""
        adjacency: dict[str, list[str]] = {node.name: [] for node in self.nodes}
        for edge in self.edges:
            if edge.src == edge.dst:
                return True
            adjacency[edge.src].append(edge.dst)

        # 0 = unvisited, 1 = visiting (on active stack), 2 = visited
        state: dict[str, int] = dict.fromkeys(adjacency, 0)
        for start in adjacency:
            if state[start] != 0:
                continue
            stack: list[tuple[str, int]] = [(start, 0)]
            state[start] = 1
            while stack:
                current, idx = stack[-1]
                nbrs = adjacency[current]
                if idx < len(nbrs):
                    stack[-1] = (current, idx + 1)
                    nxt = nbrs[idx]
                    nxt_state = state[nxt]
                    if nxt_state == 1:
                        return True
                    if nxt_state == 0:
                        state[nxt] = 1
                        stack.append((nxt, 0))
                else:
                    state[current] = 2
                    stack.pop()
        return False


class RolloutBackend(ContractBase):
    """Batched forward rollout contract over parallel inputs sharing one ``ProblemFormulation``.

    Implementations MUST NOT perform RNG sampling or distribution updates.
    """

    @abstractmethod
    def rollout(
        self,
        formulation: ProblemFormulation,
        initial_states: CuteTensorLike,
        controls: CuteTensorLike,
        params: CuteTensorLike,
        out_states: CuteTensorLike,
        out_costs: CuteTensorLike,
        out_constraints: CuteTensorLike,
        *,
        stream: CuteStreamLike,
    ) -> None:
        """Execute batched forward rollout on ``stream`` without RNG or distribution updates."""


class LinearAlgebraBackend(ContractBase):
    """Domain-unaware batched linear algebra, reduction, and QP-PCG contract.

    Implementations MUST have zero imports from ``cuteOpt.functions`` or ``cuteOpt.optimizers``.
    """

    @abstractmethod
    def batched_dot(
        self,
        x: CuteTensorLike,
        y: CuteTensorLike,
        out: CuteTensorLike,
        *,
        stream: CuteStreamLike,
    ) -> None:
        """Compute batched dot product ``out[b] = <x[b], y[b]>``."""

    @abstractmethod
    def batched_axpy(
        self,
        alpha: float,
        x: CuteTensorLike,
        y: CuteTensorLike,
        *,
        stream: CuteStreamLike,
    ) -> None:
        """Compute batched in-place ``y[b] += alpha * x[b]``."""

    @abstractmethod
    def batched_reduce_sum(
        self,
        x: CuteTensorLike,
        out: CuteTensorLike,
        *,
        stream: CuteStreamLike,
    ) -> None:
        """Compute batched sum reduction into ``out``."""

    @abstractmethod
    def batched_qp_pcg(
        self,
        matvec: Callable[[CuteTensorLike, CuteTensorLike, CuteStreamLike], None],
        rhs: CuteTensorLike,
        precond_inv: Callable[[CuteTensorLike, CuteTensorLike, CuteStreamLike], None] | None,
        out_solution: CuteTensorLike,
        *,
        max_iters: int,
        tol: float,
        stream: CuteStreamLike,
    ) -> None:
        """Solve batched SPD/QP linear systems via preconditioned conjugate gradient."""


class Optimizer(ContractBase):
    """Unified narrow contract for Sampling, Grad, and SQP optimizer families."""

    @abstractmethod
    def step(
        self,
        formulation: ProblemFormulation,
        *,
        stream: CuteStreamLike,
    ) -> None:
        """Advance optimization by one batched iteration on ``stream``."""

    @abstractmethod
    def best_control(self) -> CuteTensorLike:
        """Return a read-only handle to the current best batched control sequence."""

    @abstractmethod
    def best_cost(self) -> CuteTensorLike:
        """Return a read-only handle to the current best batched objective cost."""

    @abstractmethod
    def num_steps(self) -> int:
        """Return the number of completed optimization steps."""


__all__ = [
    "FirstOrderFunctions",
    "LinearAlgebraBackend",
    "Optimizer",
    "ProblemEdge",
    "ProblemFormulation",
    "ProblemNode",
    "RolloutBackend",
    "SecondOrderFunctions",
    "VariableSpec",
    "ViolationError",
    "ZeroOrderFunctions",
]
