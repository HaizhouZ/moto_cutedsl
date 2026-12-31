"""Core sealed architecture contracts for ``moto_cutedsl`` (Design by Contract).

Lives in canonical sealed file ``spec.py`` under ``enforced_modules = ["src/moto_cutedsl"]``.
Zero ``torch`` / ``cuda.bindings`` / ``cute.compile`` imports — pure typed contracts.
"""

from __future__ import annotations

from abc import abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from math import prod
from typing import Any, Protocol

from kCuteDSL.contracts import ContractBase, ViolationError, host_contract, invariant, require
from kCuteDSL.types import CuteStreamLike, CuteTensorLike, DType


class BlockStructure(ContractBase):
    """Algebraic sparsity structure tag enabling zero-overhead block fast paths."""

    GENERAL = "general"
    DIAGONAL = "diagonal"
    IDENTITY = "identity"
    ZERO = "zero"


@invariant(lambda self: len(self.name) > 0, "VariableSpec.name must be non-empty")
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
        return prod(self.shape)

    @require(lambda batch_size: batch_size > 0, "batch_size must be positive")
    @host_contract
    def batched_shape(self, batch_size: int) -> tuple[int, ...]:
        return (batch_size, *self.shape)


@invariant(lambda self: len(self.src) > 0, "ProblemEdge.src must be non-empty")
@invariant(lambda self: len(self.dst) > 0, "ProblemEdge.dst must be non-empty")
@dataclass(frozen=True)
class ProblemEdge(ContractBase):
    """Directed edge ``src -> dst`` inside a ``ProblemFormulation`` (cycles/self-loops allowed)."""

    src: str
    dst: str
    label: str = ""

    def __post_init__(self) -> None:
        if not self.src.strip():
            raise ViolationError("ProblemEdge.src must not be whitespace-only")
        if not self.dst.strip():
            raise ViolationError("ProblemEdge.dst must not be whitespace-only")


class ZeroOrderFunctions(ContractBase):
    """0th-order problem functions contract covering ``dynamics``, ``constraints``, and ``cost``."""

    @abstractmethod
    def state_spec(self) -> VariableSpec: ...

    @abstractmethod
    def input_spec(self) -> VariableSpec: ...

    @abstractmethod
    def dynamics(
        self,
        state: CuteTensorLike,
        control: CuteTensorLike,
        params: CuteTensorLike,
        out_next_state: CuteTensorLike,
        *,
        stream: CuteStreamLike,
    ) -> None: ...

    @abstractmethod
    def constraints(
        self,
        state: CuteTensorLike,
        control: CuteTensorLike,
        params: CuteTensorLike,
        out_residual: CuteTensorLike,
        *,
        stream: CuteStreamLike,
    ) -> None: ...

    @abstractmethod
    def cost(
        self,
        state: CuteTensorLike,
        control: CuteTensorLike,
        params: CuteTensorLike,
        out_cost: CuteTensorLike,
        *,
        stream: CuteStreamLike,
    ) -> None: ...


class DynamicsFunc(ContractBase):
    """Focused per-node dynamics function contract (evaluation + linearization)."""

    def solver_kind(self) -> str | None:
        return None

    @abstractmethod
    def eval_and_linearize(
        self,
        state: CuteTensorLike,
        control: CuteTensorLike,
        out_next_state: CuteTensorLike,
        out_jac_state: CuteTensorLike,
        out_jac_control: CuteTensorLike,
        *,
        stream: CuteStreamLike,
    ) -> None: ...


class CostFunc(ContractBase):
    """Focused per-node stage cost function contract (value, gradient, Hessian)."""

    @abstractmethod
    def eval_quad(
        self,
        state: CuteTensorLike,
        control: CuteTensorLike,
        out_cost: CuteTensorLike,
        out_grad_state: CuteTensorLike,
        out_grad_control: CuteTensorLike,
        out_hess_state: CuteTensorLike,
        out_hess_control: CuteTensorLike,
        *,
        stream: CuteStreamLike,
    ) -> None: ...


class ConstraintFunc(ContractBase):
    """Focused per-node inequality constraint function contract (``c(x, u) <= 0``)."""

    def solver_kind(self) -> str | None:
        return None

    @abstractmethod
    def residual_spec(self) -> VariableSpec: ...

    @abstractmethod
    def eval_and_linearize(
        self,
        state: CuteTensorLike,
        control: CuteTensorLike,
        out_residual: CuteTensorLike,
        out_jac_state: CuteTensorLike,
        out_jac_control: CuteTensorLike,
        *,
        stream: CuteStreamLike,
    ) -> None: ...


class BoundaryFunc(ContractBase):
    """Focused boundary anchor contract (initial ``x_0 = x_init`` or terminal ``x_T = x_goal``)."""

    @abstractmethod
    def target(self) -> CuteTensorLike: ...


class TerminalCostFunc(ContractBase):
    """Focused terminal cost function contract (value, gradient, Hessian)."""

    @abstractmethod
    def eval_quad(
        self,
        state: CuteTensorLike,
        out_cost: CuteTensorLike,
        out_grad: CuteTensorLike,
        out_hess: CuteTensorLike,
        *,
        stream: CuteStreamLike,
    ) -> None: ...


class ExplicitDynamics(ContractBase):
    """Explicit batched dynamics contract: ``x_{t+1} = f(x_t, u_t, p)``."""

    @abstractmethod
    def state_spec(self) -> VariableSpec: ...

    @abstractmethod
    def input_spec(self) -> VariableSpec: ...

    @abstractmethod
    def eval_explicit(
        self,
        state: CuteTensorLike,
        control: CuteTensorLike,
        params: CuteTensorLike,
        out_next_state: CuteTensorLike,
        *,
        stream: CuteStreamLike,
    ) -> None: ...


class ImplicitDynamics(ContractBase):
    """Implicit batched dynamics contract: ``r(x_t, u_t, x_{t+1}, p) = 0``."""

    @abstractmethod
    def state_spec(self) -> VariableSpec: ...

    @abstractmethod
    def input_spec(self) -> VariableSpec: ...

    @abstractmethod
    def residual_spec(self) -> VariableSpec: ...

    @abstractmethod
    def residual(
        self,
        state: CuteTensorLike,
        control: CuteTensorLike,
        next_state: CuteTensorLike,
        params: CuteTensorLike,
        out_residual: CuteTensorLike,
        *,
        stream: CuteStreamLike,
    ) -> None: ...


class ImplicitDynamicsFunc(ImplicitDynamics, ContractBase):
    """Focused cross-node implicit dynamics contract with ``(J_x, J_u, J_next)`` linearization."""

    def solver_kind(self) -> str | None:
        return None

    @abstractmethod
    def params(self) -> CuteTensorLike: ...

    @abstractmethod
    def eval_and_linearize(
        self,
        state: CuteTensorLike,
        control: CuteTensorLike,
        next_state: CuteTensorLike,
        params: CuteTensorLike,
        out_residual: CuteTensorLike,
        out_jac_state: CuteTensorLike,
        out_jac_control: CuteTensorLike,
        out_jac_next: CuteTensorLike,
        *,
        stream: CuteStreamLike,
    ) -> None: ...


class FirstOrderFunctions(ZeroOrderFunctions, ContractBase):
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
    ) -> None: ...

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
    ) -> None: ...


class SecondOrderFunctions(FirstOrderFunctions, ContractBase):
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
    ) -> None: ...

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
    ) -> None: ...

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
    ) -> None: ...


@invariant(lambda self: len(self.name) > 0, "ProblemNode.name must be non-empty")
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


@invariant(lambda self: len(self.name) > 0, "ProblemFormulation.name must be non-empty")
@invariant(lambda self: self.batch_size > 0, "ProblemFormulation.batch_size must be positive")
@invariant(lambda self: len(self.nodes) > 0, "ProblemFormulation.nodes must be non-empty")
@invariant(
    lambda self: len({n.name for n in self.nodes}) == len(self.nodes),
    "ProblemFormulation.nodes must have unique node names",
)
@invariant(
    lambda self: ProblemFormulation.edges_valid(self.nodes, self.edges),
    "Every ProblemEdge src and dst must reference an existing ProblemNode",
)
@dataclass(frozen=True)
class ProblemFormulation(ContractBase):
    """Directed-graph formulation holding graph structure and a single ``funcs`` container.

    Cycles (self-loops, feedback arcs, recurrent transitions) are explicitly allowed.
    """

    name: str
    nodes: tuple[ProblemNode, ...]
    edges: tuple[ProblemEdge, ...] = ()
    funcs: Mapping[str, ContractBase] = field(default_factory=dict)
    batch_size: int = 1

    @staticmethod
    def edges_valid(nodes: tuple[ProblemNode, ...], edges: tuple[ProblemEdge, ...]) -> bool:
        valid = {node.name for node in nodes}
        return all(edge.src in valid and edge.dst in valid for edge in edges)

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ViolationError("ProblemFormulation.name must not be whitespace-only")

    def node_names(self) -> tuple[str, ...]:
        return tuple(node.name for node in self.nodes)

    def node_map(self) -> dict[str, ProblemNode]:
        return {node.name: node for node in self.nodes}

    @require(
        lambda self, name: name in self.node_map(),
        "node name must exist in ProblemFormulation",
    )
    @host_contract
    def get_node(self, name: str) -> ProblemNode:
        return self.node_map()[name]

    @require(
        lambda self, node_name: node_name in self.node_map(),
        "node_name must exist in ProblemFormulation",
    )
    @host_contract
    def neighbors(self, node_name: str) -> tuple[str, ...]:
        return tuple(edge.dst for edge in self.edges if edge.src == node_name)

    @require(
        lambda self, node_name: node_name in self.node_map(),
        "node_name must exist in ProblemFormulation",
    )
    @host_contract
    def predecessors(self, node_name: str) -> tuple[str, ...]:
        return tuple(edge.src for edge in self.edges if edge.dst == node_name)

    def has_cycle(self) -> bool:
        adjacency: dict[str, list[str]] = {node.name: [] for node in self.nodes}
        for edge in self.edges:
            if edge.src == edge.dst:
                return True
            adjacency[edge.src].append(edge.dst)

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


@invariant(lambda self: len(self.src) > 0, "OCPGraphEdge.src must be non-empty")
@invariant(lambda self: len(self.dst) > 0, "OCPGraphEdge.dst must be non-empty")
@dataclass(frozen=True)
class OCPGraphEdge(ContractBase):
    """Cross-formulation coupling edge inside an ``OCPGraph`` (cycles/self-loops allowed)."""

    src: str
    dst: str
    coupling_spec: VariableSpec | None = None
    label: str = ""

    def __post_init__(self) -> None:
        if not self.src.strip():
            raise ViolationError("OCPGraphEdge.src must not be whitespace-only")
        if not self.dst.strip():
            raise ViolationError("OCPGraphEdge.dst must not be whitespace-only")

    @property
    def key(self) -> str:
        return f"{self.src}->{self.dst}:{self.label}" if self.label else f"{self.src}->{self.dst}"


@invariant(lambda self: len(self.name) > 0, "OCPGraph.name must be non-empty")
@invariant(lambda self: len(self.nodes) > 0, "OCPGraph.nodes must be non-empty")
@invariant(
    lambda self: OCPGraph.edges_valid(self.nodes, self.edges),
    "Every OCPGraphEdge endpoint must exist in OCPGraph.nodes",
)
@dataclass(frozen=True)
class OCPGraph(ContractBase):
    """Graph of heterogeneous ``ProblemFormulation`` sub-problems with coupling edges."""

    name: str
    nodes: Mapping[str, ProblemFormulation]
    edges: tuple[OCPGraphEdge, ...] = ()

    @staticmethod
    def edges_valid(
        nodes: Mapping[str, ProblemFormulation],
        edges: tuple[OCPGraphEdge, ...],
    ) -> bool:
        return all(edge.src in nodes and edge.dst in nodes for edge in edges)

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ViolationError("OCPGraph.name must not be whitespace-only")

    @classmethod
    def from_formulation(
        cls,
        formulation: ProblemFormulation,
        *,
        node_name: str | None = None,
    ) -> OCPGraph:
        key = node_name if node_name is not None else formulation.name
        return cls(name=formulation.name, nodes={key: formulation}, edges=())

    def node_names(self) -> tuple[str, ...]:
        return tuple(self.nodes.keys())

    @require(lambda self, name: name in self.nodes, "node name must exist in OCPGraph")
    def get_node(self, name: str) -> ProblemFormulation:
        return self.nodes[name]

    @require(lambda self, name: name in self.nodes, "node name must exist in OCPGraph")
    def neighbors(self, name: str) -> tuple[str, ...]:
        return tuple(edge.dst for edge in self.edges if edge.src == name)

    @require(lambda self, name: name in self.nodes, "node name must exist in OCPGraph")
    def predecessors(self, name: str) -> tuple[str, ...]:
        return tuple(edge.src for edge in self.edges if edge.dst == name)

    def has_cycle(self) -> bool:
        adjacency: dict[str, list[str]] = {k: [] for k in self.nodes}
        for edge in self.edges:
            if edge.src == edge.dst:
                return True
            adjacency[edge.src].append(edge.dst)

        state: dict[str, int] = dict.fromkeys(adjacency, 0)
        for start in adjacency:
            if state[start] != 0:
                continue
            stack: list[tuple[str, int]] = [(start, 0)]
            state[start] = 1
            while stack:
                cur, idx = stack[-1]
                nbrs = adjacency[cur]
                if idx < len(nbrs):
                    stack[-1] = (cur, idx + 1)
                    nxt = nbrs[idx]
                    nxt_state = state[nxt]
                    if nxt_state == 1:
                        return True
                    if nxt_state == 0:
                        state[nxt] = 1
                        stack.append((nxt, 0))
                else:
                    state[cur] = 2
                    stack.pop()
        return False


class RolloutBackend(ContractBase):
    """Batched forward rollout contract (no RNG / distribution updates)."""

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
    ) -> None: ...


class SparseLinearAlgebraBackend(ContractBase):
    """Domain-unaware batched linear algebra, reduction, and QP-PCG contract."""

    @abstractmethod
    def batched_dot(
        self,
        x: CuteTensorLike,
        y: CuteTensorLike,
        out: CuteTensorLike,
        *,
        stream: CuteStreamLike,
    ) -> None: ...

    @abstractmethod
    def batched_axpy(
        self,
        alpha: float,
        x: CuteTensorLike,
        y: CuteTensorLike,
        *,
        stream: CuteStreamLike,
    ) -> None: ...

    @abstractmethod
    def batched_reduce_sum(
        self,
        x: CuteTensorLike,
        out: CuteTensorLike,
        *,
        stream: CuteStreamLike,
    ) -> None: ...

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
    ) -> None: ...


@dataclass(frozen=True)
class BlockTask(ContractBase):
    """One block linear-algebra task with explicit DAG dependencies."""

    task_id: str
    op: str = "solve"
    depends_on: tuple[str, ...] = ()
    group_key: str = "default"


@dataclass(frozen=True)
class ScheduledLevel(ContractBase):
    """One topological level produced by ``SparseBlockScheduler.schedule_dag``."""

    level_index: int
    task_ids: tuple[str, ...]
    is_parallel: bool
    solve_calls: int


@dataclass(frozen=True)
class ExecutionPlan(ContractBase):
    """Auto-scheduled parallel/sequential execution plan for a block task DAG."""

    name: str
    levels: tuple[ScheduledLevel, ...]

    @property
    def num_levels(self) -> int:
        return len(self.levels)

    @property
    def parallel_levels(self) -> int:
        return sum(1 for lv in self.levels if lv.is_parallel)

    @property
    def total_tasks(self) -> int:
        return sum(len(lv.task_ids) for lv in self.levels)

    @property
    def total_solve_calls(self) -> int:
        return sum(lv.solve_calls for lv in self.levels)


@dataclass(frozen=True)
class IterativeRefinementStats(ContractBase):
    """Diagnostics returned by adaptive ``IterativeRefinement.refine``."""

    iterations: int
    initial_residual: float
    final_residual: float
    residual_history: tuple[float, ...]


class IterativeRefinement(ContractBase):
    """Generic block-level iterative refinement eliminating linear-solve error.

    Supports both:
    - **Adaptive mode** (``refine``): stops early once ``||b - A x||_inf <= tol``.
    - **CUDA-Graph fixed-step branchless mode** (``refine_fixed``): zero ``.item()``,
      zero ``.cpu()``, zero Python branches inside the loop.

    Works identically for same-precision (FP64) and mixed-precision (FP32 solve +
    FP64 residual accumulation) block solves.
    """

    @staticmethod
    def _unwrap(x: Any) -> Any:
        fn = getattr(x, "unwrap", None)
        return fn() if callable(fn) else x

    @staticmethod
    def _residual(a: Any, x: Any, b: Any) -> Any:
        ax = a.matmul(x.unsqueeze(-1)).squeeze(-1) if b.ndim == 2 else a.matmul(x)
        return b - ax

    @staticmethod
    def refine(
        a: Any,
        b: Any,
        solve_fn: Callable[[Any, Any], Any],
        *,
        max_iters: int = 10,
        tol: float = 1e-12,
        solve_cast: Callable[[Any], Any] | None = None,
    ) -> tuple[Any, IterativeRefinementStats]:
        """Adaptive iterative refinement returning ``(x_refined, stats)``."""
        a_t = IterativeRefinement._unwrap(a)
        b_t = IterativeRefinement._unwrap(b)
        cast = solve_cast if solve_cast is not None else (lambda t: t)

        x = IterativeRefinement._unwrap(solve_fn(cast(a_t), cast(b_t))).to(b_t.dtype)
        r = IterativeRefinement._residual(a_t, x, b_t)
        init_res = float(r.abs().max().item())
        cur_res = init_res
        history: list[float] = [cur_res]
        iters = 0

        for k in range(1, max_iters + 1):
            if cur_res <= tol:
                break
            dx = IterativeRefinement._unwrap(solve_fn(cast(a_t), cast(r))).to(b_t.dtype)
            x = x + dx
            r = IterativeRefinement._residual(a_t, x, b_t)
            cur_res = float(r.abs().max().item())
            history.append(cur_res)
            iters = k

        return x, IterativeRefinementStats(
            iterations=iters,
            initial_residual=init_res,
            final_residual=cur_res,
            residual_history=tuple(history),
        )

    @staticmethod
    def refine_fixed(
        a: Any,
        b: Any,
        solve_fn: Callable[[Any, Any], Any],
        *,
        num_iters: int = 4,
        solve_cast: Callable[[Any], Any] | None = None,
    ) -> Any:
        """CUDA-Graph-safe fixed-iteration branchless refinement (ZERO ``.item()``)."""
        a_t = IterativeRefinement._unwrap(a)
        b_t = IterativeRefinement._unwrap(b)
        cast = solve_cast if solve_cast is not None else (lambda t: t)

        x = IterativeRefinement._unwrap(solve_fn(cast(a_t), cast(b_t))).to(b_t.dtype)
        for _ in range(num_iters):
            r = IterativeRefinement._residual(a_t, x, b_t)
            dx = IterativeRefinement._unwrap(solve_fn(cast(a_t), cast(r))).to(b_t.dtype)
            x = x + dx
        return x


class SparseBlockScheduler(ContractBase):
    """Dependency-aware DAG auto-scheduler merging independent blocks into batched GPU calls."""

    @staticmethod
    def schedule_dag(name: str, tasks: list[BlockTask] | tuple[BlockTask, ...]) -> ExecutionPlan:
        """Partition tasks into topological levels: independent tasks batch into 1 call."""
        task_map: dict[str, BlockTask] = {}
        for t in tasks:
            if t.task_id in task_map:
                raise ValueError(f"Duplicate BlockTask id {t.task_id!r}")
            task_map[t.task_id] = t
        for t in tasks:
            for dep in t.depends_on:
                if dep not in task_map:
                    raise ValueError(f"BlockTask {t.task_id!r} depends on unknown task {dep!r}")

        in_deg: dict[str, int] = {t.task_id: len(t.depends_on) for t in tasks}
        dependents: dict[str, list[str]] = {t.task_id: [] for t in tasks}
        for t in tasks:
            for dep in t.depends_on:
                dependents[dep].append(t.task_id)

        ready: list[str] = [t.task_id for t in tasks if in_deg[t.task_id] == 0]
        levels: list[ScheduledLevel] = []
        visited = 0
        while ready:
            level_ids = tuple(ready)
            visited += len(level_ids)
            groups = {task_map[tid].group_key for tid in level_ids}
            levels.append(
                ScheduledLevel(
                    level_index=len(levels),
                    task_ids=level_ids,
                    is_parallel=len(level_ids) > 1,
                    solve_calls=len(groups),
                )
            )
            nxt: list[str] = []
            for tid in ready:
                for ch in dependents[tid]:
                    in_deg[ch] -= 1
                    if in_deg[ch] == 0:
                        nxt.append(ch)
            ready = nxt

        if visited != len(tasks):
            raise ValueError(f"BlockTask DAG {name!r} contains a cycle")
        return ExecutionPlan(name=name, levels=tuple(levels))

    @staticmethod
    def batched_solve_level(
        backend: BlockLinalgBackend,
        mats: list[Any],
        rhss: list[Any],
        wrap: Any,
    ) -> list[Any]:
        """Merge all same-shape blocks in one parallel level into a SINGLE ``backend.solve``."""
        if len(mats) != len(rhss):
            raise ValueError("mats and rhss must have equal length")
        if not mats:
            return []
        if len(mats) == 1:
            sol = backend.solve(wrap(mats[0]), wrap(rhss[0]))
            fn = getattr(sol, "unwrap", None)
            return [fn() if callable(fn) else sol]

        # Group by (B, m, m, k) so identical blocks execute in 1 batched GPU solve
        groups: dict[tuple[int, ...], list[int]] = {}
        for idx, (mat, rhs) in enumerate(zip(mats, rhss, strict=True)):
            key = (*tuple(int(d) for d in mat.shape), int(rhs.shape[-1]))
            groups.setdefault(key, []).append(idx)

        results: list[Any] = [None] * len(mats)
        for idxs in groups.values():
            if len(idxs) == 1:
                i = idxs[0]
                sol = backend.solve(wrap(mats[i]), wrap(rhss[i]))
                fn = getattr(sol, "unwrap", None)
                results[i] = fn() if callable(fn) else sol
                continue
            b_size = int(mats[idxs[0]].shape[0])
            mat_cat = backend.cat(tuple(wrap(mats[i]) for i in idxs), dim=0)
            rhs_cat = backend.cat(tuple(wrap(rhss[i]) for i in idxs), dim=0)
            sol_cat = backend.solve(mat_cat, rhs_cat)
            fn = getattr(sol_cat, "unwrap", None)
            sol_t: Any = fn() if callable(fn) else sol_cat
            for pos, i in enumerate(idxs):
                results[i] = sol_t[pos * b_size : (pos + 1) * b_size]
        return results


@dataclass(frozen=True)
class NodeBlock(ContractBase):
    """Per-node (stage) block data for batched node/edge-organized LQOC solves."""

    node_name: str
    x: Any
    u: Any
    s: Any
    z: Any
    Q: Any
    R: Any
    M: Any
    q: Any
    r: Any
    c_ineq: Any
    C_x: Any
    C_u: Any
    cost: Any
    has_init_anchor: bool = False
    r_init: Any = None
    has_term_anchor: bool = False
    r_term: Any = None


@dataclass(frozen=True)
class EdgeBlock(ContractBase):
    """Per-edge block data connecting ``src -> dst`` (explicit, implicit, or coupling edge)."""

    src: str
    dst: str
    lam: Any
    res: Any
    J_src: Any
    J_u: Any
    J_dst: Any


class BlockLinalgBackend(Protocol):
    """Injected device-backed **block-level** linear algebra runtime (no global dense KKT).

    Operates exclusively on per-node / per-edge blocks such as ``(B, nx, nx)``,
    ``(B, nu, nu)``, and ``(B, nr, nr)`` while keeping ``src/moto_cutedsl`` pure and sealed.
    """

    def device_of(self, handle: CuteTensorLike) -> object: ...

    def zeros(self, shape: tuple[int, ...], *, dtype: str, device: object) -> CuteTensorLike: ...

    def ones(self, shape: tuple[int, ...], *, dtype: str, device: object) -> CuteTensorLike: ...

    def full(
        self, shape: tuple[int, ...], value: float, *, dtype: str, device: object
    ) -> CuteTensorLike: ...

    def eye(self, n: int, *, dtype: str, device: object) -> CuteTensorLike: ...

    def bmm(self, a: CuteTensorLike, b: CuteTensorLike) -> CuteTensorLike: ...

    def solve(self, a: CuteTensorLike, b: CuteTensorLike) -> CuteTensorLike: ...

    def cat(self, tensors: tuple[CuteTensorLike, ...], dim: int) -> CuteTensorLike: ...

    def arange(self, start: int, end: int, *, device: object) -> CuteTensorLike: ...

    def current_stream(self, stream: CuteStreamLike | None) -> CuteStreamLike: ...

    def launch_hippo_update(
        self,
        kernel: object,
        compiled_cache: object,
        y: CuteTensorLike,
        lam: CuteTensorLike,
        s: CuteTensorLike,
        z: CuteTensorLike,
        mu: CuteTensorLike,
        dy: CuteTensorLike,
        dlam: CuteTensorLike,
        ds: CuteTensorLike,
        dz: CuteTensorLike,
        alpha_p: CuteTensorLike,
        alpha_d: CuteTensorLike,
        comp_gap: CuteTensorLike,
        batch_size: int,
        ny: int,
        ne: int,
        ni: int,
        stream: CuteStreamLike,
    ) -> object: ...


@dataclass(frozen=True)
class LqocStep(ContractBase):
    """Typed search direction and metadata returned by ``LQOCSubBlockSolver.compute_step``."""

    dy: CuteTensorLike
    dlam: CuteTensorLike
    ds: CuteTensorLike
    dz: CuteTensorLike
    alpha_p_max: CuteTensorLike
    alpha_d_max: CuteTensorLike
    comp_gap: CuteTensorLike
    directional_deriv: float


@dataclass(frozen=True)
class LqocEval(ContractBase):
    """Scalar aggregate evaluation metrics returned by ``LQOCSubBlockSolver.evaluate_*``."""

    cost: float
    barrier_obj: float
    eq_l1: float
    ineq_l1: float
    max_eq_res: float
    max_ineq_viol: float
    min_slack: float
    min_dual_ineq: float
    max_compl: float
    max_stat_res: float

    @property
    def violation(self) -> float:
        return self.eq_l1 + self.ineq_l1


class BackwardPassBlockElimination(ContractBase):
    """Abstract backward block-elimination + forward-substitution solver over node/edge blocks."""

    def handles_nonzero_residuals(self) -> bool:
        """Return True if this solver natively handles non-zero edge residuals in parallel."""
        return False

    @abstractmethod
    def solve_blocks(
        self,
        nodes: list[NodeBlock],
        edges: list[EdgeBlock],
        *,
        primal_reg: float = 0.0,
        dual_reg: float = 0.0,
        stream: CuteStreamLike | None = None,
    ) -> tuple[list[tuple[Any, Any]], list[Any], Any, Any]:
        """Solve node/edge block KKT.

        Returns ``(node_steps, edge_dlams, dlam_init, dlam_term)`` where
        ``node_steps`` has length ``len(nodes)`` with ``(dx_i, du_i)``
        (``du_T`` is ``None`` for the terminal node).
        """

    def factor_and_solve_blocks(
        self,
        nodes: list[NodeBlock],
        edges: list[EdgeBlock],
        *,
        primal_reg: float = 0.0,
        dual_reg: float = 0.0,
        stream: CuteStreamLike | None = None,
    ) -> tuple[tuple[list[tuple[Any, Any]], list[Any], Any, Any], Any]:
        """Factor once and solve; returns ``(solution_tuple, saved_factors)``.

        Call :meth:`solve_blocks_with_factors` on subsequent RHS-only solves
        (e.g., Mehrotra corrector or iterative refinement) with zero refactorization.
        """
        sol = self.solve_blocks(
            nodes, edges, primal_reg=primal_reg, dual_reg=dual_reg, stream=stream
        )
        return sol, (nodes, edges, primal_reg, dual_reg)

    def solve_blocks_with_factors(
        self,
        saved_factors: Any,
        nodes: list[NodeBlock],
        edges: list[EdgeBlock],
        *,
        stream: CuteStreamLike | None = None,
    ) -> tuple[list[tuple[Any, Any]], list[Any], Any, Any]:
        """Solve a new RHS using factors saved by :meth:`factor_and_solve_blocks`."""
        _, _, primal_reg, dual_reg = saved_factors
        return self.solve_blocks(
            nodes, edges, primal_reg=primal_reg, dual_reg=dual_reg, stream=stream
        )


class LQOCSubBlockSolver(ContractBase):
    """Sub-block Linear-Quadratic Optimal Control solver layer."""

    @abstractmethod
    def formulation(self) -> ProblemFormulation: ...

    @abstractmethod
    def initial_state_tuple(
        self,
    ) -> tuple[CuteTensorLike, CuteTensorLike, CuteTensorLike, CuteTensorLike, CuteTensorLike]: ...

    @abstractmethod
    def compute_step(self, *, stream: CuteStreamLike) -> LqocStep: ...

    @abstractmethod
    def evaluate_trial(
        self,
        step: LqocStep,
        alpha_p: float,
        alpha_d: float,
        *,
        stream: CuteStreamLike,
    ) -> LqocEval: ...

    @abstractmethod
    def evaluate_current(self, *, stream: CuteStreamLike) -> LqocEval: ...

    @abstractmethod
    def apply_step(
        self,
        step: LqocStep,
        alpha_p: float,
        alpha_d: float,
        *,
        stream: CuteStreamLike,
    ) -> None: ...

    @abstractmethod
    def is_converged(self, metrics: LqocEval) -> bool: ...

    @abstractmethod
    def gpu_kernel_launches(self) -> int: ...

    @abstractmethod
    def inspected_nodes(self) -> tuple[str, ...]: ...

    @abstractmethod
    def build_result(self, *, iterations: int, converged: bool, metrics: LqocEval) -> object: ...


LQOCSolver = LQOCSubBlockSolver


class Globalization(ContractBase):
    """Outer-loop globalization layer driving any ``LQOCSubBlockSolver`` to convergence."""

    @abstractmethod
    def run(
        self,
        solver: LQOCSubBlockSolver,
        *,
        max_iters: int,
        stream: CuteStreamLike,
    ) -> object: ...


class Optimizer(ContractBase):
    """Unified narrow contract for Sampling, Grad, and SQP optimizer families."""

    @abstractmethod
    def step(
        self,
        formulation: ProblemFormulation,
        *,
        stream: CuteStreamLike,
    ) -> None: ...

    @abstractmethod
    def best_control(self) -> CuteTensorLike: ...

    @abstractmethod
    def best_cost(self) -> CuteTensorLike: ...

    @abstractmethod
    def num_steps(self) -> int: ...


class CompiledStageFunc(ContractBase):
    """Contract for pre-compiled / ``@cute.jit`` / ``AotArtifact`` batched stage functions.

    Hot-path and CUDA-Graph-captured entrypoints MUST reject bare per-node Python callbacks
    via :meth:`CompiledPipelineGuard.require_compiled_func` (fail closed with ``ViolationError``).
    """

    @abstractmethod
    def is_compiled(self) -> bool: ...

    @abstractmethod
    def batched_eval(
        self,
        inputs: CuteTensorLike,
        out: CuteTensorLike,
        *,
        stream: CuteStreamLike,
    ) -> None: ...


class CompiledPipelineGuard(ContractBase):
    """Validates that hot-path funcs and ``ProblemFormulation.funcs`` are compiled."""

    @staticmethod
    def require_compiled_func(func: object, *, name: str = "stage_func") -> CompiledStageFunc:
        """Fail closed unless ``func`` is a compiled batched :class:`CompiledStageFunc`."""
        if not isinstance(func, CompiledStageFunc) or not func.is_compiled():
            raise ViolationError(
                f"{name} must be a pre-compiled/@cute.jit CompiledStageFunc "
                f"with is_compiled() == True; bare Python per-node callbacks are forbidden "
                f"in the hot path (got {type(func).__name__})."
            )
        return func

    @staticmethod
    def validate_funcs(funcs: Mapping[str, object]) -> None:
        for key, fn in funcs.items():
            CompiledPipelineGuard.require_compiled_func(fn, name=f"funcs[{key!r}]")


class SymmetricLdltSolver(ContractBase):
    """Capture-safe batched symmetric indefinite ``LDL^T`` solver (zero LU fallback).

    When a compiled CuTe DSL ``SymmetricLdltKernel`` launcher is registered via
    :meth:`set_fused_solver`, :meth:`solve` emits **1 single GPU kernel launch**
    (1 CUDA Graph node per solve) with zero Python column-loop ops.
    """

    _fused_solver: Callable[[Any, Any], Any] | None = None
    _blocked_solver: Callable[[Any, Any], Any] | None = None

    @classmethod
    def set_fused_solver(cls, fn: Callable[[Any, Any], Any] | None) -> None:
        """Register or clear the compiled CuTe DSL fused ``LDL^T`` launcher."""
        cls._fused_solver = fn

    @classmethod
    def set_blocked_solver(cls, fn: Callable[[Any, Any], Any] | None) -> None:
        """Register or clear the compiled CuTe DSL blocked-panel ``LDL^T`` launcher (``n > 64``)."""
        cls._blocked_solver = fn

    @classmethod
    def using_fused_solver(cls) -> bool:
        return cls._fused_solver is not None

    @staticmethod
    def factor(a: Any) -> tuple[Any, Any]:
        """Factor symmetric ``A = L diag(d) L^T`` returning ``(ld_work, d_vec)``.

        Stores unit lower-triangular ``L`` in the strict lower triangle of ``ld_work``
        (eliminating redundant copy loops) and diagonal pivots in ``d_vec`` of shape ``(B, n)``.
        """
        n = int(a.shape[-1])
        work = (0.5 * (a + a.transpose(-1, -2))).clone()
        d_cols: list[Any] = []
        for k in range(n):
            dk = work[:, k, k].clone()
            d_cols.append(dk.unsqueeze(-1))
            if k + 1 < n:
                col = work[:, k + 1 :, k].clone()
                lk = col / dk.unsqueeze(-1)
                work[:, k + 1 :, k] = lk
                work[:, k + 1 :, k + 1 :] = work[:, k + 1 :, k + 1 :] - (
                    lk.unsqueeze(-1) * col.unsqueeze(-2)
                )
        d_vec = work.new_zeros((int(a.shape[0]), n))
        for k in range(n):
            d_vec[:, k] = d_cols[k].squeeze(-1)
        return work, d_vec

    @staticmethod
    def solve_with_factors(ld_work: Any, d_vec: Any, b: Any) -> Any:
        """Solve ``L diag(d) L^T x = b`` using packed ``(ld_work, d_vec)`` factors."""
        n = int(ld_work.shape[-1])
        b_vec = len(b.shape) == 2
        y = (b.unsqueeze(-1) if b_vec else b).clone()
        # Forward substitution: L y = b (unit lower triangular, SAXPY order — fewer reductions)
        for k in range(n - 1):
            y[:, k + 1 :, :] = y[:, k + 1 :, :] - (
                ld_work[:, k + 1 :, k].unsqueeze(-1) * y[:, k : k + 1, :]
            )
        # Diagonal scaling: D z = y
        z = y / d_vec.unsqueeze(-1)
        # Back substitution: L^T x = z (unit upper triangular)
        for k in range(n - 2, -1, -1):
            z[:, k, :] = z[:, k, :] - (ld_work[:, k + 1 :, k].unsqueeze(-1) * z[:, k + 1 :, :]).sum(
                dim=1
            )
        return z.squeeze(-1) if b_vec else z

    @staticmethod
    def solve(a: Any, b: Any) -> Any:
        """Factor symmetric ``A`` via ``LDL^T`` and solve ``A x = b`` (no silent fallback)."""
        n = int(a.shape[-1])
        fn = SymmetricLdltSolver._fused_solver
        bfn = SymmetricLdltSolver._blocked_solver
        if n > 64:
            if bfn is not None:
                return bfn(a, b)
            if fn is not None:
                raise ValueError(
                    f"SymmetricLdltSolver: n={n} exceeds single_cta limit (64) and no "
                    "blocked_panel solver is registered via set_blocked_solver()."
                )
        elif fn is not None:
            return fn(a, b)
        l_mat, d_vec = SymmetricLdltSolver.factor(a)
        return SymmetricLdltSolver.solve_with_factors(l_mat, d_vec, b)


class ParallelAffineScan(ContractBase):
    """Shared ``O(log T)`` parallel associative affine prefix scan (single source of truth).

    Solves ``x_{t+1} = A_t x_t + b_t`` for ``t = 0..T-1`` over contiguous ``(B, T, nx, nx)``
    and ``(B, T, nx)`` tensors via ``(A_2, b_2) o (A_1, b_1) = (A_2 A_1, A_2 b_1 + b_2)``.
    Each doubling step executes **1 single batched matrix multiply** across ``T - stride`` stages.
    """

    @staticmethod
    def scan_tensors(a_seq: Any, b_seq: Any, x0: Any, *, mode: str = "parallel_scan") -> Any:
        """Return full trajectory ``x`` of shape ``(B, T + 1, nx)``.

        Supports ``mode="parallel_scan"`` (``O(log T)`` associative doubling) and
        ``mode="sequential"`` (``O(T)`` direct recurrence, chosen by ``ScheduleOptimizer``
        when ``T`` or ``(B, nx)`` is small). Fails closed on unknown ``mode``.
        """
        batch, horizon, nx = int(a_seq.shape[0]), int(a_seq.shape[1]), int(a_seq.shape[2])
        out = x0.new_zeros((batch, horizon + 1, nx))
        out[:, 0] = x0
        if horizon == 0:
            return out
        if mode == "sequential":
            cur = x0
            for t in range(horizon):
                nxt = (a_seq[:, t] @ cur.unsqueeze(-1)).squeeze(-1) + b_seq[:, t]
                out[:, t + 1] = nxt
                cur = nxt
            return out
        if mode != "parallel_scan":
            raise ValueError(
                f"Unsupported ParallelAffineScan mode {mode!r}; "
                "expected 'parallel_scan' or 'sequential'."
            )
        a_scan = a_seq.clone()
        b_scan = b_seq.clone()
        stride = 1
        while stride < horizon:
            cnt = horizon - stride
            a_hi = a_scan[:, stride:].reshape(batch * cnt, nx, nx)
            a_lo = a_scan[:, :cnt].reshape(batch * cnt, nx, nx)
            b_lo = b_scan[:, :cnt].reshape(batch * cnt, nx, 1)
            a_new = (a_hi @ a_lo).reshape(batch, cnt, nx, nx)
            b_new = (a_hi @ b_lo).squeeze(-1).reshape(batch, cnt, nx) + b_scan[:, stride:]
            a_next = a_scan.clone()
            b_next = b_scan.clone()
            a_next[:, stride:] = a_new
            b_next[:, stride:] = b_new
            a_scan = a_next
            b_scan = b_next
            stride *= 2
        x0_exp = x0.unsqueeze(1).expand(batch, horizon, nx).reshape(batch * horizon, nx, 1)
        out[:, 1:] = (a_scan.reshape(batch * horizon, nx, nx) @ x0_exp).squeeze(-1).reshape(
            batch, horizon, nx
        ) + b_scan
        return out


class EdgeEqualityFunc(ContractBase):
    """Focused edge equality contract ``f(x_src, x_dst[, u_src, p]) = 0`` (stackable per edge)."""

    def solver_kind(self) -> str | None:
        return None

    @abstractmethod
    def eval_and_linearize(
        self,
        state_src: CuteTensorLike,
        state_dst: CuteTensorLike,
        control_src: CuteTensorLike,
        params: CuteTensorLike,
        out_residual: CuteTensorLike,
        out_jac_src: CuteTensorLike,
        out_jac_dst: CuteTensorLike,
        out_jac_control: CuteTensorLike,
        *,
        stream: CuteStreamLike,
    ) -> None: ...


class _BuilderZeroOrderStub(ZeroOrderFunctions, ContractBase):
    """Minimal topology descriptor for ``OCPBuilder`` (zero compute fallback)."""

    def __init__(self, state_dim: int, input_dim: int) -> None:
        super().__init__()
        self._x_spec = VariableSpec(name="x", shape=(state_dim,), dtype=DType.FLOAT64)
        self._u_spec = VariableSpec(name="u", shape=(input_dim,), dtype=DType.FLOAT64)

    def state_spec(self) -> VariableSpec:
        return self._x_spec

    def input_spec(self) -> VariableSpec:
        return self._u_spec

    def dynamics(
        self,
        state: CuteTensorLike,
        control: CuteTensorLike,
        params: CuteTensorLike,
        out_next_state: CuteTensorLike,
        *,
        stream: CuteStreamLike,
    ) -> None:
        _ = (state, control, params, out_next_state, stream)
        raise NotImplementedError("Use formulation.funcs['<node>.dynamics'] small-func contract.")

    def constraints(
        self,
        state: CuteTensorLike,
        control: CuteTensorLike,
        params: CuteTensorLike,
        out_residual: CuteTensorLike,
        *,
        stream: CuteStreamLike,
    ) -> None:
        _ = (state, control, params, out_residual, stream)
        raise NotImplementedError(
            "Use formulation.funcs['<node>.constraints'] small-func contract."
        )

    def cost(
        self,
        state: CuteTensorLike,
        control: CuteTensorLike,
        params: CuteTensorLike,
        out_cost: CuteTensorLike,
        *,
        stream: CuteStreamLike,
    ) -> None:
        _ = (state, control, params, out_cost, stream)
        raise NotImplementedError("Use formulation.funcs['<node>.cost'] small-func contract.")


@dataclass(frozen=True)
class ConstraintExpr(ContractBase):
    """Operator-built constraint ``lhs <op> rhs`` (``op in {'==', '<=', '>='}``).

    Zero CasADi imports: works identically for typed ``SymVar`` handles, arithmetic
    ``VarExpr`` combinations, and pluggable symbolic expressions.
    """

    op: str
    lhs: object
    rhs: object
    vars: tuple[SymVar, ...] = ()

    @property
    def kind(self) -> str:
        return "equality" if self.op == "==" else "inequality"

    @property
    def normalized_op(self) -> str:
        return "==" if self.op == "==" else "<="

    def referenced_nodes(self) -> tuple[str, ...]:
        seen: list[str] = []
        for v in self.vars:
            if v.node_name is not None and v.node_name not in seen:
                seen.append(v.node_name)
        return tuple(seen)

    @staticmethod
    def collect_vars(obj: object) -> tuple[SymVar, ...]:
        if isinstance(obj, SymVar):
            return (obj,)
        if isinstance(obj, VarExpr):
            return obj.vars
        return ()

    @staticmethod
    def merge_vars(a: object, b: object) -> tuple[SymVar, ...]:
        out: list[SymVar] = []
        for item in ConstraintExpr.collect_vars(a) + ConstraintExpr.collect_vars(b):
            if not any(x.name == item.name and x.node_name == item.node_name for x in out):
                out.append(item)
        return tuple(out)


class VarExpr(ContractBase):
    """Lightweight arithmetic expression over ``SymVar`` handles supporting ``== <= >=``."""

    def __init__(self, op: str, lhs: object, rhs: object = None) -> None:
        super().__init__()
        self.op = op
        self.lhs = lhs
        self.rhs = rhs
        self.vars: tuple[SymVar, ...] = ConstraintExpr.merge_vars(lhs, rhs)

    def __sub__(self, other: object) -> VarExpr:
        return VarExpr("-", self, other)

    def __rsub__(self, other: object) -> VarExpr:
        return VarExpr("-", other, self)

    def __add__(self, other: object) -> VarExpr:
        return VarExpr("+", self, other)

    def __radd__(self, other: object) -> VarExpr:
        return VarExpr("+", other, self)

    def __neg__(self) -> VarExpr:
        return VarExpr("neg", self)

    def __mul__(self, other: object) -> VarExpr:
        return VarExpr("*", self, other)

    def __rmul__(self, other: object) -> VarExpr:
        return VarExpr("*", other, self)

    def __eq__(self, other: object) -> ConstraintExpr:  # type: ignore[override]
        return ConstraintExpr(
            op="==", lhs=self, rhs=other, vars=ConstraintExpr.merge_vars(self, other)
        )

    def __le__(self, other: object) -> ConstraintExpr:
        return ConstraintExpr(
            op="<=", lhs=self, rhs=other, vars=ConstraintExpr.merge_vars(self, other)
        )

    def __ge__(self, other: object) -> ConstraintExpr:
        return ConstraintExpr(
            op=">=", lhs=self, rhs=other, vars=ConstraintExpr.merge_vars(self, other)
        )


class SymVar(VariableSpec, ContractBase):
    """Typed variable handle supporting ``==``, ``<=``, ``>=`` and arithmetic expressions."""

    def __init__(
        self,
        name: str,
        shape: tuple[int, ...],
        dtype: DType = DType.FLOAT64,
        *,
        node_name: str | None = None,
    ) -> None:
        super().__init__(name=name, shape=shape, dtype=dtype)
        object.__setattr__(self, "node_name", node_name)

    node_name: str | None = None

    def bind_node(self, node_name: str) -> SymVar:
        """Return a handle copy tagged with its owning graph node."""
        return SymVar(self.name, self.shape, self.dtype, node_name=node_name)

    def __hash__(self) -> int:
        return hash((self.name, self.shape, self.dtype, self.node_name))

    def __sub__(self, other: object) -> VarExpr:
        return VarExpr("-", self, other)

    def __rsub__(self, other: object) -> VarExpr:
        return VarExpr("-", other, self)

    def __add__(self, other: object) -> VarExpr:
        return VarExpr("+", self, other)

    def __radd__(self, other: object) -> VarExpr:
        return VarExpr("+", other, self)

    def __neg__(self) -> VarExpr:
        return VarExpr("neg", self)

    def __mul__(self, other: object) -> VarExpr:
        return VarExpr("*", self, other)

    def __rmul__(self, other: object) -> VarExpr:
        return VarExpr("*", other, self)

    def __eq__(self, other: object) -> ConstraintExpr:  # type: ignore[override]
        return ConstraintExpr(
            op="==", lhs=self, rhs=other, vars=ConstraintExpr.merge_vars(self, other)
        )

    def __le__(self, other: object) -> ConstraintExpr:
        return ConstraintExpr(
            op="<=", lhs=self, rhs=other, vars=ConstraintExpr.merge_vars(self, other)
        )

    def __ge__(self, other: object) -> ConstraintExpr:
        return ConstraintExpr(
            op=">=", lhs=self, rhs=other, vars=ConstraintExpr.merge_vars(self, other)
        )


class OCPBuilder(ContractBase):
    """Moto-style declarative OCP graph builder with inferred variable dimensions.

    Backend-agnostic (zero CasADi/CusADi2 imports): works identically with analytic,
    compiled, or symbolic small-func entries. Stackable ``add_constraint`` and
    ``add_edge_equality`` calls store multiple independent funcs in the single
    ``ProblemFormulation.funcs`` container without requiring ``(nx, nu, nr)`` on every func.
    """

    def __init__(
        self,
        name: str = "ocp",
        *,
        batch_size: int = 1,
        horizon: int = 1,
        state: int | VariableSpec | object | None = None,
        input: int | VariableSpec | object | None = None,
        params: int | VariableSpec | object | None = None,
    ) -> None:
        super().__init__()
        if not name.strip():
            raise ViolationError("OCPBuilder.name must not be whitespace-only")
        if batch_size <= 0:
            raise ViolationError("OCPBuilder.batch_size must be positive")
        if horizon <= 0:
            raise ViolationError("OCPBuilder.horizon must be positive")
        self._name = name
        self._batch_size = batch_size
        self._horizon = horizon
        self._state_dim: int | None = None
        self._input_dim: int | None = None
        self._param_dim: int = 0
        self._syms: dict[str, VariableSpec] = {}
        self._graph_nodes: list[tuple[str, int, int, tuple[VariableSpec, ...]]] = []
        self._graph_edges: list[tuple[str, str]] = []
        self._node_vars: dict[str, tuple[VariableSpec, ...]] = {}
        self._dynamics: list[tuple[ContractBase, tuple[str, ...] | None, str | None]] = []
        self._costs: list[tuple[ContractBase, tuple[str, ...] | None, str | None]] = []
        self._term_costs: list[tuple[ContractBase, str | None, str | None]] = []
        self._constraints: list[tuple[ContractBase, tuple[str, ...] | None, str | None]] = []
        self._edge_eqs: list[
            tuple[ContractBase, tuple[tuple[str, str], ...] | None, str | None]
        ] = []
        self._boundaries: list[tuple[ContractBase, str | None, str | None]] = []
        self._subject_constraints: list[tuple[ConstraintExpr, str | None]] = []
        self.declare_vars(state=state, input=input, params=params)

    @staticmethod
    def _infer_dim(spec_or_val: int | VariableSpec | object | None) -> int | None:
        if spec_or_val is None:
            return None
        if isinstance(spec_or_val, bool):
            raise ViolationError("Variable dimension must be an integer, VariableSpec, or tensor")
        if isinstance(spec_or_val, int):
            if spec_or_val <= 0:
                raise ViolationError(f"Variable dimension must be positive, got {spec_or_val}")
            return spec_or_val
        if isinstance(spec_or_val, VariableSpec):
            dim = 1
            for s in spec_or_val.shape:
                dim *= int(s)
            return dim
        shape: Any = getattr(spec_or_val, "shape", None)
        if shape is not None and len(shape) >= 1:
            return int(shape[-1])
        raise ViolationError(f"Cannot infer variable dimension from {type(spec_or_val).__name__}")

    def declare_vars(
        self,
        *,
        state: int | VariableSpec | object | None = None,
        input: int | VariableSpec | object | None = None,
        params: int | VariableSpec | object | None = None,
    ) -> OCPBuilder:
        """Declare or infer ``(state, input, params)`` dimensions once for the whole graph."""
        sd = OCPBuilder._infer_dim(state)
        ud = (
            0
            if (isinstance(input, int) and not isinstance(input, bool) and input == 0)
            else (OCPBuilder._infer_dim(input))
        )
        pd = OCPBuilder._infer_dim(params)
        if sd is not None:
            self._state_dim = sd
        if ud is not None:
            self._input_dim = ud
        if pd is not None:
            self._param_dim = pd
        return self

    def sym(
        self,
        name: str,
        init_or_shape: int | tuple[int, ...] | VariableSpec | object | None = None,
        *,
        dtype: DType = DType.FLOAT64,
    ) -> SymVar:
        """Declare a named typed variable handle with inferred shape (zero CasADi leak).

        Also updates ``self._state_dim`` / ``self._input_dim`` / ``self._param_dim`` when
        ``name`` matches ``"x"``/``"state"``, ``"u"``/``"input"``, or ``"p"``/``"params"``.
        """
        if not name.strip():
            raise ViolationError("Variable name must not be whitespace-only")
        if init_or_shape is None:
            shape: tuple[int, ...] = (1,)
        elif isinstance(init_or_shape, tuple):
            shape = tuple(int(s) for s in init_or_shape)
        elif isinstance(init_or_shape, int) and not isinstance(init_or_shape, bool):
            shape = (init_or_shape,)
        elif isinstance(init_or_shape, VariableSpec):
            shape = init_or_shape.shape
        else:
            raw_shape: Any = getattr(init_or_shape, "shape", None)
            if raw_shape is not None and len(raw_shape) >= 1:
                shape = (int(raw_shape[-1]),)
            else:
                raise ViolationError(
                    f"Cannot infer shape for sym({name!r}) from {type(init_or_shape).__name__}"
                )
        spec = SymVar(name=name, shape=shape, dtype=dtype)
        self._syms[name] = spec
        key = name.strip().lower()
        if key in ("x", "state"):
            self._state_dim = OCPBuilder._infer_dim(spec)
        elif key in ("u", "input"):
            self._input_dim = OCPBuilder._infer_dim(spec)
        elif key in ("p", "params"):
            dim = OCPBuilder._infer_dim(spec)
            if dim is not None:
                self._param_dim = dim
        return spec

    def add_node(
        self,
        name: str,
        *,
        state: int | VariableSpec | object | None = None,
        input: int | VariableSpec | object | None = None,
        vars: tuple[VariableSpec, ...] = (),
    ) -> str:
        """Register a graph node with its own heterogeneous ``(state, input, vars)``."""
        if not name.strip():
            raise ViolationError("Node name must not be whitespace-only")
        if any(existing == name for existing, _, _, _ in self._graph_nodes):
            raise ViolationError(f"Duplicate node name {name!r}")
        sd = OCPBuilder._infer_dim(state)
        ud = (
            0
            if (isinstance(input, int) and not isinstance(input, bool) and input == 0)
            else (OCPBuilder._infer_dim(input))
        )
        if sd is None:
            for v in vars:
                if v.name.lower().startswith("x") or "state" in v.name.lower():
                    sd = OCPBuilder._infer_dim(v)
                    break
        if sd is None:
            sd = self._state_dim
        if sd is None:
            raise ViolationError(
                f"Could not infer state_dim for node {name!r}; pass state=... or vars=(x, ...)."
            )
        if ud is None:
            for v in vars:
                if v.name.lower().startswith("u") or "input" in v.name.lower():
                    ud = OCPBuilder._infer_dim(v)
                    break
        if ud is None:
            ud = 0
        bound_vars: list[VariableSpec] = []
        for v in vars:
            if isinstance(v, SymVar):
                object.__setattr__(v, "node_name", name)
            self._syms[v.name] = v
            bound_vars.append(v)
        self._graph_nodes.append((name, sd, ud, tuple(bound_vars)))
        self._node_vars[name] = tuple(bound_vars)
        if self._state_dim is None:
            self._state_dim = sd
        if self._input_dim is None and ud > 0:
            self._input_dim = ud
        return name

    def add_edge(
        self,
        src: str,
        dst: str,
        *edge_eqs: ContractBase,
        name: str | None = None,
    ) -> OCPBuilder:
        """Connect two nodes ``src -> dst`` (supports branching/merging/phase switches/cycles)."""
        self._graph_edges.append((src, dst))
        for idx, eq in enumerate(edge_eqs):
            eq_label = (
                name
                if (name is not None and len(edge_eqs) == 1)
                else (f"{name}_{idx}" if name is not None else None)
            )
            self._edge_eqs.append((eq, ((src, dst),), eq_label))
        return self

    def add_dynamics(
        self,
        fn: ContractBase,
        *,
        nodes: tuple[str, ...] | None = None,
        name: str | None = None,
    ) -> OCPBuilder:
        """Attach explicit or implicit dynamics to nodes (default: all nodes)."""
        self._dynamics.append((fn, nodes, name))
        return self

    def add_cost(
        self,
        fn: ContractBase,
        *,
        nodes: tuple[str, ...] | None = None,
        name: str | None = None,
    ) -> OCPBuilder:
        """Attach stage cost to nodes (default: all nodes)."""
        self._costs.append((fn, nodes, name))
        return self

    def add_terminal_cost(
        self,
        fn: ContractBase,
        *,
        node: str | None = None,
        name: str | None = None,
    ) -> OCPBuilder:
        """Attach terminal cost to a node (default: last node ``n_{T-1}``)."""
        self._term_costs.append((fn, node, name))
        return self

    def minimize(
        self,
        fn: ContractBase,
        *,
        nodes: tuple[str, ...] | None = None,
        terminal: bool = False,
        node: str | None = None,
        name: str | None = None,
    ) -> OCPBuilder:
        """Declarative cost entry mirroring :meth:`subject_to`.

        Attaches ``fn`` as a stage cost (default) or terminal cost (when ``terminal=True``).
        """
        if terminal:
            return self.add_terminal_cost(fn, node=node, name=name)
        return self.add_cost(fn, nodes=nodes, name=name)

    def add_constraint(
        self,
        fn: ContractBase,
        *,
        nodes: tuple[str, ...] | None = None,
        name: str | None = None,
    ) -> OCPBuilder:
        """Attach stackable inequality/stage constraint to nodes (default: all nodes)."""
        self._constraints.append((fn, nodes, name))
        return self

    def add_edge_equality(
        self,
        fn: ContractBase,
        *,
        edges: tuple[tuple[str, str], ...] | None = None,
        name: str | None = None,
    ) -> OCPBuilder:
        """Attach stackable edge equality ``f(x_src, x_dst[, u_src, p]) = 0`` to edges."""
        self._edge_eqs.append((fn, edges, name))
        return self

    def subject_to(
        self,
        constraint: ConstraintExpr | ContractBase,
        *,
        name: str | None = None,
    ) -> OCPBuilder:
        """Unified declarative constraint entry accepting ``==``, ``<=``, ``>=`` expressions.

        Automatically infers:
        - Constraint kind: ``==`` -> equality, ``<=`` / ``>=`` -> inequality (normalized ``<= 0``).
        - Graph attachment: 2 referenced nodes -> edge (auto-added if missing),
          1 node -> boundary/node constraint, 0 nodes -> broadcast across all nodes.
        """
        if isinstance(constraint, ConstraintExpr):
            nodes = constraint.referenced_nodes()
            if len(nodes) == 2:
                order = {nn: idx for idx, (nn, _, _, _) in enumerate(self._graph_nodes)}
                a, b = nodes
                src, dst = (a, b) if order.get(a, 0) <= order.get(b, 0) else (b, a)
                if (src, dst) not in self._graph_edges:
                    self._graph_edges.append((src, dst))
            self._subject_constraints.append((constraint, name))
            return self
        if isinstance(constraint, EdgeEqualityFunc):
            return self.add_edge_equality(constraint, name=name)
        if isinstance(constraint, BoundaryFunc):
            return self.add_boundary(constraint, name=name)
        return self.add_constraint(constraint, name=name)

    def add_boundary(
        self,
        fn: ContractBase,
        *,
        node: str | None = None,
        name: str | None = None,
    ) -> OCPBuilder:
        """Attach boundary anchor to a node (default: ``n_0``)."""
        self._boundaries.append((fn, node, name))
        return self

    def _infer_dims_from_funcs(self) -> tuple[int, int]:
        sd = self._state_dim
        ud = self._input_dim
        all_entries: list[ContractBase] = (
            [f for f, _, _ in self._dynamics]
            + [f for f, _, _ in self._costs]
            + [f for f, _, _ in self._constraints]
            + [f for f, _, _ in self._edge_eqs]
            + [f for f, _, _ in self._term_costs]
        )
        for fn in all_entries:
            if sd is None:
                s_spec_fn = getattr(fn, "state_spec", None)
                if callable(s_spec_fn):
                    spec_s = s_spec_fn()
                    if isinstance(spec_s, VariableSpec):
                        sd = OCPBuilder._infer_dim(spec_s)
                else:
                    s_attr = getattr(fn, "state_dim", None)
                    if isinstance(s_attr, int) and s_attr > 0:
                        sd = s_attr
            if ud is None:
                u_spec_fn = getattr(fn, "input_spec", None)
                if callable(u_spec_fn):
                    spec_u = u_spec_fn()
                    if isinstance(spec_u, VariableSpec):
                        ud = OCPBuilder._infer_dim(spec_u)
                else:
                    u_attr = getattr(fn, "input_dim", None)
                    if isinstance(u_attr, int) and u_attr > 0:
                        ud = u_attr
        if sd is None:
            raise ViolationError(
                "Could not infer state_dim; pass state=<tensor|VariableSpec|int> to OCPBuilder."
            )
        if ud is None:
            ud = 0
        return sd, ud

    def _bind_if_needed(self, fn: ContractBase, state_dim: int, input_dim: int) -> ContractBase:
        bind_fn: Any = getattr(fn, "bind", None)
        if callable(bind_fn) and not bool(getattr(fn, "is_bound", True)):
            bound: Any = bind_fn(
                state_dim=state_dim,
                input_dim=input_dim,
                param_dim=self._param_dim,
            )
            return bound  # type: ignore[no-any-return]
        return fn

    def build(self) -> ProblemFormulation:
        """Assemble the pure ``ProblemFormulation`` with a single ``funcs`` container."""
        if self._graph_nodes:
            nodes = tuple(
                ProblemNode(
                    name=nn,
                    state=VariableSpec(name="x", shape=(sd,), dtype=DType.FLOAT64),
                    input=VariableSpec(
                        name="u_none" if ud == 0 else "u",
                        shape=(max(1, ud),),
                        dtype=DType.FLOAT64,
                    ),
                    funcs=_BuilderZeroOrderStub(sd, max(1, ud)),
                )
                for nn, sd, ud, _ in self._graph_nodes
            )
            node_dims = {nn: (sd, ud) for nn, sd, ud, _ in self._graph_nodes}
            node_names = tuple(nn for nn, _, _, _ in self._graph_nodes)
            edges = tuple(ProblemEdge(src=s, dst=d) for s, d in self._graph_edges)
            edge_pairs = tuple((e.src, e.dst) for e in edges)
            state_dim, input_dim = self._graph_nodes[0][1], self._graph_nodes[0][2]
        else:
            state_dim, input_dim = self._infer_dims_from_funcs()
            stub = _BuilderZeroOrderStub(state_dim, max(1, input_dim))
            x_spec = VariableSpec(name="x", shape=(state_dim,), dtype=DType.FLOAT64)
            u_spec = VariableSpec(name="u", shape=(max(1, input_dim),), dtype=DType.FLOAT64)
            node_names = tuple(f"n_{t}" for t in range(self._horizon))
            nodes = tuple(
                ProblemNode(name=nn, state=x_spec, input=u_spec, funcs=stub) for nn in node_names
            )
            node_dims = dict.fromkeys(node_names, (state_dim, input_dim))
            edges = tuple(
                ProblemEdge(src=node_names[t], dst=node_names[t + 1])
                for t in range(self._horizon - 1)
            )
            edge_pairs = tuple((e.src, e.dst) for e in edges)
        funcs: dict[str, ContractBase] = {}

        for fn, target_nodes, label in self._dynamics:
            for nn in target_nodes if target_nodes is not None else node_names:
                n_sd, n_ud = node_dims.get(nn, (state_dim, input_dim))
                bound = self._bind_if_needed(fn, n_sd, n_ud)
                if label is not None:
                    key = f"{nn}.{label}"
                else:
                    k_i = 0
                    key = f"{nn}.dynamics"
                    while key in funcs:
                        k_i += 1
                        key = f"{nn}.dynamics_{k_i}"
                funcs[key] = bound

        for fn, target_nodes, label in self._costs:
            for nn in target_nodes if target_nodes is not None else node_names:
                n_sd, n_ud = node_dims.get(nn, (state_dim, input_dim))
                bound = self._bind_if_needed(fn, n_sd, n_ud)
                if label is not None:
                    key = f"{nn}.{label}"
                else:
                    k_i = 0
                    key = f"{nn}.cost"
                    while key in funcs:
                        k_i += 1
                        key = f"{nn}.cost_{k_i}"
                funcs[key] = bound

        for idx, (fn, target_node, label) in enumerate(self._term_costs):
            nn = target_node if target_node is not None else node_names[-1]
            n_sd, n_ud = node_dims.get(nn, (state_dim, input_dim))
            suffix = (
                label
                if label is not None
                else ("terminal_cost" if idx == 0 else f"terminal_cost_{idx}")
            )
            funcs[f"{nn}.{suffix}"] = self._bind_if_needed(fn, n_sd, n_ud)

        for fn, target_nodes, label in self._constraints:
            for nn in target_nodes if target_nodes is not None else node_names:
                n_sd, n_ud = node_dims.get(nn, (state_dim, input_dim))
                bound = self._bind_if_needed(fn, n_sd, n_ud)
                if label is not None:
                    key = f"{nn}.{label}"
                else:
                    k_i = 0
                    key = f"{nn}.constraints"
                    while key in funcs:
                        k_i += 1
                        key = f"{nn}.constraints_{k_i}"
                funcs[key] = bound

        for idx, (fn, target_edges, label) in enumerate(self._edge_eqs):
            suffix = label if label is not None else f"eq_{idx}"
            for src, dst in target_edges if target_edges is not None else edge_pairs:
                s_sd, s_ud = node_dims.get(src, (state_dim, input_dim))
                funcs[f"{src}->{dst}.{suffix}"] = self._bind_if_needed(fn, s_sd, s_ud)

        for idx, (fn, target_node, label) in enumerate(self._boundaries):
            nn = target_node if target_node is not None else node_names[0]
            suffix = (
                label if label is not None else ("boundary_init" if idx == 0 else f"boundary_{idx}")
            )
            funcs[f"{nn}.{suffix}"] = fn

        node_order = {nn: idx for idx, nn in enumerate(node_names)}
        for idx, (expr, label) in enumerate(self._subject_constraints):
            ref_nodes = expr.referenced_nodes()
            tag = label if label is not None else f"{expr.kind}_{idx}"
            if len(ref_nodes) == 2:
                a, b = ref_nodes
                src, dst = (a, b) if node_order.get(a, 0) <= node_order.get(b, 0) else (b, a)
                funcs[f"{src}->{dst}.{tag}"] = expr
            elif len(ref_nodes) == 1:
                nn = ref_nodes[0]
                prefix = "boundary_" if (nn == node_names[0] and expr.kind == "equality") else ""
                funcs[f"{nn}.{prefix}{tag}"] = expr
            else:
                for nn in node_names:
                    funcs[f"{nn}.{tag}"] = expr

        return ProblemFormulation(
            name=self._name,
            nodes=nodes,
            edges=edges,
            funcs=funcs,
            batch_size=self._batch_size,
        )

    def state_view(self, flat: Any | None = None) -> StateView:
        """Create a handle-indexed :class:`StateView` for all ``.sym(...)`` handles."""
        return StateView(tuple(self._syms.values()), flat=flat)

    def node_state_view(self, node_name: str, flat: Any | None = None) -> StateView:
        """Create a handle-indexed :class:`StateView` scoped to a single graph node."""
        if node_name not in self._node_vars:
            raise KeyError(
                f"Unknown graph node {node_name!r}; registered: {sorted(self._node_vars)}"
            )
        return StateView(self._node_vars[node_name], flat=flat)


class StateView(ContractBase):
    """Moto-style handle-indexed view/deserializer over packed flat GPU tensors.

    Supports ``state[x]``, ``state[x] = val``, ``pack()``, and ``unpack(flat)`` using
    either ``VariableSpec`` handles, string names, or symbolic handles with ``.name()``.
    Zero host-device sync and zero ``torch`` imports inside ``src/moto_cutedsl/``.
    """

    def __init__(self, specs: tuple[VariableSpec, ...], flat: Any | None = None) -> None:
        super().__init__()
        self._specs = specs
        self._layout: dict[str, tuple[int, int]] = {}
        offset = 0
        for spec in specs:
            dim = 1
            for s in spec.shape:
                dim *= int(s)
            self._layout[spec.name] = (offset, offset + dim)
            offset += dim
        self._total_dim = offset
        self._flat: Any = flat
        self._buffers: dict[str, Any] = {}

    @classmethod
    def from_flat(cls, specs: tuple[VariableSpec, ...], flat: Any) -> StateView:
        """Bind a ``StateView`` directly to a packed flat GPU tensor."""
        return cls(specs, flat=flat)

    @property
    def total_dim(self) -> int:
        return self._total_dim

    @property
    def specs(self) -> tuple[VariableSpec, ...]:
        return self._specs

    @staticmethod
    def _resolve_key(handle: VariableSpec | str | tuple[str, object] | object) -> str:
        if isinstance(handle, tuple) and len(handle) == 2:
            return StateView._resolve_key(handle[1])
        if isinstance(handle, str):
            return handle
        if isinstance(handle, VariableSpec):
            return handle.name
        is_scalar_fn = getattr(handle, "is_scalar", None)
        if callable(is_scalar_fn) and not bool(is_scalar_fn()):
            getitem_fn: Any = getattr(handle, "__getitem__", None)
            if callable(getitem_fn):
                elem = getitem_fn(0)
                elem_name_fn = getattr(elem, "name", None)
                if callable(elem_name_fn):
                    raw = str(elem_name_fn())
                    if raw.endswith("_0"):
                        return raw[:-2]
                    return raw
        name_attr = getattr(handle, "name", None)
        if callable(name_attr):
            return str(name_attr())
        if isinstance(name_attr, str):
            return name_attr
        raise KeyError(f"Cannot resolve StateView key from {type(handle).__name__}")

    def _bounds(self, handle: VariableSpec | str | object) -> tuple[int, int]:
        key = StateView._resolve_key(handle)
        if key not in self._layout:
            raise KeyError(f"Unknown variable {key!r}; registered: {sorted(self._layout)}")
        return self._layout[key]

    def __getitem__(self, handle: VariableSpec | str | object) -> Any:
        key = StateView._resolve_key(handle)
        if self._flat is not None:
            lo, hi = self._bounds(key)
            return self._flat[..., lo:hi]
        if key in self._buffers:
            return self._buffers[key]
        raise KeyError(f"Variable {key!r} has no backing flat tensor or buffer.")

    def __setitem__(self, handle: VariableSpec | str | object, value: Any) -> None:
        key = StateView._resolve_key(handle)
        if self._flat is not None:
            lo, hi = self._bounds(key)
            self._flat[..., lo:hi].copy_(value)
            return
        self._buffers[key] = value

    def unpack(self, flat: Any) -> StateView:
        """Return a new ``StateView`` bound to ``flat`` (zero-copy slice access)."""
        return StateView(self._specs, flat=flat)

    def pack(self, target: Any | None = None) -> Any:
        """Return the packed flat tensor (optionally writing buffered entries into ``target``)."""
        if target is not None:
            for spec in self._specs:
                if spec.name in self._buffers:
                    lo, hi = self._layout[spec.name]
                    target[..., lo:hi].copy_(self._buffers[spec.name])
            return target
        if self._flat is not None:
            return self._flat
        raise RuntimeError("No flat tensor bound; pass target=... to pack() or call unpack().")


__all__ = [
    "BackwardPassBlockElimination",
    "BlockLinalgBackend",
    "BlockStructure",
    "BlockTask",
    "BoundaryFunc",
    "CompiledPipelineGuard",
    "CompiledStageFunc",
    "ConstraintExpr",
    "ConstraintFunc",
    "CostFunc",
    "DynamicsFunc",
    "EdgeBlock",
    "EdgeEqualityFunc",
    "ExecutionPlan",
    "ExplicitDynamics",
    "FirstOrderFunctions",
    "Globalization",
    "ImplicitDynamics",
    "ImplicitDynamicsFunc",
    "IterativeRefinement",
    "IterativeRefinementStats",
    "LQOCSolver",
    "LQOCSubBlockSolver",
    "LqocEval",
    "LqocStep",
    "NodeBlock",
    "OCPBuilder",
    "OCPGraph",
    "OCPGraphEdge",
    "Optimizer",
    "ParallelAffineScan",
    "ProblemEdge",
    "ProblemFormulation",
    "ProblemNode",
    "RolloutBackend",
    "ScheduledLevel",
    "SecondOrderFunctions",
    "SparseBlockScheduler",
    "SparseLinearAlgebraBackend",
    "StateView",
    "SymVar",
    "SymmetricLdltSolver",
    "TerminalCostFunc",
    "VarExpr",
    "VariableSpec",
    "ViolationError",
    "ZeroOrderFunctions",
]
