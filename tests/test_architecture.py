"""Architecture contract tests for ``moto_cutedsl`` v1."""

from __future__ import annotations

import shutil
import subprocess
from dataclasses import FrozenInstanceError
from pathlib import Path
from typing import Any

import pytest
from kCuteDSL.contracts import ContractBase, ViolationError
from kCuteDSL.traits import ConceptError
from kCuteDSL.types import CuteStreamLike, CuteTensorLike, DType

from moto_cutedsl import (
    ProblemEdge,
    ProblemFormulation,
    ProblemNode,
    VariableSpec,
)
from moto_cutedsl.model import (
    ExplicitDynamics,
    FirstOrderFunctions,
    ImplicitDynamics,
    Optimizer,
    RolloutBackend,
    SecondOrderFunctions,
    SparseLinearAlgebraBackend,
    ZeroOrderFunctions,
)
from moto_cutedsl.workspace import (
    CaptureWorkspace,
    OptimizationWorkspace,
    OptimizationWorkspaceSpec,
    SolverWorkspace,
    WorkspaceLifetime,
    WorldWorkspace,
    binding_change,
    require_lifetime,
)


class _DummyTensor:
    """Minimal ``CuteTensorLike`` buffer used strictly in architecture tests."""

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


class _StubZeroOrder(ZeroOrderFunctions):
    def state_spec(self) -> VariableSpec:
        return VariableSpec(name="x", shape=(4,), dtype=DType.FLOAT32)

    def input_spec(self) -> VariableSpec:
        return VariableSpec(name="u", shape=(2,), dtype=DType.FLOAT32)

    def dynamics(
        self,
        state: CuteTensorLike,
        control: CuteTensorLike,
        params: CuteTensorLike,
        out_next_state: CuteTensorLike,
        *,
        stream: CuteStreamLike,
    ) -> None:
        pass

    def constraints(
        self,
        state: CuteTensorLike,
        control: CuteTensorLike,
        params: CuteTensorLike,
        out_residual: CuteTensorLike,
        *,
        stream: CuteStreamLike,
    ) -> None:
        pass

    def cost(
        self,
        state: CuteTensorLike,
        control: CuteTensorLike,
        params: CuteTensorLike,
        out_cost: CuteTensorLike,
        *,
        stream: CuteStreamLike,
    ) -> None:
        pass


def _make_node(name: str) -> ProblemNode:
    funcs = _StubZeroOrder()
    return ProblemNode(
        name=name,
        state=funcs.state_spec(),
        input=funcs.input_spec(),
        funcs=funcs,
    )


def test_no_selector_module_exists() -> None:
    src_root = Path(__file__).resolve().parents[1] / "src" / "moto_cutedsl"
    assert not (src_root / "selector").exists()
    assert not (src_root / "selector.py").exists()


def test_variable_spec_and_node_immutability_and_invariants() -> None:
    spec = VariableSpec(name="state", shape=(3, 4), dtype=DType.FLOAT64)
    assert spec.numel == 12
    assert spec.batched_shape(8) == (8, 3, 4)

    with pytest.raises(FrozenInstanceError):
        spec.name = "mutated"  # type: ignore[misc]

    with pytest.raises(ViolationError):
        VariableSpec(name="   ", shape=(3,))

    with pytest.raises(ViolationError):
        VariableSpec(name="bad", shape=())

    with pytest.raises(ViolationError):
        VariableSpec(name="bad", shape=(3, 0))

    with pytest.raises(ViolationError):
        spec.batched_shape(0)

    node = _make_node("stage0")
    with pytest.raises(FrozenInstanceError):
        node.name = "other"  # type: ignore[misc]

    with pytest.raises(ViolationError):
        ProblemNode(name="", state=spec, input=spec, funcs=_StubZeroOrder())

    with pytest.raises(ViolationError):
        ProblemNode(name="bad", state=spec, input=spec, funcs="not_funcs")  # type: ignore[arg-type]


def test_problem_formulation_acyclic_chain() -> None:
    n0 = _make_node("s0")
    n1 = _make_node("s1")
    n2 = _make_node("s2")
    form = ProblemFormulation(
        name="chain",
        nodes=(n0, n1, n2),
        edges=(
            ProblemEdge(src="s0", dst="s1", label="step"),
            ProblemEdge(src="s1", dst="s2", label="step"),
        ),
        batch_size=16,
    )
    assert form.node_names() == ("s0", "s1", "s2")
    assert form.get_node("s1") == n1
    assert form.neighbors("s0") == ("s1",)
    assert form.predecessors("s2") == ("s1",)
    assert form.has_cycle() is False


def test_problem_formulation_allows_self_loop_and_multi_node_cycle() -> None:
    n0 = _make_node("controller")
    self_loop = ProblemFormulation(
        name="self_loop",
        nodes=(n0,),
        edges=(ProblemEdge(src="controller", dst="controller", label="feedback"),),
        batch_size=4,
    )
    assert self_loop.has_cycle() is True
    assert self_loop.neighbors("controller") == ("controller",)
    assert self_loop.predecessors("controller") == ("controller",)

    a = _make_node("plant")
    b = _make_node("observer")
    two_cycle = ProblemFormulation(
        name="closed_loop",
        nodes=(a, b),
        edges=(
            ProblemEdge(src="plant", dst="observer", label="meas"),
            ProblemEdge(src="observer", dst="plant", label="ctrl"),
        ),
        batch_size=32,
    )
    assert two_cycle.has_cycle() is True
    assert two_cycle.neighbors("plant") == ("observer",)
    assert two_cycle.predecessors("plant") == ("observer",)


def test_problem_formulation_rejects_invalid_graphs() -> None:
    n0 = _make_node("s0")

    with pytest.raises(ViolationError):
        ProblemFormulation(name="empty", nodes=(), edges=(), batch_size=1)

    with pytest.raises(ViolationError):
        ProblemFormulation(name="dup", nodes=(n0, _make_node("s0")), edges=(), batch_size=1)

    with pytest.raises(ViolationError):
        ProblemFormulation(
            name="missing_dst",
            nodes=(n0,),
            edges=(ProblemEdge(src="s0", dst="ghost"),),
            batch_size=1,
        )

    with pytest.raises(ViolationError):
        ProblemFormulation(name="bad_batch", nodes=(n0,), edges=(), batch_size=0)


def test_contract_base_hierarchy() -> None:
    assert issubclass(ZeroOrderFunctions, ContractBase)
    assert issubclass(FirstOrderFunctions, ZeroOrderFunctions)
    assert issubclass(SecondOrderFunctions, FirstOrderFunctions)
    assert issubclass(ExplicitDynamics, ContractBase)
    assert issubclass(ImplicitDynamics, ContractBase)
    assert issubclass(RolloutBackend, ContractBase)
    assert issubclass(SparseLinearAlgebraBackend, ContractBase)
    assert issubclass(Optimizer, ContractBase)


def test_explicit_and_implicit_dynamics_contracts() -> None:
    class _IncompleteExplicit(ExplicitDynamics):
        def state_spec(self) -> VariableSpec:
            return VariableSpec(name="x", shape=(4,))

    class _IncompleteImplicit(ImplicitDynamics):
        def state_spec(self) -> VariableSpec:
            return VariableSpec(name="x", shape=(4,))

        def input_spec(self) -> VariableSpec:
            return VariableSpec(name="u", shape=(2,))

    with pytest.raises(TypeError):
        _IncompleteExplicit()  # type: ignore[abstract]

    with pytest.raises(TypeError):
        _IncompleteImplicit()  # type: ignore[abstract]

    class _DummyExplicit(ExplicitDynamics):
        def state_spec(self) -> VariableSpec:
            return VariableSpec(name="x", shape=(4,), dtype=DType.FLOAT32)

        def input_spec(self) -> VariableSpec:
            return VariableSpec(name="u", shape=(2,), dtype=DType.FLOAT32)

        def eval_explicit(
            self,
            state: CuteTensorLike,
            control: CuteTensorLike,
            params: CuteTensorLike,
            out_next_state: CuteTensorLike,
            *,
            stream: CuteStreamLike,
        ) -> None:
            pass

    class _DummyImplicit(ImplicitDynamics):
        def state_spec(self) -> VariableSpec:
            return VariableSpec(name="x", shape=(4,), dtype=DType.FLOAT32)

        def input_spec(self) -> VariableSpec:
            return VariableSpec(name="u", shape=(2,), dtype=DType.FLOAT32)

        def residual_spec(self) -> VariableSpec:
            return VariableSpec(name="r", shape=(4,), dtype=DType.FLOAT32)

        def residual(
            self,
            state: CuteTensorLike,
            control: CuteTensorLike,
            next_state: CuteTensorLike,
            params: CuteTensorLike,
            out_residual: CuteTensorLike,
            *,
            stream: CuteStreamLike,
        ) -> None:
            pass

    explicit = _DummyExplicit()
    implicit = _DummyImplicit()
    assert explicit.state_spec().batched_shape(8) == (8, 4)
    assert explicit.input_spec().batched_shape(8) == (8, 2)
    assert implicit.residual_spec().batched_shape(8) == (8, 4)

    x = _DummyTensor((8, 4))
    u = _DummyTensor((8, 2))
    p = _DummyTensor((8, 3))
    r = _DummyTensor((8, 4))
    explicit.eval_explicit(x, u, p, r, stream=0)
    implicit.residual(x, u, x, p, r, stream=0)

    # Implicit/coupled cycle composes cleanly with ProblemFormulation.
    coupled_node = ProblemNode(
        name="implicit_step",
        state=implicit.state_spec(),
        input=implicit.input_spec(),
        funcs=_StubZeroOrder(),
    )
    cyclic_form = ProblemFormulation(
        name="implicit_dae_cycle",
        nodes=(coupled_node,),
        edges=(ProblemEdge(src="implicit_step", dst="implicit_step", label="residual_eq"),),
        batch_size=8,
    )
    assert cyclic_form.has_cycle() is True
    assert cyclic_form.get_node("implicit_step").state == implicit.state_spec()


def test_workspace_lifetimes_and_binding_change_rollback() -> None:
    spec = OptimizationWorkspaceSpec(
        batch_size=4,
        horizon=10,
        state_dim=6,
        input_dim=2,
        constraint_dim=3,
    )
    params = _DummyTensor((4, 8))
    states = _DummyTensor((4, 11, 6))
    controls = _DummyTensor((4, 10, 2))
    costs = _DummyTensor((4,))
    constraints = _DummyTensor((4, 10, 3))
    scratch = _DummyTensor((4, 64))

    world = WorldWorkspace(spec, params)
    solver = SolverWorkspace(spec, states, controls, costs, constraints)
    capture = CaptureWorkspace(spec, scratch)

    require_lifetime(world, WorkspaceLifetime.WORLD)
    require_lifetime(solver, WorkspaceLifetime.SOLVER)
    require_lifetime(capture, WorkspaceLifetime.CAPTURE)

    with pytest.raises(ConceptError):
        require_lifetime(world, WorkspaceLifetime.CAPTURE)

    ws = OptimizationWorkspace(
        spec,
        solver_states=states,
        solver_controls=controls,
        solver_costs=costs,
        solver_constraints=constraints,
        world_params=params,
        capture_scratch=scratch,
    )
    assert ws.binding_version == 0
    assert ws.solver_states() is states
    assert ws.world_params() is params
    assert ws.capture_scratch() is scratch

    new_params = _DummyTensor((4, 8))
    with binding_change(ws):
        ws.rebind("_world_params", new_params)
    assert ws.binding_version == 1
    assert ws.world_params() is new_params

    def _invalid_unbind() -> None:
        with binding_change(ws):
            ws.rebind("_world_params", params)
            ws.unbind("_solver_states")

    # Unbinding a required SOLVER field triggers validation error and rollback.
    with pytest.raises(ConceptError):
        _invalid_unbind()
    assert ws.binding_version == 1
    assert ws.world_params() is new_params
    assert ws.solver_states() is states


def test_tach_enforces_exact_module_boundaries(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    result = subprocess.run(
        ["tach", "check", "--exact"],
        cwd=repo_root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, f"tach check failed:\n{result.stdout}\n{result.stderr}"

    # Verify forbidden imports fail in an isolated copy.
    tmp_repo = tmp_path / "repo"
    shutil.copytree(repo_root / "src", tmp_repo / "src")
    shutil.copy2(repo_root / "tach.toml", tmp_repo / "tach.toml")

    sampling_init = tmp_repo / "src" / "moto_cutedsl" / "optimizers" / "sampling" / "__init__.py"
    sampling_init.write_text(
        "from __future__ import annotations\nimport moto_cutedsl.optimizers.grad\n",
        encoding="utf-8",
    )
    bad_opt = subprocess.run(
        ["tach", "check", "--exact"],
        cwd=tmp_repo,
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_opt.returncode != 0

    sampling_init.write_text(
        "from __future__ import annotations\n__all__: list[str] = []\n",
        encoding="utf-8",
    )
    linalg_init = tmp_repo / "src" / "moto_cutedsl" / "backends" / "linalg" / "__init__.py"
    linalg_init.write_text(
        "from __future__ import annotations\nimport moto_cutedsl.functions\n",
        encoding="utf-8",
    )
    bad_linalg = subprocess.run(
        ["tach", "check", "--exact"],
        cwd=tmp_repo,
        capture_output=True,
        text=True,
        check=False,
    )
    assert bad_linalg.returncode != 0


def test_top_level_public_surface_and_solver_config() -> None:
    """Ensure ``moto_cutedsl`` exposes strictly ``__all__`` and hides internal symbols."""
    import moto_cutedsl

    assert dir(moto_cutedsl) == sorted(moto_cutedsl.__all__)

    for pub in (
        "SolverConfig",
        "ConstraintHandlingSpec",
        "CompiledConstrainedGraph",
        "SocpConeHandling",
        "BarrierUpdate",
        "MonotoneBarrier",
        "AdaptiveLoqoBarrier",
        "MehrotraBarrier",
        "GondzioBarrier",
        "PmmParamUpdate",
        "PiqpParamUpdate",
        "NullSpaceProjection",
        "PmmEquality",
        "ExplicitIpm",
        "ImplicitIpm",
        "PmmInequality",
        "PiqpInequality",
        "MeritBacktrackGlobalization",
        "FilterLineSearchGlobalization",
        "TrustRegionGlobalization",
        "PlainLinearRollout",
        "ProjectedLinearRollout",
        "NonlinearOpenLoopRollout",
        "NonlinearClosedLoopRollout",
        "SimultaneousStepRollout",
        "HardwareSpec",
        "ExecutionDispatchPlan",
        "ScheduleDefaults",
        "ScheduleOptimizer",
        "ScheduleAutotuner",
        "LqOptimizer",
    ):
        assert hasattr(moto_cutedsl, pub)

    for hidden in (
        "BackwardPassBlockElimination",
        "CaptureWorkspace",
        "SparseBlockScheduler",
        "BlockLinalgBackend",
        "ZeroOrderFunctions",
        "Optimizer",
    ):
        assert not hasattr(moto_cutedsl, hidden)

    cfg = moto_cutedsl.SolverConfig(
        constraint_handling=moto_cutedsl.ConstraintHandlingSpec.pmm(),
        globalization=moto_cutedsl.FilterLineSearchGlobalization(),
        rollout=moto_cutedsl.ProjectedLinearRollout(),
    )
    assert isinstance(cfg.globalization, moto_cutedsl.FilterLineSearchGlobalization)
    assert isinstance(cfg.rollout, moto_cutedsl.ProjectedLinearRollout)
    with pytest.raises(TypeError, match="globalization"):
        moto_cutedsl.SolverConfig(globalization="bad")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="rollout"):
        moto_cutedsl.SolverConfig(rollout="bad")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="constraint_handling"):
        moto_cutedsl.SolverConfig(constraint_handling="bad")  # type: ignore[arg-type]
