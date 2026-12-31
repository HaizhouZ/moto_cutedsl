"""Unified top-level sealed ``LqOptimizer`` composing specs, solvers, and globalization."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, ClassVar

from kCuteDSL.aot import AotCompiler, CudaGraphRunner, CudaStream
from kCuteDSL.contracts import ContractBase
from kCuteDSL.types import CuteStreamLike, CuteTensorLike

from moto_cutedsl.backward_pass import (
    BackwardPassFactory,
    BlockCyclicElimination,
    StackedBucketInput,
    StackedChainInput,
)
from moto_cutedsl.constraint_handling import (
    ConstraintHandlingSpec,
    EqualityHandling,
    InequalityHandling,
)
from moto_cutedsl.globalization import MeritBacktrackGlobalization
from moto_cutedsl.lqoc import SubBlockSolver
from moto_cutedsl.model import (
    BackwardPassBlockElimination,
    BlockLinalgBackend,
    CompiledPipelineGuard,
    EdgeBlock,
    Globalization,
    LQOCSubBlockSolver,
    NodeBlock,
    OCPGraph,
    OCPGraphEdge,
    Optimizer,
    ProblemFormulation,
    StateView,
    SymmetricLdltSolver,
    VariableSpec,
)
from moto_cutedsl.optimizers.fused import (
    AotBatchedGemmKernel,
    AotFlatBucketGatherKernel,
    AotFusedSchurScatterKernel,
    AotHeteroLdltKernel,
    AotPersistentBcrKernel,
    AotSmemBucketNarrowKernel,
    AotSmemBucketWideKernel,
    AotSmemLdltNarrowKernel,
    AotSmemLdltWideKernel,
    AotTwistedBtKernel,
    ExecutionDispatchPlan,
    FusedPipelineSpec,
    HardwareSpec,
    PersistentHeteroLdltF32Kernel,
    ScheduleAutotuner,
    ScheduleOptimizer,
    TileSchedulePlan,
)
from moto_cutedsl.optimizers.results import OptimizationResult
from moto_cutedsl.optimizers.sqp import SqpIpmKernel, SqpIpmSpec
from moto_cutedsl.rollout import ForwardRollout


@dataclass(frozen=True)
class GpuPipelineState(ContractBase):
    """Device-resident scalar state buffers for branchless CUDA-Graph outer loops.

    ``status_flag`` codes:
    - ``0``: running
    - ``1``: converged
    - ``2``: restoration
    - ``3``: local_infeasibility
    """

    status_flag: Any
    best_theta_dev: Any
    best_phi_dev: Any
    resto_theta_ref_dev: Any
    resto_entries_dev: Any
    resto_stall_dev: Any
    conv_iters_dev: Any
    max_eq_dev: Any
    max_ineq_dev: Any
    max_compl_dev: Any
    max_stat_dev: Any
    zero_i32: Any
    one_i32: Any
    two_i32: Any
    three_i32: Any


class BranchlessGpuStateMachine(ContractBase):
    """Sealed branchless device-side outer loop controller (zero ``.item()`` / zero ``torch``).

    Operates exclusively on device tensor handles via elementwise masking primitives
    (``eq``, ``lt``, ``le``, ``gt``, ``ge``, ``where``, ``minimum``, ``copy_``) so it
    captures cleanly inside ``kCuteDSL.aot.CudaGraphRunner``.
    """

    def __init__(
        self,
        state: GpuPipelineState,
        *,
        eq_tol: float,
        ineq_tol: float,
        compl_tol: float,
        stat_tol: float,
        kappa_resto: float = 0.9,
        infeas_tol: float = 1e-2,
        stall_limit: int = 4,
    ) -> None:
        super().__init__()
        self._state = state
        self._eq_tol = float(eq_tol)
        self._ineq_tol = float(ineq_tol)
        self._compl_tol = float(compl_tol)
        self._stat_tol = float(stat_tol)
        self._kappa_resto = float(kappa_resto)
        self._infeas_tol = float(infeas_tol)
        self._stall_limit = int(stall_limit)

    @property
    def state(self) -> GpuPipelineState:
        return self._state

    def reset(self) -> None:
        """Reset all device-resident state buffers before capture/replay."""
        st = self._state
        st.status_flag.zero_()
        st.best_theta_dev.fill_(float("inf"))
        st.best_phi_dev.fill_(float("inf"))
        st.resto_theta_ref_dev.fill_(float("inf"))
        st.resto_entries_dev.zero_()
        st.resto_stall_dev.zero_()
        st.conv_iters_dev.zero_()

    def active_mask(self) -> Any:
        """Return float mask (``1.0`` when running/restoration, ``0.0`` when done)."""
        fl = self._state.status_flag
        return (fl.eq(0) | fl.eq(2)).float()

    def update(
        self,
        *,
        theta: Any,
        phi: Any,
        eq_m: Any,
        ineq_m: Any,
        compl_m: Any,
        stat_m: Any,
        force_resto_dev: Any,
    ) -> None:
        """Advance filter, restoration, convergence, and infeasibility masks branchlessly."""
        s = self._state
        s.max_eq_dev.copy_(eq_m)
        s.max_ineq_dev.copy_(ineq_m)
        s.max_compl_dev.copy_(compl_m)
        s.max_stat_dev.copy_(stat_m)

        is_conv = (
            eq_m.lt(self._eq_tol)
            & ineq_m.le(self._ineq_tol)
            & compl_m.lt(self._compl_tol)
            & stat_m.lt(self._stat_tol)
        )
        fl = s.status_flag
        in_run = fl.eq(0)
        in_resto = fl.eq(2)
        not_done = in_run | in_resto

        # Update filter best (branchless)
        improved = theta.lt(s.best_theta_dev) | phi.lt(s.best_phi_dev)
        s.best_theta_dev.copy_(
            s.best_theta_dev.minimum(theta).where(in_run & improved, s.best_theta_dev)
        )
        s.best_phi_dev.copy_(s.best_phi_dev.minimum(phi).where(in_run & improved, s.best_phi_dev))

        # Restoration entry (running, not converged, blocked or forced)
        blocked = theta.gt(s.best_theta_dev * 1.05) | force_resto_dev
        enter_resto = in_run & (~is_conv) & blocked
        s.resto_entries_dev.copy_(s.resto_entries_dev + s.one_i32.where(enter_resto, s.zero_i32))
        s.resto_theta_ref_dev.copy_(theta.where(enter_resto, s.resto_theta_ref_dev))

        # Restoration exit vs stall -> local_infeasibility (IPOPT Sec. 3.3, branchless)
        resto_ok = in_resto & theta.le(self._kappa_resto * s.resto_theta_ref_dev)
        new_stall = (s.resto_stall_dev + s.one_i32).where(in_resto & (~resto_ok), s.zero_i32)
        s.resto_stall_dev.copy_(new_stall)
        declare_infeas = in_resto & new_stall.ge(self._stall_limit) & theta.gt(self._infeas_tol)

        # Transition: 0=running, 1=converged, 2=restoration, 3=local_infeasibility
        next_fl = s.two_i32.where(enter_resto, fl)
        next_fl = s.zero_i32.where(resto_ok, next_fl)
        next_fl = s.three_i32.where(declare_infeas, next_fl)
        next_fl = s.one_i32.where(not_done & is_conv, next_fl)
        s.status_flag.copy_(next_fl)
        s.conv_iters_dev.copy_(s.conv_iters_dev + s.one_i32.where(not_done, s.zero_i32))

    def snapshot(self) -> dict[str, float | int]:
        """Single post-loop host readback of status flag and final residuals."""
        s = self._state
        return {
            "status_flag": int(s.status_flag.item()),
            "conv_iters": int(s.conv_iters_dev.item()),
            "resto_entries": int(s.resto_entries_dev.item()),
            "max_eq": float(s.max_eq_dev.item()),
            "max_ineq": float(s.max_ineq_dev.item()),
            "max_compl": float(s.max_compl_dev.item()),
            "max_stat": float(s.max_stat_dev.item()),
        }


class LqOptimizer(Optimizer, ContractBase):
    """Unified top-level ``Optimizer`` driven by ``ConstraintHandlingSpec`` + ``Globalization``.

    Hippo, PMM, and ImplicitPDIPM exist purely as ``ConstraintHandlingSpec`` presets
    (no redundant per-algorithm optimizer subclasses).
    """

    _shared_autotuner: ScheduleAutotuner = ScheduleAutotuner()

    def __init__(
        self,
        spec: SqpIpmSpec,
        formulation: ProblemFormulation,
        *,
        backend: BlockLinalgBackend | None = None,
        constraint_handling: ConstraintHandlingSpec | None = None,
        lqoc_solver: LQOCSubBlockSolver | None = None,
        globalization: Globalization | None = None,
        kernel: SqpIpmKernel | None = None,
        backward_pass: BackwardPassBlockElimination | None = None,
        autotune: bool = False,
        precision_mode: str = "mixed_fp32_ir",
    ) -> None:
        super().__init__()
        spec.validate()
        self._spec = spec
        self._formulation = formulation
        self._precision_mode = precision_mode
        self._constraint_handling = (
            constraint_handling
            if constraint_handling is not None
            else ConstraintHandlingSpec.nullspace_ipm()
        )
        self._selected_plan: TileSchedulePlan | None = None
        self._autotune = bool(autotune)
        resolved_bp = backward_pass
        if backend is not None:
            self._selected_plan = ScheduleOptimizer.plan_graph(
                HardwareSpec(), formulation, batch_size=spec.batch_size
            ).plan
            if resolved_bp is None and lqoc_solver is None and autotune:
                resolved_bp = BackwardPassFactory.build(backend, self._selected_plan)
        self._backward_pass = resolved_bp
        self._lqoc: LQOCSubBlockSolver = (
            lqoc_solver
            if lqoc_solver is not None
            else SubBlockSolver(
                spec,
                formulation,
                backend=backend,
                constraint_handling=self._constraint_handling,
                kernel=kernel,
                backward_pass=resolved_bp,
            )
        )
        self._backend = backend if backend is not None else getattr(self._lqoc, "backend", None)
        self._globalization: Globalization | None = globalization
        self._last_result: OptimizationResult | None = None
        self._steps = 0
        self._converged = False
        self._autotuned = False

    @staticmethod
    def _is_finite_tensor(val: object) -> bool:
        fn = getattr(val, "unwrap", None)
        raw: Any = fn() if callable(fn) else val
        isfin_fn = getattr(raw, "isfinite", None)
        if not callable(isfin_fn):
            return True
        all_fn: Any = getattr(isfin_fn(), "all", None)
        if not callable(all_fn):
            return True
        all_res: Any = all_fn()
        return bool(all_res.item())

    def _run_internal_autotune(self, stream: CuteStreamLike) -> None:
        """Auto-select & cache the fastest numerically valid backward pass (zero user imports)."""
        if self._autotuned or self._backend is None:
            return
        bk = self._backend
        spec = self._spec
        build_fn = getattr(self._lqoc, "build_blocks", None)
        if not callable(build_fn):
            self._autotuned = True
            return
        y_init: Any = getattr(self._lqoc, "_y_f32", None)
        lam_init: Any = getattr(self._lqoc, "_lam_f32", None)
        s_init: Any = getattr(self._lqoc, "_s_f32", None)
        z_init: Any = getattr(self._lqoc, "_z_f32", None)
        if y_init is None or lam_init is None or s_init is None or z_init is None:
            self._autotuned = True
            return
        y_raw_fn: Any = getattr(y_init, "unwrap", None)
        if callable(y_raw_fn):
            y_raw_t: Any = y_raw_fn()
            if len(y_raw_t.shape) == 1:
                wrap: Any = type(y_init)
                b_sz = spec.batch_size
                y_init = wrap(y_raw_t.reshape(b_sz, -1).double())
                lam_init = wrap(lam_init.unwrap().reshape(b_sz, -1).double())
                s_init = wrap(s_init.unwrap().reshape(b_sz, -1).double())
                z_init = wrap(z_init.unwrap().reshape(b_sz, -1).double())
        built: Any = build_fn(y_init, lam_init, s_init, z_init, stream=stream)
        nodes, edges = built[0], built[1]
        if not edges:
            self._autotuned = True
            return

        hw = HardwareSpec()
        cands = ScheduleAutotuner.candidates(
            hw,
            batch_size=spec.batch_size,
            horizon=spec.horizon,
            nx=spec.state_dim,
            nu=spec.input_dim,
        )
        measure_hook: Any = getattr(bk, "measure_ms", None)
        best_plan: TileSchedulePlan | None = None
        best_score = float("inf")
        for cand in cands:
            cand_bp = BackwardPassFactory.build(bk, cand)
            ns_out, _, _, _ = cand_bp.solve_blocks(nodes, edges, stream=stream)
            if not LqOptimizer._is_finite_tensor(ns_out[0][0]):
                continue
            if callable(measure_hook):
                lat_val: Any = measure_hook(
                    lambda b=cand_bp: b.solve_blocks(nodes, edges, stream=stream)
                )
                lat_ms = float(lat_val)
            else:
                # Calibrated Graph-replay cost model proxy when backend provides no event timer
                l_chunk = (
                    spec.horizon
                    if cand.backward_mode == "riccati"
                    else (
                        1
                        if cand.backward_mode == "bce"
                        else (spec.horizon + cand.num_chunks - 1) // cand.num_chunks
                    )
                )
                lat_ms = float(l_chunk) * 10.0 + float(cand.num_chunks) * 0.01
            if lat_ms < best_score:
                best_score = lat_ms
                best_plan = cand

        if best_plan is None:
            raise ValueError("Internal autotune failed: no candidate produced finite output.")
        self._selected_plan = best_plan
        best_bp = BackwardPassFactory.build(bk, best_plan)
        self._backward_pass = best_bp
        set_bp = getattr(self._lqoc, "set_backward_pass", None)
        if callable(set_bp):
            set_bp(best_bp)
        self._autotuned = True

    @property
    def selected_plan(self) -> TileSchedulePlan | None:
        return self._selected_plan

    @property
    def backward_pass(self) -> BackwardPassBlockElimination | None:
        return self._backward_pass

    def _stream(self, stream: CuteStreamLike | None) -> CuteStreamLike:
        if self._backend is not None:
            return self._backend.current_stream(stream)
        return 0 if stream is None else stream

    def step(
        self,
        formulation: ProblemFormulation,
        *,
        stream: CuteStreamLike,
    ) -> None:
        if formulation.batch_size != self._formulation.batch_size:
            raise ValueError(
                f"formulation batch_size {formulation.batch_size} != {self._formulation.batch_size}"
            )
        cu_stream = self._stream(stream)
        step = self._lqoc.compute_step(stream=cu_stream)
        self._lqoc.apply_step(step, 1.0, 1.0, stream=cu_stream)
        self._steps += 1
        metrics = self._lqoc.evaluate_current(stream=cu_stream)
        self._converged = self._lqoc.is_converged(metrics)
        res = self._lqoc.build_result(
            iterations=self._steps,
            converged=self._converged,
            metrics=metrics,
        )
        assert isinstance(res, OptimizationResult)
        self._last_result = res

    def solve_blocks(
        self,
        nodes: list[Any],
        edges: list[Any],
        *,
        primal_reg: float = 0.0,
        dual_reg: float = 0.0,
        stream: CuteStreamLike | None = None,
    ) -> tuple[list[tuple[Any, Any]], list[Any], Any, Any]:
        """Solve a heterogeneous or homogeneous block-KKT step via the planner-selected solver."""
        if self._backward_pass is None:
            bk = self._backend
            if bk is None:
                raise RuntimeError("LqOptimizer.solve_blocks requires a backend.")
            plan = (
                self._selected_plan
                if self._selected_plan is not None
                else ScheduleOptimizer.plan_graph(
                    HardwareSpec(), self._formulation, batch_size=self._spec.batch_size
                ).plan
            )
            self._backward_pass = BackwardPassFactory.build(
                bk, plan, precision_mode=self._precision_mode
            )
        return self._backward_pass.solve_blocks(
            nodes,
            edges,
            primal_reg=primal_reg,
            dual_reg=dual_reg,
            stream=stream,
        )

    def solve(
        self,
        *,
        stream: CuteStreamLike | None = None,
        autotune: bool | None = None,
    ) -> OptimizationResult:
        cu_stream = self._stream(stream)
        if autotune is True or (autotune is None and self._autotune):
            self._run_internal_autotune(cu_stream)
        glob = (
            self._globalization
            if self._globalization is not None
            else MeritBacktrackGlobalization()
        )
        res = glob.run(
            self._lqoc,
            max_iters=self._spec.max_sqp_iters,
            stream=cu_stream,
        )
        assert isinstance(res, OptimizationResult)
        self._last_result = res
        self._steps = res.metrics.iterations
        self._converged = res.is_converged()
        return res

    def result(self) -> OptimizationResult:
        if self._last_result is not None:
            return self._last_result
        cu_stream = self._stream(None)
        metrics = self._lqoc.evaluate_current(stream=cu_stream)
        res = self._lqoc.build_result(
            iterations=self._steps,
            converged=self._lqoc.is_converged(metrics),
            metrics=metrics,
        )
        assert isinstance(res, OptimizationResult)
        return res

    def best_control(self) -> CuteTensorLike:
        return self.result().primal

    def best_cost(self) -> CuteTensorLike:
        return self.result().cost

    def num_steps(self) -> int:
        return self._steps

    @property
    def gpu_kernel_launches(self) -> int:
        return self._lqoc.gpu_kernel_launches()

    @property
    def inspected_nodes(self) -> tuple[str, ...]:
        return self._lqoc.inspected_nodes()

    @property
    def reduced_nullspace_calls(self) -> int:
        return int(getattr(self._lqoc, "reduced_nullspace_calls", 0))

    @property
    def null_space_projection_calls(self) -> int:
        return int(getattr(self._lqoc, "null_space_projection_calls", 0))

    @property
    def last_proj_res(self) -> float:
        return float(getattr(self._lqoc, "last_proj_res", 0.0))

    @staticmethod
    def run_captured(
        cuda_stream: CudaStream,
        capture_fn: Callable[[CudaStream], None],
        *,
        iters: int,
        warmup_iters: int = 2,
        on_before_replay: Callable[[], None] | None = None,
        on_after_replay: Callable[[], float] | None = None,
    ) -> tuple[int, int, float]:
        """Capture and replay a zero-sync CUDA Graph via ``kCuteDSL.aot.CudaGraphRunner``.

        Returns ``(graph_replays, sync_calls_in_loop, elapsed_ms)``.
        """
        replays = 0
        sync_calls = 0
        elapsed_ms = 0.0
        with CudaGraphRunner(cuda_stream, warmup_iters=warmup_iters) as runner:
            runner.capture(capture_fn)
            if on_before_replay is not None:
                on_before_replay()
            for _ in range(iters):
                runner.replay(sync=False)
                replays += 1
            if on_after_replay is not None:
                elapsed_ms = float(on_after_replay())
        return replays, sync_calls, elapsed_ms

    @staticmethod
    def run_compiled(
        stage_func: object,
        cuda_stream: CudaStream,
        capture_fn: Callable[[CudaStream], None],
        *,
        iters: int,
        warmup_iters: int = 2,
        on_before_replay: Callable[[], None] | None = None,
        on_after_replay: Callable[[], float] | None = None,
    ) -> tuple[int, int, float]:
        """Fail-closed compiled hot-path entrypoint rejecting bare Python callbacks."""
        CompiledPipelineGuard.require_compiled_func(
            stage_func, name="LqOptimizer.run_compiled(stage_func)"
        )
        return LqOptimizer.run_captured(
            cuda_stream,
            capture_fn,
            iters=iters,
            warmup_iters=warmup_iters,
            on_before_replay=on_before_replay,
            on_after_replay=on_after_replay,
        )

    @staticmethod
    def solve_coupled_blocks(
        backend: BlockLinalgBackend,
        graph: OCPGraph,
        coupling_edge: OCPGraphEdge,
        nodes: list[NodeBlock],
        edges: list[EdgeBlock],
        *,
        equality: EqualityHandling | None = None,
        backward_pass: BackwardPassBlockElimination | None = None,
        primal_reg: float = 0.0,
        dual_reg: float = 0.0,
    ) -> tuple[list[tuple[Any, Any]], list[Any], Any, Any]:
        """Jointly solve a heterogeneous coupled ``OCPGraph`` over one unified block chain.

        ``edges`` MUST include both sub-formulations' internal dynamics edges and the real
        cross-subgraph ``coupling_edge`` ``EdgeBlock`` so the entire graph is solved together
        (never solved separately and concatenated).
        """
        if coupling_edge.src not in graph.nodes or coupling_edge.dst not in graph.nodes:
            raise ValueError(
                f"coupling_edge ({coupling_edge.src} -> {coupling_edge.dst}) not in OCPGraph"
            )
        if equality is not None:
            out: tuple[list[tuple[Any, Any]], list[Any], Any, Any] = equality.solve_step(
                backend,
                nodes,
                edges,
                primal_reg=primal_reg,
                dual_reg=dual_reg,
                backward_pass=backward_pass,
            )
            return out
        if backward_pass is None:
            raise ValueError("solve_coupled_blocks requires either equality or backward_pass.")
        bp_out: tuple[list[tuple[Any, Any]], list[Any], Any, Any] = backward_pass.solve_blocks(
            nodes,
            edges,
            primal_reg=primal_reg,
            dual_reg=dual_reg,
        )
        return bp_out


_VALID_HESSIAN_MODES: frozenset[str] = frozenset({"gauss_newton", "exact"})
_VALID_PRECISION_MODES: frozenset[str] = frozenset({"fp64", "fp32", "mixed_fp32_ir"})
_SX_CACHE: dict[tuple[int, str, int], Any] = {}
_CASADI_TYPES_CACHE: dict[str, Any] = {}


class _CasadiHelper(ContractBase):
    """Fail-closed lazy loader for optional ``casadi`` (mirrors ``moto_cutedsl.symbolic``)."""

    @staticmethod
    def has_casadi() -> bool:
        if "available" in _CASADI_TYPES_CACHE:
            return bool(_CASADI_TYPES_CACHE["available"])
        imp: Any = __import__("importlib.util", fromlist=["find_spec"])
        avail = imp.find_spec("casadi") is not None
        _CASADI_TYPES_CACHE["available"] = avail
        return avail

    @staticmethod
    def casadi() -> Any:
        if not _CasadiHelper.has_casadi():
            raise ImportError(
                "Optional dependency 'casadi' is required for symbolic FactorGraph expressions. "
                "Install with: uv pip install casadi."
            )
        return __import__("casadi")

    @staticmethod
    def _sx_new(klass: Any, *_args: Any, **_kwargs: Any) -> Any:
        ca = _CasadiHelper.casadi()
        return ca.SX.__new__(klass)

    @staticmethod
    def _cfv_init(
        obj: Any,
        name: str,
        index: int,
        dim: int,
        dims: tuple[int, ...] = (),
        fields: tuple[tuple[str, int, int], ...] = (),
    ) -> None:
        ca = _CasadiHelper.casadi()
        sym = ca.SX.sym(name, dim)
        ca.SX.__init__(obj, sym)
        object.__setattr__(obj, "name", name)
        object.__setattr__(obj, "index", index)
        object.__setattr__(obj, "dim", dim)
        object.__setattr__(obj, "dims", dims)
        object.__setattr__(obj, "fields", fields)
        _SX_CACHE[(index, name, dim)] = sym

    @staticmethod
    def _cfv_getattr(obj: Any, attr: str) -> Any:
        if attr.startswith("_"):
            raise AttributeError(attr)
        fields = object.__getattribute__(obj, "fields")
        for fname, start, stop in fields:
            if fname == attr:
                ca = _CasadiHelper.casadi()
                slc_sx = ca.SX.__getitem__(obj, slice(start, stop))
                return _CasadiHelper.make_field_var(obj, fname, start, stop, slc_sx)
        raise AttributeError(attr)

    @staticmethod
    def _cfv_getitem(obj: Any, key: Any) -> Any:
        ca = _CasadiHelper.casadi()
        if isinstance(key, str):
            f = FactorVar.__getitem__(obj, key)
            slc_sx = ca.SX.__getitem__(obj, slice(f.start, f.stop))
            return _CasadiHelper.make_field_var(obj, f.field, f.start, f.stop, slc_sx)
        return ca.SX.__getitem__(obj, key)

    @staticmethod
    def _cfv_eq(obj: Any, other: Any) -> Any:
        if isinstance(other, FactorVar):
            return obj.name == other.name and obj.index == other.index and obj.dim == other.dim
        ca = _CasadiHelper.casadi()
        if isinstance(other, (ca.SX, ca.DM)):
            return ca.SX.__eq__(obj, other)
        return FactorVar.__eq__(obj, other)

    @staticmethod
    def _cfv_t(obj: Any) -> Any:
        ca = _CasadiHelper.casadi()
        return _CasadiHelper.make_transpose(obj, ca.SX.T.fget(obj), 1.0)

    @staticmethod
    def _cfv_rmatmul(obj: Any, other: Any) -> Any:
        ca = _CasadiHelper.casadi()
        if isinstance(other, (ca.SX, ca.DM)):
            return ca.SX.__rmatmul__(obj, other)
        return FactorVar.__rmatmul__(obj, other)

    @staticmethod
    def _cfv_add(obj: Any, other: Any) -> Any:
        ca = _CasadiHelper.casadi()
        if isinstance(other, (ca.SX, ca.DM, int, float)):
            return ca.SX.__add__(obj, other)
        return FactorVar.__add__(obj, other)

    @staticmethod
    def _cfv_sub(obj: Any, other: Any) -> Any:
        ca = _CasadiHelper.casadi()
        if isinstance(other, (ca.SX, ca.DM, int, float)):
            return ca.SX.__sub__(obj, other)
        return FactorVar.__sub__(obj, other)

    @staticmethod
    def _cfv_neg(obj: Any) -> Any:
        ca = _CasadiHelper.casadi()
        return ca.SX.__neg__(obj)

    @staticmethod
    def _cfv_hash(obj: Any) -> int:
        return hash((obj.name, obj.index, obj.dim))

    @staticmethod
    def _cfv_sx(obj: Any) -> Any:
        return obj

    @staticmethod
    def _cfield_init(
        obj: Any,
        owner: Any,
        field: str,
        start: int,
        stop: int,
        sx_slice: Any,
    ) -> None:
        ca = _CasadiHelper.casadi()
        ca.SX.__init__(obj, sx_slice)
        object.__setattr__(obj, "owner", owner)
        object.__setattr__(obj, "field", field)
        object.__setattr__(obj, "start", start)
        object.__setattr__(obj, "stop", stop)

    @staticmethod
    def _cfield_hash(obj: Any) -> int:
        return hash((obj.owner.name, obj.field, obj.start, obj.stop))

    @staticmethod
    def _cfield_sx(obj: Any) -> Any:
        return obj

    @staticmethod
    def _ct_init(obj: Any, var_a: Any, sx_t: Any, coeff: float = 1.0) -> None:
        ca = _CasadiHelper.casadi()
        ca.SX.__init__(obj, sx_t)
        _FactorTranspose.__init__(obj, var_a, coeff=coeff)

    @staticmethod
    def _ct_matmul(obj: Any, other: Any) -> Any:
        ca = _CasadiHelper.casadi()
        if isinstance(other, (ca.SX, ca.DM)):
            return ca.SX.__matmul__(obj, other)
        return _FactorTranspose.__matmul__(obj, other)

    @staticmethod
    def _ensure_types() -> tuple[Any, Any, Any]:
        cached = _CASADI_TYPES_CACHE.get("classes")
        if cached is not None:
            return cached  # type: ignore[no-any-return]
        ca = _CasadiHelper.casadi()
        cfv_cls = type(
            "_CasadiFactorVar",
            (FactorVar, ca.SX),
            {
                "__new__": _CasadiHelper._sx_new,
                "__init__": _CasadiHelper._cfv_init,
                "__getattr__": _CasadiHelper._cfv_getattr,
                "__getitem__": _CasadiHelper._cfv_getitem,
                "__eq__": _CasadiHelper._cfv_eq,
                "__rmatmul__": _CasadiHelper._cfv_rmatmul,
                "__add__": _CasadiHelper._cfv_add,
                "__sub__": _CasadiHelper._cfv_sub,
                "__neg__": _CasadiHelper._cfv_neg,
                "__hash__": _CasadiHelper._cfv_hash,
                "T": property(_CasadiHelper._cfv_t),
                "sx": _CasadiHelper._cfv_sx,
                "casadi": _CasadiHelper._cfv_sx,
            },
        )
        cfield_cls = type(
            "_CasadiFieldVar",
            (FactorFieldVar, ca.SX),
            {
                "__new__": _CasadiHelper._sx_new,
                "__init__": _CasadiHelper._cfield_init,
                "__hash__": _CasadiHelper._cfield_hash,
                "sx": _CasadiHelper._cfield_sx,
                "casadi": _CasadiHelper._cfield_sx,
            },
        )
        ct_cls = type(
            "_CasadiFactorTranspose",
            (_FactorTranspose, ca.SX),
            {
                "__new__": _CasadiHelper._sx_new,
                "__init__": _CasadiHelper._ct_init,
                "__matmul__": _CasadiHelper._ct_matmul,
            },
        )
        bundle = (cfv_cls, cfield_cls, ct_cls)
        _CASADI_TYPES_CACHE["classes"] = bundle
        return bundle

    @staticmethod
    def make_var(
        name: str,
        index: int,
        dim: int,
        fields: tuple[tuple[str, int, int], ...] = (),
    ) -> FactorVar:
        if not _CasadiHelper.has_casadi():
            return FactorVar(name=name, index=index, dim=dim, fields=fields)
        cfv_cls, _, _ = _CasadiHelper._ensure_types()
        return cfv_cls(name, index, dim, (), fields)  # type: ignore[no-any-return]

    @staticmethod
    def make_field_var(
        owner: Any,
        field: str,
        start: int,
        stop: int,
        sx_slice: Any,
    ) -> Any:
        _, cfield_cls, _ = _CasadiHelper._ensure_types()
        return cfield_cls(owner, field, start, stop, sx_slice)

    @staticmethod
    def make_transpose(var_a: Any, sx_t: Any, coeff: float = 1.0) -> Any:
        _, _, ct_cls = _CasadiHelper._ensure_types()
        return ct_cls(var_a, sx_t, coeff)

    @staticmethod
    def is_casadi_expr(obj: object) -> bool:
        tname = type(obj).__module__
        return tname.startswith("casadi") and hasattr(obj, "is_scalar")

    @staticmethod
    def unwrap_eq_residual(expr: Any) -> Any:
        """Convert ``lhs == rhs`` CasADi relational SX into residual ``lhs - rhs``."""
        ca = _CasadiHelper.casadi()
        if hasattr(expr, "is_op") and expr.is_scalar() and expr.is_op(ca.OP_EQ):
            return expr.dep(0) - expr.dep(1)
        return expr

    @staticmethod
    def normalize_spec(
        init_or_dim: int | VariableSpec | Any | None,
        subfields: dict[str, int] | None = None,
    ) -> tuple[int, tuple[tuple[str, int, int], ...]]:
        """Infer variable dim & named subfield layout from int, VariableSpec, tensor, or kwargs."""
        if subfields:
            return _CasadiHelper.normalize_fields(
                int(init_or_dim) if isinstance(init_or_dim, int) else None, subfields
            )
        if isinstance(init_or_dim, int):
            return _CasadiHelper.normalize_fields(init_or_dim, None)
        if isinstance(init_or_dim, VariableSpec):
            dim = 1
            for s in init_or_dim.shape:
                dim *= int(s)
            return _CasadiHelper.normalize_fields(dim, None)
        shape = getattr(init_or_dim, "shape", None)
        if shape is not None and len(shape) >= 1:
            return _CasadiHelper.normalize_fields(int(shape[-1]), None)
        raise ValueError(
            "Provide either an int dim, VariableSpec, tensor x0, or subfield kwargs "
            "(e.g. g.sym('x', q=29, v=29))."
        )

    @staticmethod
    def normalize_fields(
        dim: int | None,
        fields: dict[str, int] | None,
    ) -> tuple[int, tuple[tuple[str, int, int], ...]]:
        if fields is None:
            if dim is None or dim <= 0:
                raise ValueError(f"Variable dimension must be positive, got {dim}.")
            return dim, ()
        if not fields:
            raise ValueError("fields mapping must be non-empty when provided.")
        layout: list[tuple[str, int, int]] = []
        off = 0
        for fname, fdim in fields.items():
            if int(fdim) <= 0:
                raise ValueError(f"Field {fname!r} dimension must be positive, got {fdim}.")
            layout.append((fname, off, off + int(fdim)))
            off += int(fdim)
        if dim is not None and int(dim) != off:
            raise ValueError(f"dim={dim} does not match sum(fields.values())={off}.")
        return off, tuple(layout)

    @staticmethod
    def lookup_field(
        fields: tuple[tuple[str, int, int], ...],
        field_name: str,
    ) -> tuple[int, int]:
        for name, start, stop in fields:
            if name == field_name:
                return start, stop
        valid = [n for n, _, _ in fields]
        raise KeyError(f"Unknown field {field_name!r}; available fields: {valid}.")


@dataclass(frozen=True)
class SolverConfig(ContractBase):
    """User-facing solver tolerances, regularization, Hessian mode, and strategy presets."""

    default_hessian: str = "gauss_newton"
    tol: float = 1e-5
    eq_tol: float = 1e-5
    stat_tol: float = 1e-6
    max_iters: int = 20
    primal_reg: float = 0.0
    dual_reg: float = 0.0
    ir_iters: int = 1
    precision_mode: str = "mixed_fp32_ir"
    constraint_handling: ConstraintHandlingSpec | None = None
    globalization: Globalization | None = None
    rollout: ForwardRollout | None = None

    def __post_init__(self) -> None:
        if self.default_hessian not in _VALID_HESSIAN_MODES:
            raise ValueError(
                f"Invalid default_hessian={self.default_hessian!r}; "
                f"expected one of {sorted(_VALID_HESSIAN_MODES)}."
            )
        if self.precision_mode not in _VALID_PRECISION_MODES:
            raise ValueError(
                f"Invalid precision_mode={self.precision_mode!r}; "
                f"expected one of {sorted(_VALID_PRECISION_MODES)}."
            )
        ch_val: Any = self.constraint_handling
        if ch_val is not None and not isinstance(ch_val, ConstraintHandlingSpec):
            raise TypeError(
                "constraint_handling must be ConstraintHandlingSpec or None, "
                f"got {type(ch_val).__name__}."
            )
        gl_val: Any = self.globalization
        if gl_val is not None and not isinstance(gl_val, Globalization):
            raise TypeError(
                "globalization must be a Globalization instance or None, "
                f"got {type(gl_val).__name__}."
            )
        ro_val: Any = self.rollout
        if ro_val is not None and not isinstance(ro_val, ForwardRollout):
            raise TypeError(
                f"rollout must be a ForwardRollout instance or None, got {type(ro_val).__name__}."
            )
        if self.tol <= 0.0 or self.eq_tol <= 0.0 or self.stat_tol <= 0.0:
            raise ValueError("SolverConfig tolerances (tol, eq_tol, stat_tol) must be positive.")
        if self.max_iters <= 0:
            raise ValueError(f"max_iters must be positive, got {self.max_iters}.")
        if self.primal_reg < 0.0 or self.dual_reg < 0.0:
            raise ValueError("primal_reg and dual_reg must be non-negative.")
        if self.ir_iters < 0:
            raise ValueError(f"ir_iters must be non-negative, got {self.ir_iters}.")


@dataclass(frozen=True)
class _FactorTerm(ContractBase):
    """Atomic algebraic term inside a :class:`FactorExpr`."""

    kind: str  # "quad" | "pair" | "lin" | "aff" | "const"
    var_a: Any = None
    var_b: Any = None
    data: Any = None
    coeff: float = 1.0


@dataclass(frozen=True)
class FactorNode(ContractBase):
    """First-class factor node in a :class:`FactorGraph`."""

    name: str
    kind: str  # "cost" | "equality" | "inequality"
    hessian_mode: str | None
    variables: tuple[FactorVar, ...]
    is_symbolic: bool = False
    handling: Any = None


@dataclass(frozen=True)
class FactorConstraint(ContractBase):
    """Declarative constraint handle (``sol.dual(c)``, ``sol[c]``, ``sol.residual(c)``)."""

    expr: FactorExpr
    kind: str  # "eq" | "le" | "ge"
    name: str = ""
    hessian_mode: str | None = None
    node: FactorNode | None = None
    symbolic_expr: Any = None
    handling: Any = None


class FactorExpr(ContractBase):
    """Pure algebraic expression AST over :class:`FactorVar` and :class:`FactorVarSlice`."""

    def __init__(self, terms: tuple[_FactorTerm, ...]) -> None:
        super().__init__()
        self._terms = terms

    @property
    def terms(self) -> tuple[_FactorTerm, ...]:
        return self._terms

    def _scale(self, s: float) -> FactorExpr:
        return FactorExpr(
            tuple(
                _FactorTerm(
                    kind=t.kind,
                    var_a=t.var_a,
                    var_b=t.var_b,
                    data=t.data,
                    coeff=t.coeff * s,
                )
                for t in self._terms
            )
        )

    def __mul__(self, other: object) -> FactorExpr:
        if isinstance(other, (int, float)):
            return self._scale(float(other))
        return NotImplemented

    def __rmul__(self, other: object) -> FactorExpr:
        if isinstance(other, (int, float)):
            return self._scale(float(other))
        return NotImplemented

    def __neg__(self) -> FactorExpr:
        return self._scale(-1.0)

    def __add__(self, other: object) -> FactorExpr:
        if isinstance(other, FactorExpr):
            return FactorExpr(self._terms + other._terms)
        if isinstance(other, (FactorVar, FactorVarSlice)):
            return FactorExpr(
                (*self._terms, _FactorTerm(kind="aff", var_a=other, data=None, coeff=1.0))
            )
        if isinstance(other, FactorVarSeq):
            return FactorExpr(
                (*self._terms, _FactorTerm(kind="aff", var_a=other[:], data=None, coeff=1.0))
            )
        return FactorExpr((*self._terms, _FactorTerm(kind="const", data=other, coeff=1.0)))

    def __radd__(self, other: object) -> FactorExpr:
        if isinstance(other, (int, float)) and other == 0:
            return self
        return self.__add__(other)

    def __sub__(self, other: object) -> FactorExpr:
        if isinstance(other, FactorExpr):
            return FactorExpr(self._terms + other._scale(-1.0)._terms)
        if isinstance(other, (FactorVar, FactorVarSlice)):
            return FactorExpr(
                (*self._terms, _FactorTerm(kind="aff", var_a=other, data=None, coeff=-1.0))
            )
        if isinstance(other, FactorVarSeq):
            return FactorExpr(
                (*self._terms, _FactorTerm(kind="aff", var_a=other[:], data=None, coeff=-1.0))
            )
        return FactorExpr((*self._terms, _FactorTerm(kind="const", data=other, coeff=-1.0)))

    def __rsub__(self, other: object) -> FactorExpr:
        return self._scale(-1.0).__add__(other)

    def __eq__(self, other: object) -> FactorConstraint:  # type: ignore[override]
        diff = self.__sub__(other) if not (isinstance(other, (int, float)) and other == 0) else self
        return FactorConstraint(expr=diff, kind="eq")

    def __le__(self, other: object) -> FactorConstraint:
        diff = self.__sub__(other) if not (isinstance(other, (int, float)) and other == 0) else self
        return FactorConstraint(expr=diff, kind="le")

    def __ge__(self, other: object) -> FactorConstraint:
        diff = self.__sub__(other) if not (isinstance(other, (int, float)) and other == 0) else self
        return FactorConstraint(expr=diff, kind="ge")


class _FactorRowExpr(ContractBase):
    """Intermediate row expression ``v.T @ M`` awaiting ``@ v2``."""

    def __init__(self, var_a: FactorVar | FactorVarSlice, mat: Any, coeff: float = 1.0) -> None:
        super().__init__()
        self._var_a = var_a
        self._mat = mat
        self._coeff = coeff

    def __mul__(self, other: object) -> _FactorRowExpr:
        if isinstance(other, (int, float)):
            return _FactorRowExpr(self._var_a, self._mat, self._coeff * float(other))
        return NotImplemented

    def __rmul__(self, other: object) -> _FactorRowExpr:
        return self.__mul__(other)

    def __neg__(self) -> _FactorRowExpr:
        return _FactorRowExpr(self._var_a, self._mat, -self._coeff)

    def __matmul__(self, other: object) -> FactorExpr:
        if isinstance(other, FactorVarSeq):
            other = other[:]
        if isinstance(other, (FactorVar, FactorVarSlice)):
            same = (
                isinstance(self._var_a, FactorVar)
                and isinstance(other, FactorVar)
                and self._var_a.name == other.name
                and self._var_a.index == other.index
            ) or (
                isinstance(self._var_a, FactorVarSlice)
                and isinstance(other, FactorVarSlice)
                and self._var_a.seq_name == other.seq_name
                and self._var_a.start == other.start
                and self._var_a.stop == other.stop
            )
            if same:
                return FactorExpr(
                    (
                        _FactorTerm(
                            kind="quad", var_a=self._var_a, data=self._mat, coeff=self._coeff
                        ),
                    )
                )
            return FactorExpr(
                (
                    _FactorTerm(
                        kind="pair",
                        var_a=self._var_a,
                        var_b=other,
                        data=self._mat,
                        coeff=self._coeff,
                    ),
                )
            )
        return NotImplemented


class _FactorTranspose(ContractBase):
    """Transpose handle ``v.T`` supporting ``0.5 * v.T @ H @ v`` and ``v.T @ b``."""

    def __init__(self, var_a: FactorVar | FactorVarSlice, coeff: float = 1.0) -> None:
        super().__init__()
        self._var_a = var_a
        self._coeff = coeff

    def __mul__(self, other: object) -> _FactorTranspose:
        if isinstance(other, (int, float)):
            return _FactorTranspose(self._var_a, self._coeff * float(other))
        return NotImplemented

    def __rmul__(self, other: object) -> _FactorTranspose:
        return self.__mul__(other)

    def __neg__(self) -> _FactorTranspose:
        return _FactorTranspose(self._var_a, -self._coeff)

    def __matmul__(self, other: object) -> _FactorRowExpr | FactorExpr:
        shape = getattr(other, "shape", None)
        if shape is not None:
            nd = len(shape)
            if (
                nd == 1
                or (nd == 2 and (int(shape[1]) == 1 or int(shape[0]) != int(shape[1])))
                or (nd == 3 and int(shape[2]) == 1)
            ):
                return FactorExpr(
                    (_FactorTerm(kind="lin", var_a=self._var_a, data=other, coeff=self._coeff),)
                )
        return _FactorRowExpr(self._var_a, other, coeff=self._coeff)


@dataclass(frozen=True)
class FactorFieldVar(ContractBase):
    """Named sub-field slice handle (e.g. ``x["q"]``, ``xs[5]["v"]``, ``xs[:-1]["q"]``)."""

    owner: FactorVar | FactorVarSlice
    field: str
    start: int
    stop: int

    @property
    def dim(self) -> int:
        return self.stop - self.start

    def sx(self) -> Any:
        if not isinstance(self.owner, FactorVar):
            raise ValueError("CasADi .sx() is supported on single FactorVar fields, not slices.")
        return self.owner.sx()[self.start : self.stop]

    def casadi(self) -> Any:
        return self.sx()


@dataclass(frozen=True)
class FactorVar(ContractBase):
    """Typed algebraic variable handle inside a :class:`FactorGraph`."""

    name: str
    index: int
    dim: int
    dims: tuple[int, ...] = ()
    fields: tuple[tuple[str, int, int], ...] = ()

    def sx(self) -> Any:
        """Return cached CasADi ``SX.sym(name, dim)`` symbol for this variable."""
        key = (self.index, self.name, self.dim)
        sym = _SX_CACHE.get(key)
        if sym is None:
            ca = _CasadiHelper.casadi()
            sym = ca.SX.sym(self.name, self.dim)
            _SX_CACHE[key] = sym
        return sym

    def casadi(self) -> Any:
        return self.sx()

    def __getattr__(self, attr: str) -> FactorFieldVar:
        if attr.startswith("_"):
            raise AttributeError(attr)
        for fname, start, stop in self.fields:
            if fname == attr:
                return FactorFieldVar(owner=self, field=fname, start=start, stop=stop)
        raise AttributeError(attr)

    def __getitem__(self, field_name: str) -> FactorFieldVar:
        start, stop = _CasadiHelper.lookup_field(self.fields, field_name)
        return FactorFieldVar(owner=self, field=field_name, start=start, stop=stop)

    @property
    def T(self) -> _FactorTranspose:
        return _FactorTranspose(self)

    def __rmatmul__(self, other: object) -> FactorExpr:
        return FactorExpr((_FactorTerm(kind="aff", var_a=self, data=other, coeff=1.0),))

    def __add__(self, other: object) -> FactorExpr:
        return FactorExpr((_FactorTerm(kind="aff", var_a=self, data=None, coeff=1.0),)) + other

    def __sub__(self, other: object) -> FactorExpr:
        return FactorExpr((_FactorTerm(kind="aff", var_a=self, data=None, coeff=1.0),)) - other

    def __neg__(self) -> FactorExpr:
        return FactorExpr((_FactorTerm(kind="aff", var_a=self, data=None, coeff=-1.0),))

    def __eq__(self, other: object) -> FactorConstraint:  # type: ignore[override]
        return FactorExpr((_FactorTerm(kind="aff", var_a=self, data=None, coeff=1.0),)) == other

    def __le__(self, other: object) -> FactorConstraint:
        return FactorExpr((_FactorTerm(kind="aff", var_a=self, data=None, coeff=1.0),)) <= other

    def __ge__(self, other: object) -> FactorConstraint:
        return FactorExpr((_FactorTerm(kind="aff", var_a=self, data=None, coeff=1.0),)) >= other


@dataclass(frozen=True)
class FactorVarSlice(ContractBase):
    """Vectorized slice handle over a :class:`FactorVarSeq` (zero Python stage loops)."""

    seq_name: str
    start: int
    stop: int
    dim: int
    fields: tuple[tuple[str, int, int], ...] = ()

    @property
    def length(self) -> int:
        return self.stop - self.start

    def __getattr__(self, attr: str) -> FactorFieldVar:
        if attr.startswith("_"):
            raise AttributeError(attr)
        for fname, f_start, f_stop in self.fields:
            if fname == attr:
                return FactorFieldVar(owner=self, field=fname, start=f_start, stop=f_stop)
        raise AttributeError(attr)

    def __getitem__(self, field_name: str) -> FactorFieldVar:
        f_start, f_stop = _CasadiHelper.lookup_field(self.fields, field_name)
        return FactorFieldVar(owner=self, field=field_name, start=f_start, stop=f_stop)

    @property
    def T(self) -> _FactorTranspose:
        return _FactorTranspose(self)

    def __rmatmul__(self, other: object) -> FactorExpr:
        return FactorExpr((_FactorTerm(kind="aff", var_a=self, data=other, coeff=1.0),))

    def __add__(self, other: object) -> FactorExpr:
        return FactorExpr((_FactorTerm(kind="aff", var_a=self, data=None, coeff=1.0),)) + other

    def __sub__(self, other: object) -> FactorExpr:
        return FactorExpr((_FactorTerm(kind="aff", var_a=self, data=None, coeff=1.0),)) - other

    def __eq__(self, other: object) -> FactorConstraint:  # type: ignore[override]
        return FactorExpr((_FactorTerm(kind="aff", var_a=self, data=None, coeff=1.0),)) == other


class FactorVarSeq(ContractBase):
    """Sequence of homogeneous variables declared via :meth:`FactorGraph.vars`."""

    def __init__(
        self,
        name: str,
        items: tuple[FactorVar, ...],
        dim: int,
        fields: tuple[tuple[str, int, int], ...] = (),
    ) -> None:
        super().__init__()
        self._name = name
        self._items = items
        self._dim = dim
        self._fields = fields

    @property
    def name(self) -> str:
        return self._name

    @property
    def dim(self) -> int:
        return self._dim

    @property
    def fields(self) -> tuple[tuple[str, int, int], ...]:
        return self._fields

    def __len__(self) -> int:
        return len(self._items)

    def __getattr__(self, attr: str) -> FactorFieldVar:
        if attr.startswith("_"):
            raise AttributeError(attr)
        for fname, f_start, f_stop in self._fields:
            if fname == attr:
                return FactorFieldVar(owner=self[:], field=fname, start=f_start, stop=f_stop)
        raise AttributeError(attr)

    def __getitem__(self, key: int | slice | str) -> Any:
        if isinstance(key, str):
            return self[:][key]
        if isinstance(key, slice):
            start, stop, step = key.indices(len(self._items))
            if step != 1:
                raise ValueError("FactorVarSeq slicing only supports step=1.")
            return FactorVarSlice(
                seq_name=self._name,
                start=start,
                stop=stop,
                dim=self._dim,
                fields=self._fields,
            )
        return self._items[key]

    @property
    def T(self) -> _FactorTranspose:
        return _FactorTranspose(self[:])

    def __rmatmul__(self, other: object) -> FactorExpr:
        return FactorExpr((_FactorTerm(kind="aff", var_a=self[:], data=other, coeff=1.0),))

    def __add__(self, other: object) -> FactorExpr:
        return FactorExpr((_FactorTerm(kind="aff", var_a=self[:], data=None, coeff=1.0),)) + other

    def __sub__(self, other: object) -> FactorExpr:
        return FactorExpr((_FactorTerm(kind="aff", var_a=self[:], data=None, coeff=1.0),)) - other

    def __eq__(self, other: object) -> FactorConstraint:  # type: ignore[override]
        return FactorExpr((_FactorTerm(kind="aff", var_a=self[:], data=None, coeff=1.0),)) == other


class FactorSolution(ContractBase):
    """Unified solution container with symbolic field, ``StateView``, dual, and residual lookup."""

    def __init__(
        self,
        *,
        values: dict[str, Any],
        index_map: dict[int, str],
        plan: ExecutionDispatchPlan,
        topology: str,
        x: Any = None,
        u: Any = None,
        lam: Any = None,
        duals: dict[str, Any] | None = None,
        residuals: dict[str, Any] | None = None,
        converged: bool = True,
        iterations: int = 1,
        max_eq_residual: float = 0.0,
        max_stat_residual: float = 0.0,
    ) -> None:
        super().__init__()
        self._values = values
        self._index_map = index_map
        self._plan = plan
        self._topology = topology
        self._x = x
        self._u = u
        self._lam = lam
        self._duals: dict[str, Any] = dict(duals) if duals is not None else {}
        self._residuals: dict[str, Any] = dict(residuals) if residuals is not None else {}
        self._converged = converged
        self._iterations = iterations
        self._max_eq_residual = max_eq_residual
        self._max_stat_residual = max_stat_residual

    @property
    def plan(self) -> ExecutionDispatchPlan:
        return self._plan

    @property
    def topology(self) -> str:
        return self._topology

    @property
    def x(self) -> Any:
        return self._x

    @property
    def u(self) -> Any:
        return self._u

    @property
    def lam(self) -> Any:
        return self._lam

    @property
    def converged(self) -> bool:
        return self._converged

    @property
    def iterations(self) -> int:
        return self._iterations

    @property
    def max_eq_residual(self) -> float:
        return self._max_eq_residual

    @property
    def max_stat_residual(self) -> float:
        return self._max_stat_residual

    def state_view(self, var: FactorVar | FactorVarSeq) -> StateView:
        """Return a :class:`StateView` bound directly to the solved flat tensor for ``var``."""
        if not var.fields:
            raise ValueError(f"Variable {var.name!r} has no named fields; pass kwargs like q=29.")
        specs = tuple(
            VariableSpec(name=fname, shape=(stop - start,)) for fname, start, stop in var.fields
        )
        return StateView.from_flat(specs, self._values[var.name])

    def node_state_view(self, node: FactorNode | str) -> StateView:
        """Return a Moto-style :class:`StateView` over variables grouped in ``g.add_node(...)``."""
        if isinstance(node, FactorNode):
            specs = tuple(VariableSpec(name=v.name, shape=(v.dim,)) for v in node.variables)
            sv = StateView(specs)
            for v in node.variables:
                sv[v.name] = self._values[v.name]
            return sv
        raise ValueError(f"Pass the FactorNode handle returned by g.add_node(...), got {node!r}.")

    def dual(self, constraint: FactorConstraint | str) -> Any:
        """Return Lagrange multiplier ``lambda`` for a declared constraint handle or name."""
        key = constraint.name if isinstance(constraint, FactorConstraint) else constraint
        if key not in self._duals:
            raise KeyError(f"No dual recorded for constraint {key!r}.")
        return self._duals[key]

    def residual(self, constraint: FactorConstraint | str) -> Any:
        """Return evaluated residual for a declared constraint handle or name."""
        key = constraint.name if isinstance(constraint, FactorConstraint) else constraint
        if key not in self._residuals:
            raise KeyError(f"No residual recorded for constraint {key!r}.")
        return self._residuals[key]

    def get(
        self,
        key: Any,
        sub: Any = None,
    ) -> Any:
        """Moto-style handle retrieval: ``sol.get(x)``, ``sol.get(x.q)``, ``sol.get(node, x)``."""
        if sub is not None:
            return self[(key, sub)]
        return self[key]

    def __call__(self, key: Any, sub: Any = None) -> Any:
        """Moto-style callable retrieval: ``sol(x)``, ``sol(x.q)``, ``sol(c)``."""
        return self.get(key, sub)

    def __getitem__(
        self,
        key: FactorVar
        | FactorVarSeq
        | FactorVarSlice
        | FactorFieldVar
        | FactorConstraint
        | tuple[Any, Any]
        | str
        | int,
    ) -> Any:
        if isinstance(key, tuple) and len(key) == 2:
            node_k, var_k = key
            if isinstance(node_k, FactorNode):
                return self[var_k]
            if isinstance(node_k, FactorVarSeq) and isinstance(var_k, int):
                return self._values[node_k.name][:, var_k]
            base = self[var_k]
            return base[:, node_k] if isinstance(node_k, int) else base
        if isinstance(key, FactorConstraint):
            return self.dual(key)
        if isinstance(key, FactorFieldVar):
            base = self[key.owner]
            if isinstance(base, list):
                return base[key.start : key.stop]
            return base[..., key.start : key.stop]
        if isinstance(key, FactorVarSlice):
            return self._values[key.seq_name][:, key.start : key.stop]
        if isinstance(key, (FactorVar, FactorVarSeq)):
            return self._values[key.name]
        if isinstance(key, str):
            return self._values[key]
        return self._values[self._index_map[key]]


class FactorGraph(ContractBase):
    """Pure declarative ``minimize`` + ``subject_to`` Factor Graph API with traversal & CasADi."""

    def __init__(self, name: str = "factor_graph", *, batch_size: int = 1) -> None:
        super().__init__()
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}.")
        self._name = name
        self._batch_size = batch_size
        self._vars: list[FactorVar] = []
        self._var_by_name: dict[str, FactorVar] = {}
        self._seqs: dict[str, FactorVarSeq] = {}
        self._objectives: list[FactorExpr] = []
        self._symbolic_objectives: list[tuple[FactorNode, Any, bool]] = []
        self._constraints: list[FactorConstraint] = []
        self._factors: list[FactorNode] = []
        self._adj: dict[str, list[str]] = {}
        self._incident: dict[str, list[FactorNode]] = {}

    @property
    def name(self) -> str:
        return self._name

    @property
    def batch_size(self) -> int:
        return self._batch_size

    @property
    def declared_vars(self) -> tuple[FactorVar, ...]:
        return tuple(self._vars)

    @property
    def nodes(self) -> tuple[FactorVar, ...]:
        return tuple(self._vars)

    @property
    def factors(self) -> tuple[FactorNode, ...]:
        return tuple(self._factors)

    @property
    def constraint_handlers(self) -> dict[str, Any]:
        """Return mapping of constraint names to their explicitly attached handling strategy."""
        return {c.name: c.handling for c in self._constraints if c.handling is not None}

    @property
    def edges(self) -> tuple[tuple[FactorVar, FactorVar], ...]:
        seen: set[tuple[int, int]] = set()
        out: list[tuple[FactorVar, FactorVar]] = []
        for fn in self._factors:
            vlist = fn.variables
            for i in range(len(vlist)):
                for j in range(i + 1, len(vlist)):
                    a, b = vlist[i], vlist[j]
                    key = (min(a.index, b.index), max(a.index, b.index))
                    if key not in seen:
                        seen.add(key)
                        out.append((self._vars[key[0]], self._vars[key[1]]))
        return tuple(out)

    @property
    def declared_seqs(self) -> dict[str, FactorVarSeq]:
        return dict(self._seqs)

    @property
    def objectives(self) -> tuple[FactorExpr, ...]:
        return tuple(self._objectives)

    @property
    def symbolic_objectives(self) -> tuple[tuple[FactorNode, Any, bool], ...]:
        return tuple(self._symbolic_objectives)

    @property
    def constraints(self) -> tuple[FactorConstraint, ...]:
        return tuple(self._constraints)

    def __len__(self) -> int:
        return len(self._vars)

    def __iter__(self) -> Any:
        return iter(self._vars)

    def __contains__(self, item: object) -> bool:
        if isinstance(item, FactorVar):
            return item.name in self._var_by_name
        if isinstance(item, str):
            return item in self._var_by_name or item in self._seqs
        return False

    def __getitem__(self, name: str) -> Any:
        if name in self._var_by_name:
            return self._var_by_name[name]
        if name in self._seqs:
            return self._seqs[name]
        raise KeyError(f"Unknown variable {name!r} in FactorGraph {self._name!r}.")

    def _register_factor(self, node: FactorNode) -> None:
        self._factors.append(node)
        for v in node.variables:
            self._incident[v.name].append(node)
        vnames = [v.name for v in node.variables]
        for i in range(len(vnames)):
            for j in range(i + 1, len(vnames)):
                a, b = vnames[i], vnames[j]
                if b not in self._adj[a]:
                    self._adj[a].append(b)
                if a not in self._adj[b]:
                    self._adj[b].append(a)

    def _resolve_var_ref(self, ref: Any) -> tuple[FactorVar, ...]:
        if isinstance(ref, FactorVar):
            return (ref,)
        if isinstance(ref, FactorVarSlice):
            seq = self._seqs[ref.seq_name]
            return tuple(seq[i] for i in range(ref.start, ref.stop))
        if isinstance(ref, FactorVarSeq):
            return tuple(ref[i] for i in range(len(ref)))
        return ()

    def _collect_expr_vars(self, expr: FactorExpr) -> tuple[FactorVar, ...]:
        seen: dict[int, FactorVar] = {}
        for t in expr.terms:
            for v in self._resolve_var_ref(t.var_a):
                seen[v.index] = v
            for v in self._resolve_var_ref(t.var_b):
                seen[v.index] = v
        return tuple(seen[k] for k in sorted(seen))

    def _infer_casadi_vars(self, ca_expr: Any, explicit: Any) -> tuple[FactorVar, ...]:
        if explicit is not None:
            if isinstance(explicit, FactorVar):
                return (explicit,)
            if isinstance(explicit, FactorVarSeq):
                return tuple(explicit[i] for i in range(len(explicit)))
            return tuple(explicit)
        ca = _CasadiHelper.casadi()
        sym_names = {str(s.name()) for s in ca.symvar(ca_expr)}
        matched = [
            v
            for v in self._vars
            if v.name in sym_names or any(sn.startswith(f"{v.name}_") for sn in sym_names)
        ]
        if not matched:
            return tuple(self._vars)
        return tuple(matched)

    def neighbors(self, v: FactorVar | str) -> tuple[FactorVar, ...]:
        key = v.name if isinstance(v, FactorVar) else v
        return tuple(self._var_by_name[n] for n in self._adj[key])

    def incident_factors(self, v: FactorVar | str) -> tuple[FactorNode, ...]:
        key = v.name if isinstance(v, FactorVar) else v
        return tuple(self._incident[key])

    def degree(self, v: FactorVar | str) -> int:
        key = v.name if isinstance(v, FactorVar) else v
        return len(self._incident[key])

    def bfs(self, start: FactorVar | str) -> tuple[FactorVar, ...]:
        skey = start.name if isinstance(start, FactorVar) else start
        visited: set[str] = {skey}
        q: deque[str] = deque([skey])
        order: list[FactorVar] = []
        while q:
            cur = q.popleft()
            order.append(self._var_by_name[cur])
            for nb in self._adj[cur]:
                if nb not in visited:
                    visited.add(nb)
                    q.append(nb)
        return tuple(order)

    def dfs(self, start: FactorVar | str) -> tuple[FactorVar, ...]:
        skey = start.name if isinstance(start, FactorVar) else start
        visited: set[str] = set()
        stack: list[str] = [skey]
        order: list[FactorVar] = []
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            visited.add(cur)
            order.append(self._var_by_name[cur])
            for nb in reversed(self._adj[cur]):
                if nb not in visited:
                    stack.append(nb)
        return tuple(order)

    def connected_components(self) -> tuple[tuple[FactorVar, ...], ...]:
        visited: set[str] = set()
        comps: list[tuple[FactorVar, ...]] = []
        for v in self._vars:
            if v.name in visited:
                continue
            comp = self.bfs(v)
            for cv in comp:
                visited.add(cv.name)
            comps.append(comp)
        return tuple(comps)

    def to_mermaid(self) -> str:
        """Render the bipartite variable/factor graph as Mermaid flowchart markup."""
        lines = ["graph LR"]
        for v in self._vars:
            vid = f"v_{v.index}"
            vlabel = v.name.replace('"', "'")
            lines.append(f'    {vid}["{vlabel} ({v.dim})"]')
        for idx, fn in enumerate(self._factors):
            fid = f"f_{idx}"
            hm = fn.hessian_mode or "default"
            flabel = f"{fn.name} [{fn.kind}:{hm}]".replace('"', "'")
            lines.append(f'    {fid}("{flabel}")')
            for v in fn.variables:
                lines.append(f"    v_{v.index} --- {fid}")
        return "\n".join(lines)

    def node(self, name: str) -> Any:
        """Return declared variable or sequence handle by name."""
        return self[name]

    def add_node(self, name: str, *, vars: tuple[FactorVar, ...] | list[FactorVar]) -> FactorNode:
        """Group declared ``g.sym(...)`` handles into a Moto-style named graph node."""
        vtuple = tuple(vars)
        node = FactorNode(
            name=name,
            kind="node",
            hessian_mode=None,
            variables=vtuple,
            is_symbolic=False,
        )
        self._register_factor(node)
        return node

    def sym(
        self,
        name: str,
        init_or_dim: int | VariableSpec | Any | None = None,
        **subfields: int,
    ) -> FactorVar:
        """Moto-style symbol: ``g.sym('x', 4)``, ``g.sym('x', x0)``, ``g.sym('x', q=29, v=29)``."""
        total_dim, field_layout = _CasadiHelper.normalize_spec(
            init_or_dim, subfields if subfields else None
        )
        if name in self._var_by_name:
            raise ValueError(f"Duplicate variable name {name!r}.")
        v = _CasadiHelper.make_var(name, len(self._vars), total_dim, field_layout)
        self._vars.append(v)
        self._var_by_name[name] = v
        self._adj[name] = []
        self._incident[name] = []
        return v

    def syms(
        self,
        name: str,
        count: int,
        init_or_dim: int | VariableSpec | Any | None = None,
        **subfields: int,
    ) -> FactorVarSeq:
        """Moto-style sequence: ``g.syms('x', 101, 70)`` or ``g.syms('x', 101, q=29, v=29)``."""
        if count <= 0:
            raise ValueError(f"count must be positive, got {count}.")
        total_dim, field_layout = _CasadiHelper.normalize_spec(
            init_or_dim, subfields if subfields else None
        )
        items = tuple(
            self.sym(f"{name}[{i}]", total_dim, **subfields)
            if subfields
            else self.sym(f"{name}[{i}]", total_dim)
            for i in range(count)
        )
        seq = FactorVarSeq(name=name, items=items, dim=total_dim, fields=field_layout)
        self._seqs[name] = seq
        return seq

    def var(
        self,
        name: str,
        dim: int | None = None,
        *,
        fields: dict[str, int] | None = None,
    ) -> FactorVar:
        """Alias for :meth:`sym`."""
        return self.sym(name, dim, **(fields if fields is not None else {}))

    def vars(
        self,
        name: str,
        count: int,
        dim: int | None = None,
        *,
        fields: dict[str, int] | None = None,
    ) -> FactorVarSeq:
        """Alias for :meth:`syms`."""
        return self.syms(name, count, dim, **(fields if fields is not None else {}))

    def _validate_hessian(self, hessian: str | None) -> None:
        if hessian is not None and hessian not in _VALID_HESSIAN_MODES:
            raise ValueError(
                f"Invalid hessian={hessian!r}; expected one of "
                f"{sorted(_VALID_HESSIAN_MODES)} or None."
            )

    def minimize(
        self,
        expr: Any,
        *,
        vars: Any = None,
        hessian: str | None = None,
        name: str | None = None,
        least_squares: bool = False,
    ) -> FactorNode:
        """Add objective expression (algebraic or CasADi ``SX``/``MX``)."""
        self._validate_hessian(hessian)
        fname = name or f"cost_{len(self._factors)}"
        if _CasadiHelper.is_casadi_expr(expr):
            vtuple = self._infer_casadi_vars(expr, vars)
            node = FactorNode(
                name=fname,
                kind="cost",
                hessian_mode=hessian,
                variables=vtuple,
                is_symbolic=True,
            )
            self._symbolic_objectives.append((node, expr, least_squares))
            self._register_factor(node)
            return node
        self._objectives.append(expr)
        vtuple = self._collect_expr_vars(expr)
        node = FactorNode(
            name=fname,
            kind="cost",
            hessian_mode=hessian,
            variables=vtuple,
            is_symbolic=False,
        )
        self._register_factor(node)
        return node

    def subject_to(
        self,
        constraint: Any,
        *,
        vars: Any = None,
        hessian: str | None = None,
        handling: EqualityHandling | InequalityHandling | ConstraintHandlingSpec | None = None,
        name: str | None = None,
    ) -> FactorConstraint:
        """Add declarative constraint (algebraic or CasADi ``SX``/``MX`` equality)."""
        self._validate_hessian(hessian)
        fname = name or f"c_{len(self._factors)}"
        if _CasadiHelper.is_casadi_expr(constraint):
            if handling is not None and not isinstance(
                handling, (EqualityHandling, ConstraintHandlingSpec)
            ):
                raise TypeError(
                    "Equality constraint handling must be EqualityHandling or "
                    f"ConstraintHandlingSpec, got {type(handling).__name__}."
                )
            c_res = _CasadiHelper.unwrap_eq_residual(constraint)
            vtuple = self._infer_casadi_vars(c_res, vars)
            node = FactorNode(
                name=fname,
                kind="equality",
                hessian_mode=hessian,
                variables=vtuple,
                is_symbolic=True,
                handling=handling,
            )
            fc = FactorConstraint(
                expr=FactorExpr(()),
                kind="eq",
                name=fname,
                hessian_mode=hessian,
                node=node,
                symbolic_expr=c_res,
                handling=handling,
            )
            self._constraints.append(fc)
            self._register_factor(node)
            return fc
        kind_str = "equality" if constraint.kind == "eq" else "inequality"
        if handling is not None:
            if kind_str == "equality" and not isinstance(
                handling, (EqualityHandling, ConstraintHandlingSpec)
            ):
                raise TypeError(
                    "Equality constraint handling must be EqualityHandling or "
                    f"ConstraintHandlingSpec, got {type(handling).__name__}."
                )
            if kind_str == "inequality" and not isinstance(
                handling, (InequalityHandling, ConstraintHandlingSpec)
            ):
                raise TypeError(
                    "Inequality constraint handling must be InequalityHandling or "
                    f"ConstraintHandlingSpec, got {type(handling).__name__}."
                )
        vtuple = self._collect_expr_vars(constraint.expr)
        node = FactorNode(
            name=fname,
            kind=kind_str,
            hessian_mode=hessian,
            variables=vtuple,
            is_symbolic=False,
            handling=handling,
        )
        fc = FactorConstraint(
            expr=constraint.expr,
            kind=constraint.kind,
            name=fname,
            hessian_mode=hessian,
            node=node,
            handling=handling,
        )
        self._constraints.append(fc)
        self._register_factor(node)
        return fc

    def _infer_topology(self) -> str:
        if self._symbolic_objectives or any(c.symbolic_expr is not None for c in self._constraints):
            return "symbolic_nlp"
        has_slice = any(
            isinstance(t.var_a, FactorVarSlice) or isinstance(t.var_b, FactorVarSlice)
            for e in self._objectives
            for t in e.terms
        ) or any(
            isinstance(t.var_a, FactorVarSlice) for c in self._constraints for t in c.expr.terms
        )
        if has_slice or (self._constraints and len(self._seqs) >= 1):
            return "stage_ocp_chain"
        pair_count = sum(1 for e in self._objectives for t in e.terms if t.kind == "pair")
        if pair_count > 0 and len(self._seqs) == 1:
            return "tridiagonal_chain"
        if len(self._vars) == 1 and pair_count == 0:
            return "single_dense_spd"
        if len(self._vars) > 1 and pair_count == 0:
            return "hetero_block_forest"
        if pair_count > 0:
            return "tridiagonal_chain"
        raise ValueError(f"Could not infer supported topology for FactorGraph {self._name!r}.")

    def compile(
        self,
        *,
        hw: HardwareSpec | dict[str, Any] | None = None,
        config: SolverConfig | None = None,
        autotune: bool = False,
        tuning_table: dict[str, dict[str, Any]] | None = None,
        stream: object = None,
    ) -> CompiledFactorGraph:
        """Zero-config compile: infer topology, select kernels via ``HardwareSpec``, AOT-compile."""
        target_hw = (
            HardwareSpec.from_dict(hw)
            if isinstance(hw, dict)
            else (hw if hw is not None else HardwareSpec())
        )
        cfg = config if config is not None else SolverConfig()
        topology = self._infer_topology()
        _ = autotune
        return CompiledFactorGraph(
            graph=self,
            topology=topology,
            hw=target_hw,
            config=cfg,
            tuning_table=tuning_table,
            stream=stream,
        )


class _DuckBlockLinalgBackend(ContractBase):
    """Minimal zero-torch duck-typed backend for ``BlockCyclicElimination.solve_stacked``."""

    @staticmethod
    def _unwrap(x: Any) -> Any:
        return x.unwrap() if hasattr(x, "unwrap") else x

    @staticmethod
    def cat(tensors: tuple[Any, ...], dim: int = 0) -> Any:
        raw = [_DuckBlockLinalgBackend._unwrap(t) for t in tensors]
        # Zero-torch generic concat via Python tensor protocol (PyTorch/CuPy/etc.)
        # Use torch-free __torch_function__? Check tensor.cat or stack if present:
        first = raw[0]
        if hasattr(first, "cat"):
            return first.cat(raw, dim=dim)
        # Fallback using pre-allocated empty + slice assign (100% pure duck-typing!)
        sizes = [int(t.shape[dim]) for t in raw]
        out_shape = list(first.shape)
        out_shape[dim] = sum(sizes)
        out = first.new_empty(tuple(out_shape))
        pos = 0
        for t, sz in zip(raw, sizes, strict=True):
            slc = [slice(None)] * len(out_shape)
            slc[dim] = slice(pos, pos + sz)
            out[tuple(slc)] = t
            pos += sz
        return out

    @staticmethod
    def bmm(a: Any, b: Any) -> Any:
        return _DuckBlockLinalgBackend._unwrap(a) @ _DuckBlockLinalgBackend._unwrap(b)

    @staticmethod
    def eye(n: int, *, dtype: str = "float32", device: object = None) -> Any:
        raise RuntimeError(f"Unsupported eye({n}, {dtype}, {device}) in zero-config backend.")

    @staticmethod
    def zeros(shape: tuple[int, ...], *, dtype: str = "float32", device: object = None) -> Any:
        raise RuntimeError(f"Unsupported zeros({shape}, {dtype}, {device}) in zero-config backend.")

    @staticmethod
    def tensor_i32(values: list[int], *, ref: Any) -> Any:
        # Pure duck-typed int32 tensor creation on ref.device (zero `import torch`)
        i32_dt = ref.new_empty((1,)).int().dtype
        return ref.new_tensor(values, dtype=i32_dt)

    @staticmethod
    def device_of(handle: CuteTensorLike) -> object:
        return getattr(_DuckBlockLinalgBackend._unwrap(handle), "device", None)

    @staticmethod
    def ones(shape: tuple[int, ...], *, dtype: str, device: object) -> CuteTensorLike:
        raise RuntimeError(f"Unsupported ones({shape}, {dtype}, {device}) in zero-config backend.")

    @staticmethod
    def full(
        shape: tuple[int, ...],
        value: float,
        *,
        dtype: str,
        device: object,
    ) -> CuteTensorLike:
        raise RuntimeError(
            f"Unsupported full({shape}, {value}, {dtype}, {device}) in zero-config backend."
        )

    @staticmethod
    def solve(a: CuteTensorLike, b: CuteTensorLike) -> CuteTensorLike:
        _ = (a, b)
        raise RuntimeError("Unsupported solve() in zero-config backend.")

    @staticmethod
    def arange(start: int, end: int, *, device: object) -> CuteTensorLike:
        raise RuntimeError(f"Unsupported arange({start}, {end}, {device}) in zero-config backend.")

    @staticmethod
    def current_stream(stream: CuteStreamLike | None) -> CuteStreamLike:
        _ = stream
        raise RuntimeError("Unsupported current_stream() in zero-config backend.")

    @staticmethod
    def launch_hippo_update(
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
    ) -> object:
        _ = (
            kernel,
            compiled_cache,
            y,
            lam,
            s,
            z,
            mu,
            dy,
            dlam,
            ds,
            dz,
            alpha_p,
            alpha_d,
            comp_gap,
            batch_size,
            ny,
            ne,
            ni,
            stream,
        )
        raise RuntimeError("Unsupported launch_hippo_update() in zero-config backend.")


class CompiledFactorGraph(ContractBase):
    """Zero-config AOT-compiled declarative :class:`FactorGraph` (``SYNCS=0`` Graph replay)."""

    _aot_compiler: ClassVar[AotCompiler] = AotCompiler()
    _aot_cache: ClassVar[dict[str, Any]] = {}

    @classmethod
    def _get_aot(cls, name: str, kernel_cls: Any) -> Any:
        art = cls._aot_cache.get(name)
        if art is None:
            art = cls._aot_compiler.compile(kernel_cls(FusedPipelineSpec()))
            cls._aot_cache[name] = art
        return art

    def __init__(
        self,
        *,
        graph: FactorGraph,
        topology: str,
        hw: HardwareSpec,
        config: SolverConfig,
        tuning_table: dict[str, dict[str, Any]] | None,
        stream: object,
    ) -> None:
        super().__init__()
        self._graph = graph
        self._topology = topology
        self._hw = hw
        self._config = config
        self._tuning_table: dict[str, dict[str, Any]] = (
            dict(tuning_table) if tuning_table is not None else {}
        )
        self._stream: Any = stream
        self._backend = _DuckBlockLinalgBackend()
        self._ws: dict[tuple[Any, ...], Any] = {}

        self._unary_map: dict[int, tuple[Any, Any]] = {}
        self._pair_list: list[tuple[int, int, Any]] = []
        self._stacked_chain: StackedChainInput | None = None
        self._hetero_bundle: dict[str, Any] | None = None
        self._tridiag_bundle: tuple[Any, Any, Any, Any, Any] | None = None
        self._nlp_bundle: dict[str, Any] | None = None
        self._last_hessian: Any = None
        if self._topology != "symbolic_nlp" and self._graph.constraint_handlers:
            raise ValueError(
                f"Topology {self._topology!r} does not execute per-constraint mixed handling; "
                "use CompositeSubBlockSolver(constraint_handlers=..., constraint_slices=...) "
                "for mixed inequality/equality constraint slices."
            )
        if self._topology == "symbolic_nlp":
            self._prepare_symbolic_nlp()
        else:
            self._parse_expressions()

        self._plan = self._build_plan()
        BlockCyclicElimination.configure_hardware(
            sms=self._hw.sms, max_smem_optin=self._hw.max_smem_optin
        )
        self._bce = BlockCyclicElimination(
            self._backend,
            precision_mode=self._config.precision_mode,
            ir_iters=self._config.ir_iters,
        )
        if self._topology == "hetero_block_forest":
            self._prepare_hetero()
        elif self._topology == "tridiagonal_chain":
            self._prepare_tridiag()

    @property
    def plan(self) -> ExecutionDispatchPlan:
        return self._plan

    @property
    def config(self) -> SolverConfig:
        return self._config

    @property
    def topology(self) -> str:
        return self._topology

    @property
    def hardware(self) -> HardwareSpec:
        return self._hw

    @property
    def last_hessian(self) -> Any:
        return self._last_hessian

    def _resolve_stream(self, stream: object) -> CudaStream:
        st = stream if stream is not None else self._stream
        if isinstance(st, CudaStream):
            return st
        if st is None:
            created = CudaStream.create()
            self._stream = created
            return created
        return CudaStream.from_raw(st)

    def _normalize_lin_rhs(self, mat_or_vec: Any, hessian: Any) -> Any:
        shape = getattr(mat_or_vec, "shape", None)
        if shape is not None and len(shape) == 2 and hessian is not None:
            h_sh = getattr(hessian, "shape", None)
            if (
                h_sh is not None
                and len(h_sh) == 3
                and int(shape[0]) == int(h_sh[1])
                and int(shape[1]) == int(h_sh[0])
            ):
                return mat_or_vec.T.contiguous()
        return mat_or_vec

    def _parse_expressions(self) -> None:
        fg = self._graph
        if self._topology in ("single_dense_spd", "tridiagonal_chain", "hetero_block_forest"):
            h_by_v: dict[int, Any] = {}
            g_by_v: dict[int, Any] = {}
            for expr in fg.objectives:
                for t in expr.terms:
                    if t.kind == "quad":
                        vi = t.var_a.index
                        scale = t.coeff * 2.0
                        h_val = t.data if abs(scale - 1.0) < 1e-12 else t.data * scale
                        h_by_v[vi] = h_val if vi not in h_by_v else (h_by_v[vi] + h_val)
                    elif t.kind == "pair":
                        c_val = t.data if abs(t.coeff - 1.0) < 1e-12 else t.data * t.coeff
                        self._pair_list.append((t.var_a.index, t.var_b.index, c_val))
                    elif t.kind in ("lin", "aff"):
                        vi = t.var_a.index
                        rhs_part = t.data * (-t.coeff)
                        g_by_v[vi] = rhs_part if vi not in g_by_v else (g_by_v[vi] + rhs_part)
            for v in fg.declared_vars:
                if v.index in h_by_v:
                    hv = h_by_v[v.index]
                    gv = g_by_v.get(v.index)
                    if gv is None:
                        raise ValueError(
                            f"Variable {v.name!r} has quadratic term without linear RHS."
                        )
                    self._unary_map[v.index] = (hv, self._normalize_lin_rhs(gv, hv))
            return

        # Vectorized stage_ocp_chain -> zero-copy StackedChainInput
        q_b: Any = None
        gx_b: Any = None
        r_b: Any = None
        gu_b: Any = None
        m_b: Any = None
        q_term: Any = None
        g_term: Any = None
        nx = 0
        nu = 0
        horizon = 0
        for expr in fg.objectives:
            for t in expr.terms:
                if isinstance(t.var_a, FactorVarSlice):
                    if t.kind == "quad":
                        if t.var_a.length == 1:
                            q_term = t.data
                        elif q_b is None and nx in (0, t.var_a.dim) and t.var_a.dim >= nu:
                            q_b = t.data
                            nx = t.var_a.dim
                            horizon = t.var_a.length
                        else:
                            r_b = t.data
                            nu = t.var_a.dim
                    elif t.kind == "pair" and isinstance(t.var_b, FactorVarSlice):
                        m_b = t.data if abs(t.coeff - 1.0) < 1e-12 else t.data * t.coeff
                    elif t.kind in ("lin", "aff"):
                        vec = t.data * t.coeff
                        if t.var_a.length == 1:
                            g_term = vec
                        elif gx_b is None and t.var_a.dim == nx:
                            gx_b = vec
                        else:
                            gu_b = vec
                elif isinstance(t.var_a, FactorVar):
                    if t.kind == "quad":
                        q_term = t.data * (t.coeff * 2.0)
                    elif t.kind in ("lin", "aff"):
                        g_term = t.data * t.coeff

        jsrc_b: Any = None
        ju_b: Any = None
        e_in_x_b: Any = None
        e_in_term: Any = None
        res_e: Any = None
        r_init: Any = None
        has_init = False
        for c in fg.constraints:
            if c.kind != "eq":
                raise ValueError("Vectorized FactorGraph chain expects '==' constraints.")
            terms = c.expr.terms
            if (
                len(terms) == 2
                and any(isinstance(t.var_a, FactorVar) and t.var_a.index == 0 for t in terms)
                and any(t.kind == "const" for t in terms)
            ):
                has_init = True
                for t in terms:
                    if t.kind == "const":
                        r_init = t.data * t.coeff
                continue
            for t in terms:
                if t.kind == "const":
                    res_e = t.data * t.coeff
                elif t.kind == "aff" and isinstance(t.var_a, FactorVarSlice):
                    mat = t.data * t.coeff
                    if t.var_a.start == 1:
                        e_in_x_b = mat
                        e_in_term = mat.reshape(fg.batch_size, horizon, nx, nx)[:, -1]
                    elif t.var_a.dim == nx and t.var_a.start == 0:
                        jsrc_b = mat
                    else:
                        ju_b = mat

        if q_b is None or gx_b is None or jsrc_b is None or e_in_x_b is None or res_e is None:
            raise ValueError("Incomplete vectorized OCP chain: need Q, q, J_src, J_dst, and res.")
        b_sz = fg.batch_size
        nt_i32 = _DuckBlockLinalgBackend.tensor_i32(list(range(horizon)), ref=q_b)
        bkt = StackedBucketInput(
            nu=nu,
            cnt=horizon,
            q_b=q_b.reshape(b_sz * horizon, nx, nx).contiguous(),
            g_x_b=gx_b.reshape(b_sz * horizon, nx).contiguous(),
            jsrc_b=jsrc_b.reshape(b_sz * horizon, nx, nx).contiguous(),
            e_in_x_b=e_in_x_b.reshape(b_sz * horizon, nx, nx).contiguous(),
            node_t_i32=nt_i32,
            r_b=(r_b.reshape(b_sz * horizon, nu, nu).contiguous() if r_b is not None else None),
            m_b=(m_b.reshape(b_sz * horizon, nx, nu).contiguous() if m_b is not None else None),
            g_u_b=(gu_b.reshape(b_sz * horizon, nu).contiguous() if gu_b is not None else None),
            ju_b=(ju_b.reshape(b_sz * horizon, nx, nu).contiguous() if ju_b is not None else None),
        )
        self._stacked_chain = StackedChainInput(
            batch=b_sz,
            horizon=horizon,
            nx=nx,
            has_init=has_init,
            has_term=False,
            buckets=(bkt,),
            res_e=res_e.reshape(b_sz, horizon, nx).contiguous(),
            r_init=(r_init.reshape(b_sz, nx).contiguous() if r_init is not None else None),
            q_term=(
                q_term.reshape(b_sz, nx, nx).contiguous()
                if q_term is not None
                else q_b.reshape(b_sz, horizon, nx, nx)[:, -1].contiguous()
            ),
            g_term=(
                g_term.reshape(b_sz, nx).contiguous()
                if g_term is not None
                else gx_b.reshape(b_sz, horizon, nx)[:, -1].contiguous()
            ),
            e_in_term=e_in_term.reshape(b_sz, nx, nx).contiguous(),
        )

    def _build_plan(self) -> ExecutionDispatchPlan:
        fg = self._graph
        if self._topology == "symbolic_nlp":
            tot_n = sum(v.dim for v in fg.declared_vars)
            return ScheduleOptimizer.plan_dispatch(
                fg.batch_size, horizon=1, nx=max(1, tot_n), dtype="float64", hw=self._hw
            )
        if self._topology == "stage_ocp_chain" and self._stacked_chain is not None:
            ch = self._stacked_chain
            max_nu = max((b.nu for b in ch.buckets), default=0)
            return ScheduleOptimizer.plan_dispatch(
                ch.batch, horizon=ch.horizon, nx=ch.nx, nu=max_nu, dtype="float32", hw=self._hw
            )
        if self._topology == "hetero_block_forest":
            dims = [v.dim for v in fg.declared_vars]
            return ScheduleOptimizer.plan_dispatch(
                1,
                horizon=len(dims),
                nx=max(dims),
                heterogeneous=True,
                num_tasks=len(dims),
                dtype="float32",
                hw=self._hw,
            )
        if self._topology == "single_dense_spd":
            h0, _ = self._unary_map[0]
            dt_str = "float64" if "64" in str(h0.dtype) else "float32"
            return ScheduleOptimizer.plan_dispatch(
                fg.batch_size, horizon=1, nx=fg.declared_vars[0].dim, dtype=dt_str, hw=self._hw
            )
        h0, _ = self._unary_map[0]
        dt_str = "float64" if "64" in str(h0.dtype) else "float32"
        return ScheduleOptimizer.plan_dispatch(
            fg.batch_size,
            horizon=max(1, len(fg.declared_vars) - 1),
            nx=fg.declared_vars[0].dim,
            dtype=dt_str,
            hw=self._hw,
        )

    def _runner_smem(self, a: Any, b: Any) -> Any:
        return self._run_smem_multi(a, b, self._resolve_stream(None))

    def _runner_blocked_adapt(self, a: Any, b: Any) -> Any:
        return self._runner_smem(a.float().contiguous(), b.float().contiguous()).to(a.dtype)

    def _runner_bkt(
        self,
        q_b: Any,
        r_b: Any,
        m_b: Any,
        g_x_b: Any,
        g_u_b: Any,
        e_in_x_b: Any,
        jsrc_b: Any,
        ju_b: Any,
        b_cnt: int,
        nx: int,
        nu: int,
    ) -> Any:
        st = self._resolve_stream(None)
        n_dim = nx + nu
        out = q_b.new_empty((b_cnt, n_dim, 1 + 2 * nx))
        art = (
            CompiledFactorGraph._get_aot("bkt_narrow", AotSmemBucketNarrowKernel)
            if n_dim <= 128
            else CompiledFactorGraph._get_aot("bkt_wide", AotSmemBucketWideKernel)
        )
        art(
            q_b.contiguous(),
            r_b.contiguous(),
            m_b.contiguous(),
            g_x_b.contiguous(),
            g_u_b.contiguous(),
            e_in_x_b.contiguous(),
            jsrc_b.contiguous(),
            ju_b.contiguous(),
            out,
            stream=st,
        )
        return out

    def _runner_fss(
        self,
        jsrc_b: Any,
        ju_b: Any,
        e_in_x_b: Any,
        sol_b: Any,
        node_t: Any,
        d_out_all: Any,
        r_out_all: Any,
        l_all: Any,
        d_in_all: Any,
        r_in_all: Any,
        u_all: Any,
        batch: int,
        cnt: int,
        m_blocks: int,
        offset: int,
        has_init: int,
        nx: int,
        nu: int,
    ) -> None:
        _ = (batch, cnt, m_blocks, offset, has_init, nx, nu)
        st = self._resolve_stream(None)
        art = CompiledFactorGraph._get_aot("fss", AotFusedSchurScatterKernel)
        art(
            jsrc_b.contiguous(),
            ju_b.contiguous(),
            e_in_x_b.contiguous(),
            sol_b.contiguous(),
            node_t.contiguous(),
            d_out_all,
            r_out_all,
            l_all,
            d_in_all,
            r_in_all,
            u_all,
            stream=st,
        )

    def _runner_ga(
        self,
        lam_all: Any,
        node_t: Any,
        batch: int,
        cnt: int,
        m_blocks: int,
        offset: int,
        has_init: int,
        nx: int,
    ) -> tuple[Any, Any]:
        _ = (m_blocks, offset, has_init)
        st = self._resolve_stream(None)
        li = lam_all.new_empty((batch, cnt, nx))
        lo = lam_all.new_empty((batch, cnt, nx))
        art = CompiledFactorGraph._get_aot("ga", AotFlatBucketGatherKernel)
        art(lam_all.contiguous(), node_t.contiguous(), li, lo, stream=st)
        return li, lo

    def _runner_gemm(self, a: Any, b: Any, *, negate: bool = False) -> Any:
        st = self._resolve_stream(None)
        out = a.new_empty((int(a.shape[0]), int(a.shape[1]), int(b.shape[2])))
        art = CompiledFactorGraph._get_aot("gemm", AotBatchedGemmKernel)
        art(a.contiguous(), b.contiguous(), out, stream=st)
        return -out if negate else out

    def _runner_bt(
        self, d: Any, l_mat: Any, u_mat: Any, r: Any, batch: int, m_len: int, n_dim: int
    ) -> Any:
        return self._run_twisted_bt(
            d, l_mat, u_mat, r, batch, m_len, n_dim, self._resolve_stream(None)
        )

    def _auto_wire(self) -> tuple[Any, ...]:
        prev = (
            getattr(BlockCyclicElimination, "_smem_ldlt_multi_rhs_runner", None),
            getattr(BlockCyclicElimination, "_smem_bucket_ldlt_runner", None),
            getattr(BlockCyclicElimination, "_fused_schur_scatter_runner", None),
            getattr(BlockCyclicElimination, "_flat_bucket_gather_f32", None),
            getattr(BlockCyclicElimination, "_batched_gemm_f32", None),
            getattr(BlockCyclicElimination, "_block_thomas_runner", None),
            getattr(SymmetricLdltSolver, "_blocked_solver", None),
        )
        BlockCyclicElimination.set_smem_ldlt_multi_rhs_runner(self._runner_smem)
        BlockCyclicElimination.set_smem_bucket_ldlt_runner(self._runner_bkt)
        BlockCyclicElimination.set_fused_schur_scatter_runner(self._runner_fss)
        BlockCyclicElimination.set_flat_bucket_gather_f32_runner(self._runner_ga)
        BlockCyclicElimination.set_batched_gemm_f32_runner(self._runner_gemm)
        BlockCyclicElimination.set_block_thomas_runner(self._runner_bt)
        SymmetricLdltSolver.set_blocked_solver(self._runner_blocked_adapt)
        return prev

    @staticmethod
    def _restore_runners(prev: tuple[Any, ...]) -> None:
        BlockCyclicElimination.set_smem_ldlt_multi_rhs_runner(prev[0])
        BlockCyclicElimination.set_smem_bucket_ldlt_runner(prev[1])
        BlockCyclicElimination.set_fused_schur_scatter_runner(prev[2])
        BlockCyclicElimination.set_flat_bucket_gather_f32_runner(prev[3])
        BlockCyclicElimination.set_batched_gemm_f32_runner(prev[4])
        BlockCyclicElimination.set_block_thomas_runner(prev[5])
        SymmetricLdltSolver.set_blocked_solver(prev[6])

    def _run_smem_multi(self, a_mat: Any, b_rhs: Any, stream: CudaStream) -> Any:
        squeezed = b_rhs.ndim == 2
        b_3d = b_rhs.unsqueeze(-1) if squeezed else b_rhs
        b_sz, n_dim, k_rhs = int(a_mat.shape[0]), int(a_mat.shape[1]), int(b_3d.shape[2])
        out = a_mat.new_empty((b_sz, n_dim, k_rhs))
        art = (
            CompiledFactorGraph._get_aot("smem_narrow", AotSmemLdltNarrowKernel)
            if n_dim <= 128
            else CompiledFactorGraph._get_aot("smem_wide", AotSmemLdltWideKernel)
        )
        art(a_mat.contiguous(), b_3d.contiguous(), out, stream=stream)
        return out.squeeze(-1) if squeezed else out

    def _run_twisted_bt(
        self,
        d: Any,
        l_mat: Any,
        u_mat: Any,
        r: Any,
        batch: int,
        m_len: int,
        n_dim: int,
        stream: CudaStream,
    ) -> Any:
        ws_key = ("tbt_ws", batch, m_len, n_dim, str(d.device))
        ws = self._ws.get(ws_key)
        if ws is None:
            ws = (
                d.new_empty((batch, m_len, n_dim, n_dim)),
                r.new_empty((batch, m_len, n_dim)),
                d.new_empty((batch, 2, n_dim, n_dim)),
                r.new_empty((batch, 2, n_dim)),
                r.new_empty((batch, m_len, n_dim)),
            )
            self._ws[ws_key] = ws
        w_buf, y_buf, mid_d, mid_r, x_out = ws
        art = CompiledFactorGraph._get_aot("tbt", AotTwistedBtKernel)
        art(
            d.contiguous(),
            l_mat.contiguous(),
            u_mat.contiguous(),
            r.contiguous(),
            w_buf,
            y_buf,
            mid_d,
            mid_r,
            x_out,
            stream=stream,
        )
        return x_out

    def _prepare_tridiag(self) -> None:
        fg = self._graph
        m_len = len(fg.declared_vars)
        n_dim = fg.declared_vars[0].dim
        b_sz = fg.batch_size
        d_ref, r_ref = self._unary_map[0]
        d_mat = d_ref.new_zeros((b_sz, m_len, n_dim, n_dim))
        l_mat = d_ref.new_zeros((b_sz, m_len, n_dim, n_dim))
        u_mat = d_ref.new_zeros((b_sz, m_len, n_dim, n_dim))
        rhs = r_ref.new_zeros((b_sz, m_len, n_dim))
        for i in range(m_len):
            hi, ri = self._unary_map[i]
            d_mat[:, i] = hi
            rhs[:, i] = ri
        for i, j, c_ij in self._pair_list:
            u_mat[:, i] = c_ij
            l_mat[:, j] = c_ij.transpose(-1, -2)
        x_pbcr = rhs.new_empty((b_sz, m_len, n_dim))
        self._tridiag_bundle = (d_mat, l_mat, u_mat, rhs, x_pbcr)

    def _prepare_hetero(self) -> None:
        fg = self._graph
        vars_list = fg.declared_vars
        hessians = [self._unary_map[v.index][0] for v in vars_list]
        rhs_list = [self._unary_map[v.index][1] for v in vars_list]
        dims_n = [int(h.shape[0]) for h in hessians]
        dims_k = [1 if r.ndim == 1 else int(r.shape[1]) for r in rhs_list]
        lpt_order, _, _, _, _ = PersistentHeteroLdltF32Kernel.plan_lpt_hetero_tasks(dims_n, dims_k)
        ord_n = [dims_n[i] for i in lpt_order]
        ord_k = [dims_k[i] for i in lpt_order]
        _, h_offs, r_offs, tot_h, tot_r = PersistentHeteroLdltF32Kernel.plan_lpt_hetero_tasks(
            ord_n, ord_k
        )
        ref = hessians[0]
        h_flat = ref.new_empty((tot_h,))
        rhs_flat = ref.new_empty((tot_r,))
        sol_flat = ref.new_empty((tot_r,))
        for pos, orig_i in enumerate(lpt_order):
            n_i = dims_n[orig_i]
            k_i = dims_k[orig_i]
            h_flat[h_offs[pos] : h_offs[pos] + n_i * n_i].copy_(
                hessians[orig_i].contiguous().reshape(-1)
            )
            rhs_flat[r_offs[pos] : r_offs[pos] + n_i * k_i].copy_(
                rhs_list[orig_i].contiguous().reshape(-1)
            )
        ctas = self._plan.persistent_ctas
        self._hetero_bundle = {
            "vars": vars_list,
            "order": lpt_order,
            "ord_n": ord_n,
            "ord_k": ord_k,
            "r_offs": r_offs,
            "h_flat": h_flat,
            "rhs_flat": rhs_flat,
            "sol_flat": sol_flat,
            "t_n": _DuckBlockLinalgBackend.tensor_i32(ord_n, ref=ref),
            "t_k": _DuckBlockLinalgBackend.tensor_i32(ord_k, ref=ref),
            "t_ho": _DuckBlockLinalgBackend.tensor_i32(h_offs, ref=ref),
            "t_ro": _DuckBlockLinalgBackend.tensor_i32(r_offs, ref=ref),
            "ctr": _DuckBlockLinalgBackend.tensor_i32([0] * max(1, ctas), ref=ref),
            "rhs_is_1d": [r.ndim == 1 for r in rhs_list],
        }

    def _prepare_symbolic_nlp(self) -> None:
        ca = _CasadiHelper.casadi()
        fg = self._graph
        vars_list = fg.declared_vars
        x_syms = [v.sx() for v in vars_list]
        x_all = ca.vertcat(*x_syms)
        nx = int(x_all.shape[0])
        h_total = ca.SX.zeros(nx, nx)
        g_total = ca.SX.zeros(nx, 1)
        f_total = ca.SX(0.0)
        for node, expr, least_squares in fg.symbolic_objectives:
            mode = node.hessian_mode or self._config.default_hessian
            is_vec = (not expr.is_scalar()) or least_squares
            if is_vec:
                r_vec = expr.reshape((-1, 1))
                j_r = ca.jacobian(r_vec, x_all)
                f_total = f_total + 0.5 * ca.dot(r_vec, r_vec)
                g_total = g_total + j_r.T @ r_vec
                if mode == "gauss_newton":
                    h_total = h_total + j_r.T @ j_r
                else:
                    h_ex, _ = ca.hessian(0.5 * ca.dot(r_vec, r_vec), x_all)
                    h_total = h_total + h_ex
            else:
                f_total = f_total + expr
                h_ex, g_ex = ca.hessian(expr, x_all)
                g_total = g_total + g_ex
                h_total = h_total + h_ex

        c_parts: list[Any] = []
        c_meta: list[tuple[str, int, int, str]] = []
        c_off = 0
        lam_syms: list[Any] = []
        for fc in fg.constraints:
            if fc.symbolic_expr is None:
                continue
            mode = fc.hessian_mode or self._config.default_hessian
            cv = fc.symbolic_expr.reshape((-1, 1))
            m_c = int(cv.shape[0])
            l_sym = ca.SX.sym(f"__lam_{fc.name}", m_c)
            c_parts.append(cv)
            lam_syms.append(l_sym)
            c_meta.append((fc.name, c_off, c_off + m_c, mode))
            c_off += m_c
            if mode == "exact":
                h_c, _ = ca.hessian(ca.dot(l_sym, cv), x_all)
                h_total = h_total + h_c

        c_all = ca.vertcat(*c_parts) if c_parts else ca.SX.zeros(0, 1)
        lam_all = ca.vertcat(*lam_syms) if lam_syms else ca.SX.zeros(0, 1)
        j_c = ca.jacobian(c_all, x_all) if c_off > 0 else ca.SX.zeros(0, nx)
        fn = ca.Function(
            f"fg_nlp_{fg.name}",
            [x_all, lam_all],
            [f_total, g_total, h_total, c_all, j_c],
        )
        self._nlp_bundle = {
            "fn": fn,
            "nx": nx,
            "nc": c_off,
            "c_meta": c_meta,
            "vars": vars_list,
        }

    def _solve_symbolic_nlp(self, x0: Any) -> FactorSolution:
        ca = _CasadiHelper.casadi()
        nb = self._nlp_bundle
        assert nb is not None
        cfg = self._config
        nx = int(nb["nx"])
        nc = int(nb["nc"])
        fn = nb["fn"]
        vars_list = nb["vars"]
        idx_map = {v.index: v.name for v in vars_list}

        x_cur = [0.0] * nx
        if isinstance(x0, dict):
            off = 0
            for v in vars_list:
                raw_v = x0.get(v, x0.get(v.name))
                if raw_v is not None:
                    vals = raw_v
                    if hasattr(vals, "tolist"):
                        vals = vals.tolist()
                    if isinstance(vals, (int, float)):
                        x_cur[off] = float(vals)
                    else:
                        for i in range(v.dim):
                            x_cur[off + i] = float(vals[i])
                off += v.dim
        elif x0 is not None:
            raw = x0.tolist() if hasattr(x0, "tolist") else list(x0)
            for i in range(nx):
                x_cur[i] = float(raw[i])

        x_dm = ca.DM(x_cur)
        lam_dm = ca.DM.zeros(nc, 1)
        converged = False
        iters = 0
        max_eq = 0.0
        max_stat = 0.0
        c_last = ca.DM.zeros(nc, 1)

        for it in range(cfg.max_iters):
            iters = it + 1
            _, g_dm, h_dm, c_dm, jc_dm = fn(x_dm, lam_dm)
            c_last = c_dm
            self._last_hessian = h_dm
            stat_vec = g_dm + (jc_dm.T @ lam_dm if nc > 0 else ca.DM.zeros(nx, 1))
            max_stat = float(ca.norm_inf(stat_vec))
            max_eq = float(ca.norm_inf(c_dm)) if nc > 0 else 0.0
            if max_stat <= cfg.stat_tol and max_eq <= cfg.eq_tol:
                converged = True
                break
            if max(max_stat, max_eq) <= cfg.tol:
                converged = True
                break

            h_reg = h_dm + cfg.primal_reg * ca.DM.eye(nx)
            if nc == 0:
                dx = -ca.solve(h_reg, g_dm)
                x_dm = x_dm + dx
            else:
                top = ca.horzcat(h_reg, jc_dm.T)
                bot = ca.horzcat(jc_dm, -cfg.dual_reg * ca.DM.eye(nc))
                kkt = ca.vertcat(top, bot)
                rhs = -ca.vertcat(stat_vec, c_dm)
                step = ca.solve(kkt, rhs)
                x_dm = x_dm + step[:nx]
                lam_dm = lam_dm + step[nx:]

        _, g_f, _, c_f, jc_f = fn(x_dm, lam_dm)
        c_last = c_f
        stat_f = g_f + (jc_f.T @ lam_dm if nc > 0 else ca.DM.zeros(nx, 1))
        max_stat = float(ca.norm_inf(stat_f))
        max_eq = float(ca.norm_inf(c_f)) if nc > 0 else 0.0
        if max_stat <= max(cfg.tol, cfg.stat_tol) and max_eq <= max(cfg.tol, cfg.eq_tol):
            converged = True

        x_list = [float(x_dm[i]) for i in range(nx)]
        vals_out: dict[str, Any] = {}
        off = 0
        for v in vars_list:
            vals_out[v.name] = x_list[off : off + v.dim]
            off += v.dim
        duals_out: dict[str, Any] = {}
        res_out: dict[str, Any] = {}
        for cname, c_s, c_e, _ in nb["c_meta"]:
            duals_out[cname] = [float(lam_dm[i]) for i in range(c_s, c_e)]
            res_out[cname] = [float(c_last[i]) for i in range(c_s, c_e)]
        return FactorSolution(
            values=vals_out,
            index_map=idx_map,
            plan=self._plan,
            topology=self._topology,
            x=x_list,
            lam=duals_out,
            duals=duals_out,
            residuals=res_out,
            converged=converged,
            iterations=iters,
            max_eq_residual=max_eq,
            max_stat_residual=max_stat,
        )

    def solve(self, *, x0: Any = None, stream: object = None) -> FactorSolution:
        """Execute zero-config AOT-compiled FactorGraph (``SYNCS=0`` Graph-capture safe)."""
        if self._topology == "symbolic_nlp":
            return self._solve_symbolic_nlp(x0)
        prev_stream = self._stream
        st = self._resolve_stream(stream)
        self._stream = st
        prev_runners = self._auto_wire()
        res = self._solve_on_stream(st)
        CompiledFactorGraph._restore_runners(prev_runners)
        self._stream = prev_stream
        return res

    def _solve_on_stream(self, st: CudaStream) -> FactorSolution:
        fg = self._graph
        p = self._plan
        idx_map = {v.index: v.name for v in fg.declared_vars}

        if self._topology == "single_dense_spd":
            h_mat, b_rhs = self._unary_map[0]
            dt_str = "float64" if "64" in str(h_mat.dtype) else "float32"
            if (
                p.spd_solver in ("symmetric_ldlt", "smem_narrow", "smem_wide")
                and dt_str == "float32"
            ):
                if self._config.primal_reg > 0.0:
                    reg = self._config.primal_reg
                    h_use = h_mat.clone()
                    diag = h_use.diagonal(dim1=-2, dim2=-1)
                    diag.add_(reg)
                else:
                    h_use = h_mat
                x_res = self._run_smem_multi(h_use, b_rhs, st)
            else:
                raise ValueError(
                    "Zero-config AotCompiler path supports float32 n<=192, "
                    f"got {p.spd_solver} ({dt_str})."
                )
            return FactorSolution(
                values={fg.declared_vars[0].name: x_res},
                index_map=idx_map,
                plan=p,
                topology=self._topology,
                x=x_res,
            )

        if self._topology == "tridiagonal_chain":
            m_len = len(fg.declared_vars)
            n_dim = fg.declared_vars[0].dim
            b_sz = fg.batch_size
            tb = self._tridiag_bundle
            assert tb is not None
            d_mat, l_mat, u_mat, rhs, x_pbcr = tb
            if p.chain_solver == "persistent_bcr":
                art = CompiledFactorGraph._get_aot("pbcr", AotPersistentBcrKernel)
                art(d_mat, l_mat, u_mat, rhs, x_pbcr, stream=st)
                x_all = x_pbcr
            else:
                x_all = self._run_twisted_bt(d_mat, l_mat, u_mat, rhs, b_sz, m_len, n_dim, st)
            vals: dict[str, Any] = {fg.declared_vars[i].name: x_all[:, i] for i in range(m_len)}
            for seq_name in fg.declared_seqs:
                vals[seq_name] = x_all
            return FactorSolution(
                values=vals, index_map=idx_map, plan=p, topology=self._topology, x=x_all
            )

        if self._topology == "hetero_block_forest":
            hb = self._hetero_bundle
            assert hb is not None
            art = CompiledFactorGraph._get_aot("hetero", AotHeteroLdltKernel)
            art(
                hb["h_flat"],
                hb["rhs_flat"],
                hb["sol_flat"],
                hb["t_n"],
                hb["t_k"],
                hb["t_ho"],
                hb["t_ro"],
                hb["ctr"],
                stream=st,
            )
            vals_h: dict[str, Any] = {}
            sol_f = hb["sol_flat"]
            for pos, orig_i in enumerate(hb["order"]):
                n_i = hb["ord_n"][pos]
                k_i = hb["ord_k"][pos]
                s = sol_f[hb["r_offs"][pos] : hb["r_offs"][pos] + n_i * k_i]
                v = hb["vars"][orig_i]
                vals_h[v.name] = s.reshape(n_i) if hb["rhs_is_1d"][orig_i] else s.reshape(n_i, k_i)
            return FactorSolution(
                values=vals_h,
                index_map=idx_map,
                plan=p,
                topology=self._topology,
                x=list(vals_h.values()),
            )

        if self._topology == "stage_ocp_chain" and self._stacked_chain is not None:
            steps, dy_term, lam_all, _ = self._bce.solve_stacked(
                self._stacked_chain,
                primal_reg=self._config.primal_reg,
                dual_reg=self._config.dual_reg,
                stream=st,
            )
            vals_ocp: dict[str, Any] = {"x": (steps, dy_term), "lam": lam_all}
            duals_ocp: dict[str, Any] = {c.name: lam_all for c in fg.constraints}
            return FactorSolution(
                values=vals_ocp,
                index_map=idx_map,
                plan=p,
                topology=self._topology,
                x=dy_term,
                u=steps,
                lam=lam_all,
                duals=duals_ocp,
            )

        raise ValueError(f"Unsupported topology {self._topology!r}.")


__all__ = [
    "BranchlessGpuStateMachine",
    "CompiledFactorGraph",
    "FactorConstraint",
    "FactorExpr",
    "FactorFieldVar",
    "FactorGraph",
    "FactorNode",
    "FactorSolution",
    "FactorVar",
    "FactorVarSeq",
    "FactorVarSlice",
    "GpuPipelineState",
    "LqOptimizer",
    "SolverConfig",
]
