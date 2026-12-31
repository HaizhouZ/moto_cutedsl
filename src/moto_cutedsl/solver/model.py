"""Unified top-level sealed ``LqOptimizer`` composing specs, solvers, and globalization."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from kCuteDSL.aot import CudaGraphRunner, CudaStream
from kCuteDSL.contracts import ContractBase
from kCuteDSL.types import CuteStreamLike, CuteTensorLike

from moto_cutedsl.backward_pass import BackwardPassFactory
from moto_cutedsl.constraint_handling import ConstraintHandlingSpec, EqualityHandling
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
)
from moto_cutedsl.optimizers.fused import (
    HardwareSpec,
    ScheduleAutotuner,
    ScheduleOptimizer,
    TileSchedulePlan,
)
from moto_cutedsl.optimizers.results import OptimizationResult
from moto_cutedsl.optimizers.sqp import SqpIpmKernel, SqpIpmSpec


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


__all__ = ["BranchlessGpuStateMachine", "GpuPipelineState", "LqOptimizer"]
