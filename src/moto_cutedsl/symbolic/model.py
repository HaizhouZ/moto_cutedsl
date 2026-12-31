"""Sealed optional CasADi / CuSADi2 symbolic adapter lowering into ``moto_cutedsl.model``.

**Zero host-device communication at runtime**: no ``.cpu()``, ``.numpy()``, ``.item()``,
``.tolist()``, ``.synchronize()``, or Python ``for b in range(batch)`` loops exist anywhere
in runtime evaluation. Bytecode extraction via ``cusadi2.extract_serial_program`` happens
once at ``__init__`` time on the host; every runtime call launches the sealed GPU CuTe DSL
:class:`Cusadi2BytecodeKernel` once per batch (``syncs == 0``, CUDA-Graph-capturable).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, ClassVar

from kCuteDSL.contracts import ContractBase
from kCuteDSL.types import CuteStreamLike, CuteTensorLike, DType

from moto_cutedsl.model import (
    BoundaryFunc,
    ConstraintFunc,
    CostFunc,
    DynamicsFunc,
    EdgeEqualityFunc,
    ImplicitDynamicsFunc,
    ProblemEdge,
    ProblemFormulation,
    ProblemNode,
    TerminalCostFunc,
    VariableSpec,
    ZeroOrderFunctions,
)
from moto_cutedsl.optimizers.fused import HardwareSpec, ScheduleOptimizer
from moto_cutedsl.symbolic._vendor_cusadi2 import Cusadi2VendorFrontend
from moto_cutedsl.symbolic.kernel import (
    ARITH_CASADI_OPCODES,
    SUPPORTED_CASADI_OPCODES,
    TRIG_CASADI_OPCODES,
)


class _SymbolicDeps(ContractBase):
    """Fail-closed lazy loader for optional ``casadi`` and ``cusadi2`` packages."""

    @staticmethod
    def casadi() -> Any:
        imp: Any = __import__("importlib.util", fromlist=["find_spec"])
        if imp.find_spec("casadi") is None:
            raise ImportError(
                "Optional dependency 'casadi' is required for moto_cutedsl.symbolic. "
                "Install with: uv pip install 'moto_cutedsl[symbolic]' (or 'casadi')."
            )
        return __import__("casadi")

    @staticmethod
    def cusadi2() -> Any:
        """Return the vendored pure-Python ``cusadi2`` extraction frontend (zero external dep)."""
        return Cusadi2VendorFrontend

    @staticmethod
    def unwrap(handle: Any) -> Any:
        fn = getattr(handle, "unwrap", None)
        return fn() if callable(fn) else handle

    @staticmethod
    def write_back(target: Any, value: Any) -> None:
        raw = _SymbolicDeps.unwrap(target)
        raw.copy_(value.to(dtype=raw.dtype, device=raw.device))


class Cusadi2PlanRuntime(ContractBase):
    """Host-compiled ``cusadi2`` ``SerialProgram`` bundle with incremental compile & eval.

    - **Incremental compile**: deterministic ``blake2b`` content hash over canonicalized
      CasADi SX graph (name-independent!), dtype, ``cusadi2`` version, and opcode schema.
      Identical math hits ``_plan_cache`` and skips ``extract_serial_program``.
    - **Incremental eval (host version-token)**: tracks ``(data_ptr, _version)`` metadata
      (zero GPU sync!) to skip redundant kernel launches when inputs/outputs are unchanged.
    - **Incremental eval (GPU dirty mask)**: optional 1D ``int32`` device tensor skips
      clean batch lanes on-device without any host-device communication.
    """

    OPCODE_SCHEMA_VERSION: str = "4"
    VALID_PARALLEL_MODES: ClassVar[frozenset[str]] = frozenset(
        {"auto", "batch", "stage", "level", "stage_level"}
    )
    MAX_LEVEL_SMEM_SLOTS: int = 4096
    _gpu_launcher: Callable[..., None] | None = None
    _plan_cache: ClassVar[dict[str, dict[str, Any]]] = {}
    cache_hits: int = 0
    cache_misses: int = 0

    @staticmethod
    def _compute_plan_hash(casadi_fn: Any, *, dtype: str = "float64") -> str:
        ca = _SymbolicDeps.casadi()
        c2 = _SymbolicDeps.cusadi2()
        hashlib_mod: Any = __import__("hashlib")
        sx_in = [casadi_fn.sx_in(i) for i in range(int(casadi_fn.n_in()))]
        sx_out = list(casadi_fn.call(sx_in))
        canon_fn = ca.Function("canon", sx_in, sx_out)
        canon_bytes = str(canon_fn.serialize()).encode()
        meta = (
            f"|dtype={dtype}|c2={getattr(c2, '__version__', '0.3.0')}"
            f"|schema={Cusadi2PlanRuntime.OPCODE_SCHEMA_VERSION}"
        ).encode()
        return str(hashlib_mod.blake2b(canon_bytes + meta, digest_size=16).hexdigest())

    @classmethod
    def clear_cache(cls) -> None:
        cls._plan_cache.clear()
        cls.cache_hits = 0
        cls.cache_misses = 0

    @classmethod
    def export_cache(cls) -> dict[str, dict[str, Any]]:
        """Export compiled plan cache as a pure JSON-serializable dict (KA402-clean)."""
        return {k: dict(v) for k, v in cls._plan_cache.items()}

    @classmethod
    def import_cache(cls, payload: Mapping[str, Mapping[str, Any]]) -> int:
        count = 0
        for k, entry in payload.items():
            cls._plan_cache[str(k)] = dict(entry)
            count += 1
        return count

    def __init__(
        self,
        casadi_fn: Any,
        *,
        dtype: str = "float64",
        parallel_mode: str = "auto",
    ) -> None:
        super().__init__()
        if dtype not in ("float32", "float64"):
            raise ValueError(f"Unsupported dtype={dtype!r}; expected 'float32' or 'float64'.")
        if parallel_mode not in Cusadi2PlanRuntime.VALID_PARALLEL_MODES:
            raise ValueError(
                f"Invalid parallel_mode {parallel_mode!r}; "
                f"expected one of {sorted(Cusadi2PlanRuntime.VALID_PARALLEL_MODES)}."
            )
        fn = (
            casadi_fn.expand()
            if hasattr(casadi_fn, "is_a") and not casadi_fn.is_a("SXFunction")
            else casadi_fn
        )
        self._fn = fn
        self.dtype: str = dtype
        self.name: str = str(fn.name())
        self.parallel_mode: str = parallel_mode
        self.plan_hash: str = Cusadi2PlanRuntime._compute_plan_hash(fn, dtype=dtype)

        entry: dict[str, Any]
        cached = Cusadi2PlanRuntime._plan_cache.get(self.plan_hash)
        if cached is not None:
            Cusadi2PlanRuntime.cache_hits += 1
            entry = cached
        else:
            Cusadi2PlanRuntime.cache_misses += 1
            c2 = _SymbolicDeps.cusadi2()
            ca = _SymbolicDeps.casadi()
            raw_prog = c2.extract_serial_program(fn)
            # Use CasADi's built-in CSE + constant folding natively (zero reimplementation)
            sx_ins = [fn.sx_in(i) for i in range(int(fn.n_in()))]
            sx_outs = fn.call(sx_ins)
            cse_outs = [ca.cse(o) for o in sx_outs]
            opt_fn = ca.Function(
                f"{fn.name()}",
                sx_ins,
                cse_outs,
                [fn.name_in(i) for i in range(int(fn.n_in()))],
                [fn.name_out(i) for i in range(int(fn.n_out()))],
                {"cse": True},
            )
            prog = c2.extract_serial_program(opt_fn)
            raw_n = int(raw_prog.n_instr)
            opt_n = int(prog.n_instr)
            reduction = (100.0 * float(raw_n - opt_n) / float(raw_n)) if raw_n > 0 else 0.0
            opt_stats: dict[str, float | int] = {
                "raw_insts": raw_n,
                "opt_insts": opt_n,
                "reduction_pct": round(reduction, 2),
            }
            if opt_n <= raw_n:
                fn = opt_fn
                self._fn = opt_fn
            else:
                prog = raw_prog
                opt_stats = {"raw_insts": raw_n, "opt_insts": raw_n, "reduction_pct": 0.0}
            bad_ops = sorted(
                {int(op) for op in prog.ops if int(op) not in SUPPORTED_CASADI_OPCODES}
            )
            if bad_ops:
                raise ValueError(
                    f"CasADi function '{fn.name()}' uses unsupported opcode(s) {bad_ops} "
                    f"for Cusadi2BytecodeKernel (supported: {sorted(SUPPORTED_CASADI_OPCODES)})."
                )
            const_list = [float(v) for v in prog.const_vals]
            in_offsets: list[int] = []
            acc_in = 0
            for idx in range(int(fn.n_in())):
                in_offsets.append(acc_in)
                acc_in += int(fn.nnz_in(idx))

            out_offsets: list[int] = []
            out_shapes: list[tuple[int, int]] = []
            out_flat_indices: list[tuple[int, ...]] = []
            acc_out = 0
            for idx in range(int(fn.n_out())):
                out_offsets.append(acc_out)
                sp = fn.sparsity_out(idx)
                rows, cols = int(sp.size1()), int(sp.size2())
                trip_r, trip_c = sp.get_triplet()
                out_shapes.append((rows, cols))
                out_flat_indices.append(
                    tuple(int(r) * cols + int(c) for r, c in zip(trip_r, trip_c, strict=True))
                )
                acc_out += int(fn.nnz_out(idx))

            lp = c2.extract_level_plan(fn)
            lp_consts = [float(v) for v in lp.const_vals]
            lp_cslots = [int(v) for v in lp.const_slots]
            lp_widths = [int(v) for v in lp.level_widths]
            entry = {
                "n_instr": int(prog.n_instr),
                "sz_w": max(1, int(prog.sz_w)),
                "ops": tuple(int(v) for v in prog.ops),
                "outs": tuple(int(v) for v in prog.outs),
                "in_a": tuple(int(v) for v in prog.in_a),
                "in_b": tuple(int(v) for v in prog.in_b),
                "const_vals": tuple(const_list) if const_list else (0.0,),
                "in_offsets": tuple(in_offsets) if in_offsets else (0,),
                "total_in": max(1, acc_in),
                "out_offsets": tuple(out_offsets) if out_offsets else (0,),
                "out_shapes": tuple(out_shapes),
                "out_flat_indices": tuple(out_flat_indices),
                "total_out": max(1, acc_out),
                "opt_stats": opt_stats,
                # Topological LevelPlan for intra-CTA level-parallel mode
                "n_levels": int(lp.n_levels),
                "max_level_width": max(lp_widths, default=0),
                "peak_live_slots": int(lp.peak_live_slots),
                "level_offsets": tuple(int(v) for v in lp.level_offsets),
                "level_widths": tuple(lp_widths),
                "level_ops": tuple(int(v) for v in lp.node_ops),
                "level_outs": tuple(int(v) for v in lp.node_outs),
                "level_in_a": tuple(int(v) for v in lp.node_in_a),
                "level_in_b": tuple(int(v) for v in lp.node_in_b),
                "level_const_slots": tuple(lp_cslots) if lp_cslots else (0,),
                "level_const_vals": tuple(lp_consts) if lp_consts else (0.0,),
                "n_level_consts": len(lp_cslots),
            }
            Cusadi2PlanRuntime._plan_cache[self.plan_hash] = entry

        self.n_instr: int = int(entry["n_instr"])
        self.sz_w: int = int(entry["sz_w"])
        self.ops: tuple[int, ...] = tuple(int(v) for v in entry["ops"])
        self.outs: tuple[int, ...] = tuple(int(v) for v in entry["outs"])
        self.in_a: tuple[int, ...] = tuple(int(v) for v in entry["in_a"])
        self.in_b: tuple[int, ...] = tuple(int(v) for v in entry["in_b"])
        self.const_vals: tuple[float, ...] = tuple(float(v) for v in entry["const_vals"])
        self.in_offsets: tuple[int, ...] = tuple(int(v) for v in entry["in_offsets"])
        self.total_in: int = int(entry["total_in"])
        self.out_offsets: tuple[int, ...] = tuple(int(v) for v in entry["out_offsets"])
        self.out_shapes: tuple[tuple[int, int], ...] = tuple(
            (int(s[0]), int(s[1])) for s in entry["out_shapes"]
        )
        self.out_flat_indices: tuple[tuple[int, ...], ...] = tuple(
            tuple(int(i) for i in idx_t) for idx_t in entry["out_flat_indices"]
        )
        self.total_out: int = int(entry["total_out"])
        self.opt_stats: dict[str, float | int] = dict(entry.get("opt_stats", {}))
        used_ops = frozenset(self.ops)
        if used_ops <= ARITH_CASADI_OPCODES:
            self.opcode_tier: str = "arith"
        elif used_ops <= TRIG_CASADI_OPCODES:
            self.opcode_tier = "trig"
        else:
            self.opcode_tier = "full"

        # Level-parallel observability & tables
        self.num_levels: int = int(entry["n_levels"])
        self.max_level_width: int = int(entry["max_level_width"])
        self.peak_live_slots: int = int(entry["peak_live_slots"])
        self.level_offsets: tuple[int, ...] = tuple(int(v) for v in entry["level_offsets"])
        self.level_widths: tuple[int, ...] = tuple(int(v) for v in entry["level_widths"])
        self.level_ops: tuple[int, ...] = tuple(int(v) for v in entry["level_ops"])
        self.level_outs: tuple[int, ...] = tuple(int(v) for v in entry["level_outs"])
        self.level_in_a: tuple[int, ...] = tuple(int(v) for v in entry["level_in_a"])
        self.level_in_b: tuple[int, ...] = tuple(int(v) for v in entry["level_in_b"])
        self.level_const_slots: tuple[int, ...] = tuple(int(v) for v in entry["level_const_slots"])
        self.level_const_vals: tuple[float, ...] = tuple(
            float(v) for v in entry["level_const_vals"]
        )
        self.n_level_consts: int = int(entry["n_level_consts"])

        if (
            self.parallel_mode in ("level", "stage_level")
            and self.peak_live_slots > Cusadi2PlanRuntime.MAX_LEVEL_SMEM_SLOTS
        ):
            raise ValueError(
                f"CasADi function '{self.name}' requires peak_live_slots={self.peak_live_slots} "
                f"> SMEM limit {Cusadi2PlanRuntime.MAX_LEVEL_SMEM_SLOTS} for parallel_mode='level'."
            )

        # Incremental eval version-token tracking (zero GPU sync)
        self._last_in_sig: tuple[tuple[int, int], ...] | None = None
        self._last_out_ptrs: tuple[int, ...] | None = None
        self._explicit_dirty: bool = True
        self.eval_calls: int = 0
        self.eval_skipped: int = 0

    _HEAVY_OPCODE_NAMES: ClassVar[dict[int, str]] = {
        6: "exp",
        7: "log",
        8: "pow",
        9: "constpow",
        10: "sqrt",
        13: "sin",
        14: "cos",
        15: "tan",
        16: "asin",
        17: "acos",
        18: "atan",
        26: "floor",
        27: "ceil",
        28: "fmod",
        31: "copysign",
        33: "erf",
        37: "sinh",
        38: "cosh",
        39: "tanh",
        40: "asinh",
        41: "acosh",
        42: "atanh",
        43: "atan2",
        93: "log1p",
        94: "expm1",
        95: "hypot",
    }

    def perf_hints(self) -> dict[str, object]:
        """Return lightweight CuSADi2 bytecode tiering and parallelism performance hints."""
        used_ops = frozenset(self.ops)
        heavy_ops = sorted(
            self._HEAVY_OPCODE_NAMES.get(op, f"op_{op}")
            for op in used_ops
            if op not in ARITH_CASADI_OPCODES
        )
        hints: list[str] = []
        if self.opcode_tier == "full":
            full_only = sorted(
                self._HEAVY_OPCODE_NAMES.get(op, f"op_{op}")
                for op in used_ops
                if op not in TRIG_CASADI_OPCODES
            )
            hints.append(
                f"Opcodes {full_only} promoted kernel to 'full' (50-op) tier "
                "with higher register pressure and I-cache footprint."
            )
        elif self.opcode_tier == "trig":
            hints.append(f"Opcodes {heavy_ops} promoted kernel from 'arith' to 'trig' tier.")
        if self.peak_live_slots > Cusadi2PlanRuntime.MAX_LEVEL_SMEM_SLOTS:
            hints.append(
                f"peak_live_slots={self.peak_live_slots} exceeds "
                f"MAX_LEVEL_SMEM_SLOTS={Cusadi2PlanRuntime.MAX_LEVEL_SMEM_SLOTS}; "
                "parallel_mode='level' is unavailable."
            )
        return {
            "opcode_tier": self.opcode_tier,
            "num_opcodes_used": len(used_ops),
            "num_levels": self.num_levels,
            "max_level_width": self.max_level_width,
            "peak_live_slots": self.peak_live_slots,
            "heavy_opcodes": heavy_ops,
            "hints": hints,
        }

    def invalidate(self) -> None:
        """Mark cached outputs dirty so the next ``eval_gpu`` re-launches on GPU."""
        self._explicit_dirty = True

    @staticmethod
    def _tensor_sig(tensors: tuple[Any, ...]) -> tuple[tuple[int, int], ...]:
        sig: list[tuple[int, int]] = []
        for t in tensors:
            dp_fn: Any = getattr(t, "data_ptr", None)
            ptr_val: Any = dp_fn() if callable(dp_fn) else id(t)
            ptr = int(ptr_val)
            ver = int(getattr(t, "_version", 0))
            sig.append((ptr, ver))
        return tuple(sig)

    @staticmethod
    def _out_ptrs(tensors: tuple[Any, ...]) -> tuple[int, ...]:
        ptrs: list[int] = []
        for t in tensors:
            dp_fn: Any = getattr(t, "data_ptr", None)
            ptr_val: Any = dp_fn() if callable(dp_fn) else id(t)
            ptrs.append(int(ptr_val))
        return tuple(ptrs)

    @classmethod
    def set_gpu_launcher(cls, launcher: Callable[..., None] | None) -> None:
        """Register or clear the compiled ``Cusadi2BytecodeKernel`` GPU launcher."""
        cls._gpu_launcher = launcher

    @classmethod
    def has_gpu_launcher(cls) -> bool:
        return cls._gpu_launcher is not None

    def casadi_function(self) -> Any:
        return self._fn

    def resolve_parallel_mode(
        self,
        batch_size: int,
        horizon: int = 1,
        *,
        hw: HardwareSpec | None = None,
    ) -> str:
        """Resolve ``'auto'`` via :meth:`ScheduleOptimizer.plan_symbolic_parallel`."""
        if self.parallel_mode != "auto":
            return self.parallel_mode
        return ScheduleOptimizer.plan_symbolic_parallel(
            HardwareSpec() if hw is None else hw,
            batch_size=batch_size,
            horizon=horizon,
            num_levels=self.num_levels,
            max_level_width=self.max_level_width,
            peak_live_slots=self.peak_live_slots,
            total_insts=len(self.ops),
            max_level_smem_slots=Cusadi2PlanRuntime.MAX_LEVEL_SMEM_SLOTS,
        )

    def eval_gpu(
        self,
        input_tensors: tuple[Any, ...],
        out_targets: tuple[Any, ...],
        *,
        stream: CuteStreamLike,
        bypass_cache: bool = False,
        dirty_mask: Any = None,
        parallel_mode: str | None = None,
        horizon: int = 1,
    ) -> None:
        """Execute this ``cusadi2`` plan on GPU with zero host-device sync.

        Skips kernel launch when input/output version tokens are unchanged (unless
        ``bypass_cache=True`` or ``dirty_mask`` is supplied).
        """
        launcher = Cusadi2PlanRuntime._gpu_launcher
        if launcher is None:
            raise RuntimeError(
                "No GPU Cusadi2BytecodeKernel launcher registered. "
                "Register one via Cusadi2PlanRuntime.set_gpu_launcher(...) "
                "(CPU fallback is forbidden)."
            )
        if (
            parallel_mode is not None
            and parallel_mode not in Cusadi2PlanRuntime.VALID_PARALLEL_MODES
        ):
            raise ValueError(
                f"Invalid parallel_mode {parallel_mode!r}; "
                f"expected one of {sorted(Cusadi2PlanRuntime.VALID_PARALLEL_MODES)}."
            )
        in_sig = Cusadi2PlanRuntime._tensor_sig(input_tensors)
        out_ptrs = Cusadi2PlanRuntime._out_ptrs(out_targets)
        if (
            dirty_mask is None
            and parallel_mode is None
            and not bypass_cache
            and not self._explicit_dirty
            and in_sig == self._last_in_sig
            and out_ptrs == self._last_out_ptrs
        ):
            self.eval_skipped += 1
            return
        if dirty_mask is not None:
            launcher(self, input_tensors, out_targets, stream, dirty_mask)
        elif parallel_mode is not None or self.parallel_mode != "batch" or horizon > 1:
            mode = (
                self.resolve_parallel_mode(int(input_tensors[0].shape[0]), horizon=horizon)
                if parallel_mode is None or parallel_mode == "auto"
                else parallel_mode
            )
            launcher(self, input_tensors, out_targets, stream, None, mode, horizon)
        else:
            launcher(self, input_tensors, out_targets, stream)
        self._last_in_sig = in_sig
        self._last_out_ptrs = out_ptrs
        self._explicit_dirty = False
        self.eval_calls += 1


class _ZeroOrderStub(ZeroOrderFunctions, ContractBase):
    """Minimal topology descriptor when nodes only carry small-func entries in ``funcs``."""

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


class SymbolicDynamics(DynamicsFunc, ContractBase):
    """CasADi symbolic explicit dynamics ``x_{t+1} = f(x, u)`` -> GPU ``DynamicsFunc``.

    Optional ``jac_fn(x, u) -> (jac_x, jac_u)`` lets callers supply analytic derivatives
    (e.g. from Pinocchio ``computeRNEADerivatives`` / frame Jacobians) instead of calling
    ``ca.jacobian`` on the full expression tree.
    """

    def __init__(
        self,
        state_dim: int,
        input_dim: int,
        expr_fn: Callable[[Any, Any], Any],
        *,
        jac_fn: Callable[[Any, Any], tuple[Any, Any]] | None = None,
        name: str = "symbolic_dynamics",
        solver_kind: str | None = None,
        parallel_mode: str = "auto",
    ) -> None:
        super().__init__()
        ca = _SymbolicDeps.casadi()
        self._name = name
        self._solver_kind = solver_kind
        self._uses_analytic_jac = jac_fn is not None
        x = ca.SX.sym("x", state_dim)
        u = ca.SX.sym("u", input_dim)
        f_expr = expr_fn(x, u)
        if jac_fn is not None:
            jx_expr, ju_expr = jac_fn(x, u)
        else:
            jx_expr = ca.jacobian(f_expr, x)
            ju_expr = ca.jacobian(f_expr, u)
        self._fn = ca.Function(
            name,
            [x, u],
            [f_expr, jx_expr, ju_expr],
            ["x", "u"],
            ["f_next", "jac_x", "jac_u"],
        )
        self._runtime = Cusadi2PlanRuntime(self._fn, parallel_mode=parallel_mode)

    @property
    def uses_analytic_jacobian(self) -> bool:
        return self._uses_analytic_jac

    def solver_kind(self) -> str | None:
        return self._solver_kind

    def casadi_function(self) -> Any:
        return self._fn

    def plan_runtime(self) -> Cusadi2PlanRuntime:
        return self._runtime

    def eval_and_linearize(
        self,
        state: CuteTensorLike,
        control: CuteTensorLike,
        out_next_state: CuteTensorLike,
        out_jac_state: CuteTensorLike,
        out_jac_control: CuteTensorLike,
        *,
        stream: CuteStreamLike,
    ) -> None:
        self._runtime.eval_gpu(
            (_SymbolicDeps.unwrap(state), _SymbolicDeps.unwrap(control)),
            (
                _SymbolicDeps.unwrap(out_next_state),
                _SymbolicDeps.unwrap(out_jac_state),
                _SymbolicDeps.unwrap(out_jac_control),
            ),
            stream=stream,
        )


class SymbolicImplicitDynamics(ImplicitDynamicsFunc, ContractBase):
    """CasADi symbolic implicit dynamics ``r(x, u, x_next, p) = 0`` -> GPU contract.

    Optional ``jac_fn(x, u, x_next, p) -> (jac_x, jac_u, jac_next)`` bypasses ``ca.jacobian``
    when analytic derivatives are supplied directly.
    """

    def __init__(
        self,
        state_dim: int,
        input_dim: int,
        residual_dim: int,
        expr_fn: Callable[[Any, Any, Any, Any], Any],
        params: CuteTensorLike,
        *,
        jac_fn: Callable[[Any, Any, Any, Any], tuple[Any, Any, Any]] | None = None,
        param_dim: int = 0,
        name: str = "symbolic_implicit_dynamics",
        solver_kind: str | None = None,
        parallel_mode: str = "auto",
    ) -> None:
        super().__init__()
        ca = _SymbolicDeps.casadi()
        self._name = name
        self._params = params
        self._solver_kind = solver_kind
        self._uses_analytic_jac = jac_fn is not None
        self._x_spec = VariableSpec(name="x", shape=(state_dim,), dtype=DType.FLOAT64)
        self._u_spec = VariableSpec(name="u", shape=(input_dim,), dtype=DType.FLOAT64)
        self._r_spec = VariableSpec(name="r", shape=(residual_dim,), dtype=DType.FLOAT64)
        p_raw = _SymbolicDeps.unwrap(params)
        p_d = param_dim if param_dim > 0 else int(p_raw.shape[-1])
        x = ca.SX.sym("x", state_dim)
        u = ca.SX.sym("u", input_dim)
        xn = ca.SX.sym("x_next", state_dim)
        p = ca.SX.sym("p", p_d)
        r_expr = expr_fn(x, u, xn, p)
        if jac_fn is not None:
            jx_expr, ju_expr, jn_expr = jac_fn(x, u, xn, p)
        else:
            jx_expr = ca.jacobian(r_expr, x)
            ju_expr = ca.jacobian(r_expr, u)
            jn_expr = ca.jacobian(r_expr, xn)
        self._fn = ca.Function(
            name,
            [x, u, xn, p],
            [r_expr, jx_expr, ju_expr, jn_expr],
            ["x", "u", "x_next", "p"],
            ["res", "jac_x", "jac_u", "jac_next"],
        )
        self._runtime = Cusadi2PlanRuntime(self._fn, parallel_mode=parallel_mode)
        self._res_fn = ca.Function(
            f"{name}_res", [x, u, xn, p], [r_expr], ["x", "u", "x_next", "p"], ["res"]
        )
        self._res_runtime = Cusadi2PlanRuntime(self._res_fn)

    @property
    def uses_analytic_jacobian(self) -> bool:
        return self._uses_analytic_jac

    def solver_kind(self) -> str | None:
        return self._solver_kind

    def state_spec(self) -> VariableSpec:
        return self._x_spec

    def input_spec(self) -> VariableSpec:
        return self._u_spec

    def residual_spec(self) -> VariableSpec:
        return self._r_spec

    def params(self) -> CuteTensorLike:
        return self._params

    def casadi_function(self) -> Any:
        return self._fn

    def plan_runtime(self) -> Cusadi2PlanRuntime:
        return self._runtime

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
        self._res_runtime.eval_gpu(
            (
                _SymbolicDeps.unwrap(state),
                _SymbolicDeps.unwrap(control),
                _SymbolicDeps.unwrap(next_state),
                _SymbolicDeps.unwrap(params),
            ),
            (_SymbolicDeps.unwrap(out_residual),),
            stream=stream,
        )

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
    ) -> None:
        self._runtime.eval_gpu(
            (
                _SymbolicDeps.unwrap(state),
                _SymbolicDeps.unwrap(control),
                _SymbolicDeps.unwrap(next_state),
                _SymbolicDeps.unwrap(params),
            ),
            (
                _SymbolicDeps.unwrap(out_residual),
                _SymbolicDeps.unwrap(out_jac_state),
                _SymbolicDeps.unwrap(out_jac_control),
                _SymbolicDeps.unwrap(out_jac_next),
            ),
            stream=stream,
        )


class SymbolicCost(CostFunc, ContractBase):
    """CasADi symbolic stage cost ``l(x, u)`` -> GPU ``CostFunc``.

    ``hessian_mode="gauss_newton"`` omits second-order constraint Hessians downstream;
    ``hessian_mode="exact"`` opts in to exact second-order derivatives.
    """

    VALID_HESSIAN_MODES: ClassVar[frozenset[str]] = frozenset({"gauss_newton", "exact"})

    def __init__(
        self,
        state_dim: int,
        input_dim: int,
        expr_fn: Callable[[Any, Any], Any],
        *,
        hessian_mode: str = "gauss_newton",
        name: str = "symbolic_cost",
        parallel_mode: str = "auto",
    ) -> None:
        super().__init__()
        if hessian_mode not in self.VALID_HESSIAN_MODES:
            raise ValueError(
                f"Unknown hessian_mode={hessian_mode!r}; expected one of "
                f"{sorted(self.VALID_HESSIAN_MODES)}."
            )
        ca = _SymbolicDeps.casadi()
        self._hessian_mode = hessian_mode
        x = ca.SX.sym("x", state_dim)
        u = ca.SX.sym("u", input_dim)
        c_expr = expr_fn(x, u)
        hx, gx = ca.hessian(c_expr, x)
        hu, gu = ca.hessian(c_expr, u)
        self._fn = ca.Function(
            name,
            [x, u],
            [c_expr, gx, gu, hx, hu],
            ["x", "u"],
            ["cost", "grad_x", "grad_u", "hess_x", "hess_u"],
        )
        self._runtime = Cusadi2PlanRuntime(self._fn, parallel_mode=parallel_mode)

    @property
    def hessian_mode(self) -> str:
        return self._hessian_mode

    def casadi_function(self) -> Any:
        return self._fn

    def plan_runtime(self) -> Cusadi2PlanRuntime:
        return self._runtime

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
    ) -> None:
        self._runtime.eval_gpu(
            (_SymbolicDeps.unwrap(state), _SymbolicDeps.unwrap(control)),
            (
                _SymbolicDeps.unwrap(out_cost),
                _SymbolicDeps.unwrap(out_grad_state),
                _SymbolicDeps.unwrap(out_grad_control),
                _SymbolicDeps.unwrap(out_hess_state),
                _SymbolicDeps.unwrap(out_hess_control),
            ),
            stream=stream,
        )


class SymbolicTerminalCost(TerminalCostFunc, ContractBase):
    """CasADi symbolic terminal cost ``l_f(x)`` -> GPU ``TerminalCostFunc``."""

    def __init__(
        self,
        state_dim: int,
        expr_fn: Callable[[Any], Any],
        *,
        name: str = "symbolic_terminal_cost",
        parallel_mode: str = "auto",
    ) -> None:
        super().__init__()
        ca = _SymbolicDeps.casadi()
        x = ca.SX.sym("x", state_dim)
        c_expr = expr_fn(x)
        hx, gx = ca.hessian(c_expr, x)
        self._fn = ca.Function(name, [x], [c_expr, gx, hx], ["x"], ["cost", "grad", "hess"])
        self._runtime = Cusadi2PlanRuntime(self._fn, parallel_mode=parallel_mode)

    def casadi_function(self) -> Any:
        return self._fn

    def plan_runtime(self) -> Cusadi2PlanRuntime:
        return self._runtime

    def eval_quad(
        self,
        state: CuteTensorLike,
        out_cost: CuteTensorLike,
        out_grad: CuteTensorLike,
        out_hess: CuteTensorLike,
        *,
        stream: CuteStreamLike,
    ) -> None:
        self._runtime.eval_gpu(
            (_SymbolicDeps.unwrap(state),),
            (
                _SymbolicDeps.unwrap(out_cost),
                _SymbolicDeps.unwrap(out_grad),
                _SymbolicDeps.unwrap(out_hess),
            ),
            stream=stream,
        )


class SymbolicConstraint(ConstraintFunc, ContractBase):
    """CasADi symbolic inequality constraint ``c(x, u) <= 0`` -> GPU ``ConstraintFunc``.

    Optional ``jac_fn(x, u) -> (jac_x, jac_u)`` supplies analytic Jacobians directly.
    ``hessian_mode="gauss_newton"`` omits/zeros constraint Hessians.
    """

    def __init__(
        self,
        state_dim: int,
        input_dim: int,
        residual_dim: int,
        expr_fn: Callable[[Any, Any], Any],
        *,
        jac_fn: Callable[[Any, Any], tuple[Any, Any]] | None = None,
        hessian_mode: str = "gauss_newton",
        name: str = "symbolic_constraint",
        solver_kind: str | None = None,
        parallel_mode: str = "auto",
    ) -> None:
        super().__init__()
        if hessian_mode not in SymbolicCost.VALID_HESSIAN_MODES:
            raise ValueError(
                f"Unknown hessian_mode={hessian_mode!r}; expected one of "
                f"{sorted(SymbolicCost.VALID_HESSIAN_MODES)}."
            )
        ca = _SymbolicDeps.casadi()
        self._solver_kind = solver_kind
        self._hessian_mode = hessian_mode
        self._uses_analytic_jac = jac_fn is not None
        self._r_spec = VariableSpec(name="c_ineq", shape=(residual_dim,), dtype=DType.FLOAT64)
        x = ca.SX.sym("x", state_dim)
        u = ca.SX.sym("u", input_dim)
        c_expr = expr_fn(x, u)
        if jac_fn is not None:
            jx_expr, ju_expr = jac_fn(x, u)
        else:
            jx_expr = ca.jacobian(c_expr, x)
            ju_expr = ca.jacobian(c_expr, u)
        self._fn = ca.Function(
            name,
            [x, u],
            [c_expr, jx_expr, ju_expr],
            ["x", "u"],
            ["res", "jac_x", "jac_u"],
        )
        self._runtime = Cusadi2PlanRuntime(self._fn, parallel_mode=parallel_mode)

    @property
    def uses_analytic_jacobian(self) -> bool:
        return self._uses_analytic_jac

    @property
    def hessian_mode(self) -> str:
        return self._hessian_mode

    def solver_kind(self) -> str | None:
        return self._solver_kind

    def residual_spec(self) -> VariableSpec:
        return self._r_spec

    def casadi_function(self) -> Any:
        return self._fn

    def plan_runtime(self) -> Cusadi2PlanRuntime:
        return self._runtime

    def eval_and_linearize(
        self,
        state: CuteTensorLike,
        control: CuteTensorLike,
        out_residual: CuteTensorLike,
        out_jac_state: CuteTensorLike,
        out_jac_control: CuteTensorLike,
        *,
        stream: CuteStreamLike,
    ) -> None:
        self._runtime.eval_gpu(
            (_SymbolicDeps.unwrap(state), _SymbolicDeps.unwrap(control)),
            (
                _SymbolicDeps.unwrap(out_residual),
                _SymbolicDeps.unwrap(out_jac_state),
                _SymbolicDeps.unwrap(out_jac_control),
            ),
            stream=stream,
        )


class SymbolicBoundary(BoundaryFunc, ContractBase):
    """Focused boundary anchor wrapping a target ``CuteTensorLike``."""

    def __init__(self, target_tensor: CuteTensorLike) -> None:
        super().__init__()
        self._target = target_tensor

    def target(self) -> CuteTensorLike:
        return self._target


class SymbolicEdgeConstraint(EdgeEqualityFunc, ContractBase):
    """Dimension-inferred CasADi edge equality ``f(x_src, x_dst[, u_src, p]) = 0``.

    No mandatory ``(state_dim, input_dim, residual_dim)`` args: ``residual_dim`` is
    inferred directly from the symbolic expression output shape, and ``(state_dim,
    input_dim, param_dim)`` are inferred via :class:`OCPBuilder` calling :meth:`bind`
    (or passed optionally up front).
    """

    def __init__(
        self,
        expr_fn: Callable[..., Any],
        *,
        jac_fn: Callable[..., tuple[Any, Any, Any]] | None = None,
        hessian_mode: str = "gauss_newton",
        state_dim: int | None = None,
        input_dim: int | None = None,
        param_dim: int = 0,
        params: CuteTensorLike | None = None,
        name: str = "symbolic_edge_eq",
        solver_kind: str | None = None,
        parallel_mode: str = "auto",
    ) -> None:
        super().__init__()
        if hessian_mode not in SymbolicCost.VALID_HESSIAN_MODES:
            raise ValueError(
                f"Unknown hessian_mode={hessian_mode!r}; expected one of "
                f"{sorted(SymbolicCost.VALID_HESSIAN_MODES)}."
            )
        self._expr_fn = expr_fn
        self._jac_fn = jac_fn
        self._hessian_mode = hessian_mode
        self._uses_analytic_jac = jac_fn is not None
        self._name = name
        self._solver_kind = solver_kind
        self._parallel_mode = parallel_mode
        self._params = params
        self._state_dim: int | None = state_dim
        self._input_dim: int | None = input_dim
        self._param_dim: int = param_dim
        self._residual_dim: int | None = None
        self._fn: Any = None
        self._runtime: Cusadi2PlanRuntime | None = None
        self._arity: int = SymbolicEdgeConstraint._count_params(expr_fn)
        if state_dim is not None:
            self.bind(
                state_dim=state_dim,
                input_dim=input_dim if input_dim is not None else 0,
                param_dim=param_dim,
            )

    @property
    def uses_analytic_jacobian(self) -> bool:
        return self._uses_analytic_jac

    @property
    def hessian_mode(self) -> str:
        return self._hessian_mode

    @staticmethod
    def _count_params(fn: Callable[..., Any]) -> int:
        inspect_mod: Any = __import__("inspect")
        sig = inspect_mod.signature(fn)
        n = len(sig.parameters)
        if n < 2 or n > 4:
            raise ValueError(
                f"SymbolicEdgeConstraint expr_fn must take 2..4 args "
                f"(x_src, x_dst[, u_src, p]), got {n}."
            )
        return int(n)

    @property
    def is_bound(self) -> bool:
        return self._runtime is not None

    @property
    def state_dim(self) -> int | None:
        return self._state_dim

    @property
    def input_dim(self) -> int | None:
        return self._input_dim

    @property
    def param_dim(self) -> int:
        return self._param_dim

    @property
    def residual_dim(self) -> int:
        if self._residual_dim is None:
            raise RuntimeError("SymbolicEdgeConstraint is not bound yet; call bind(...) first.")
        return self._residual_dim

    def bind(
        self,
        *,
        state_dim: int,
        input_dim: int = 0,
        param_dim: int = 0,
    ) -> SymbolicEdgeConstraint:
        """Compile CasADi ``SXFunction`` + GPU plan runtime using inferred dimensions."""
        ca = _SymbolicDeps.casadi()
        if state_dim <= 0:
            raise ValueError(f"state_dim must be positive, got {state_dim}")
        self._state_dim = state_dim
        self._input_dim = max(0, input_dim)
        p_d = param_dim
        if p_d <= 0 and self._params is not None:
            p_raw = _SymbolicDeps.unwrap(self._params)
            p_shape: Any = getattr(p_raw, "shape", None)
            if p_shape is not None and len(p_shape) >= 1:
                p_d = int(p_shape[-1])
        self._param_dim = max(0, p_d)

        x_src = ca.SX.sym("x_src", state_dim)
        x_dst = ca.SX.sym("x_dst", state_dim)
        u_src = ca.SX.sym("u_src", max(1, self._input_dim))
        p_sym = ca.SX.sym("p", max(1, self._param_dim))

        if self._arity == 2:
            r_expr = self._expr_fn(x_src, x_dst)
        elif self._arity == 3:
            r_expr = self._expr_fn(x_src, x_dst, u_src)
        else:
            r_expr = self._expr_fn(x_src, x_dst, u_src, p_sym)

        r_shape = tuple(int(s) for s in r_expr.shape)
        r_dim = 1
        for s in r_shape:
            r_dim *= s
        self._residual_dim = r_dim

        if self._jac_fn is not None:
            if self._arity == 2:
                j_src, j_dst, j_u = self._jac_fn(x_src, x_dst)
            elif self._arity == 3:
                j_src, j_dst, j_u = self._jac_fn(x_src, x_dst, u_src)
            else:
                j_src, j_dst, j_u = self._jac_fn(x_src, x_dst, u_src, p_sym)
        else:
            j_src = ca.jacobian(r_expr, x_src)
            j_dst = ca.jacobian(r_expr, x_dst)
            j_u = ca.jacobian(r_expr, u_src)

        if self._arity == 2:
            in_syms = [x_src, x_dst]
            in_names = ["x_src", "x_dst"]
        elif self._arity == 3:
            in_syms = [x_src, x_dst, u_src]
            in_names = ["x_src", "x_dst", "u_src"]
        else:
            in_syms = [x_src, x_dst, u_src, p_sym]
            in_names = ["x_src", "x_dst", "u_src", "p"]

        self._fn = ca.Function(
            self._name,
            in_syms,
            [r_expr, j_src, j_dst, j_u],
            in_names,
            ["res", "jac_src", "jac_dst", "jac_u"],
        )
        self._runtime = Cusadi2PlanRuntime(self._fn, parallel_mode=self._parallel_mode)
        return self

    def solver_kind(self) -> str | None:
        return self._solver_kind

    def casadi_function(self) -> Any:
        if self._fn is None:
            raise RuntimeError("SymbolicEdgeConstraint is not bound yet; call bind(...) first.")
        return self._fn

    def plan_runtime(self) -> Cusadi2PlanRuntime:
        if self._runtime is None:
            raise RuntimeError("SymbolicEdgeConstraint is not bound yet; call bind(...) first.")
        return self._runtime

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
    ) -> None:
        if self._runtime is None:
            raise RuntimeError("SymbolicEdgeConstraint is not bound yet; call bind(...) first.")
        if self._arity == 2:
            in_t: tuple[Any, ...] = (
                _SymbolicDeps.unwrap(state_src),
                _SymbolicDeps.unwrap(state_dst),
            )
        elif self._arity == 3:
            in_t = (
                _SymbolicDeps.unwrap(state_src),
                _SymbolicDeps.unwrap(state_dst),
                _SymbolicDeps.unwrap(control_src),
            )
        else:
            in_t = (
                _SymbolicDeps.unwrap(state_src),
                _SymbolicDeps.unwrap(state_dst),
                _SymbolicDeps.unwrap(control_src),
                _SymbolicDeps.unwrap(params),
            )
        self._runtime.eval_gpu(
            in_t,
            (
                _SymbolicDeps.unwrap(out_residual),
                _SymbolicDeps.unwrap(out_jac_src),
                _SymbolicDeps.unwrap(out_jac_dst),
                _SymbolicDeps.unwrap(out_jac_control),
            ),
            stream=stream,
        )


class PrecomputePlan(ContractBase):
    """Moto-style parameter-only ``p -> precomputed_p`` remap with version-token caching.

    Runs on GPU via :class:`Cusadi2PlanRuntime` ONLY when the input parameter tensor ``p``
    changes (zero host-device sync, zero recompute when only ``(x, u)`` change).
    """

    def __init__(
        self,
        param_dim: int,
        expr_fn: Callable[[Any], Any],
        *,
        name: str = "precompute_remap",
        parallel_mode: str = "auto",
    ) -> None:
        super().__init__()
        ca = _SymbolicDeps.casadi()
        p = ca.SX.sym("p", param_dim)
        out_expr = expr_fn(p)
        self._out_dim = int(out_expr.shape[0]) * int(out_expr.shape[1])
        self._fn = ca.Function(name, [p], [out_expr], ["p"], ["p_out"])
        self._runtime = Cusadi2PlanRuntime(self._fn, parallel_mode=parallel_mode)

    @property
    def out_dim(self) -> int:
        return self._out_dim

    @property
    def eval_calls(self) -> int:
        return self._runtime.eval_calls

    @property
    def eval_skipped(self) -> int:
        return self._runtime.eval_skipped

    def plan_runtime(self) -> Cusadi2PlanRuntime:
        return self._runtime

    def casadi_function(self) -> Any:
        return self._fn

    def eval_gpu(
        self,
        params: CuteTensorLike,
        out_precomputed: CuteTensorLike,
        *,
        stream: CuteStreamLike,
    ) -> None:
        """Evaluate ``p -> precomputed_p`` on GPU, skipping launch if ``p`` is unchanged."""
        self._runtime.eval_gpu(
            (_SymbolicDeps.unwrap(params),),
            (_SymbolicDeps.unwrap(out_precomputed),),
            stream=stream,
        )


class Cusadi2PlanExporter(ContractBase):
    """Exports lowered ``casadi.Function`` bundles via real ``cusadi2.write_plan``."""

    @staticmethod
    def export_plans(
        functions: Mapping[str, Any],
        output_dir: str,
        *,
        n_stages: int = 1,
        write_kernel: bool = True,
        dtype: str = "double",
    ) -> dict[str, str]:
        """Write ``<name>.plan`` files (and optional kernel source) via external ``cusadi2``."""
        imp: Any = __import__("importlib.util", fromlist=["find_spec"])
        if imp.find_spec("cusadi2") is None:
            raise ImportError(
                "Optional external 'cusadi2' package is required for binary .plan/CUDA export. "
                "Runtime GPU evaluation uses the vendored pure-Python extractor with no install."
            )
        c2: Any = __import__("cusadi2")
        os_mod: Any = __import__("os")
        os_mod.makedirs(output_dir, exist_ok=True)
        written: dict[str, str] = {}
        for name, obj in functions.items():
            fn = obj.casadi_function() if hasattr(obj, "casadi_function") else obj
            if hasattr(fn, "is_a") and not fn.is_a("SXFunction"):
                fn = fn.expand()
            plan_path = str(os_mod.path.join(output_dir, f"{name}.plan"))
            c2.write_plan(fn, plan_path, n_stages=n_stages)
            written[name] = plan_path
        if write_kernel:
            k_path = str(os_mod.path.join(output_dir, "cusadi2_kernel.cu"))
            c2.write_kernel_source(k_path, dtype=dtype)
            written["_kernel_source"] = k_path
        return written


class SymbolicOcpBuilder(ContractBase):
    """Lowers symbolic (and/or mixed analytic) stage funcs into ``ProblemFormulation``."""

    VALID_HESSIAN_MODES: ClassVar[frozenset[str]] = frozenset({"gauss_newton", "exact"})

    @staticmethod
    def sym(
        name: str,
        init_or_shape: int | tuple[int, ...] | VariableSpec | object | None = None,
    ) -> Any:
        """Create a CasADi ``SX.sym`` with shape inferred from int, tuple, spec, or tensor."""
        ca = _SymbolicDeps.casadi()
        if init_or_shape is None:
            return ca.SX.sym(name, 1)
        if isinstance(init_or_shape, int) and not isinstance(init_or_shape, bool):
            return ca.SX.sym(name, init_or_shape)
        if isinstance(init_or_shape, tuple):
            dim = 1
            for s in init_or_shape:
                dim *= int(s)
            return ca.SX.sym(name, dim)
        if isinstance(init_or_shape, VariableSpec):
            dim = 1
            for s in init_or_shape.shape:
                dim *= int(s)
            return ca.SX.sym(name, dim)
        raw_shape: Any = getattr(init_or_shape, "shape", None)
        if raw_shape is not None and len(raw_shape) >= 1:
            return ca.SX.sym(name, int(raw_shape[-1]))
        raise ValueError(
            f"Cannot infer symbol shape for {name!r} from {type(init_or_shape).__name__}"
        )

    @staticmethod
    def build_chain(
        name: str,
        *,
        batch_size: int,
        horizon: int,
        state_dim: int,
        input_dim: int,
        dynamics: DynamicsFunc | ImplicitDynamicsFunc,
        cost: CostFunc,
        constraints: ConstraintFunc | None = None,
        terminal_cost: TerminalCostFunc | None = None,
        initial_boundary: BoundaryFunc | None = None,
        terminal_boundary: BoundaryFunc | None = None,
        node_overrides: Mapping[str, ContractBase] | None = None,
        hessian_mode: str = "gauss_newton",
    ) -> ProblemFormulation:
        """Assemble a chain ``ProblemFormulation`` accepting mixed symbolic/analytic funcs."""
        if hessian_mode not in SymbolicOcpBuilder.VALID_HESSIAN_MODES:
            raise ValueError(
                f"Unknown hessian_mode={hessian_mode!r}; expected one of "
                f"{sorted(SymbolicOcpBuilder.VALID_HESSIAN_MODES)}."
            )
        stub = _ZeroOrderStub(state_dim, input_dim)
        x_spec = VariableSpec(name="x", shape=(state_dim,), dtype=DType.FLOAT64)
        u_spec = VariableSpec(name="u", shape=(input_dim,), dtype=DType.FLOAT64)
        nodes = tuple(
            ProblemNode(name=f"n_{t}", state=x_spec, input=u_spec, funcs=stub)
            for t in range(horizon)
        )
        edges = tuple(ProblemEdge(src=f"n_{t}", dst=f"n_{t + 1}") for t in range(horizon - 1))
        funcs: dict[str, ContractBase] = {}
        for t in range(horizon):
            key = f"n_{t}"
            funcs[f"{key}.dynamics"] = dynamics
            funcs[f"{key}.cost"] = cost
            if constraints is not None:
                funcs[f"{key}.constraints"] = constraints
        if terminal_cost is not None:
            funcs[f"n_{horizon - 1}.terminal_cost"] = terminal_cost
        if initial_boundary is not None:
            funcs["n_0.boundary_init"] = initial_boundary
        if terminal_boundary is not None:
            funcs[f"n_{horizon - 1}.boundary_term"] = terminal_boundary
        if node_overrides is not None:
            for k, v in node_overrides.items():
                funcs[k] = v
        return ProblemFormulation(
            name=name,
            nodes=nodes,
            edges=edges,
            funcs=funcs,
            batch_size=batch_size,
        )
