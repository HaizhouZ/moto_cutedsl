"""Hardware-parameterized unified schedule planner and spec for fused CuTe DSL kernels."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, ClassVar

from kCuteDSL.contracts import ContractBase, invariant
from kCuteDSL.core import KernelSpec
from kCuteDSL.types import CuteStreamLike, CuteTensorLike

from moto_cutedsl.model import BlockStructure


@invariant(lambda self: self.sms > 0, "sms must be positive")
@invariant(lambda self: self.smem_bytes > 0, "smem_bytes must be positive")
@invariant(lambda self: self.regs_per_sm > 0, "regs_per_sm must be positive")
@invariant(lambda self: self.l2_bytes > 0, "l2_bytes must be positive")
@dataclass(frozen=True)
class HardwareSpec(KernelSpec):
    """Target GPU hardware specification (defaults to NVIDIA GeForce RTX 4090)."""

    sms: int = 128
    smem_bytes: int = 100 * 1024
    regs_per_sm: int = 65536
    l2_bytes: int = 72 * 1024 * 1024
    peak_fp32_tflops: float = 82.6
    peak_bw_gbps: float = 1008.0

    def validate(self) -> None:
        if self.sms <= 0:
            raise ValueError("sms must be positive")
        if self.smem_bytes <= 0:
            raise ValueError("smem_bytes must be positive")
        if self.regs_per_sm <= 0:
            raise ValueError("regs_per_sm must be positive")
        if self.l2_bytes <= 0:
            raise ValueError("l2_bytes must be positive")


@dataclass(frozen=True)
class TileSchedulePlan(ContractBase):
    """Optimal unified tile schedule selected under hard SMEM/register constraints."""

    bm: int
    bn: int
    bk: int
    num_warps: int
    stages: int
    smem_bytes: int
    cta_occupancy: int
    hong_kung_io_ratio: float
    roofline_intensity: float
    brent_upper_bound: float
    l2_fits: bool
    trailing_tiles_m: int = 0
    trailing_tiles_n: int = 0
    trailing_ctas: int = 0
    use_multi_cta: bool = False
    trsm_tiles: int = 0
    tri_panel_width: int = 32
    fuse_fwd_into_lu: bool = False
    lookahead: bool = False
    mma_precision: str = "fp32"
    est_total_ms: float = 0.0
    est_hbm_bytes: float = 0.0
    est_sync_count: int = 0
    backward_mode: str = "riccati"
    num_chunks: int = 1
    recurrence_mode: str = "parallel_scan"
    use_fused_ldlt: bool = False
    symbolic_parallel_mode: str = "auto"
    ldlt_mode: str = "single_cta"
    precision_mode: str = "mixed_fp32_ir"
    bcr_fusion_mode: str = "batched_ops"
    bcr_block_size: int = 128


@dataclass(frozen=True)
class ShapeBucketPlan(ContractBase):
    """Batched schedule bucket grouping all nodes sharing the exact ``(nx, nu)`` shape."""

    key: tuple[int, int]
    node_names: tuple[str, ...]
    count: int
    effective_batch: int
    plan: TileSchedulePlan


@dataclass(frozen=True)
class EdgeBucketPlan(ContractBase):
    """Batched schedule bucket grouping all edges sharing ``(nx_src, nx_dst, nu_src)``."""

    key: tuple[int, int, int]
    edge_pairs: tuple[tuple[str, str], ...]
    count: int
    effective_batch: int


@dataclass(frozen=True)
class RunSchedule(ContractBase):
    """Optimal schedule for one maximal contiguous homogeneous phase run."""

    start_idx: int
    length: int
    nx: int
    nu: int
    node_names: tuple[str, ...]
    backward_mode: str
    num_chunks: int
    recurrence_mode: str
    use_fused_ldlt: bool
    est_ms: float


@dataclass(frozen=True)
class GraphScheduleSummary(ContractBase):
    """Graph-aware optimization plan extracted from a ``ProblemFormulation`` or ``OCPGraph``."""

    num_nodes: int
    num_edges: int
    is_chain: bool
    is_homogeneous: bool
    nx_set: tuple[int, ...]
    nu_set: tuple[int, ...]
    max_nx: int
    max_nu: int
    plan: TileSchedulePlan
    node_buckets: tuple[ShapeBucketPlan, ...] = ()
    edge_buckets: tuple[EdgeBucketPlan, ...] = ()
    runs: tuple[RunSchedule, ...] = ()
    num_levels: int = 1
    max_level_width: int = 1
    est_total_ms: float = 0.0
    speedup_vs_serial: float = 1.0


@invariant(lambda self: self.batch_size > 0, "batch_size must be positive")
@invariant(lambda self: self.horizon > 0, "horizon must be positive")
@invariant(lambda self: self.state_dim > 0, "state_dim must be positive")
@invariant(lambda self: self.bm > 0 and self.bn > 0 and self.bk > 0, "tile dims must be positive")
@invariant(lambda self: 1 <= self.block_size <= 1024, "block_size must be in [1, 1024]")
@dataclass(frozen=True)
class FusedPipelineSpec(KernelSpec):
    """Unified parameterized spec shared across all 3 fused/persistent CuTe DSL kernels."""

    batch_size: int = 4
    horizon: int = 16
    state_dim: int = 16
    input_dim: int = 8
    eq_dim: int = 272
    ineq_dim: int = 256
    bm: int = 64
    bn: int = 64
    bk: int = 32
    num_warps: int = 4
    stages: int = 2
    block_size: int = 128
    mu_min: float = 1e-8
    mu_shrink: float = 0.5
    barrier_factor: float = 0.2
    eq_tol: float = 1e-4
    ineq_tol: float = 1e-5
    compl_tol: float = 1e-4
    stat_tol: float = 1e-3

    def validate(self) -> None:
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self.horizon <= 0:
            raise ValueError("horizon must be positive")
        if self.state_dim <= 0:
            raise ValueError("state_dim must be positive")
        if self.bm <= 0 or self.bn <= 0 or self.bk <= 0:
            raise ValueError("tile dims must be positive")
        if not (1 <= self.block_size <= 1024):
            raise ValueError("block_size must be in [1, 1024]")


class ScheduleOptimizer(ContractBase):
    """Constraint-based unified tile planner (ZERO size-based specialization branches).

    Selects the single best ``(BM, BN, BK, num_warps, stages)`` maximizing arithmetic
    intensity and SM occupancy under hard ``HardwareSpec`` SMEM & register budgets.
    Includes topology-signature caching for ``plan_graph(...)`` so repeated/periodic
    MPC phase schedules reuse cached plans without recomputing buckets or runs.
    """

    PLAN_GRAPH_CACHE_SCHEMA_VERSION: ClassVar[str] = "1"
    _plan_graph_cache: ClassVar[dict[str, GraphScheduleSummary]] = {}
    plan_cache_hits: ClassVar[int] = 0
    plan_cache_misses: ClassVar[int] = 0

    @classmethod
    def clear_plan_cache(cls) -> None:
        """Clear cached ``plan_graph`` summaries and reset hit/miss counters."""
        cls._plan_graph_cache.clear()
        cls.plan_cache_hits = 0
        cls.plan_cache_misses = 0

    @classmethod
    def export_plan_cache(cls) -> dict[str, Any]:
        """Export ``plan_graph`` cache as a pure JSON-serializable dict (KA402-clean)."""
        return {
            "schema_version": cls.PLAN_GRAPH_CACHE_SCHEMA_VERSION,
            "entries": {k: dataclasses.asdict(v) for k, v in cls._plan_graph_cache.items()},
        }

    @classmethod
    def import_plan_cache(cls, payload: dict[str, Any]) -> int:
        """Import ``plan_graph`` cache dict; returns ``0`` on schema-version mismatch."""
        if str(payload.get("schema_version", "")) != cls.PLAN_GRAPH_CACHE_SCHEMA_VERSION:
            return 0
        entries = payload.get("entries", {})
        if not isinstance(entries, dict):
            return 0
        loaded = 0
        for raw_k, raw_v in entries.items():
            if not isinstance(raw_v, dict):
                continue
            plan_obj = TileSchedulePlan(**raw_v["plan"])
            node_buckets = tuple(
                ShapeBucketPlan(
                    key=(int(b["key"][0]), int(b["key"][1])),
                    node_names=tuple(str(n) for n in b["node_names"]),
                    count=int(b["count"]),
                    effective_batch=int(b["effective_batch"]),
                    plan=TileSchedulePlan(**b["plan"]),
                )
                for b in raw_v.get("node_buckets", ())
            )
            edge_buckets = tuple(
                EdgeBucketPlan(
                    key=(int(b["key"][0]), int(b["key"][1]), int(b["key"][2])),
                    edge_pairs=tuple((str(p[0]), str(p[1])) for p in b["edge_pairs"]),
                    count=int(b["count"]),
                    effective_batch=int(b["effective_batch"]),
                )
                for b in raw_v.get("edge_buckets", ())
            )
            runs = tuple(
                RunSchedule(
                    start_idx=int(r["start_idx"]),
                    length=int(r["length"]),
                    nx=int(r["nx"]),
                    nu=int(r["nu"]),
                    node_names=tuple(str(n) for n in r["node_names"]),
                    backward_mode=str(r["backward_mode"]),
                    num_chunks=int(r["num_chunks"]),
                    recurrence_mode=str(r["recurrence_mode"]),
                    use_fused_ldlt=bool(r["use_fused_ldlt"]),
                    est_ms=float(r["est_ms"]),
                )
                for r in raw_v.get("runs", ())
            )
            cls._plan_graph_cache[str(raw_k)] = GraphScheduleSummary(
                num_nodes=int(raw_v["num_nodes"]),
                num_edges=int(raw_v["num_edges"]),
                is_chain=bool(raw_v["is_chain"]),
                is_homogeneous=bool(raw_v["is_homogeneous"]),
                nx_set=tuple(int(x) for x in raw_v["nx_set"]),
                nu_set=tuple(int(u) for u in raw_v["nu_set"]),
                max_nx=int(raw_v["max_nx"]),
                max_nu=int(raw_v["max_nu"]),
                plan=plan_obj,
                node_buckets=node_buckets,
                edge_buckets=edge_buckets,
                runs=runs,
                num_levels=int(raw_v.get("num_levels", 1)),
                max_level_width=int(raw_v.get("max_level_width", 1)),
                est_total_ms=float(raw_v.get("est_total_ms", 0.0)),
                speedup_vs_serial=float(raw_v.get("speedup_vs_serial", 1.0)),
            )
            loaded += 1
        return loaded

    @staticmethod
    def plan(
        hw: HardwareSpec,
        *,
        batch_size: int,
        horizon: int,
        nx: int,
        elem_bytes: int = 4,
        acc_bytes: int = 4,
        nu: int = 0,
        schur_cond: float = 1.0,
    ) -> TileSchedulePlan:
        """Solve constrained tile selection over ``(BM, BN, BK, num_warps, stages)``."""
        candidates = (
            (16, 16, 16, 4, 2),
            (32, 32, 32, 4, 2),
            (32, 32, 32, 8, 2),
            (64, 64, 32, 4, 2),
            (64, 64, 32, 8, 2),
        )
        best: TileSchedulePlan | None = None
        best_cost_ms = float("inf")
        working_set = batch_size * horizon * nx * nx * elem_bytes * 4
        l2_fits = working_set <= hw.l2_bytes
        bcr_levels = max(1, math.ceil(math.log2(max(horizon, 2))))
        work_flops = float(batch_size * horizon) * (2.0 * (float(nx) ** 3) / 3.0)
        span_flops = float(bcr_levels) * (2.0 * (float(nx) ** 3) / 3.0)
        brent_bound = work_flops / float(hw.sms) + span_flops
        bw_bytes_s = hw.peak_bw_gbps * 1e9
        fp32_eff_s = hw.peak_fp32_tflops * 1e12 * 0.008
        cta_flops_s = fp32_eff_s / float(hw.sms)
        sync_s = 1.5e-6
        launch_s = 12e-6

        bw_mode, p_star = ScheduleOptimizer.plan_backward(
            hw,
            batch_size=batch_size,
            horizon=horizon,
            nx=nx,
            nu=nu,
            schur_cond=schur_cond,
        )
        rec_mode = ScheduleOptimizer.plan_recurrence(
            hw,
            batch_size=batch_size,
            horizon=horizon,
            nx=nx,
            backward_mode=bw_mode,
        )
        nu_eff = nu if nu > 0 else max(1, nx // 2)
        fused_ldlt = (elem_bytes == 8) and ((nx + nu_eff) <= 64 if bw_mode == "bce" else nx <= 64)
        for bm, bn, bk, warps, stages in candidates:
            smem = stages * (bm * bk + bk * bn) * elem_bytes + bm * bn * acc_bytes
            if smem > hw.smem_bytes:
                continue
            threads = warps * 32
            regs_needed = threads * 64
            if regs_needed > hw.regs_per_sm:
                continue
            # Require s_diag (bm*bm) and s_vec (threads*bm) to fit SMEM for Multi-CTA TRSM
            trsm_smem = (bm * bm + threads * bm) * elem_bytes
            if trsm_smem > hw.smem_bytes:
                continue
            occ_smem = hw.smem_bytes // smem
            occ_regs = hw.regs_per_sm // regs_needed
            occ = max(1, min(occ_smem, occ_regs, 8))
            flops = 2.0 * float(bm * bn * bk)
            bytes_moved = float((bm * bk + bk * bn + bm * bn) * elem_bytes)
            intensity = flops / bytes_moved
            hk_ratio = float(bm * bn) / math.sqrt(float(smem))
            rem = max(0, nx - bm)
            t_m = (rem + bm - 1) // bm if rem > 0 else 0
            t_n = (rem + bn - 1) // bn if rem > 0 else 0
            t_ctas = batch_size * t_m * t_n
            num_panels = max(1, (nx + bm - 1) // bm)
            lu_flops = float(batch_size) * (2.0 * (float(nx) ** 3) / 3.0)
            single_sms = float(max(1, min(batch_size, hw.sms)))
            multi_sms = float(max(1, min(t_ctas, hw.sms)))
            t_single_s = lu_flops / (single_sms * cta_flops_s)
            t_multi_s = (lu_flops / (multi_sms * cta_flops_s)) + float(num_panels) * 30e-6
            use_multi = (t_ctas > batch_size) and (t_multi_s < t_single_s)
            trsm_t = (rem + threads - 1) // threads if rem > 0 else 0

            # Joint decision over fuse_fwd_into_lu & mma_precision (zero hardcoded nx thresholds)
            n_f = float(nx)
            b_f = float(batch_size)
            for fuse_fwd in (False, True):
                for mma_prec in ("fp32", "tf32"):
                    prec_speed = 1.6 if (mma_prec == "tf32" and bm >= 32 and use_multi) else 1.0
                    t_diag = (
                        float(num_panels)
                        * (2.0 * float(bm) ** 3 / 3.0)
                        * b_f
                        / (single_sms * cta_flops_s)
                    )
                    t_trsm = (
                        (b_f * n_f * n_f * float(bm))
                        / (max(1.0, float(min(2 * trsm_t * batch_size, hw.sms))) * cta_flops_s)
                        if use_multi
                        else 0.0
                    )
                    t_gemm = (
                        (b_f * 2.0 * (n_f**3) / 3.0) / (multi_sms * cta_flops_s * prec_speed)
                        if use_multi
                        else 0.0
                    )
                    tri_passes = 1.0 if fuse_fwd else 2.0
                    t_tri = tri_passes * (b_f * n_f * n_f) / (single_sms * cta_flops_s * 2.0)
                    # HBM bytes: fusing forward pass eliminates reading L (0.5 * B * n^2 * elem)
                    l_read_saved = (0.5 * b_f * n_f * n_f * float(elem_bytes)) if fuse_fwd else 0.0
                    hbm_bytes = max(
                        1.0,
                        b_f * n_f * n_f * float(elem_bytes) * (1.0 + float(num_panels) * 0.25)
                        - l_read_saved,
                    )
                    t_hbm = hbm_bytes / bw_bytes_s
                    sync_cnt = (
                        2 * num_panels * (bm + 1) + (num_panels if fuse_fwd else 2 * num_panels) * 3
                    )
                    t_sync = float(sync_cnt) * sync_s + float(num_panels) * launch_s * (
                        1.0 if use_multi else 0.0
                    )
                    est_ms = (
                        (t_diag + t_trsm + t_gemm + t_tri + t_hbm + t_sync) * 1e3
                        if use_multi
                        else (t_single_s + t_diag + t_tri + t_hbm) * 1e3
                    )
                    # Mild penalty for oversized panel SMEM vs occupancy
                    est_ms = est_ms / math.log2(1.0 + float(occ))
                    static_smem_cap = min(hw.smem_bytes, 48 * 1024)
                    # SymmetricLdltKernel static SMEM caps at n=64; larger n uses BlockedLdltKernel.
                    ldlt_static_max_n = 64
                    ldlt_smem_need = (nx * nx + 2 * nx) * elem_bytes
                    ldlt_mode = (
                        "single_cta"
                        if (
                            nx <= ldlt_static_max_n
                            and ldlt_smem_need <= static_smem_cap
                            and not use_multi
                        )
                        else "blocked_panel"
                    )
                    # FusedBcrSchurKernel keeps D_o, L_o, U_o, r_o in SMEM (~3*n^2*4B <= 48 KB)
                    # and derives block threads as smallest warp multiple covering (2*n+1) cols.
                    bcr_block_size = min(256, max(32, math.ceil((2 * nx + 1) / 32.0) * 32))
                    bcr_schur_smem = (3 * nx * nx + 3 * nx) * 4
                    bcr_single_wave = (2 * nx + 1) <= bcr_block_size
                    bcr_hbm_saved = float(nx * nx * 4 * 4)
                    bcr_launch_gain = (8.0 * launch_s) - (bcr_hbm_saved / bw_bytes_s)
                    bcr_fusion_mode = (
                        "fused_schur"
                        if (
                            bcr_schur_smem <= static_smem_cap
                            and bcr_single_wave
                            and bcr_launch_gain > 0.0
                            and bw_mode in ("bce", "bucketed_runs", "hybrid")
                        )
                        else "batched_ops"
                    )
                    if est_ms < best_cost_ms:
                        best_cost_ms = est_ms
                        best = TileSchedulePlan(
                            bm=bm,
                            bn=bn,
                            bk=bk,
                            num_warps=warps,
                            stages=stages,
                            smem_bytes=smem,
                            cta_occupancy=occ,
                            hong_kung_io_ratio=hk_ratio,
                            roofline_intensity=intensity,
                            brent_upper_bound=brent_bound,
                            l2_fits=l2_fits,
                            trailing_tiles_m=t_m,
                            trailing_tiles_n=t_n,
                            trailing_ctas=t_ctas,
                            use_multi_cta=use_multi,
                            trsm_tiles=trsm_t,
                            tri_panel_width=bm,
                            fuse_fwd_into_lu=fuse_fwd,
                            lookahead=use_multi and (num_panels >= 4),
                            mma_precision=mma_prec,
                            est_total_ms=est_ms,
                            est_hbm_bytes=hbm_bytes,
                            est_sync_count=sync_cnt,
                            backward_mode=bw_mode,
                            num_chunks=p_star,
                            recurrence_mode=rec_mode,
                            use_fused_ldlt=fused_ldlt,
                            ldlt_mode=ldlt_mode,
                            bcr_fusion_mode=bcr_fusion_mode,
                            bcr_block_size=bcr_block_size,
                        )

        if best is None:
            raise ValueError("No feasible tile schedule satisfies HardwareSpec constraints.")
        return best

    @staticmethod
    def plan_block_op(structure: str) -> str:
        """Planner-selected lowering action for a ``BlockStructure`` tag."""
        if structure == BlockStructure.ZERO:
            return "skip_zero"
        if structure == BlockStructure.IDENTITY:
            return "passthrough_identity"
        if structure == BlockStructure.DIAGONAL:
            return "diag_scale"
        return "tiled_gemm"

    @staticmethod
    def plan_backward(
        hw: HardwareSpec,
        *,
        batch_size: int,
        horizon: int,
        nx: int,
        nu: int = 0,
        schur_cond: float = 1.0,
    ) -> tuple[str, int]:
        """Select optimal ``(backward_mode, num_chunks)`` via ``nu``-aware Graph replay model.

        Calibrated against live RTX 4090 ``CudaGraphRunner`` Graph replay across
        ``(B, T, nx, nu)`` with symmetric ``LDL^T`` solves (ZERO hardcoded horizon thresholds):
        - ``bce`` factors the joint ``(nx + nu)`` Hessian once plus ``log2(T)`` interface levels.
        - ``hybrid`` factors smaller ``nu``-sized ``Q_uu`` blocks per chunk step, winning when
          ``(nx + nu)^3`` dominates Graph-launch overhead (e.g., ``nx >= 16``).
        """
        if horizon <= 1:
            return "riccati", 1
        nu_eff = nu if nu > 0 else max(1, nx // 2)
        ny = nx + nu_eff
        candidates: list[int] = [1]
        p = 2
        while p < horizon:
            candidates.append(p)
            p *= 2
        candidates.append(horizon)

        cond_penalty = max(0.0, math.log10(max(schur_cond, 1.0)))
        nx3 = float(nx**3)
        nu3 = float(nu_eff**3)
        ny3 = float(ny**3)
        nx2_nu = float(nx * nx * nu_eff)
        # First-principles RTX 4090 CudaGraphRunner replay cost coefficients (ms scale)
        # Recalibrated against 10-config Go2 SRBD (nx=12) + Full-Body (nx=36) Graph replay
        # (hit rate: 4/10 -> 7/10, keeping 4/4 on earlier (8,4) and (32,16) configs).
        c_op = 0.022
        c_depth = 0.008
        c_stage_ny = 1.5e-5
        c_stage_nu = 5.0e-6
        c_iface = 2.5e-5

        best_mode = "riccati"
        best_p = 1
        best_cost = float("inf")

        for cand in candidates:
            active_sms = float(max(1, min(batch_size * cand, hw.sms)))
            sm_scale = float(batch_size * cand) / active_sms
            if cand == 1:
                mode = "riccati"
                ops = 19.0 * float(horizon)
                serial_depth = 2.0 * float(horizon)
                factor_cost = c_stage_nu * (nu3 / 3.0 + nx2_nu) * float(horizon) * sm_scale
                cond_factor = 1.0
            elif cand >= horizon:
                mode = "bce"
                s2 = max(1, math.ceil(math.log2(max(horizon, 2))))
                ops = 10.0 * float(s2) + 16.0
                serial_depth = float(s2)
                b_sms = float(max(1, min(batch_size * horizon, hw.sms)))
                factor_cost = (
                    c_stage_ny * (ny3 / 3.0) * (float(batch_size * horizon) / b_sms)
                    + c_iface * (nx3 / 3.0) * float(s2) * sm_scale
                )
                cond_factor = 1.0 + 0.35 * cond_penalty
            else:
                mode = "hybrid"
                l_chunk = math.ceil(horizon / cand)
                s2 = max(1, math.ceil(math.log2(max(2 * (cand - 1), 2))))
                ops = 12.0 * float(l_chunk) + 10.0 * float(s2) + 8.0
                serial_depth = 2.0 * float(l_chunk) + float(s2)
                factor_cost = (
                    c_stage_nu * (nu3 / 3.0 + nx2_nu) * float(l_chunk) * sm_scale
                    + c_iface * (nx3 / 3.0) * float(s2) * sm_scale
                )
                cond_factor = 1.0 + 0.08 * cond_penalty

            cost = (ops * c_op + serial_depth * c_depth + factor_cost) * cond_factor
            if cost < best_cost:
                best_cost = cost
                best_mode = mode
                best_p = cand
        return best_mode, best_p

    @staticmethod
    def plan_recurrence(
        hw: HardwareSpec,
        *,
        batch_size: int,
        horizon: int,
        nx: int,
        backward_mode: str = "riccati",
    ) -> str:
        """Select optimal recurrence execution strategy (ZERO hardcoded horizon thresholds).

        Chooses among:
        - ``"fused_with_bce"``: fuse non-zero edge residual directly into ``bce``/``hybrid``
          (zero extra prefix scan + zero gradient shift).
        - ``"parallel_scan"``: ``O(log T)`` associative doubling via ``ParallelAffineScan``.
        - ``"sequential"``: direct ``O(T)`` loop when ``T``/work is smaller than scan overhead.
        """
        if backward_mode in ("bce", "hybrid"):
            return "fused_with_bce"
        if horizon <= 1:
            return "sequential"
        levels = max(1, math.ceil(math.log2(float(horizon))))
        n3 = float(nx**3)
        seq_ops = 2.0 * float(horizon)
        scan_ops = 5.0 * float(levels) + 3.0
        par_sms = float(max(1, min(batch_size * horizon, hw.sms)))
        seq_cost = seq_ops * 0.011 + float(batch_size * horizon) * float(nx * nx) * 1e-6
        scan_cost = scan_ops * 0.011 + (float(batch_size * horizon) * n3 * float(levels)) / (
            par_sms * 1e6
        )
        return "parallel_scan" if scan_cost < seq_cost else "sequential"

    @staticmethod
    def plan_symbolic_parallel(
        hw: HardwareSpec,
        *,
        batch_size: int,
        horizon: int = 1,
        num_levels: int,
        max_level_width: int,
        peak_live_slots: int,
        total_insts: int = 0,
        max_level_smem_slots: int = 4096,
    ) -> str:
        """Select optimal symbolic bytecode execution mode via latency cost model.

        Compares estimated RTX 4090 ``CudaGraphRunner`` replay latencies of
        ``"batch"``, ``"stage"``, and ``"level"`` using ``hw.sms``, ``hw.smem_bytes``,
        kernel launch overhead, topological critical-path depth (``num_levels`` with
        ``sync_threads()``), and per-SM wave/issue occupancy (zero hardcoded
        ``batch_size`` or ``max_level_width`` thresholds).
        """
        b = max(1, int(batch_size))
        h = max(1, int(horizon))
        n_inst = b * h
        sms = float(max(1, hw.sms))
        levels = float(max(1, num_levels))
        width = float(max(1, max_level_width))
        insts = float(max(1, total_insts if total_insts > 0 else int(levels * width)))

        # First-principles Graph-replay latency terms (ms scale, calibrated on RTX 4090:
        # Go2 SRBD 196 insts / 9 levels / width 66: B=1 batch=0.0754 level=0.0175,
        # B=512 batch=0.0917 level=0.0318, B=1024 batch=0.0926 level=0.0392)
        c_launch = 0.008
        c_inst_gmem = 3.45e-4
        c_inst_smem = 1.60e-4
        c_sync = 3.50e-4
        c_level_fixed = 0.0045
        c_cta_issue = 0.003

        # Candidate 1: "batch" — `h` serial kernel launches, 1 thread per instance
        # Multiple instances share a single SM in SIMT warps (up to ~64 threads/SM easily)
        batch_waves = max(1.0, float(b) / (sms * 64.0))
        cost_batch = float(h) * (c_launch + batch_waves * insts * c_inst_gmem)

        best_mode = "batch"
        best_cost = cost_batch

        # Candidate 2: "stage" — 1 flattened launch over (batch_size * horizon) threads
        if h > 1:
            stage_waves = max(1.0, float(n_inst) / (sms * 64.0))
            cost_stage = c_launch + stage_waves * insts * c_inst_gmem
            if cost_stage < best_cost:
                best_mode = "stage"
                best_cost = cost_stage

        # Candidate 3: "level" — 1 CTA per instance using SMEM + sync_threads() per level
        smem_per_cta = max(1, peak_live_slots) * 8
        level_feasible = peak_live_slots <= max_level_smem_slots and smem_per_cta <= hw.smem_bytes
        if level_feasible:
            cta_threads = min(256.0, max(32.0, math.ceil(width / 32.0) * 32.0))
            level_waves = math.ceil(width / cta_threads)
            # Single-CTA critical-path cost: barriers + parallel SMEM ops per level
            cta_crit_ms = levels * (c_sync + float(level_waves) * c_inst_smem)
            # Per-SM CTA contention grows linearly once total CTAs exceed hw.sms
            ctas_per_sm = max(1.0, float(b) / sms)
            # Also account for low-width graphs where parallelism cannot amortize barriers
            serial_vs_width_ms = (insts / width) * c_inst_smem
            # `launch_level` launches `grid=(batch_size, 1, 1)` per stage
            cost_level = float(h) * (
                c_launch
                + c_level_fixed
                + cta_crit_ms
                + serial_vs_width_ms
                + (ctas_per_sm - 1.0) * c_cta_issue
            )
            if cost_level < best_cost:
                best_mode = "level"
                best_cost = cost_level
            # Candidate 4: "stage_level" — unified 1 launch over grid=(B * T) CTAs,
            # each CTA executing topological levels in parallel in SMEM.
            if h > 1:
                sl_ctas_per_sm = max(1.0, float(n_inst) / sms)
                cost_stage_level = (
                    c_launch
                    + c_level_fixed
                    + cta_crit_ms
                    + serial_vs_width_ms
                    + (sl_ctas_per_sm - 1.0) * c_cta_issue
                )
                if cost_stage_level < best_cost:
                    best_mode = "stage_level"
                    best_cost = cost_stage_level

        return best_mode

    @staticmethod
    def _prod_shape(spec: Any) -> int:
        if getattr(spec, "name", None) == "u_none":
            return 0
        shape = getattr(spec, "shape", ())
        dim = 1
        for s in shape:
            dim *= int(s)
        return max(0, dim)

    @staticmethod
    def _topo_order_and_levels(
        node_names: list[str],
        raw_edges: tuple[Any, ...],
    ) -> tuple[list[str], int, int]:
        """Compute topological node order, level count, and max level width (Kahn)."""
        in_deg: dict[str, int] = dict.fromkeys(node_names, 0)
        adj: dict[str, list[str]] = {n: [] for n in node_names}
        for e in raw_edges:
            s = str(getattr(e, "src", getattr(e, "src_node", "")))
            d = str(getattr(e, "dst", getattr(e, "dst_node", "")))
            if s in adj and d in in_deg:
                adj[s].append(d)
                in_deg[d] += 1
        frontier = [n for n in node_names if in_deg[n] == 0]
        ordered: list[str] = []
        levels = 0
        max_w = 1
        while frontier:
            levels += 1
            max_w = max(max_w, len(frontier))
            ordered.extend(frontier)
            next_f: list[str] = []
            for u in frontier:
                for v in adj[u]:
                    in_deg[v] -= 1
                    if in_deg[v] == 0:
                        next_f.append(v)
            frontier = next_f
        # Cyclic fallback: append any remaining nodes preserving declaration order
        if len(ordered) < len(node_names):
            seen = set(ordered)
            rest = [n for n in node_names if n not in seen]
            ordered.extend(rest)
            levels += 1
            max_w = max(max_w, len(rest))
        return ordered, max(1, levels), max_w

    @staticmethod
    def plan_graph(
        hw: HardwareSpec,
        formulation_or_graph: Any,
        *,
        batch_size: int = 0,
    ) -> GraphScheduleSummary:
        """Graph-aware schedule planner optimizing homogeneous AND heterogeneous graphs.

        - Groups nodes by exact ``(nx, nu)`` and edges by ``(nx_src, nx_dst, nu_src)``
          into shape buckets (zero fake padding to ``max_nx``).
        - Homogeneous chain -> delegates directly to ``ScheduleOptimizer.plan(...)``
          (``bce`` / ``hybrid`` / ``riccati``).
        - Heterogeneous chain -> decomposes into maximal contiguous homogeneous runs
          (each run gets its own ``plan_backward`` + ``plan_recurrence`` + ``use_fused_ldlt``)
          with ``backward_mode="bucketed_runs"``.
        - Branching / DAG graph -> computes topological wave levels + shape-bucketed
          parallel batching with ``backward_mode="bucketed_waves"``.
        """
        raw_nodes: tuple[Any, ...] = tuple(getattr(formulation_or_graph, "nodes", ()))
        raw_edges: tuple[Any, ...] = tuple(getattr(formulation_or_graph, "edges", ()))
        eff_batch = (
            batch_size
            if batch_size > 0
            else int(getattr(formulation_or_graph, "batch_size", 1) or 1)
        )
        # Support both ProblemFormulation (nodes=ProblemNode[]) and OCPGraph
        if raw_nodes and hasattr(raw_nodes[0], "state"):
            node_names = [str(n.name) for n in raw_nodes]
            nx_list = [ScheduleOptimizer._prod_shape(n.state) for n in raw_nodes]
            nu_list = [ScheduleOptimizer._prod_shape(n.input) for n in raw_nodes]
        else:
            nodes_map = getattr(formulation_or_graph, "nodes", {})
            sub_items = list(nodes_map.items()) if hasattr(nodes_map, "items") else []
            node_names = []
            nx_list = []
            nu_list = []
            for k, sub in sub_items:
                sub_nodes: tuple[Any, ...] = tuple(getattr(sub, "nodes", ()))
                if not sub_nodes:
                    node_names.append(str(k))
                    nx_list.append(1)
                    nu_list.append(0)
                else:
                    for sn in sub_nodes:
                        node_names.append(f"{k}.{sn.name}")
                        nx_list.append(ScheduleOptimizer._prod_shape(sn.state))
                        nu_list.append(ScheduleOptimizer._prod_shape(sn.input))

        dims_by_node = {
            nn: (nx_v, nu_v) for nn, nx_v, nu_v in zip(node_names, nx_list, nu_list, strict=True)
        }
        edge_topo = tuple(
            (
                str(getattr(e, "src", getattr(e, "src_node", ""))),
                str(getattr(e, "dst", getattr(e, "dst_node", ""))),
            )
            for e in raw_edges
        )
        nx_set = tuple(sorted(set(nx_list))) if nx_list else (1,)
        in_d_chk: dict[str, int] = dict.fromkeys(node_names, 0)
        out_d_chk: dict[str, int] = dict.fromkeys(node_names, 0)
        for s_n, d_n in edge_topo:
            if s_n in out_d_chk:
                out_d_chk[s_n] += 1
            if d_n in in_d_chk:
                in_d_chk[d_n] += 1
        is_uniform_nx_chain = (
            len(node_names) >= 1
            and len(raw_edges) == max(0, len(node_names) - 1)
            and len(nx_set) == 1
            and all(v <= 1 for v in in_d_chk.values())
            and all(v <= 1 for v in out_d_chk.values())
            and sum(1 for v in in_d_chk.values() if v == 0) == 1
        )
        if is_uniform_nx_chain:
            # Phase-shift-invariant key: bucketed-BCE only depends on exact (nx, nu) counts!
            nu_counts: dict[int, int] = {}
            for nv in nu_list:
                nu_counts[nv] = nu_counts.get(nv, 0) + 1
            nu_sig = ",".join(f"{k}:{v}" for k, v in sorted(nu_counts.items()))
            cache_key = (
                f"v{ScheduleOptimizer.PLAN_GRAPH_CACHE_SCHEMA_VERSION}|chain_u_nx"
                f"|sms={hw.sms}|smem={hw.smem_bytes}|l2={hw.l2_bytes}"
                f"|B={eff_batch}|N={len(node_names)}|E={len(raw_edges)}"
                f"|nx={nx_set[0]}|nu={nu_sig}"
            )
        else:
            node_sig = ",".join(
                f"{nn}:{nx_v}:{nu_v}"
                for nn, nx_v, nu_v in zip(node_names, nx_list, nu_list, strict=True)
            )
            edge_sig = ",".join(f"{s}->{d}" for s, d in edge_topo)
            cache_key = (
                f"v{ScheduleOptimizer.PLAN_GRAPH_CACHE_SCHEMA_VERSION}|exact"
                f"|sms={hw.sms}|smem={hw.smem_bytes}|l2={hw.l2_bytes}"
                f"|B={eff_batch}|nodes={node_sig}|edges={edge_sig}"
            )
        cached = ScheduleOptimizer._plan_graph_cache.get(cache_key)
        if cached is not None:
            ScheduleOptimizer.plan_cache_hits += 1
            return cached
        ScheduleOptimizer.plan_cache_misses += 1
        nx_set = tuple(sorted(set(nx_list))) if nx_list else (1,)
        nu_set = tuple(sorted(set(nu_list))) if nu_list else (0,)
        max_nx = max(nx_set)
        max_nu = max(nu_set)
        n_nodes = len(node_names)
        n_edges = len(raw_edges)
        is_homog = (len(nx_set) == 1) and (len(nu_set) == 1)

        # 1. Shape-bucket grouping (zero padding to max_nx)
        nb_map: dict[tuple[int, int], list[str]] = {}
        for nn in node_names:
            key = dims_by_node[nn]
            nb_map.setdefault(key, []).append(nn)
        node_buckets: list[ShapeBucketPlan] = []
        for key in sorted(nb_map):
            names_k = tuple(nb_map[key])
            k_batch = eff_batch * len(names_k)
            k_plan = ScheduleOptimizer.plan(
                hw,
                batch_size=k_batch,
                horizon=1,
                nx=max(1, key[0]),
                nu=key[1],
            )
            node_buckets.append(
                ShapeBucketPlan(
                    key=key,
                    node_names=names_k,
                    count=len(names_k),
                    effective_batch=k_batch,
                    plan=k_plan,
                )
            )

        eb_map: dict[tuple[int, int, int], list[tuple[str, str]]] = {}
        for e in raw_edges:
            s = str(getattr(e, "src", getattr(e, "src_node", "")))
            d = str(getattr(e, "dst", getattr(e, "dst_node", "")))
            s_nx, s_nu = dims_by_node.get(s, (max_nx, max_nu))
            d_nx, _ = dims_by_node.get(d, (max_nx, max_nu))
            ek = (s_nx, d_nx, s_nu)
            eb_map.setdefault(ek, []).append((s, d))
        edge_buckets = tuple(
            EdgeBucketPlan(
                key=ek,
                edge_pairs=tuple(pairs),
                count=len(pairs),
                effective_batch=eff_batch * len(pairs),
            )
            for ek, pairs in sorted(eb_map.items())
        )

        # 2. Check chain topology & compute topological levels
        in_deg: dict[str, int] = dict.fromkeys(node_names, 0)
        out_deg: dict[str, int] = dict.fromkeys(node_names, 0)
        for e in raw_edges:
            s = str(getattr(e, "src", getattr(e, "src_node", "")))
            d = str(getattr(e, "dst", getattr(e, "dst_node", "")))
            if s in out_deg:
                out_deg[s] += 1
            if d in in_deg:
                in_deg[d] += 1
        is_chain = (
            n_nodes >= 1
            and n_edges == max(0, n_nodes - 1)
            and all(v <= 1 for v in in_deg.values())
            and all(v <= 1 for v in out_deg.values())
            and sum(1 for v in in_deg.values() if v == 0) == 1
        )
        topo_order, num_levels, max_level_width = ScheduleOptimizer._topo_order_and_levels(
            node_names, raw_edges
        )

        # 3. Maximal contiguous homogeneous run decomposition (along topological order)
        runs: list[RunSchedule] = []
        run_start = 0
        while run_start < len(topo_order):
            r_key = dims_by_node[topo_order[run_start]]
            run_end = run_start + 1
            while run_end < len(topo_order) and dims_by_node[topo_order[run_end]] == r_key:
                run_end += 1
            r_names = tuple(topo_order[run_start:run_end])
            r_len = len(r_names)
            r_plan = ScheduleOptimizer.plan(
                hw,
                batch_size=eff_batch,
                horizon=r_len,
                nx=max(1, r_key[0]),
                nu=r_key[1],
            )
            runs.append(
                RunSchedule(
                    start_idx=run_start,
                    length=r_len,
                    nx=r_key[0],
                    nu=r_key[1],
                    node_names=r_names,
                    backward_mode=r_plan.backward_mode,
                    num_chunks=r_plan.num_chunks,
                    recurrence_mode=r_plan.recurrence_mode,
                    use_fused_ldlt=r_plan.use_fused_ldlt,
                    est_ms=r_plan.est_total_ms,
                )
            )
            run_start = run_end

        if is_chain and is_homog:
            plan = ScheduleOptimizer.plan(
                hw,
                batch_size=eff_batch,
                horizon=max(1, n_nodes),
                nx=max(1, max_nx),
                nu=max_nu,
            )
            est_total_ms = plan.est_total_ms
        elif is_chain:
            base = ScheduleOptimizer.plan(
                hw,
                batch_size=eff_batch,
                horizon=max(1, n_nodes),
                nx=max(1, max_nx),
                nu=max_nu,
            )
            est_total_ms = sum(r.est_ms for r in runs)
            plan = dataclasses.replace(
                base,
                backward_mode="bucketed_runs",
                num_chunks=len(runs),
                recurrence_mode="per_run",
                est_total_ms=est_total_ms,
            )
        else:
            base = ScheduleOptimizer.plan(
                hw,
                batch_size=eff_batch,
                horizon=max(1, num_levels),
                nx=max(1, max_nx),
                nu=max_nu,
            )
            est_total_ms = sum(nb.plan.est_total_ms for nb in node_buckets)
            plan = dataclasses.replace(
                base,
                backward_mode="bucketed_waves",
                num_chunks=len(node_buckets),
                recurrence_mode="topo_level",
                est_total_ms=est_total_ms,
            )

        # Estimate serial per-node cost to report bucketed speedup honestly
        serial_est_ms = max(
            est_total_ms, sum(nb.plan.est_total_ms * nb.count for nb in node_buckets)
        )
        speedup = serial_est_ms / max(est_total_ms, 1e-9)

        summary = GraphScheduleSummary(
            num_nodes=n_nodes,
            num_edges=n_edges,
            is_chain=is_chain,
            is_homogeneous=is_homog,
            nx_set=nx_set,
            nu_set=nu_set,
            max_nx=max_nx,
            max_nu=max_nu,
            plan=plan,
            node_buckets=tuple(node_buckets),
            edge_buckets=edge_buckets,
            runs=tuple(runs),
            num_levels=num_levels,
            max_level_width=max_level_width,
            est_total_ms=est_total_ms,
            speedup_vs_serial=speedup,
        )
        ScheduleOptimizer._plan_graph_cache[cache_key] = summary
        return summary

    @staticmethod
    def plan_chunks(
        hw: HardwareSpec,
        *,
        batch_size: int,
        horizon: int,
        nx: int,
        nu: int = 0,
        schur_cond: float = 1.0,
    ) -> int:
        """Select optimal ``P*`` chunk count (delegates to unified :meth:`plan_backward`)."""
        _, p_star = ScheduleOptimizer.plan_backward(
            hw, batch_size=batch_size, horizon=horizon, nx=nx, nu=nu, schur_cond=schur_cond
        )
        return p_star

    @staticmethod
    def default_plan(
        hw: HardwareSpec | None = None,
        *,
        batch_size: int,
        horizon: int,
        nx: int,
        nu: int = 0,
        schur_cond: float = 1.0,
        dtype: str = "float64",
    ) -> TileSchedulePlan:
        """Zero-config universal out-of-the-box optimal ``TileSchedulePlan``."""
        target_hw = HardwareSpec() if hw is None else hw
        if dtype == "float64":
            elem_bytes, acc_bytes = 8, 8
        elif dtype == "float32":
            elem_bytes, acc_bytes = 4, 4
        else:
            raise ValueError(f"Unsupported dtype {dtype!r}; expected 'float64' or 'float32'.")
        return ScheduleOptimizer.plan(
            target_hw,
            batch_size=batch_size,
            horizon=horizon,
            nx=nx,
            nu=nu,
            elem_bytes=elem_bytes,
            acc_bytes=acc_bytes,
            schur_cond=schur_cond,
        )


class ScheduleDefaults(ContractBase):
    """Out-of-the-box defaults calibrated on NVIDIA GeForce RTX 4090 ``CudaGraphRunner``."""

    VALID_PRECISION_MODES: ClassVar[frozenset[str]] = frozenset({"mixed_fp32_ir", "fp64", "fp32"})
    DEFAULT_PRECISION_MODE: str = "mixed_fp32_ir"
    DEFAULT_DTYPE: str = "float64"
    DEFAULT_MAX_RESIDUAL: float = 1e-4

    @staticmethod
    def relative_residual(r_norm: float, rhs_norm: float) -> float:
        """Scale-invariant relative residual ``r_norm / (1.0 + max(0.0, rhs_norm))``."""
        return float(r_norm) / (1.0 + max(0.0, float(rhs_norm)))

    @staticmethod
    def hardware() -> HardwareSpec:
        return HardwareSpec()

    @staticmethod
    def plan(
        *,
        batch_size: int,
        horizon: int,
        nx: int,
        nu: int = 0,
        schur_cond: float = 1.0,
        dtype: str = "float64",
        precision_mode: str = "mixed_fp32_ir",
        hw: HardwareSpec | None = None,
    ) -> TileSchedulePlan:
        """Return calibrated universal default ``TileSchedulePlan`` with zero tuning."""
        if precision_mode not in ScheduleDefaults.VALID_PRECISION_MODES:
            raise ValueError(
                f"Unknown precision_mode={precision_mode!r}; "
                f"expected one of {sorted(ScheduleDefaults.VALID_PRECISION_MODES)}."
            )
        p = ScheduleOptimizer.default_plan(
            hw,
            batch_size=batch_size,
            horizon=horizon,
            nx=nx,
            nu=nu,
            schur_cond=schur_cond,
            dtype=dtype,
        )
        return dataclasses.replace(p, precision_mode=precision_mode)


class ScheduleAutotuner(ContractBase):
    """Pure sealed autotuner over ``(backward_mode, num_chunks, recurrence_mode)``.

    Zero ``torch`` / ``cuda.bindings.driver`` imports inside ``src/moto_cutedsl``:
    callers inject ``measure_fn(plan) -> (latency_ms, residual)`` (e.g., powered by
    ``kCuteDSL.aot.CudaGraphRunner`` replay). Rejects numerically invalid candidates
    and fails closed with ``ValueError`` when all candidates exceed ``max_residual``.
    """

    VALID_AUTOTUNE_SCOPES: ClassVar[frozenset[str]] = frozenset(
        {"all", "backward", "recurrence", "symbolic"}
    )
    RECURRENCE_MODES: ClassVar[tuple[str, ...]] = (
        "sequential",
        "parallel_scan",
        "fused_with_bce",
    )
    SYMBOLIC_MODES: ClassVar[tuple[str, ...]] = ("batch", "stage", "level")

    def __init__(self) -> None:
        super().__init__()
        self._cache: dict[str, TileSchedulePlan] = {}

    @staticmethod
    def normalize_scope(scope: str | tuple[str, ...] = "all") -> tuple[str, ...]:
        """Validate and canonicalize an autotune ``scope`` (fail closed on unknown)."""
        raw_items = (scope,) if isinstance(scope, str) else tuple(scope)
        if not raw_items:
            raise ValueError(
                f"Autotune scope must not be empty; expected subset of "
                f"{sorted(ScheduleAutotuner.VALID_AUTOTUNE_SCOPES)}."
            )
        unknown = [s for s in raw_items if s not in ScheduleAutotuner.VALID_AUTOTUNE_SCOPES]
        if unknown:
            raise ValueError(
                f"Unknown autotune scope(s) {unknown!r}; expected subset of "
                f"{sorted(ScheduleAutotuner.VALID_AUTOTUNE_SCOPES)}."
            )
        if "all" in raw_items:
            return ("all",)
        return tuple(sorted(set(raw_items)))

    @staticmethod
    def cache_key(
        hw: HardwareSpec,
        *,
        batch_size: int,
        horizon: int,
        nx: int,
        nu: int = 0,
        schur_cond: float = 1.0,
        dtype: str = "float64",
        scope: str | tuple[str, ...] = "all",
    ) -> str:
        norm_scope = ScheduleAutotuner.normalize_scope(scope)
        nu_eff = nu if nu > 0 else max(1, nx // 2)
        scope_tag = ",".join(norm_scope)
        return (
            f"scope={scope_tag}|sms={hw.sms}|smem={hw.smem_bytes}|l2={hw.l2_bytes}"
            f"|B={batch_size}|T={horizon}|nx={nx}|nu={nu_eff}"
            f"|cond={schur_cond:.3e}|dtype={dtype}"
        )

    @staticmethod
    def candidates(
        hw: HardwareSpec,
        *,
        batch_size: int,
        horizon: int,
        nx: int,
        nu: int = 0,
        schur_cond: float = 1.0,
        dtype: str = "float64",
        scope: str | tuple[str, ...] = "all",
        num_levels: int = 0,
        max_level_width: int = 0,
        peak_live_slots: int = 0,
        total_insts: int = 0,
        max_level_smem_slots: int = 4096,
    ) -> list[TileSchedulePlan]:
        """Enumerate candidate plans restricted to the requested autotune ``scope``."""
        norm_scope = ScheduleAutotuner.normalize_scope(scope)
        tune_all = norm_scope == ("all",)
        tune_bw = tune_all or ("backward" in norm_scope)
        tune_rec = tune_all or ("recurrence" in norm_scope)
        tune_sym = ("symbolic" in norm_scope) or (tune_all and num_levels > 0)

        base = ScheduleOptimizer.default_plan(
            hw,
            batch_size=batch_size,
            horizon=horizon,
            nx=nx,
            nu=nu,
            schur_cond=schur_cond,
            dtype=dtype,
        )
        if num_levels > 0:
            default_sym = ScheduleOptimizer.plan_symbolic_parallel(
                hw,
                batch_size=batch_size,
                horizon=horizon,
                num_levels=num_levels,
                max_level_width=max(1, max_level_width),
                peak_live_slots=peak_live_slots,
                total_insts=total_insts,
                max_level_smem_slots=max_level_smem_slots,
            )
            base = dataclasses.replace(base, symbolic_parallel_mode=default_sym)

        nu_eff = nu if nu > 0 else max(1, nx // 2)
        elem_bytes = 8 if dtype == "float64" else 4

        if tune_bw:
            bw_pairs: list[tuple[str, int]] = [("riccati", 1)]
            p = 2
            while p < horizon:
                bw_pairs.append(("hybrid", p))
                p *= 2
            if horizon > 1:
                bw_pairs.append(("bce", horizon))
        else:
            bw_pairs = [(base.backward_mode, base.num_chunks)]

        if tune_sym:
            level_ok = (peak_live_slots <= max_level_smem_slots) and (
                max(1, peak_live_slots) * 8 <= hw.smem_bytes
            )
            sym_modes: tuple[str, ...] = (
                ScheduleAutotuner.SYMBOLIC_MODES if level_ok else ("batch", "stage")
            )
        else:
            sym_modes = (base.symbolic_parallel_mode,)

        plans: list[TileSchedulePlan] = []
        for mode, p_val in bw_pairs:
            fused_ldlt = (elem_bytes == 8) and ((nx + nu_eff) <= 64 if mode == "bce" else nx <= 64)
            if tune_rec and not tune_bw:
                rec_modes: tuple[str, ...] = ScheduleAutotuner.RECURRENCE_MODES
            else:
                rec_modes = (
                    ScheduleOptimizer.plan_recurrence(
                        hw, batch_size=batch_size, horizon=horizon, nx=nx, backward_mode=mode
                    ),
                )
            for rec_mode in rec_modes:
                for sym_mode in sym_modes:
                    plans.append(
                        dataclasses.replace(
                            base,
                            backward_mode=mode,
                            num_chunks=p_val,
                            recurrence_mode=rec_mode,
                            use_fused_ldlt=fused_ldlt,
                            symbolic_parallel_mode=sym_mode,
                        )
                    )
        return plans

    def tune(
        self,
        hw: HardwareSpec,
        *,
        batch_size: int,
        horizon: int,
        nx: int,
        nu: int = 0,
        schur_cond: float = 1.0,
        dtype: str = "float64",
        measure_fn: Callable[[TileSchedulePlan], tuple[float, float]],
        max_residual: float = ScheduleDefaults.DEFAULT_MAX_RESIDUAL,
        force_retune: bool = False,
        scope: str | tuple[str, ...] = "all",
        num_levels: int = 0,
        max_level_width: int = 0,
        peak_live_slots: int = 0,
        total_insts: int = 0,
        max_level_smem_slots: int = 4096,
    ) -> TileSchedulePlan:
        """Select fastest valid ``TileSchedulePlan`` and cache it (fail closed if none valid)."""
        key = self.cache_key(
            hw,
            batch_size=batch_size,
            horizon=horizon,
            nx=nx,
            nu=nu,
            schur_cond=schur_cond,
            dtype=dtype,
            scope=scope,
        )
        if not force_retune and key in self._cache:
            return self._cache[key]

        cands = self.candidates(
            hw,
            batch_size=batch_size,
            horizon=horizon,
            nx=nx,
            nu=nu,
            schur_cond=schur_cond,
            dtype=dtype,
            scope=scope,
            num_levels=num_levels,
            max_level_width=max_level_width,
            peak_live_slots=peak_live_slots,
            total_insts=total_insts,
            max_level_smem_slots=max_level_smem_slots,
        )
        best_plan: TileSchedulePlan | None = None
        best_ms = float("inf")
        rejected: list[str] = []
        for cand in cands:
            lat_ms, res = measure_fn(cand)
            if not math.isfinite(lat_ms) or not math.isfinite(res) or res > max_residual:
                rejected.append(
                    f"{cand.backward_mode}(P={cand.num_chunks}): lat={lat_ms}, res={res}"
                )
                continue
            if lat_ms < best_ms:
                best_ms = lat_ms
                best_plan = cand

        if best_plan is None:
            raise ValueError(
                f"All {len(cands)} autotuner candidates failed max_residual={max_residual}: "
                + "; ".join(rejected)
            )
        self._cache[key] = best_plan
        return best_plan

    def to_dict(self) -> dict[str, dict[str, Any]]:
        """Export tuned schedule cache as a JSON-serializable dictionary."""
        return {k: dataclasses.asdict(v) for k, v in self._cache.items()}

    def from_dict(self, payload: dict[str, dict[str, Any]]) -> int:
        """Load tuned schedule cache entries from a dictionary, returning count loaded."""
        count = 0
        for k, entry in payload.items():
            self._cache[str(k)] = TileSchedulePlan(**entry)
            count += 1
        return count


class FusedSolveAdapter(ContractBase):
    """Wraps a ``BlockLinalgBackend`` to route vector ``solve`` calls through fused kernels.

    Keeps ``src/moto_cutedsl`` 100% pure (zero ``torch``, zero ``cuda.bindings.driver``, zero
    bare ``cute.compile``) while allowing ``LqOptimizer``, ``BlockCyclicElimination``, and
    ``NullSpaceProjection`` to execute solves through ``PersistentBcrFactorSolveKernel``.
    """

    def __init__(
        self,
        base_backend: Any,
        fused_vec_solve: Callable[[Any, Any], Any],
    ) -> None:
        super().__init__()
        self._base = base_backend
        self._fused_vec_solve = fused_vec_solve
        self._fused_kernel_calls = 0

    @property
    def fused_kernel_calls(self) -> int:
        return self._fused_kernel_calls

    @property
    def solve_calls(self) -> int:
        return int(getattr(self._base, "solve_calls", 0))

    def device_of(self, handle: CuteTensorLike) -> object:
        return self._base.device_of(handle)

    def zeros(self, shape: tuple[int, ...], *, dtype: str, device: object) -> CuteTensorLike:
        out: CuteTensorLike = self._base.zeros(shape, dtype=dtype, device=device)
        return out

    def ones(self, shape: tuple[int, ...], *, dtype: str, device: object) -> CuteTensorLike:
        out: CuteTensorLike = self._base.ones(shape, dtype=dtype, device=device)
        return out

    def full(
        self, shape: tuple[int, ...], value: float, *, dtype: str, device: object
    ) -> CuteTensorLike:
        out: CuteTensorLike = self._base.full(shape, value, dtype=dtype, device=device)
        return out

    def eye(self, n: int, *, dtype: str, device: object) -> CuteTensorLike:
        out: CuteTensorLike = self._base.eye(n, dtype=dtype, device=device)
        return out

    def bmm(self, a: CuteTensorLike, b: CuteTensorLike) -> CuteTensorLike:
        out: CuteTensorLike = self._base.bmm(a, b)
        return out

    def solve(self, a: CuteTensorLike, b: CuteTensorLike) -> CuteTensorLike:
        a_fn = getattr(a, "unwrap", None)
        b_fn = getattr(b, "unwrap", None)
        a_raw = a_fn() if callable(a_fn) else a
        b_raw = b_fn() if callable(b_fn) else b
        if getattr(b_raw, "ndim", 0) == 2 and getattr(a_raw, "ndim", 0) == 3:
            self._fused_kernel_calls += 1
            sol = self._fused_vec_solve(a_raw, b_raw)
            if callable(a_fn):
                ctor: Any = type(a)
                wrapped: CuteTensorLike = ctor(sol)
                return wrapped
            return sol
        res: CuteTensorLike = self._base.solve(a, b)
        return res

    def cat(self, tensors: tuple[CuteTensorLike, ...], dim: int) -> CuteTensorLike:
        out: CuteTensorLike = self._base.cat(tensors, dim=dim)
        return out

    def arange(self, start: int, end: int, *, device: object) -> CuteTensorLike:
        out: CuteTensorLike = self._base.arange(start, end, device=device)
        return out

    def current_stream(self, stream: CuteStreamLike | None) -> CuteStreamLike:
        out: CuteStreamLike = self._base.current_stream(stream)
        return out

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
    ) -> object:
        return self._base.launch_hippo_update(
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


class CacheBundle(ContractBase):
    """Unified 3-layer pure-dict cache bundle (``autotuner``, ``plan_graph``, ``cusadi2_plans``).

    Zero ``json``/``pathlib`` imports inside sealed ``src/`` (KA402-clean): callers serialize
    the returned dict with ``json.dumps`` / ``json.loads`` at the host boundary.
    """

    CACHE_BUNDLE_SCHEMA_VERSION: ClassVar[str] = "1"

    @classmethod
    def export_all(
        cls,
        *,
        autotuner: ScheduleAutotuner | None = None,
        include_plan_graph: bool = True,
        cusadi2_plans: dict[str, dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        """Export all configured caches into one versioned JSON-serializable dict."""
        return {
            "schema_version": cls.CACHE_BUNDLE_SCHEMA_VERSION,
            "autotuner": autotuner.to_dict() if autotuner is not None else {},
            "plan_graph": ScheduleOptimizer.export_plan_cache() if include_plan_graph else {},
            "cusadi2_plans": dict(cusadi2_plans) if cusadi2_plans is not None else {},
        }

    @classmethod
    def import_all(
        cls,
        payload: dict[str, Any],
        *,
        autotuner: ScheduleAutotuner | None = None,
        include_plan_graph: bool = True,
    ) -> dict[str, int]:
        """Import a cache bundle dict; returns per-layer loaded counts (``0`` on mismatch)."""
        counts = {"autotuner": 0, "plan_graph": 0, "cusadi2_plans": 0}
        if str(payload.get("schema_version", "")) != cls.CACHE_BUNDLE_SCHEMA_VERSION:
            return counts
        if autotuner is not None:
            at_data = payload.get("autotuner", {})
            if isinstance(at_data, dict):
                counts["autotuner"] = autotuner.from_dict(at_data)
        if include_plan_graph:
            pg_data = payload.get("plan_graph", {})
            if isinstance(pg_data, dict) and pg_data:
                counts["plan_graph"] = ScheduleOptimizer.import_plan_cache(pg_data)
        c2_data = payload.get("cusadi2_plans", {})
        if isinstance(c2_data, dict):
            counts["cusadi2_plans"] = len(c2_data)
        return counts


class StructuredBlockOps(ContractBase):
    """Structure-aware block operations dispatching on ``BlockStructure`` tags."""

    @staticmethod
    def bmm(
        backend: Any,
        a: Any,
        b: Any,
        *,
        structure: str = BlockStructure.GENERAL,
    ) -> Any:
        """Compute ``A @ B`` via ``ScheduleOptimizer.plan_block_op`` lowering."""
        action = ScheduleOptimizer.plan_block_op(structure)
        if action == "passthrough_identity":
            return b
        a_fn = getattr(a, "unwrap", None)
        b_fn = getattr(b, "unwrap", None)
        a_t: Any = a_fn() if callable(a_fn) else a
        b_t: Any = b_fn() if callable(b_fn) else b
        if action == "skip_zero":
            out_shape = (int(a_t.shape[0]), int(a_t.shape[1]), int(b_t.shape[2]))
            res_z = a_t.new_zeros(out_shape)
            return type(b)(res_z) if callable(b_fn) else res_z
        if action == "diag_scale":
            diag = a_t.diagonal(dim1=-2, dim2=-1).unsqueeze(-1)
            res_d = diag * b_t
            return type(b)(res_d) if callable(b_fn) else res_d
        return backend.bmm(a, b)

    @staticmethod
    def solve(
        backend: Any,
        a: Any,
        b: Any,
        *,
        structure: str = BlockStructure.GENERAL,
    ) -> Any:
        """Solve ``A x = b`` via ``ScheduleOptimizer.plan_block_op`` lowering."""
        action = ScheduleOptimizer.plan_block_op(structure)
        if action == "passthrough_identity":
            return b
        if action == "skip_zero":
            raise ValueError("Cannot solve singular ZERO-structured block.")
        if action == "diag_scale":
            a_fn = getattr(a, "unwrap", None)
            b_fn = getattr(b, "unwrap", None)
            a_t: Any = a_fn() if callable(a_fn) else a
            b_t: Any = b_fn() if callable(b_fn) else b
            diag = a_t.diagonal(dim1=-2, dim2=-1)
            if b_t.ndim == 3:
                diag = diag.unsqueeze(-1)
            res_d = b_t / diag
            return type(b)(res_d) if callable(b_fn) else res_d
        return backend.solve(a, b)


__all__ = [
    "FusedPipelineSpec",
    "FusedSolveAdapter",
    "HardwareSpec",
    "ScheduleOptimizer",
    "StructuredBlockOps",
    "TileSchedulePlan",
]
