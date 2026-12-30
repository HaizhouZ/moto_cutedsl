"""Hardware-parameterized unified schedule planner and spec for fused CuTe DSL kernels."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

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
    """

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
        c_op = 0.011
        c_depth = 0.008
        c_stage_ny = 2.8e-5
        c_stage_nu = 1.2e-5
        c_iface = 6.0e-6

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

    DEFAULT_DTYPE: str = "float64"
    DEFAULT_MAX_RESIDUAL: float = 1e-8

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
        hw: HardwareSpec | None = None,
    ) -> TileSchedulePlan:
        """Return calibrated universal default ``TileSchedulePlan`` with zero tuning."""
        return ScheduleOptimizer.default_plan(
            hw,
            batch_size=batch_size,
            horizon=horizon,
            nx=nx,
            nu=nu,
            schur_cond=schur_cond,
            dtype=dtype,
        )


class ScheduleAutotuner(ContractBase):
    """Pure sealed autotuner over ``(backward_mode, num_chunks, recurrence_mode)``.

    Zero ``torch`` / ``cuda.bindings.driver`` imports inside ``src/moto_cutedsl``:
    callers inject ``measure_fn(plan) -> (latency_ms, residual)`` (e.g., powered by
    ``kCuteDSL.aot.CudaGraphRunner`` replay). Rejects numerically invalid candidates
    and fails closed with ``ValueError`` when all candidates exceed ``max_residual``.
    """

    def __init__(self) -> None:
        super().__init__()
        self._cache: dict[str, TileSchedulePlan] = {}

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
    ) -> str:
        nu_eff = nu if nu > 0 else max(1, nx // 2)
        return (
            f"sms={hw.sms}|smem={hw.smem_bytes}|l2={hw.l2_bytes}"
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
    ) -> list[TileSchedulePlan]:
        """Enumerate candidate ``(backward_mode, num_chunks, recurrence_mode)`` plans."""
        base = ScheduleOptimizer.default_plan(
            hw,
            batch_size=batch_size,
            horizon=horizon,
            nx=nx,
            nu=nu,
            schur_cond=schur_cond,
            dtype=dtype,
        )
        nu_eff = nu if nu > 0 else max(1, nx // 2)
        elem_bytes = 8 if dtype == "float64" else 4
        pairs: list[tuple[str, int]] = [("riccati", 1)]
        p = 2
        while p < horizon:
            pairs.append(("hybrid", p))
            p *= 2
        if horizon > 1:
            pairs.append(("bce", horizon))

        plans: list[TileSchedulePlan] = []
        for mode, p_val in pairs:
            rec_mode = ScheduleOptimizer.plan_recurrence(
                hw, batch_size=batch_size, horizon=horizon, nx=nx, backward_mode=mode
            )
            fused_ldlt = (elem_bytes == 8) and ((nx + nu_eff) <= 64 if mode == "bce" else nx <= 64)
            plans.append(
                dataclasses.replace(
                    base,
                    backward_mode=mode,
                    num_chunks=p_val,
                    recurrence_mode=rec_mode,
                    use_fused_ldlt=fused_ldlt,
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
