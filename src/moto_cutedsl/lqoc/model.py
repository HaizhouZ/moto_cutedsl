"""Sealed node/edge-organized ``LQOCSubBlockSolver`` layer.

Zero ``torch``, zero ``cuda.bindings``, zero bare ``cute.compile``, and
**zero global dense KKT assembly**:
- Evaluates ``ProblemFormulation.funcs`` into per-node ``NodeBlock`` and per-edge
  ``EdgeBlock`` lists.
- Condenses inequality slacks/duals locally per node.
- Solves the resulting block-structured LQOC subproblem exclusively via
  ``BackwardPassBlockElimination.solve_blocks(...)`` (``RiccatiBackwardPass`` or
  ``BlockCyclicElimination``) over an injected ``BlockLinalgBackend``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar

from kCuteDSL.aot import AotCompiler
from kCuteDSL.contracts import ContractBase
from kCuteDSL.types import CuteStreamLike, CuteTensorLike

from moto_cutedsl.backward_pass import BlockCyclicElimination, RiccatiBackwardPass
from moto_cutedsl.constraint_handling import (
    BarrierUpdate,
    FractionToBoundary,
    PiqpInequality,
    PiqpParamUpdate,
    PmmEquality,
    SocpConeHandling,
)
from moto_cutedsl.model import (
    BackwardPassBlockElimination,
    BlockLinalgBackend,
    BoundaryFunc,
    ConstraintFunc,
    CostFunc,
    DynamicsFunc,
    EdgeBlock,
    ImplicitDynamicsFunc,
    LqocEval,
    LqocStep,
    LQOCSubBlockSolver,
    NodeBlock,
    ProblemFormulation,
    TerminalCostFunc,
)
from moto_cutedsl.optimizers.fused import (
    AotBceAssembleRhsF32Kernel,
    AotBceAssembleRhsF64Kernel,
    AotBceRecoverPrimalF32Kernel,
    AotBceRecoverPrimalF64Kernel,
    AotFusedIpmCondenseF64Kernel,
    AotFusedIpmCondenseRhsOnlyF64Kernel,
    AotFusedIpmRecoverFtbF64Kernel,
    AotFusedIpmStationarityF64Kernel,
    AotFusedSchurScatterF64Kernel,
    AotFusedSchurScatterKernel,
    AotFusedSocpCondenseF64Kernel,
    AotFusedSocpCondenseRhsOnlyF64Kernel,
    AotFusedSocpRecoverFtbF64Kernel,
    AotKktResidualF64Kernel,
    AotPersistentBcrKernel,
    AotSmemBucketFactorF64Kernel,
    AotSmemBucketFactorNarrowKernel,
    AotSmemBucketFactorWideKernel,
    AotSmemLdltFactorF32Kernel,
    AotSmemLdltNarrowKernel,
    AotSmemLdltRhsOnlyF32Kernel,
    AotSmemLdltWideKernel,
    AotSymmetricLdltF64Kernel,
    AotSymmetricLdltFactorF64Kernel,
    AotSymmetricLdltRhsOnlyF64Kernel,
    AotTwistedBtFactorF64Kernel,
    AotTwistedBtFactorKernel,
    AotTwistedBtKernel,
    AotTwistedBtRhsOnlyF64Kernel,
    AotTwistedBtRhsOnlyKernel,
    FusedPipelineSpec,
)
from moto_cutedsl.optimizers.results import (
    ConvergenceMetrics,
    NodeLayoutEntry,
    OptimizationResult,
)
from moto_cutedsl.optimizers.sqp import AotSqpIpmF64Kernel, SqpIpmKernel, SqpIpmSpec
from moto_cutedsl.rollout import NullSpaceProjector


class _AotBceRunners(ContractBase):
    """Zero-alloc AOT hardware-dispatch runner bundle bound to ``stream_box``."""

    def __init__(
        self,
        art_ldlt: Any,
        art_tbt: Any,
        stream_box: dict[str, Any],
        compile_fn: Any = None,
    ) -> None:
        super().__init__()
        self._art_ldlt = art_ldlt
        self._art_tbt = art_tbt
        self._stream_box = stream_box
        self._compile_fn = compile_fn
        self._ws: dict[tuple[Any, ...], dict[str, Any]] = {}

    def _get_art(self, name: str, kernel_cls: Any) -> Any:
        if self._compile_fn is None:
            raise ValueError(f"compile_fn required to lazily compile {name}")
        return self._compile_fn(name, kernel_cls)

    def ldlt_f64(self, a_mat: Any, b_mat: Any) -> Any:
        key: tuple[Any, ...] = (
            "ldlt64",
            int(a_mat.shape[0]),
            int(a_mat.shape[1]),
            int(b_mat.shape[2]),
        )
        out = self._ws.get(key)
        if out is None or out.get("out") is None:
            self._ws[key] = {
                "out": b_mat.new_empty(
                    (int(a_mat.shape[0]), int(a_mat.shape[1]), int(b_mat.shape[2]))
                )
            }
        buf = self._ws[key]["out"]
        self._art_ldlt(a_mat.contiguous(), b_mat.contiguous(), buf, stream=self._stream_box["st"])
        return buf

    def smem_ldlt_f32(self, a_mat: Any, b_rhs: Any) -> Any:
        squeezed = b_rhs.ndim == 2
        b_3d = b_rhs.unsqueeze(-1) if squeezed else b_rhs
        b_sz = int(a_mat.shape[0])
        n_dim = int(a_mat.shape[1])
        k_rhs = int(b_3d.shape[2])
        key: tuple[Any, ...] = ("smem_ldlt32", b_sz, n_dim, k_rhs)
        bufs = self._ws.get(key)
        if bufs is None:
            bufs = {"out": a_mat.new_empty((b_sz, n_dim, k_rhs))}
            self._ws[key] = bufs
        art = (
            self._get_art("smem_ldlt_narrow_f32", AotSmemLdltNarrowKernel)
            if n_dim <= 128
            else self._get_art("smem_ldlt_wide_f32", AotSmemLdltWideKernel)
        )
        art(a_mat.contiguous(), b_3d.contiguous(), bufs["out"], stream=self._stream_box["st"])
        return bufs["out"].squeeze(-1) if squeezed else bufs["out"]

    def blocked_ldlt(self, a_mat: Any, b_rhs: Any) -> Any:
        return self.smem_ldlt_f32(a_mat.float().contiguous(), b_rhs.float().contiguous()).to(
            a_mat.dtype
        )

    def pbcr_f32(self, d: Any, l_m: Any, u_m: Any, r_v: Any) -> Any:
        key: tuple[Any, ...] = (
            "pbcr32",
            int(r_v.shape[0]),
            int(r_v.shape[1]),
            int(r_v.shape[2]),
        )
        bufs = self._ws.get(key)
        if bufs is None:
            bufs = {"x_out": r_v.new_empty(tuple(int(s) for s in r_v.shape))}
            self._ws[key] = bufs
        art = self._get_art("persistent_bcr_f32", AotPersistentBcrKernel)
        art(
            d.contiguous(),
            l_m.contiguous(),
            u_m.contiguous(),
            r_v.contiguous(),
            bufs["x_out"],
            stream=self._stream_box["st"],
        )
        return bufs["x_out"]

    def fss_f32(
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
        art = self._get_art("fused_schur_scatter_f32", AotFusedSchurScatterKernel)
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
            stream=self._stream_box["st"],
        )

    def tbt_f32(
        self, d: Any, l_m: Any, u_m: Any, r_v: Any, batch: int, m_len: int, n_dim: int
    ) -> Any:
        key: tuple[Any, ...] = ("tbt32", batch, m_len, n_dim)
        bufs = self._ws.get(key)
        if bufs is None:
            bufs = {
                "w": d.new_empty((batch, m_len, n_dim, n_dim)),
                "y": r_v.new_empty((batch, m_len, n_dim)),
                "md": d.new_empty((batch, 2, n_dim, n_dim)),
                "mr": r_v.new_empty((batch, 2, n_dim)),
                "xo": r_v.new_empty((batch, m_len, n_dim)),
            }
            self._ws[key] = bufs
        self._art_tbt(
            d.contiguous(),
            l_m.contiguous(),
            u_m.contiguous(),
            r_v.contiguous(),
            bufs["w"],
            bufs["y"],
            bufs["md"],
            bufs["mr"],
            bufs["xo"],
            stream=self._stream_box["st"],
        )
        return bufs["xo"]

    def smem_bucket_factor(
        self,
        q_b: Any,
        r_b: Any,
        m_b: Any,
        g_x_b: Any,
        g_u_b: Any,
        e_in_x_b: Any,
        jsrc_b: Any,
        ju_b: Any,
        bc: int,
        nx: int,
        nu: int,
    ) -> tuple[Any, Any, Any]:
        na = nx + nu
        kr = 1 + 2 * nx
        npk = na * (na + 1) // 2
        key: tuple[Any, ...] = ("bkt_fac32", bc, nx, nu)
        bufs = self._ws.get(key)
        if bufs is None:
            bufs = {
                "sol": q_b.new_empty((bc, na, kr)),
                "ld": q_b.new_empty((bc, npk)),
                "id": q_b.new_empty((bc, na)),
            }
            self._ws[key] = bufs
        art = (
            self._get_art("bkt_fac_narrow_f32", AotSmemBucketFactorNarrowKernel)
            if na <= 128
            else self._get_art("bkt_fac_wide_f32", AotSmemBucketFactorWideKernel)
        )
        art(
            q_b,
            r_b,
            m_b,
            g_x_b,
            g_u_b,
            e_in_x_b,
            jsrc_b,
            ju_b,
            bufs["sol"],
            bufs["ld"],
            bufs["id"],
            stream=self._stream_box["st"],
        )
        return bufs["sol"], bufs["ld"], bufs["id"]

    def smem_ldlt_factor(self, a_mat: Any, b_mat: Any) -> tuple[Any, Any, Any]:
        b_sz = int(a_mat.shape[0])
        n_dim = int(a_mat.shape[1])
        k_rhs = int(b_mat.shape[2])
        npk = n_dim * (n_dim + 1) // 2
        key: tuple[Any, ...] = ("ldlt_fac32", b_sz, n_dim, k_rhs)
        bufs = self._ws.get(key)
        if bufs is None:
            bufs = {
                "sol": a_mat.new_empty((b_sz, n_dim, k_rhs)),
                "ld": a_mat.new_empty((b_sz, npk)),
                "id": a_mat.new_empty((b_sz, n_dim)),
            }
            self._ws[key] = bufs
        art = self._get_art("smem_ldlt_fac_f32", AotSmemLdltFactorF32Kernel)
        art(
            a_mat.contiguous(),
            b_mat.contiguous(),
            bufs["sol"],
            bufs["ld"],
            bufs["id"],
            stream=self._stream_box["st"],
        )
        return bufs["sol"], bufs["ld"], bufs["id"]

    def smem_ldlt_rhs_f32(self, ld_pack: Any, inv_d: Any, g_in: Any) -> Any:
        b_sz = int(g_in.shape[0])
        n_dim = int(g_in.shape[1])
        key: tuple[Any, ...] = ("ldlt_rhs32", b_sz, n_dim)
        bufs = self._ws.get(key)
        if bufs is None:
            bufs = {"out": g_in.new_empty((b_sz, n_dim))}
            self._ws[key] = bufs
        art = self._get_art("smem_ldlt_rhs_f32", AotSmemLdltRhsOnlyF32Kernel)
        art(
            ld_pack,
            inv_d,
            g_in.contiguous(),
            bufs["out"],
            stream=self._stream_box["st"],
        )
        return bufs["out"]

    def ldlt_factor_f64(self, a_mat: Any, b_mat: Any) -> tuple[Any, Any, Any]:
        bt = int(a_mat.shape[0])
        n_dim = int(a_mat.shape[1])
        k_rhs = int(b_mat.shape[2])
        npk = n_dim * (n_dim + 1) // 2
        key: tuple[Any, ...] = ("ldlt_fac64", bt, n_dim, k_rhs)
        bufs = self._ws.get(key)
        if bufs is None:
            bufs = {
                "sol": a_mat.new_empty((bt, n_dim, k_rhs)),
                "ld": a_mat.new_empty((bt, npk)),
                "id": a_mat.new_empty((bt, n_dim)),
            }
            self._ws[key] = bufs
        art = self._get_art("sym_ldlt_fac_f64", AotSymmetricLdltFactorF64Kernel)
        art(
            a_mat.contiguous(),
            b_mat.contiguous(),
            bufs["sol"],
            bufs["ld"],
            bufs["id"],
            stream=self._stream_box["st"],
        )
        return bufs["sol"], bufs["ld"], bufs["id"]

    def ldlt_rhs_f64(self, ld_pack: Any, inv_d: Any, g_in: Any) -> Any:
        bt = int(g_in.shape[0])
        n_dim = int(g_in.shape[1])
        key: tuple[Any, ...] = ("ldlt_rhs64", bt, n_dim)
        bufs = self._ws.get(key)
        if bufs is None:
            bufs = {"out": g_in.new_empty((bt, n_dim))}
            self._ws[key] = bufs
        art = self._get_art("sym_ldlt_rhs_f64", AotSymmetricLdltRhsOnlyF64Kernel)
        art(ld_pack, inv_d, g_in.contiguous(), bufs["out"], stream=self._stream_box["st"])
        return bufs["out"]

    def tbt_factor_f32(self, d: Any, l_m: Any, u_m: Any, r_v: Any) -> tuple[Any, dict[str, Any]]:
        b_sz = int(d.shape[0])
        m_len = int(d.shape[1])
        n_dim = int(d.shape[2])
        npk = n_dim * (n_dim + 1) // 2
        key: tuple[Any, ...] = ("tbt_fac32", b_sz, m_len, n_dim)
        bufs = self._ws.get(key)
        if bufs is None:
            bufs = {
                "w": d.new_empty((b_sz, m_len, n_dim, n_dim)),
                "y": r_v.new_empty((b_sz, m_len, n_dim)),
                "md": d.new_empty((b_sz, 2, n_dim, n_dim)),
                "mr": r_v.new_empty((b_sz, 2, n_dim)),
                "ld": d.new_empty((b_sz, m_len, npk)),
                "id": d.new_empty((b_sz, m_len, n_dim)),
                "xo": r_v.new_empty((b_sz, m_len, n_dim)),
                "l": l_m,
                "u": u_m,
            }
            self._ws[key] = bufs
        l_c = l_m.contiguous()
        u_c = u_m.contiguous()
        bufs["l"] = l_c
        bufs["u"] = u_c
        art = self._get_art("tbt_fac_f32", AotTwistedBtFactorKernel)
        art(
            d.contiguous(),
            l_c,
            u_c,
            r_v.contiguous(),
            bufs["w"],
            bufs["y"],
            bufs["md"],
            bufs["mr"],
            bufs["ld"],
            bufs["id"],
            bufs["xo"],
            stream=self._stream_box["st"],
        )
        return bufs["xo"], bufs

    def tbt_rhs_f32(self, bufs: dict[str, Any], r_v: Any) -> Any:
        art = self._get_art("tbt_rhs_f32", AotTwistedBtRhsOnlyKernel)
        art(
            bufs["l"],
            bufs["u"],
            bufs["ld"],
            bufs["id"],
            bufs["w"],
            r_v.contiguous(),
            bufs["y"],
            bufs["mr"],
            bufs["xo"],
            stream=self._stream_box["st"],
        )
        return bufs["xo"]

    def tbt_factor_f64(self, d: Any, l_m: Any, u_m: Any, r_v: Any) -> tuple[Any, dict[str, Any]]:
        b_sz = int(d.shape[0])
        m_len = int(d.shape[1])
        n_dim = int(d.shape[2])
        npk = n_dim * (n_dim + 1) // 2
        key: tuple[Any, ...] = ("tbt_fac64", b_sz, m_len, n_dim)
        bufs = self._ws.get(key)
        if bufs is None:
            bufs = {
                "w": d.new_empty((b_sz, m_len, n_dim, n_dim)),
                "y": r_v.new_empty((b_sz, m_len, n_dim)),
                "md": d.new_empty((b_sz, 2, n_dim, n_dim)),
                "mr": r_v.new_empty((b_sz, 2, n_dim)),
                "ld": d.new_empty((b_sz, m_len, npk)),
                "id": d.new_empty((b_sz, m_len, n_dim)),
                "xo": r_v.new_empty((b_sz, m_len, n_dim)),
                "l": l_m,
                "u": u_m,
            }
            self._ws[key] = bufs
        l_c = l_m.contiguous()
        u_c = u_m.contiguous()
        bufs["l"] = l_c
        bufs["u"] = u_c
        art = self._get_art("tbt_fac_f64", AotTwistedBtFactorF64Kernel)
        art(
            d.contiguous(),
            l_c,
            u_c,
            r_v.contiguous(),
            bufs["w"],
            bufs["y"],
            bufs["md"],
            bufs["mr"],
            bufs["ld"],
            bufs["id"],
            bufs["xo"],
            stream=self._stream_box["st"],
        )
        return bufs["xo"], bufs

    def tbt_rhs_f64(self, bufs: dict[str, Any], r_v: Any) -> Any:
        art = self._get_art("tbt_rhs_f64", AotTwistedBtRhsOnlyF64Kernel)
        art(
            bufs["l"],
            bufs["u"],
            bufs["ld"],
            bufs["id"],
            bufs["w"],
            r_v.contiguous(),
            bufs["y"],
            bufs["mr"],
            bufs["xo"],
            stream=self._stream_box["st"],
        )
        return bufs["xo"]

    def kkt_res_f64(
        self,
        q_mat: Any,
        r_mat: Any,
        m_mat: Any,
        q_vec: Any,
        r_vec: Any,
        q_term: Any,
        g_term: Any,
        jsrc: Any,
        ju: Any,
        jdst: Any,
        res_e: Any,
        r_init: Any,
        r_term: Any,
        primal_reg: float,
        dual_reg: float,
        has_init: int,
        has_term: int,
        dx: Any,
        du: Any,
        dx_term: Any,
        lam_all: Any,
    ) -> tuple[Any, Any, Any, Any, Any, Any]:
        b_sz = int(q_mat.shape[0])
        h_len = int(q_mat.shape[1])
        nx = int(q_mat.shape[2])
        nu = int(r_mat.shape[2])
        key: tuple[Any, ...] = (
            "kkt_res64",
            b_sz,
            h_len,
            nx,
            nu,
            round(float(primal_reg), 16),
            round(float(dual_reg), 16),
            int(has_init),
            int(has_term),
        )
        bufs = self._ws.get(key)
        if bufs is None:
            reg_b = q_mat.new_empty((2,))
            reg_b[0] = float(primal_reg)
            reg_b[1] = float(dual_reg)
            fl_b = q_mat.new_zeros((2,)).int()
            fl_b[0] = int(has_init)
            fl_b[1] = int(has_term)
            bufs = {
                "reg": reg_b.contiguous(),
                "fl": fl_b.contiguous(),
                "rqx": q_mat.new_empty((b_sz, h_len, nx)),
                "rru": q_mat.new_empty((b_sz, h_len, nu)),
                "rqt": q_mat.new_empty((b_sz, nx)),
                "rdyn": q_mat.new_empty((b_sz, h_len, nx)),
                "ri": q_mat.new_empty((b_sz, nx)),
                "rt": q_mat.new_empty((b_sz, nx)),
            }
            self._ws[key] = bufs
        art = self._get_art("kkt_res_f64", AotKktResidualF64Kernel)
        art(
            q_mat,
            r_mat,
            m_mat,
            q_vec,
            r_vec,
            q_term,
            g_term,
            jsrc,
            ju,
            jdst,
            res_e,
            r_init,
            r_term,
            bufs["reg"],
            bufs["fl"],
            dx,
            du,
            dx_term,
            lam_all,
            bufs["rqx"],
            bufs["rru"],
            bufs["rqt"],
            bufs["rdyn"],
            bufs["ri"],
            bufs["rt"],
            stream=self._stream_box["st"],
        )
        return bufs["rqx"], bufs["rru"], bufs["rqt"], bufs["rdyn"], bufs["ri"], bufs["rt"]

    def smem_bucket_factor_f64(
        self,
        q_b: Any,
        r_b: Any,
        m_b: Any,
        g_x_b: Any,
        g_u_b: Any,
        e_in_x_b: Any,
        jsrc_b: Any,
        ju_b: Any,
        bc: int,
        nx: int,
        nu: int,
    ) -> tuple[Any, Any, Any]:
        na = nx + nu
        kr = 1 + 2 * nx
        npk = na * (na + 1) // 2
        key: tuple[Any, ...] = ("bkt_fac64", bc, nx, nu)
        bufs = self._ws.get(key)
        if bufs is None:
            bufs = {
                "sol": q_b.new_empty((bc, na, kr)),
                "ld": q_b.new_empty((bc, npk)),
                "id": q_b.new_empty((bc, na)),
            }
            self._ws[key] = bufs
        art = self._get_art("bkt_fac_f64", AotSmemBucketFactorF64Kernel)
        art(
            q_b,
            r_b,
            m_b,
            g_x_b,
            g_u_b,
            e_in_x_b,
            jsrc_b,
            ju_b,
            bufs["sol"],
            bufs["ld"],
            bufs["id"],
            stream=self._stream_box["st"],
        )
        return bufs["sol"], bufs["ld"], bufs["id"]

    def fss_f64(
        self,
        jsrc_b: Any,
        ju_b: Any,
        e_in_x_b: Any,
        sol_b: Any,
        d_out_all: Any,
        r_out_all: Any,
        l_all: Any,
        d_in_all: Any,
        r_in_all: Any,
        u_all: Any,
    ) -> None:
        art = self._get_art("fused_schur_scatter_f64", AotFusedSchurScatterF64Kernel)
        art(
            jsrc_b,
            ju_b,
            e_in_x_b,
            sol_b,
            d_out_all,
            r_out_all,
            l_all,
            d_in_all,
            r_in_all,
            u_all,
            stream=self._stream_box["st"],
        )

    def bce_assemble_rhs_f64(
        self,
        jsrc: Any,
        ju: Any,
        e_in_x: Any,
        e_in_term: Any,
        hinv_g_s: Any,
        hinv_g_t: Any,
        res_e: Any,
        r_init: Any,
        m_blocks: int,
    ) -> Any:
        b_sz = int(jsrc.shape[0])
        nx = int(jsrc.shape[2])
        key: tuple[Any, ...] = ("asm_rhs64", b_sz, m_blocks, nx)
        bufs = self._ws.get(key)
        if bufs is None:
            bufs = {"rhs": jsrc.new_empty((b_sz, m_blocks, nx))}
            self._ws[key] = bufs
        art = self._get_art("bce_asm_rhs_f64", AotBceAssembleRhsF64Kernel)
        art(
            jsrc,
            ju,
            e_in_x,
            e_in_term,
            hinv_g_s,
            hinv_g_t,
            res_e,
            r_init,
            bufs["rhs"],
            stream=self._stream_box["st"],
        )
        return bufs["rhs"]

    def bce_assemble_rhs_f32(
        self,
        jsrc: Any,
        ju: Any,
        e_in_x: Any,
        e_in_term: Any,
        hinv_g_s: Any,
        hinv_g_t: Any,
        res_e: Any,
        r_init: Any,
        m_blocks: int,
    ) -> Any:
        b_sz = int(jsrc.shape[0])
        nx = int(jsrc.shape[2])
        key: tuple[Any, ...] = ("asm_rhs32", b_sz, m_blocks, nx)
        bufs = self._ws.get(key)
        if bufs is None:
            bufs = {"rhs": jsrc.new_empty((b_sz, m_blocks, nx))}
            self._ws[key] = bufs
        art = self._get_art("bce_asm_rhs_f32", AotBceAssembleRhsF32Kernel)
        art(
            jsrc,
            ju,
            e_in_x,
            e_in_term,
            hinv_g_s,
            hinv_g_t,
            res_e,
            r_init,
            bufs["rhs"],
            stream=self._stream_box["st"],
        )
        return bufs["rhs"]

    def bce_recover_primal_f64(
        self,
        hinv_g_s: Any,
        hinv_in_s: Any,
        hinv_out_s: Any,
        hinv_g_t: Any,
        hinv_in_term: Any,
        lam_all: Any,
        nu: int,
    ) -> tuple[Any, Any, Any]:
        b_sz = int(hinv_g_s.shape[0])
        h_len = int(hinv_g_s.shape[1])
        nx = int(hinv_g_t.shape[1])
        key: tuple[Any, ...] = ("rec_p64", b_sz, h_len, nx, nu)
        bufs = self._ws.get(key)
        if bufs is None:
            bufs = {
                "dx": hinv_g_s.new_empty((b_sz, h_len, nx)),
                "du": hinv_g_s.new_empty((b_sz, h_len, nu)),
                "dxt": hinv_g_s.new_empty((b_sz, nx)),
            }
            self._ws[key] = bufs
        art = self._get_art("bce_rec_p_f64", AotBceRecoverPrimalF64Kernel)
        art(
            hinv_g_s,
            hinv_in_s,
            hinv_out_s,
            hinv_g_t,
            hinv_in_term,
            lam_all,
            bufs["dx"],
            bufs["du"],
            bufs["dxt"],
            stream=self._stream_box["st"],
        )
        return bufs["dx"], bufs["du"], bufs["dxt"]

    def bce_recover_primal_f32(
        self,
        hinv_g_s: Any,
        hinv_in_s: Any,
        hinv_out_s: Any,
        hinv_g_t: Any,
        hinv_in_term: Any,
        lam_all: Any,
        nu: int,
    ) -> tuple[Any, Any, Any]:
        b_sz = int(hinv_g_s.shape[0])
        h_len = int(hinv_g_s.shape[1])
        nx = int(hinv_g_t.shape[1])
        key: tuple[Any, ...] = ("rec_p32", b_sz, h_len, nx, nu)
        bufs = self._ws.get(key)
        if bufs is None:
            bufs = {
                "dx": hinv_g_s.new_empty((b_sz, h_len, nx)),
                "du": hinv_g_s.new_empty((b_sz, h_len, nu)),
                "dxt": hinv_g_s.new_empty((b_sz, nx)),
            }
            self._ws[key] = bufs
        art = self._get_art("bce_rec_p_f32", AotBceRecoverPrimalF32Kernel)
        art(
            hinv_g_s,
            hinv_in_s,
            hinv_out_s,
            hinv_g_t,
            hinv_in_term,
            lam_all,
            bufs["dx"],
            bufs["du"],
            bufs["dxt"],
            stream=self._stream_box["st"],
        )
        return bufs["dx"], bufs["du"], bufs["dxt"]


class _BackendOps(ContractBase):
    """Static helper container (avoids free-standing functions inside sealed modules)."""

    @staticmethod
    def unwrap(handle: CuteTensorLike) -> Any:
        fn = getattr(handle, "unwrap", None)
        return fn() if callable(fn) else handle

    @staticmethod
    def require_backend(backend: BlockLinalgBackend | None) -> BlockLinalgBackend:
        if backend is None:
            raise ValueError(
                "A BlockLinalgBackend implementation must be injected into the sealed LQOC solver."
            )
        return backend


@dataclass(frozen=True)
class LqocBaseState(ContractBase):
    """Shared base primal-dual state migrated between ``LQOCSubBlockSolver`` instances."""

    primal: Any
    duals_eq: Any
    slacks: Any
    duals_ineq: Any
    barrier_mu: Any
    proximal_rho: float = 1e-10
    proximal_delta: float = 1e-10
    penalty_beta: float = 10.0
    ineq_residual: Any = None
    eq_res_max: float = 0.0
    compl_max: float = 0.0


class StateMigrator(ContractBase):
    """Numerical state migration utilities across PMM, Hippo, and ImplicitPDIPM."""

    @staticmethod
    def migrate_pmm_to_ipm(state: LqocBaseState, *, eps: float = 1e-4) -> LqocBaseState:
        if state.ineq_residual is not None:
            s_new = (-state.ineq_residual).clamp_min(eps)
        else:
            s_new = state.slacks.clamp_min(eps)
        z_new = state.duals_ineq.clamp_min(eps)
        mu_new = (s_new * z_new).mean(dim=1).clamp_min(eps * eps)
        compl_max = float((s_new * z_new).abs().max().item())
        return LqocBaseState(
            primal=state.primal.clone(),
            duals_eq=state.duals_eq.clone(),
            slacks=s_new,
            duals_ineq=z_new,
            barrier_mu=mu_new,
            proximal_rho=1e-10,
            proximal_delta=1e-10,
            penalty_beta=state.penalty_beta,
            ineq_residual=state.ineq_residual.clone() if state.ineq_residual is not None else None,
            eq_res_max=state.eq_res_max,
            compl_max=compl_max,
        )

    @staticmethod
    def migrate_ipm_to_pmm(state: LqocBaseState, *, eps: float = 1e-8) -> LqocBaseState:
        mu_mean = float(state.barrier_mu.clamp_min(eps * eps).mean().item())
        sqrt_mu = mu_mean**0.5
        beta = max(1.0, min(1e4, 1.0 / max(sqrt_mu, eps)))
        prox = max(eps, min(1e-2, sqrt_mu))
        s_keep = state.slacks.clamp_min(eps)
        z_keep = state.duals_ineq.clamp_min(0.0)
        compl_max = float((s_keep * z_keep).abs().max().item())
        return LqocBaseState(
            primal=state.primal.clone(),
            duals_eq=state.duals_eq.clone(),
            slacks=s_keep,
            duals_ineq=z_keep,
            barrier_mu=state.barrier_mu.clone(),
            proximal_rho=prox,
            proximal_delta=prox,
            penalty_beta=beta,
            ineq_residual=state.ineq_residual.clone() if state.ineq_residual is not None else None,
            eq_res_max=state.eq_res_max,
            compl_max=compl_max,
        )

    @staticmethod
    def migrate(src_kind: str, dst_kind: str, state: LqocBaseState) -> LqocBaseState:
        valid = {"pmm", "hippo", "implicit_pdipm"}
        if src_kind not in valid or dst_kind not in valid:
            raise ValueError(f"Unsupported migration pair {src_kind!r} -> {dst_kind!r}")
        if src_kind == "pmm" and dst_kind in {"hippo", "implicit_pdipm"}:
            return StateMigrator.migrate_pmm_to_ipm(state)
        if src_kind in {"hippo", "implicit_pdipm"} and dst_kind == "pmm":
            return StateMigrator.migrate_ipm_to_pmm(state)
        s_keep = state.slacks.clamp_min(1e-12)
        z_keep = state.duals_ineq.clamp_min(1e-12)
        mu_keep = state.barrier_mu.clamp_min(1e-12)
        return LqocBaseState(
            primal=state.primal.clone(),
            duals_eq=state.duals_eq.clone(),
            slacks=s_keep,
            duals_ineq=z_keep,
            barrier_mu=mu_keep,
            proximal_rho=state.proximal_rho,
            proximal_delta=state.proximal_delta,
            penalty_beta=state.penalty_beta,
            ineq_residual=state.ineq_residual.clone() if state.ineq_residual is not None else None,
            eq_res_max=state.eq_res_max,
            compl_max=float((s_keep * z_keep).abs().max().item()),
        )


class _BaseFormulationLqocSolver(LQOCSubBlockSolver, ContractBase):
    """Shared node/edge block evaluation + block-elimination GPU updates."""

    _ipm_aot_compiler: ClassVar[AotCompiler] = AotCompiler()
    _ipm_aot_cache: ClassVar[dict[str, Any]] = {}

    @classmethod
    def _get_ipm_aot(cls, name: str, kernel_cls: Any) -> Any:
        art = cls._ipm_aot_cache.get(name)
        if art is None:
            spec_fn: Any = getattr(kernel_cls, "default_spec", None)
            k_spec = spec_fn() if callable(spec_fn) else FusedPipelineSpec()
            art = cls._ipm_aot_compiler.compile(kernel_cls(k_spec))
            cls._ipm_aot_cache[name] = art
        return art

    def __init__(
        self,
        spec: SqpIpmSpec,
        formulation: ProblemFormulation,
        *,
        backend: BlockLinalgBackend | None = None,
        require_implicit: bool = False,
        kernel: SqpIpmKernel | None = None,
        backward_pass: BackwardPassBlockElimination | None = None,
        barrier_update: BarrierUpdate | PiqpParamUpdate | None = None,
        fraction_to_boundary: FractionToBoundary | None = None,
        use_fused_ipm: bool | None = None,
        socp_slices: list[tuple[slice, SocpConeHandling]] | None = None,
    ) -> None:
        super().__init__()
        spec.validate()
        self._spec = spec
        self._formulation = formulation
        self._backend = _BackendOps.require_backend(backend)
        self._kernel = kernel if kernel is not None else SqpIpmKernel(spec)
        self._backward_pass: BackwardPassBlockElimination = (
            backward_pass if backward_pass is not None else RiccatiBackwardPass(self._backend)
        )
        self._barrier: BarrierUpdate | PiqpParamUpdate = (
            barrier_update if barrier_update is not None else BarrierUpdate.from_spec(spec)
        )
        self._last_barrier_kkt_err: Any = None
        self._last_sigma_t: Any = None
        self._row_rho_vec: Any = None
        self._row_mehrotra_mask: Any = None
        self._row_mcc_mask: Any = None
        self._use_fused_ipm_opt = use_fused_ipm
        # Split multi-cone SocpConeHandling entries into individual Lorentz cone slices
        expanded_socp: list[tuple[slice, SocpConeHandling]] = []
        for sl, socp_h in socp_slices or []:
            if len(socp_h.cone_dims) == 1:
                expanded_socp.append((sl, socp_h))
            else:
                pos = sl.start
                for d_c in socp_h.cone_dims:
                    expanded_socp.append(
                        (
                            slice(pos, pos + d_c),
                            SocpConeHandling(
                                cone_dims=(d_c,),
                                barrier=socp_h.barrier_update,
                                fraction_to_boundary=socp_h.fraction_to_boundary,
                                reg=socp_h.primal_reg(0.0),
                            ),
                        )
                    )
                    pos += d_c
        self._socp_slices: list[tuple[slice, SocpConeHandling]] = expanded_socp
        self._socp_cache: list[dict[slice, tuple[Any, ...]]] = []
        self._fused_ws: dict[tuple[int, ...], dict[str, Any]] = {}
        self._ftb = (
            fraction_to_boundary
            if fraction_to_boundary is not None
            else FractionToBoundary.from_spec(spec)
        )

        self._node_names = formulation.node_names()
        self._batch_size = formulation.batch_size
        self._horizon = len(self._node_names)
        b = self._batch_size
        fmap = formulation.funcs

        device: object = None
        nx_list: list[int] = []
        nu_list: list[int] = []
        neq_dyn_list: list[int] = []
        ni_list: list[int] = []
        for name in self._node_names:
            node = formulation.get_node(name)
            dyn = fmap.get(f"{name}.dynamics")
            cost = fmap.get(f"{name}.cost")
            cons = fmap.get(f"{name}.constraints")
            if require_implicit:
                if not isinstance(dyn, ImplicitDynamicsFunc):
                    raise TypeError(
                        f"formulation.funcs['{name}.dynamics'] must be ImplicitDynamicsFunc "
                        f"for {type(self).__name__}"
                    )
            elif not isinstance(dyn, (DynamicsFunc, ImplicitDynamicsFunc)):
                raise TypeError(
                    f"formulation.funcs['{name}.dynamics'] must be DynamicsFunc or "
                    "ImplicitDynamicsFunc"
                )
            if not isinstance(cost, CostFunc):
                raise TypeError(f"formulation.funcs['{name}.cost'] must be CostFunc")
            if not isinstance(cons, ConstraintFunc):
                raise TypeError(f"formulation.funcs['{name}.constraints'] must be ConstraintFunc")
            b_init = fmap.get(f"{name}.boundary_init")
            if b_init is not None:
                if not isinstance(b_init, BoundaryFunc):
                    raise TypeError(
                        f"formulation.funcs['{name}.boundary_init'] must be BoundaryFunc"
                    )
                device = self._backend.device_of(b_init.target())
            b_term = fmap.get(f"{name}.boundary_term")
            if b_term is not None:
                if not isinstance(b_term, BoundaryFunc):
                    raise TypeError(
                        f"formulation.funcs['{name}.boundary_term'] must be BoundaryFunc"
                    )
                device = self._backend.device_of(b_term.target())
            t_cost = fmap.get(f"{name}.terminal_cost")
            if t_cost is not None and not isinstance(t_cost, TerminalCostFunc):
                raise TypeError(
                    f"formulation.funcs['{name}.terminal_cost'] must be TerminalCostFunc"
                )
            nx_list.append(node.state.numel)
            nu_list.append(node.input.numel)
            neq_dyn_list.append(
                dyn.residual_spec().numel
                if isinstance(dyn, ImplicitDynamicsFunc)
                else node.state.numel
            )
            ni_list.append(cons.residual_spec().numel)

        if device is None:
            raise ValueError("ProblemFormulation must anchor at least one boundary tensor")
        self._device = device

        self._nx_term = nx_list[-1]
        self._n_states = sum(nx_list) + self._nx_term
        self._n_inputs = sum(nu_list)
        self._ny = self._n_states + self._n_inputs

        state_offset = 0
        input_offset = self._n_states
        eq_offset = 0
        ineq_offset = 0
        layouts: list[NodeLayoutEntry] = []
        self._init_anchors: dict[int, slice] = {}
        self._term_anchors: dict[int, slice] = {}

        for idx, name in enumerate(self._node_names):
            nx = nx_list[idx]
            nu = nu_list[idx]
            nr = neq_dyn_list[idx]
            ni = ni_list[idx]
            s_slice = slice(state_offset, state_offset + nx)
            u_slice = slice(input_offset, input_offset + nu)
            if f"{name}.boundary_init" in fmap:
                self._init_anchors[idx] = slice(eq_offset, eq_offset + nx)
                eq_offset += nx
            dyn_eq_slice = slice(eq_offset, eq_offset + nr)
            eq_offset += nr
            if f"{name}.boundary_term" in fmap:
                self._term_anchors[idx] = slice(eq_offset, eq_offset + nx)
                eq_offset += nx
            i_slice = slice(ineq_offset, ineq_offset + ni)
            ineq_offset += ni
            layouts.append(
                NodeLayoutEntry(
                    node_name=name,
                    state_slice=s_slice,
                    input_slice=u_slice,
                    eq_slice=dyn_eq_slice,
                    ineq_slice=i_slice,
                )
            )
            state_offset += nx
            input_offset += nu

        self._node_layouts = tuple(layouts)
        self._x_term_slice = slice(state_offset, state_offset + self._nx_term)
        self._ne = eq_offset
        self._ni = ineq_offset

        bk = self._backend
        self._y_f64: Any = bk.zeros((b * self._ny,), dtype="float64", device=device)
        self._lam_f64: Any = bk.zeros((b * self._ne,), dtype="float64", device=device)
        self._s_f64: Any = bk.ones((b * self._ni,), dtype="float64", device=device)
        self._z_f64: Any = bk.ones((b * self._ni,), dtype="float64", device=device)
        self._mu_f64: Any = bk.full((b,), float(spec.mu_init), dtype="float64", device=device)

        self._dy_f64: Any = bk.zeros((b * self._ny,), dtype="float64", device=device)
        self._dlam_f64: Any = bk.zeros((b * self._ne,), dtype="float64", device=device)
        self._ds_f64: Any = bk.zeros((b * self._ni,), dtype="float64", device=device)
        self._dz_f64: Any = bk.zeros((b * self._ni,), dtype="float64", device=device)
        self._alpha_p_f64: Any = bk.ones((b,), dtype="float64", device=device)
        self._alpha_d_f64: Any = bk.ones((b,), dtype="float64", device=device)
        self._gap_f64: Any = bk.ones((b,), dtype="float64", device=device)
        p_f64 = self._mu_f64.unwrap().new_empty((3,))
        p_f64[0] = float(spec.mu_min)
        p_f64[1] = float(spec.mu_shrink)
        p_f64[2] = float(spec.barrier_factor)
        self._params_f64: Any = p_f64.contiguous()
        self._dummy_eq_f64: Any = self._mu_f64.unwrap().new_zeros((b, 1)).contiguous()
        self._dummy_deq_f64: Any = self._mu_f64.unwrap().new_zeros((b, 1)).contiguous()
        self._dummy_ineq_s_f64: Any = self._mu_f64.unwrap().new_ones((b, 1)).contiguous()
        self._dummy_ineq_z_f64: Any = self._mu_f64.unwrap().new_ones((b, 1)).contiguous()
        self._dummy_ds_f64: Any = self._mu_f64.unwrap().new_zeros((b, 1)).contiguous()
        self._dummy_dz_f64: Any = self._mu_f64.unwrap().new_zeros((b, 1)).contiguous()

        # Mirrored FP32 views kept for OptimizationResult & legacy callers.
        self._y_f32: Any = bk.zeros((b * self._ny,), dtype="float32", device=device)
        self._lam_f32: Any = bk.zeros((b * self._ne,), dtype="float32", device=device)
        self._s_f32: Any = bk.ones((b * self._ni,), dtype="float32", device=device)
        self._z_f32: Any = bk.ones((b * self._ni,), dtype="float32", device=device)
        self._mu_f32: Any = bk.full((b,), float(spec.mu_init), dtype="float32", device=device)

        self._dy_f32: Any = bk.zeros((b * self._ny,), dtype="float32", device=device)
        self._dlam_f32: Any = bk.zeros((b * self._ne,), dtype="float32", device=device)
        self._ds_f32: Any = bk.zeros((b * self._ni,), dtype="float32", device=device)
        self._dz_f32: Any = bk.zeros((b * self._ni,), dtype="float32", device=device)
        self._alpha_p_f32: Any = bk.ones((b,), dtype="float32", device=device)
        self._alpha_d_f32: Any = bk.ones((b,), dtype="float32", device=device)
        self._gap_f32: Any = bk.ones((b,), dtype="float32", device=device)
        self._cost_f32: Any = bk.zeros((b,), dtype="float32", device=device)

        self._compiled_cache: object = None
        self._gpu_launches = 0
        self._inspected_nodes: tuple[str, ...] = ()
        self._linear_stage_idx: list[int] = []
        self._lin_sel: Any = None
        if self._socp_slices and self._horizon > 0 and self._ni > 0:
            ni_st = self._ni // self._horizon
            cone_set: set[int] = set()
            for sl, _ in self._socp_slices:
                cone_set.update(range(sl.start, sl.stop))
            self._linear_stage_idx = [i for i in range(ni_st) if i not in cone_set]
            li = self._linear_stage_idx
            if li:
                if li == list(range(li[0], li[-1] + 1)):
                    self._lin_sel = slice(li[0], li[-1] + 1)
                else:
                    self._lin_sel = li
            ric = self._mu_f32.unwrap().new_zeros((ni_st,)).int().contiguous()
            for sl, _ in self._socp_slices:
                ric[sl.start : sl.stop] = 1
            self._row_is_cone_i32: Any = ric.contiguous()
            # Initialize SOCP cone slacks & duals strictly inside int(Q^d) in FP64
            s_v64 = self._s_f64.unwrap().view(b, self._horizon, ni_st)
            z_v64 = self._z_f64.unwrap().view(b, self._horizon, ni_st)
            for sl, socp_h in self._socp_slices:
                s0_c, z0_c = socp_h.initial_cone_point(s_v64[:, :, sl] * 0.0, eps=1.0)
                s_v64[:, :, sl] = s0_c.double()
                z_v64[:, :, sl] = z0_c.double()
            self._s_f32.unwrap().copy_(self._s_f64.unwrap().float())
            self._z_f32.unwrap().copy_(self._z_f64.unwrap().float())
        else:
            self._row_is_cone_i32 = self._mu_f32.unwrap().new_zeros((1,)).int().contiguous()

    def _has_socp(self) -> bool:
        return bool(self._socp_slices)

    def _can_use_fused_socp3d(self) -> bool:
        return bool(self._socp_slices) and all(h.cone_dims == (3,) for _, h in self._socp_slices)

    def _should_use_fused_ipm(self, nodes: list[NodeBlock]) -> bool:
        if self._has_socp():
            return False
        if self._use_fused_ipm_opt is False:
            return False
        horizon = len(nodes) - 1
        if horizon <= 0:
            return False
        nx0 = int(nodes[0].Q.shape[1])
        nu0 = int(nodes[0].R.shape[1]) if nodes[0].R is not None else 0
        ni0 = int(nodes[0].s.shape[1])
        if nx0 <= 0 or nu0 <= 0 or ni0 <= 0 or nx0 > 128 or nu0 > 128 or ni0 > 256:
            return False
        return all(
            n.R is not None
            and n.M is not None
            and int(n.Q.shape[1]) == nx0
            and int(n.R.shape[1]) == nu0
            and int(n.s.shape[1]) == ni0
            for n in nodes[:horizon]
        )

    def _ensure_fused_ws(
        self, b: int, t: int, nx: int, nu: int, ni: int, ref: Any
    ) -> dict[str, Any]:
        key = (b, t, nx, nu, ni)
        ws = self._fused_ws.get(key)
        if ws is None:
            f64 = ref.double().dtype
            ws = {
                "rx": ref.new_empty((b, t, nx), dtype=f64),
                "ru": ref.new_empty((b, t, nu), dtype=f64),
                "rx_term": ref.new_empty((b, nx), dtype=f64),
                "q_eff_mat": ref.new_empty((b, t, nx, nx), dtype=f64),
                "r_eff_mat": ref.new_empty((b, t, nu, nu), dtype=f64),
                "m_eff_mat": ref.new_empty((b, t, nx, nu), dtype=f64),
                "q_eff": ref.new_empty((b, t, nx), dtype=f64),
                "r_eff": ref.new_empty((b, t, nu), dtype=f64),
                "ds": ref.new_empty((b, t, ni), dtype=f64),
                "dz": ref.new_empty((b, t, ni), dtype=f64),
                "alpha_p": ref.new_empty((b,), dtype=f64),
                "alpha_d": ref.new_empty((b,), dtype=f64),
                "rho_zero": ref.new_zeros((ni,), dtype=f64),
                "zero_init": ref.new_zeros((b, nx), dtype=f64),
                "zero_term": ref.new_zeros((b, nx), dtype=f64),
                "tau_buf": ref.new_full((1,), float(self._ftb.tau), dtype=f64),
            }
            if self._can_use_fused_socp3d():
                nc = len(self._socp_slices)
                co = ref.new_zeros((nc,)).int().contiguous()
                ric = ref.new_zeros((ni,)).int().contiguous()
                for ci, (sl, _) in enumerate(self._socp_slices):
                    co[ci] = int(sl.start)
                    ric[sl.start : sl.stop] = 1
                ws["cone_cache"] = ref.new_zeros((b, t, nc, 33), dtype=f64)
                ws["cone_offsets"] = co.contiguous()
                ws["row_is_cone"] = ric.contiguous()
                ws["mode_bar"] = ref.new_zeros((1,)).int().contiguous()
                ws["mode_aff"] = ref.new_ones((1,)).int().contiguous()
                ws["mode_meh"] = ref.new_full((1,), 2).int().contiguous()
                ws["ds_a"] = ref.new_empty((b, t, ni), dtype=f64)
                ws["dz_a"] = ref.new_empty((b, t, ni), dtype=f64)
                ws["zero_ds"] = ref.new_zeros((b, t, ni), dtype=f64)
            self._fused_ws[key] = ws
        return ws

    @staticmethod
    def _stack_f32(bk: Any, wrap: Any, unwrap: Any, seq: list[Any]) -> Any:
        return unwrap(bk.cat(tuple(wrap(x.unsqueeze(1)) for x in seq), dim=1)).double().contiguous()

    def run_fused_ipm_step(
        self,
        nodes: list[NodeBlock],
        edges: list[EdgeBlock],
        lam_init: Any,
        lam_term: Any,
        r_c_f64: Any,
        *,
        rhs_only: bool = False,
        stream: CuteStreamLike,
    ) -> tuple[Any, Any, Any, Any, Any, Any, Any, Any]:
        """Run fused FP64 CuTeDSL stationarity + condense (or RHS-only) in 2 launches."""
        bk = self._backend
        unwrap = _BackendOps.unwrap
        wrap: Any = type(self._y_f32)
        b = self._batch_size
        t = len(edges)
        nx = int(nodes[0].Q.shape[1])
        nu = int(nodes[0].R.shape[1]) if nodes[0].R is not None else 0
        ni = int(nodes[0].s.shape[1])
        ws = self._ensure_fused_ws(b, t, nx, nu, ni, nodes[0].Q)

        cx_f = self._stack_f32(bk, wrap, unwrap, [n.C_x for n in nodes[:t]])
        cu_f = self._stack_f32(bk, wrap, unwrap, [n.C_u for n in nodes[:t]])
        s_f = self._stack_f32(bk, wrap, unwrap, [n.s for n in nodes[:t]])
        z_f = self._stack_f32(bk, wrap, unwrap, [n.z for n in nodes[:t]])
        c_f = self._stack_f32(bk, wrap, unwrap, [n.c_ineq for n in nodes[:t]])
        rho_f = (
            self._row_rho_vec.double().contiguous()
            if self._row_rho_vec is not None
            else ws["rho_zero"]
        )
        if not rhs_only:
            q_f = self._stack_f32(bk, wrap, unwrap, [n.q for n in nodes[:t]])
            r_f = self._stack_f32(bk, wrap, unwrap, [n.r for n in nodes[:t]])
            qt_f = nodes[t].q.double().contiguous()
            jsrc_f = self._stack_f32(bk, wrap, unwrap, [e.J_src for e in edges])
            jdst_f = self._stack_f32(bk, wrap, unwrap, [e.J_dst for e in edges])
            ju_f = self._stack_f32(bk, wrap, unwrap, [e.J_u for e in edges])
            lam_f = self._stack_f32(bk, wrap, unwrap, [e.lam for e in edges])
            li_f = lam_init.double().contiguous() if lam_init is not None else ws["zero_init"]
            lt_f = lam_term.double().contiguous() if lam_term is not None else ws["zero_term"]
            stat_art = self._get_ipm_aot("ipm_stat_f64", AotFusedIpmStationarityF64Kernel)
            stat_art(
                q_f,
                r_f,
                qt_f,
                jsrc_f,
                jdst_f,
                ju_f,
                cx_f,
                cu_f,
                lam_f,
                li_f,
                lt_f,
                z_f,
                ws["rx"],
                ws["ru"],
                ws["rx_term"],
                stream=stream,
            )
            q_m = self._stack_f32(bk, wrap, unwrap, [n.Q for n in nodes[:t]])
            r_m = self._stack_f32(bk, wrap, unwrap, [n.R for n in nodes[:t]])
            m_m = self._stack_f32(bk, wrap, unwrap, [n.M for n in nodes[:t]])
            cond_art = self._get_ipm_aot("ipm_cond_f64", AotFusedIpmCondenseF64Kernel)
            cond_art(
                q_m,
                r_m,
                m_m,
                ws["rx"],
                ws["ru"],
                cx_f,
                cu_f,
                s_f,
                z_f,
                c_f,
                r_c_f64.contiguous(),
                rho_f,
                ws["q_eff_mat"],
                ws["r_eff_mat"],
                ws["m_eff_mat"],
                ws["q_eff"],
                ws["r_eff"],
                stream=stream,
            )
        else:
            rhs_art = self._get_ipm_aot("ipm_rhs_f64", AotFusedIpmCondenseRhsOnlyF64Kernel)
            rhs_art(
                ws["rx"],
                ws["ru"],
                cx_f,
                cu_f,
                s_f,
                z_f,
                c_f,
                r_c_f64.contiguous(),
                rho_f,
                ws["q_eff"],
                ws["r_eff"],
                stream=stream,
            )
        return (
            ws["q_eff_mat"],
            ws["r_eff_mat"],
            ws["m_eff_mat"],
            ws["q_eff"],
            ws["r_eff"],
            ws["rx_term"],
            cx_f,
            cu_f,
        )

    def run_fused_recover_ftb(
        self,
        dx_f: Any,
        du_f: Any,
        cx_f: Any,
        cu_f: Any,
        s_f: Any,
        z_f: Any,
        c_f: Any,
        rc_f: Any,
        *,
        stream: CuteStreamLike,
    ) -> tuple[Any, Any, Any, Any]:
        """Run fused FP64 CuTeDSL step recovery + FTB reduction in 1 single launch."""
        b, t, nx = int(dx_f.shape[0]), int(dx_f.shape[1]), int(dx_f.shape[2])
        nu = int(du_f.shape[2])
        ni = int(s_f.shape[2])
        ws = self._ensure_fused_ws(b, t, nx, nu, ni, dx_f)
        rho_f = (
            self._row_rho_vec.double().contiguous()
            if self._row_rho_vec is not None
            else ws["rho_zero"]
        )
        rec_art = self._get_ipm_aot("ipm_rec_f64", AotFusedIpmRecoverFtbF64Kernel)
        rec_art(
            dx_f.contiguous(),
            du_f.contiguous(),
            cx_f,
            cu_f,
            s_f,
            z_f,
            c_f,
            rc_f.contiguous(),
            rho_f,
            ws["tau_buf"],
            ws["ds"],
            ws["dz"],
            ws["alpha_p"],
            ws["alpha_d"],
            stream=stream,
        )
        return ws["ds"], ws["dz"], ws["alpha_p"], ws["alpha_d"]

    @property
    def spec(self) -> SqpIpmSpec:
        return self._spec

    @property
    def barrier_update(self) -> BarrierUpdate | PiqpParamUpdate:
        return self._barrier

    @property
    def fraction_to_boundary(self) -> FractionToBoundary:
        return self._ftb

    @property
    def backend(self) -> BlockLinalgBackend:
        return self._backend

    def formulation(self) -> ProblemFormulation:
        return self._formulation

    def initial_state_tuple(
        self,
    ) -> tuple[CuteTensorLike, CuteTensorLike, CuteTensorLike, CuteTensorLike, CuteTensorLike]:
        return (
            self._y_f32.view(self._batch_size, self._ny),
            self._lam_f32.view(self._batch_size, self._ne),
            self._s_f32.view(self._batch_size, self._ni),
            self._z_f32.view(self._batch_size, self._ni),
            self._mu_f32,
        )

    def build_blocks(
        self,
        y_handle: CuteTensorLike,
        lam_handle: CuteTensorLike | None,
        s_handle: CuteTensorLike | None,
        z_handle: CuteTensorLike | None,
        *,
        stream: CuteStreamLike,
    ) -> tuple[list[NodeBlock], list[EdgeBlock], Any, Any]:
        """Evaluate ``formulation.funcs`` in parallel into per-node/per-edge blocks."""
        cu_stream = self._backend.current_stream(stream)
        b = self._batch_size
        dev = self._device
        bk = self._backend
        unwrap = _BackendOps.unwrap
        wrap: Any = type(y_handle)
        fmap = self._formulation.funcs

        y_t = unwrap(y_handle)
        lam_t = unwrap(lam_handle) if lam_handle is not None else y_t.new_zeros((b, self._ne))
        s_t = unwrap(s_handle) if s_handle is not None else y_t.new_ones((b, self._ni))
        z_t = unwrap(z_handle) if z_handle is not None else y_t.new_ones((b, self._ni))

        node_names = self._formulation.node_names()
        for name in node_names:
            _ = self._formulation.neighbors(name)
            _ = self._formulation.predecessors(name)
        _ = self._formulation.has_cycle()
        self._inspected_nodes = node_names

        node_blocks: list[NodeBlock] = []
        edge_blocks: list[EdgeBlock] = []
        lam_init: Any = None
        lam_term: Any = None
        r_term_last: Any = None
        has_term_last = False
        Q_term_last: Any = None
        q_term_last: Any = None
        cost_term_last: Any = None

        for idx, (name, layout) in enumerate(zip(node_names, self._node_layouts, strict=True)):
            xs = layout.state_slice
            us = layout.input_slice
            xs_next = (
                self._node_layouts[idx + 1].state_slice
                if idx + 1 < self._horizon
                else self._x_term_slice
            )

            x_t = y_t[:, xs]
            u_t = y_t[:, us]
            x_next = y_t[:, xs_next]
            nx = int(x_t.shape[1])
            nu = int(u_t.shape[1])
            n_in = layout.ineq_slice.stop - layout.ineq_slice.start
            eye_x = unwrap(bk.eye(nx, dtype="float64", device=dev)).unsqueeze(0)

            has_init = idx in self._init_anchors
            r_init: Any = None
            if has_init:
                b_init = fmap[f"{name}.boundary_init"]
                assert isinstance(b_init, BoundaryFunc)
                x_init = unwrap(b_init.target())
                r_init = x_t - x_init.to(x_t.dtype)
                lam_init = lam_t[:, self._init_anchors[idx]]

            dyn = fmap[f"{name}.dynamics"]
            if isinstance(dyn, ImplicitDynamicsFunc):
                nr = layout.eq_slice.stop - layout.eq_slice.start
                nx_next = int(x_next.shape[1])
                r_dyn: Any = bk.zeros((b, nr), dtype="float64", device=dev)
                jac_x: Any = bk.zeros((b, nr, nx), dtype="float64", device=dev)
                jac_u: Any = bk.zeros((b, nr, nu), dtype="float64", device=dev)
                jac_next: Any = bk.zeros((b, nr, nx_next), dtype="float64", device=dev)
                dyn.eval_and_linearize(
                    wrap(x_t),
                    wrap(u_t),
                    wrap(x_next),
                    dyn.params(),
                    r_dyn,
                    jac_x,
                    jac_u,
                    jac_next,
                    stream=cu_stream,
                )
                e_res = unwrap(r_dyn)
                e_jx = unwrap(jac_x)
                e_ju = unwrap(jac_u)
                e_jn = unwrap(jac_next)
            else:
                assert isinstance(dyn, DynamicsFunc)
                f_next: Any = bk.zeros((b, nx), dtype="float64", device=dev)
                jac_x = bk.zeros((b, nx, nx), dtype="float64", device=dev)
                jac_u = bk.zeros((b, nx, nu), dtype="float64", device=dev)
                dyn.eval_and_linearize(wrap(x_t), wrap(u_t), f_next, jac_x, jac_u, stream=cu_stream)
                e_res = x_next - unwrap(f_next)
                e_jx = -unwrap(jac_x)
                e_ju = -unwrap(jac_u)
                e_jn = eye_x.expand(b, nx, nx).clone()

            dst_name = node_names[idx + 1] if idx + 1 < self._horizon else f"{name}_term"
            edge_blocks.append(
                EdgeBlock(
                    src=name,
                    dst=dst_name,
                    lam=lam_t[:, layout.eq_slice],
                    res=e_res,
                    J_src=e_jx,
                    J_u=e_ju,
                    J_dst=e_jn,
                )
            )

            cons = fmap[f"{name}.constraints"]
            assert isinstance(cons, ConstraintFunc)
            c_i: Any = bk.zeros((b, n_in), dtype="float64", device=dev)
            ji_x: Any = bk.zeros((b, n_in, nx), dtype="float64", device=dev)
            ji_u: Any = bk.zeros((b, n_in, nu), dtype="float64", device=dev)
            cons.eval_and_linearize(wrap(x_t), wrap(u_t), c_i, ji_x, ji_u, stream=cu_stream)

            cost_fn = fmap[f"{name}.cost"]
            assert isinstance(cost_fn, CostFunc)
            cost_t: Any = bk.zeros((b,), dtype="float64", device=dev)
            gx_t: Any = bk.zeros((b, nx), dtype="float64", device=dev)
            gu_t: Any = bk.zeros((b, nu), dtype="float64", device=dev)
            hx_t: Any = bk.zeros((b, nx, nx), dtype="float64", device=dev)
            hu_t: Any = bk.zeros((b, nu, nu), dtype="float64", device=dev)
            cost_fn.eval_quad(
                wrap(x_t), wrap(u_t), cost_t, gx_t, gu_t, hx_t, hu_t, stream=cu_stream
            )

            node_blocks.append(
                NodeBlock(
                    node_name=name,
                    x=x_t,
                    u=u_t,
                    s=s_t[:, layout.ineq_slice],
                    z=z_t[:, layout.ineq_slice],
                    Q=unwrap(hx_t),
                    R=unwrap(hu_t),
                    M=y_t.new_zeros((b, nx, nu)),
                    q=unwrap(gx_t),
                    r=unwrap(gu_t),
                    c_ineq=unwrap(c_i),
                    C_x=unwrap(ji_x),
                    C_u=unwrap(ji_u),
                    cost=unwrap(cost_t),
                    has_init_anchor=has_init,
                    r_init=r_init,
                )
            )

            if idx in self._term_anchors:
                b_term = fmap[f"{name}.boundary_term"]
                assert isinstance(b_term, BoundaryFunc)
                x_goal = unwrap(b_term.target())
                has_term_last = True
                r_term_last = x_next - x_goal.to(x_next.dtype)
                lam_term = lam_t[:, self._term_anchors[idx]]

            t_cost_fn = fmap.get(f"{name}.terminal_cost")
            if t_cost_fn is not None:
                assert isinstance(t_cost_fn, TerminalCostFunc)
                tc: Any = bk.zeros((b,), dtype="float64", device=dev)
                tg: Any = bk.zeros((b, nx), dtype="float64", device=dev)
                th: Any = bk.zeros((b, nx, nx), dtype="float64", device=dev)
                t_cost_fn.eval_quad(wrap(x_next), tc, tg, th, stream=cu_stream)
                cost_term_last = unwrap(tc)
                q_term_last = unwrap(tg)
                Q_term_last = unwrap(th)

        x_term = y_t[:, self._x_term_slice]
        nx_term = int(x_term.shape[1])
        node_blocks.append(
            NodeBlock(
                node_name=f"{node_names[-1]}_term",
                x=x_term,
                u=None,
                s=y_t.new_zeros((b, 0)),
                z=y_t.new_zeros((b, 0)),
                Q=Q_term_last if Q_term_last is not None else y_t.new_zeros((b, nx_term, nx_term)),
                R=None,
                M=None,
                q=q_term_last if q_term_last is not None else y_t.new_zeros((b, nx_term)),
                r=None,
                c_ineq=y_t.new_zeros((b, 0)),
                C_x=y_t.new_zeros((b, 0, nx_term)),
                C_u=y_t.new_zeros((b, 0, 0)),
                cost=cost_term_last if cost_term_last is not None else y_t.new_zeros((b,)),
                has_term_anchor=has_term_last,
                r_term=r_term_last,
            )
        )
        return node_blocks, edge_blocks, lam_init, lam_term

    def _stationarity_per_node(
        self,
        nodes: list[NodeBlock],
        edges: list[EdgeBlock],
        lam_init: Any,
        lam_term: Any,
    ) -> list[tuple[Any, Any]]:
        """Compute local stationarity residuals ``(r_x_i, r_u_i)`` (batched when homogeneous)."""
        bk = self._backend
        unwrap = _BackendOps.unwrap
        wrap: Any = type(self._y_f32)
        horizon = len(edges)
        if horizon > 0:
            nx0 = int(nodes[0].q.shape[1])
            nu0 = int(nodes[0].r.shape[1]) if nodes[0].r is not None else 0
            nc0 = int(nodes[0].z.shape[1])
            homog = (
                nu0 > 0
                and all(
                    nd.r is not None
                    and int(nd.q.shape[1]) == nx0
                    and int(nd.r.shape[1]) == nu0
                    and int(nd.z.shape[1]) == nc0
                    for nd in nodes[:horizon]
                )
                and int(nodes[horizon].q.shape[1]) == nx0
                and all(int(e.lam.shape[1]) == nx0 for e in edges)
            )
            if homog:
                batch = int(nodes[0].q.shape[0])
                bt = batch * horizon
                rx_s = unwrap(
                    bk.cat(tuple(wrap(n.q.unsqueeze(1)) for n in nodes[:horizon]), dim=1)
                ).clone()
                ru_s = unwrap(
                    bk.cat(tuple(wrap(n.r.unsqueeze(1)) for n in nodes[:horizon]), dim=1)
                ).clone()
                if nodes[0].has_init_anchor and lam_init is not None:
                    rx_s[:, 0] = rx_s[:, 0] + lam_init
                lam_all = unwrap(
                    bk.cat(tuple(wrap(e.lam.unsqueeze(1)) for e in edges), dim=1)
                ).reshape(bt, nx0, 1)
                jsrc_t = (
                    unwrap(bk.cat(tuple(wrap(e.J_src.unsqueeze(1)) for e in edges), dim=1))
                    .reshape(bt, nx0, nx0)
                    .transpose(-1, -2)
                )
                ju_t = (
                    unwrap(bk.cat(tuple(wrap(e.J_u.unsqueeze(1)) for e in edges), dim=1))
                    .reshape(bt, nx0, nu0)
                    .transpose(-1, -2)
                )
                rx_s = rx_s + unwrap(bk.bmm(wrap(jsrc_t), wrap(lam_all))).squeeze(-1).reshape(
                    batch, horizon, nx0
                )
                ru_s = ru_s + unwrap(bk.bmm(wrap(ju_t), wrap(lam_all))).squeeze(-1).reshape(
                    batch, horizon, nu0
                )
                jdst_t = (
                    unwrap(bk.cat(tuple(wrap(e.J_dst.unsqueeze(1)) for e in edges), dim=1))
                    .reshape(bt, nx0, nx0)
                    .transpose(-1, -2)
                )
                in_contrib = (
                    unwrap(bk.bmm(wrap(jdst_t), wrap(lam_all)))
                    .squeeze(-1)
                    .reshape(batch, horizon, nx0)
                )
                if horizon > 1:
                    rx_s[:, 1:] = rx_s[:, 1:] + in_contrib[:, : horizon - 1]
                if nc0 > 0:
                    z_s = unwrap(
                        bk.cat(tuple(wrap(n.z.unsqueeze(1)) for n in nodes[:horizon]), dim=1)
                    ).reshape(bt, nc0, 1)
                    cx_t = (
                        unwrap(
                            bk.cat(tuple(wrap(n.C_x.unsqueeze(1)) for n in nodes[:horizon]), dim=1)
                        )
                        .reshape(bt, nc0, nx0)
                        .transpose(-1, -2)
                    )
                    cu_t = (
                        unwrap(
                            bk.cat(tuple(wrap(n.C_u.unsqueeze(1)) for n in nodes[:horizon]), dim=1)
                        )
                        .reshape(bt, nc0, nu0)
                        .transpose(-1, -2)
                    )
                    rx_s = rx_s + unwrap(bk.bmm(wrap(cx_t), wrap(z_s))).squeeze(-1).reshape(
                        batch, horizon, nx0
                    )
                    ru_s = ru_s + unwrap(bk.bmm(wrap(cu_t), wrap(z_s))).squeeze(-1).reshape(
                        batch, horizon, nu0
                    )
                nd_last = nodes[horizon]
                rx_last = nd_last.q.clone() + in_contrib[:, horizon - 1]
                if nd_last.has_term_anchor and lam_term is not None:
                    rx_last = rx_last + lam_term
                if int(nd_last.z.shape[1]) > 0:
                    rx_last = rx_last + unwrap(
                        bk.bmm(wrap(nd_last.C_x.transpose(-1, -2)), wrap(nd_last.z.unsqueeze(-1)))
                    ).squeeze(-1)
                    out_h = [(rx_s[:, t], ru_s[:, t]) for t in range(horizon)]
                    out_h.append((rx_last, None))
                    return out_h
                out_h = [(rx_s[:, t], ru_s[:, t]) for t in range(horizon)]
                out_h.append((rx_last, None))
                return out_h
        out: list[tuple[Any, Any]] = []
        for i, node in enumerate(nodes):
            rx = node.q.clone()
            ru: Any = node.r.clone() if node.r is not None else None
            if node.has_init_anchor and lam_init is not None:
                rx = rx + lam_init
            if node.has_term_anchor and lam_term is not None:
                rx = rx + lam_term
            if i < horizon:
                e_out = edges[i]
                rx = rx + unwrap(
                    bk.bmm(wrap(e_out.J_src.transpose(-1, -2)), wrap(e_out.lam.unsqueeze(-1)))
                ).squeeze(-1)
                if ru is not None:
                    ru = ru + unwrap(
                        bk.bmm(wrap(e_out.J_u.transpose(-1, -2)), wrap(e_out.lam.unsqueeze(-1)))
                    ).squeeze(-1)
            if i > 0:
                e_in = edges[i - 1]
                rx = rx + unwrap(
                    bk.bmm(wrap(e_in.J_dst.transpose(-1, -2)), wrap(e_in.lam.unsqueeze(-1)))
                ).squeeze(-1)
            if int(node.z.shape[1]) > 0:
                rx = rx + unwrap(
                    bk.bmm(wrap(node.C_x.transpose(-1, -2)), wrap(node.z.unsqueeze(-1)))
                ).squeeze(-1)
                if ru is not None:
                    ru = ru + unwrap(
                        bk.bmm(wrap(node.C_u.transpose(-1, -2)), wrap(node.z.unsqueeze(-1)))
                    ).squeeze(-1)
            out.append((rx, ru))
        return out

    def _eval_at(
        self,
        y_t: Any,
        lam_t: Any,
        s_t: Any,
        z_t: Any,
        mu_t: Any,
        stream: CuteStreamLike,
    ) -> tuple[LqocEval, Any]:
        wrap: Any = type(self._y_f32)
        nodes, edges, lam_init, lam_term = self.build_blocks(
            wrap(y_t), wrap(lam_t), wrap(s_t), wrap(z_t), stream=stream
        )
        stat_list = self._stationarity_per_node(nodes, edges, lam_init, lam_term)

        total_cost = nodes[0].cost.clone()
        for node in nodes[1:]:
            total_cost = total_cost + node.cost

        eq_l1_t = y_t.new_zeros((self._batch_size,))
        max_eq = 0.0
        for e in edges:
            eq_l1_t = eq_l1_t + e.res.abs().sum(dim=1)
            max_eq = max(max_eq, float(e.res.abs().max().item()))
        if nodes[0].has_init_anchor:
            eq_l1_t = eq_l1_t + nodes[0].r_init.abs().sum(dim=1)
            max_eq = max(max_eq, float(nodes[0].r_init.abs().max().item()))
        if nodes[-1].has_term_anchor:
            eq_l1_t = eq_l1_t + nodes[-1].r_term.abs().sum(dim=1)
            max_eq = max(max_eq, float(nodes[-1].r_term.abs().max().item()))

        ineq_l1_t = y_t.new_zeros((self._batch_size,))
        max_ineq = float("-inf")
        max_stat = 0.0
        for (rx, ru), node in zip(stat_list, nodes, strict=True):
            max_stat = max(max_stat, float(rx.abs().max().item()))
            if ru is not None:
                max_stat = max(max_stat, float(ru.abs().max().item()))
            if int(node.c_ineq.shape[1]) > 0:
                if not self._has_socp():
                    ineq_l1_t = ineq_l1_t + node.c_ineq.clamp_min(0.0).sum(dim=1)
                    max_ineq = max(max_ineq, float(node.c_ineq.max().item()))
                else:
                    # IPOPT slack-form primal feasibility residual ||c_I + s||_1 for filter
                    ineq_l1_t = ineq_l1_t + (node.c_ineq + node.s).abs().sum(dim=1)
                    if self._linear_stage_idx:
                        c_lin = node.c_ineq[:, self._linear_stage_idx]
                        max_ineq = max(max_ineq, float(c_lin.max().item()))
                    for sl, socp_h in self._socp_slices:
                        c_off = 0
                        for d_c in socp_h.cone_dims:
                            cc = node.c_ineq[:, sl][:, c_off : c_off + d_c]
                            viol_c = (cc[:, 1:] * cc[:, 1:]).sum(dim=1).clamp_min(0.0).sqrt() + cc[
                                :, 0
                            ]
                            max_ineq = max(max_ineq, float(viol_c.max().item()))
                            c_off += d_c
        if max_ineq == float("-inf"):
            max_ineq = 0.0

        if not self._has_socp():
            s_pos = s_t.clamp_min(1e-12)
            compl = s_t * z_t
            barrier_term = -(mu_t.unsqueeze(-1) * s_pos.log()).sum(dim=1)
            min_slack_val = float(s_t.min().item())
            min_dual_val = float(z_t.min().item())
            max_compl_val = float(compl.abs().max().item())
        else:
            b_sz = self._batch_size
            ni_st = self._ni // max(1, self._horizon)
            sv = s_t.view(b_sz, self._horizon, ni_st)
            zv = z_t.view(b_sz, self._horizon, ni_st)
            barrier_term = y_t.new_zeros((b_sz,))
            min_slack_val = float("inf")
            min_dual_val = float("inf")
            max_compl_val = 0.0
            if self._linear_stage_idx:
                sl_t = sv[:, :, self._linear_stage_idx]
                zl_t = zv[:, :, self._linear_stage_idx]
                barrier_term = barrier_term - (
                    mu_t.view(b_sz, 1, 1) * sl_t.clamp_min(1e-12).log()
                ).sum(dim=(1, 2))
                min_slack_val = min(min_slack_val, float(sl_t.min().item()))
                min_dual_val = min(min_dual_val, float(zl_t.min().item()))
                max_compl_val = max(max_compl_val, float((sl_t * zl_t).abs().max().item()))
            for sl, socp_h in self._socp_slices:
                c_off = 0
                for d_c in socp_h.cone_dims:
                    sc = sv[:, :, sl][:, :, c_off : c_off + d_c]
                    zc = zv[:, :, sl][:, :, c_off : c_off + d_c]
                    ds_det = SocpConeHandling.lorentz_det(sc)
                    dz_det = SocpConeHandling.lorentz_det(zc)
                    barrier_term = barrier_term - (
                        0.5 * mu_t.view(b_sz, 1) * ds_det.clamp_min(1e-24).log()
                    ).sum(dim=1)
                    min_slack_val = min(min_slack_val, float(ds_det.min().item()))
                    min_dual_val = min(min_dual_val, float(dz_det.min().item()))
                    dot_sz = (sc * zc).sum(dim=-1)
                    max_compl_val = max(max_compl_val, float(dot_sz.abs().max().item()))
                    c_off += d_c
        barrier_obj = float((total_cost + barrier_term).mean().item())
        metrics = LqocEval(
            cost=float(total_cost.mean().item()),
            barrier_obj=barrier_obj,
            eq_l1=float(eq_l1_t.mean().item()),
            ineq_l1=float(ineq_l1_t.mean().item()),
            max_eq_res=max_eq,
            max_ineq_viol=max_ineq,
            min_slack=min_slack_val,
            min_dual_ineq=min_dual_val,
            max_compl=max_compl_val,
            max_stat_res=max_stat,
        )
        return metrics, total_cost

    def evaluate_current(self, *, stream: CuteStreamLike) -> LqocEval:
        cu_stream = self._backend.current_stream(stream)
        b, ny, ne, ni = self._batch_size, self._ny, self._ne, self._ni
        metrics, total_cost = self._eval_at(
            self._y_f64.unwrap().view(b, ny),
            self._lam_f64.unwrap().view(b, ne),
            self._s_f64.unwrap().view(b, ni),
            self._z_f64.unwrap().view(b, ni),
            self._mu_f64.unwrap(),
            cu_stream,
        )
        self._cost_f32.unwrap().copy_(total_cost.float())
        return metrics

    def evaluate_trial(
        self,
        step: LqocStep,
        alpha_p: float,
        alpha_d: float,
        *,
        stream: CuteStreamLike,
    ) -> LqocEval:
        cu_stream = self._backend.current_stream(stream)
        b, ny, ne, ni = self._batch_size, self._ny, self._ne, self._ni
        ap = (_BackendOps.unwrap(step.alpha_p_max) * alpha_p).double().unsqueeze(-1)
        ad = (_BackendOps.unwrap(step.alpha_d_max) * alpha_d).double().unsqueeze(-1)
        y = self._y_f64.unwrap().view(b, ny) + ap * _BackendOps.unwrap(step.dy)
        lam = self._lam_f64.unwrap().view(b, ne) + ad * _BackendOps.unwrap(step.dlam)
        s_t = _BackendOps.unwrap(self._s_f64).view(b, ni) + ap * _BackendOps.unwrap(step.ds)
        z_t = _BackendOps.unwrap(self._z_f64).view(b, ni) + ad * _BackendOps.unwrap(step.dz)
        if not self._has_socp():
            s = s_t.clamp_min(1e-12)
            z = z_t.clamp_min(1e-12)
        else:
            s = s_t
            z = z_t
            if self._linear_stage_idx and self._horizon > 0:
                ni_st = ni // self._horizon
                sv = s.view(b, self._horizon, ni_st)
                zv = z.view(b, self._horizon, ni_st)
                sv[:, :, self._linear_stage_idx] = sv[:, :, self._linear_stage_idx].clamp_min(1e-12)
                zv[:, :, self._linear_stage_idx] = zv[:, :, self._linear_stage_idx].clamp_min(1e-12)
        mu = self._mu_f64.unwrap()
        metrics, _ = self._eval_at(y, lam, s, z, mu, cu_stream)
        return metrics

    def _condense_nodes(
        self,
        nodes: list[NodeBlock],
        stat_list: list[tuple[Any, Any]],
        r_c_list: list[Any],
    ) -> list[NodeBlock]:
        """Condense inequality slacks/duals locally (batched ``(B*T)`` when homogeneous)."""
        bk = self._backend
        unwrap = _BackendOps.unwrap
        wrap: Any = type(self._y_f32)
        horizon = len(nodes) - 1
        homog = False
        if horizon > 0 and not self._has_socp():
            nx0 = int(nodes[0].Q.shape[1])
            nu0 = int(nodes[0].R.shape[1]) if nodes[0].R is not None else 0
            nc0 = int(nodes[0].s.shape[1])
            homog = (
                nu0 > 0
                and nc0 > 0
                and all(
                    n.R is not None
                    and n.M is not None
                    and stat_list[i][1] is not None
                    and int(n.Q.shape[1]) == nx0
                    and int(n.R.shape[1]) == nu0
                    and int(n.s.shape[1]) == nc0
                    for i, n in enumerate(nodes[:horizon])
                )
            )
            if homog:
                batch = int(nodes[0].Q.shape[0])
                bt = batch * horizon
                q_s = unwrap(
                    bk.cat(tuple(wrap(n.Q.unsqueeze(1)) for n in nodes[:horizon]), dim=1)
                ).reshape(bt, nx0, nx0)
                r_s = unwrap(
                    bk.cat(tuple(wrap(n.R.unsqueeze(1)) for n in nodes[:horizon]), dim=1)
                ).reshape(bt, nu0, nu0)
                m_s = unwrap(
                    bk.cat(tuple(wrap(n.M.unsqueeze(1)) for n in nodes[:horizon]), dim=1)
                ).reshape(bt, nx0, nu0)
                rx_s = unwrap(
                    bk.cat(tuple(wrap(stat_list[i][0].unsqueeze(1)) for i in range(horizon)), dim=1)
                ).reshape(bt, nx0)
                ru_s = unwrap(
                    bk.cat(tuple(wrap(stat_list[i][1].unsqueeze(1)) for i in range(horizon)), dim=1)
                ).reshape(bt, nu0)
                s_s = unwrap(
                    bk.cat(tuple(wrap(n.s.unsqueeze(1)) for n in nodes[:horizon]), dim=1)
                ).reshape(bt, nc0)
                z_s = unwrap(
                    bk.cat(tuple(wrap(n.z.unsqueeze(1)) for n in nodes[:horizon]), dim=1)
                ).reshape(bt, nc0)
                c_s = unwrap(
                    bk.cat(tuple(wrap(n.c_ineq.unsqueeze(1)) for n in nodes[:horizon]), dim=1)
                ).reshape(bt, nc0)
                rc_s = unwrap(
                    bk.cat(tuple(wrap(r_c_list[i].unsqueeze(1)) for i in range(horizon)), dim=1)
                ).reshape(bt, nc0)
                cx_s = unwrap(
                    bk.cat(tuple(wrap(n.C_x.unsqueeze(1)) for n in nodes[:horizon]), dim=1)
                ).reshape(bt, nc0, nx0)
                cu_s = unwrap(
                    bk.cat(tuple(wrap(n.C_u.unsqueeze(1)) for n in nodes[:horizon]), dim=1)
                ).reshape(bt, nc0, nu0)
                if self._row_rho_vec is not None:
                    rho_row = self._row_rho_vec.to(device=s_s.device, dtype=s_s.dtype).unsqueeze(0)
                    denom = s_s + rho_row * z_s
                else:
                    denom = s_s
                sigma = (z_s / denom).unsqueeze(1)
                rhs_in = ((z_s * (c_s + s_s) - rc_s) / denom).unsqueeze(-1)
                cx_t = cx_s.transpose(-1, -2)
                cu_t = cu_s.transpose(-1, -2)
                q_eff = (q_s + unwrap(bk.bmm(wrap(cx_t * sigma), wrap(cx_s)))).reshape(
                    batch, horizon, nx0, nx0
                )
                r_eff = (r_s + unwrap(bk.bmm(wrap(cu_t * sigma), wrap(cu_s)))).reshape(
                    batch, horizon, nu0, nu0
                )
                m_eff = (m_s + unwrap(bk.bmm(wrap(cx_t * sigma), wrap(cu_s)))).reshape(
                    batch, horizon, nx0, nu0
                )
                qv_eff = (rx_s + unwrap(bk.bmm(wrap(cx_t), wrap(rhs_in))).squeeze(-1)).reshape(
                    batch, horizon, nx0
                )
                rv_eff = (ru_s + unwrap(bk.bmm(wrap(cu_t), wrap(rhs_in))).squeeze(-1)).reshape(
                    batch, horizon, nu0
                )
                condensed_b: list[NodeBlock] = [
                    NodeBlock(
                        node_name=nodes[i].node_name,
                        x=nodes[i].x,
                        u=nodes[i].u,
                        s=nodes[i].s,
                        z=nodes[i].z,
                        Q=q_eff[:, i],
                        R=r_eff[:, i],
                        M=m_eff[:, i],
                        q=qv_eff[:, i],
                        r=rv_eff[:, i],
                        c_ineq=nodes[i].c_ineq,
                        C_x=nodes[i].C_x,
                        C_u=nodes[i].C_u,
                        cost=nodes[i].cost,
                        has_init_anchor=nodes[i].has_init_anchor,
                        r_init=nodes[i].r_init,
                        has_term_anchor=nodes[i].has_term_anchor,
                        r_term=nodes[i].r_term,
                    )
                    for i in range(horizon)
                ]
                # Terminal node (1 block)
                nt = nodes[horizon]
                qt_e, qvt_e = nt.Q, stat_list[horizon][0]
                if int(nt.s.shape[1]) > 0:
                    sig_t = (nt.z / nt.s).unsqueeze(1)
                    rh_t = ((nt.z * (nt.c_ineq + nt.s) - r_c_list[horizon]) / nt.s).unsqueeze(-1)
                    cxt_t = nt.C_x.transpose(-1, -2)
                    qt_e = qt_e + unwrap(bk.bmm(wrap(cxt_t * sig_t), wrap(nt.C_x)))
                    qvt_e = qvt_e + unwrap(bk.bmm(wrap(cxt_t), wrap(rh_t))).squeeze(-1)
                condensed_b.append(
                    NodeBlock(
                        node_name=nt.node_name,
                        x=nt.x,
                        u=nt.u,
                        s=nt.s,
                        z=nt.z,
                        Q=qt_e,
                        R=nt.R,
                        M=nt.M,
                        q=qvt_e,
                        r=stat_list[horizon][1],
                        c_ineq=nt.c_ineq,
                        C_x=nt.C_x,
                        C_u=nt.C_u,
                        cost=nt.cost,
                        has_init_anchor=nt.has_init_anchor,
                        r_init=nt.r_init,
                        has_term_anchor=nt.has_term_anchor,
                        r_term=nt.r_term,
                    )
                )
                return condensed_b
        condensed: list[NodeBlock] = []
        for node, (rx, ru), r_c in zip(nodes, stat_list, r_c_list, strict=True):
            Q_eff = node.Q
            R_eff = node.R
            M_eff = node.M
            q_eff = rx
            r_eff = ru
            if int(node.s.shape[1]) > 0:
                if self._has_socp():
                    cx_t = node.C_x.transpose(-1, -2)
                    cu_t = node.C_u.transpose(-1, -2)
                    if self._linear_stage_idx:
                        li = self._linear_stage_idx
                        s_l = node.s[:, li]
                        z_l = node.z[:, li]
                        c_l = node.c_ineq[:, li]
                        rc_l = r_c[:, li]
                        if self._row_rho_vec is not None and int(self._row_rho_vec.shape[0]) == int(
                            node.s.shape[1]
                        ):
                            rho_l = (
                                self._row_rho_vec[li]
                                .to(device=s_l.device, dtype=s_l.dtype)
                                .unsqueeze(0)
                            )
                            denom_l = s_l + rho_l * z_l
                        else:
                            denom_l = s_l
                        sig_l = z_l / denom_l
                        rhs_l = (z_l * (c_l + s_l) - rc_l) / denom_l
                        cxl = node.C_x[:, li, :]
                        cxlt = cxl.transpose(-1, -2)
                        Q_eff = Q_eff + unwrap(bk.bmm(wrap(cxlt * sig_l.unsqueeze(1)), wrap(cxl)))
                        q_eff = q_eff + unwrap(
                            bk.bmm(wrap(cxlt), wrap(rhs_l.unsqueeze(-1)))
                        ).squeeze(-1)
                        if R_eff is not None and r_eff is not None and M_eff is not None:
                            cul = node.C_u[:, li, :]
                            cult = cul.transpose(-1, -2)
                            R_eff = R_eff + unwrap(
                                bk.bmm(wrap(cult * sig_l.unsqueeze(1)), wrap(cul))
                            )
                            M_eff = M_eff + unwrap(
                                bk.bmm(wrap(cxlt * sig_l.unsqueeze(1)), wrap(cul))
                            )
                            r_eff = r_eff + unwrap(
                                bk.bmm(wrap(cult), wrap(rhs_l.unsqueeze(-1)))
                            ).squeeze(-1)
                    while len(self._socp_cache) <= len(condensed):
                        self._socp_cache.append({})
                    stage_cache = self._socp_cache[len(condensed)]
                    for sl, socp_h in self._socp_slices:
                        rho_c = (
                            float(self._row_rho_vec[sl.start].item())
                            if self._row_rho_vec is not None
                            else 0.0
                        )
                        dq_m, dr_m, dm_m, dq_v, dr_v, w_m, wi_m, hi_m, rnt_v, lam_v = (
                            socp_h.condense_cone_block(
                                node.s[:, sl],
                                node.z[:, sl],
                                node.c_ineq[:, sl],
                                node.C_x[:, sl, :],
                                node.C_u[:, sl, :] if R_eff is not None else None,
                                r_c[:, sl],
                                rho_reg=rho_c if rho_c > 1e-10 else 0.0,
                            )
                        )
                        Q_eff = Q_eff + dq_m
                        q_eff = q_eff + dq_v
                        if R_eff is not None and r_eff is not None and M_eff is not None:
                            R_eff = R_eff + dr_m
                            M_eff = M_eff + dm_m
                            r_eff = r_eff + dr_v
                        stage_cache[sl] = (w_m, wi_m, hi_m, rnt_v, lam_v)
                else:
                    if self._row_rho_vec is not None and int(self._row_rho_vec.shape[0]) == int(
                        node.s.shape[1]
                    ):
                        rho_row = self._row_rho_vec.to(
                            device=node.s.device, dtype=node.s.dtype
                        ).unsqueeze(0)
                        denom = node.s + rho_row * node.z
                    else:
                        denom = node.s
                    sigma = node.z / denom
                    r_p = node.c_ineq + node.s
                    rhs_in = (node.z * r_p - r_c) / denom
                    cx_t = node.C_x.transpose(-1, -2)
                    cu_t = node.C_u.transpose(-1, -2)
                    Q_eff = Q_eff + unwrap(bk.bmm(wrap(cx_t * sigma.unsqueeze(1)), wrap(node.C_x)))
                    q_eff = q_eff + unwrap(bk.bmm(wrap(cx_t), wrap(rhs_in.unsqueeze(-1)))).squeeze(
                        -1
                    )
                    if R_eff is not None and r_eff is not None and M_eff is not None:
                        R_eff = R_eff + unwrap(
                            bk.bmm(wrap(cu_t * sigma.unsqueeze(1)), wrap(node.C_u))
                        )
                        M_eff = M_eff + unwrap(
                            bk.bmm(wrap(cx_t * sigma.unsqueeze(1)), wrap(node.C_u))
                        )
                        r_eff = r_eff + unwrap(
                            bk.bmm(wrap(cu_t), wrap(rhs_in.unsqueeze(-1)))
                        ).squeeze(-1)
            condensed.append(
                NodeBlock(
                    node_name=node.node_name,
                    x=node.x,
                    u=node.u,
                    s=node.s,
                    z=node.z,
                    Q=Q_eff,
                    R=R_eff,
                    M=M_eff,
                    q=q_eff,
                    r=r_eff,
                    c_ineq=node.c_ineq,
                    C_x=node.C_x,
                    C_u=node.C_u,
                    cost=node.cost,
                    has_init_anchor=node.has_init_anchor,
                    r_init=node.r_init,
                    has_term_anchor=node.has_term_anchor,
                    r_term=node.r_term,
                )
            )
        return condensed

    def _recover_ineq_steps(
        self,
        nodes: list[NodeBlock],
        node_steps: list[tuple[Any, Any]],
        r_c_list: list[Any],
    ) -> tuple[list[Any], list[Any]]:
        """Recover ``(ds_i, dz_i)`` locally (batched ``(B*T)`` when homogeneous)."""
        bk = self._backend
        unwrap = _BackendOps.unwrap
        wrap: Any = type(self._y_f32)
        horizon = len(nodes) - 1
        if horizon > 0 and not self._has_socp():
            nx0 = int(nodes[0].x.shape[1])
            nc0 = int(nodes[0].s.shape[1])
            nu0 = int(node_steps[0][1].shape[1]) if node_steps[0][1] is not None else 0
            homog = (
                nc0 > 0
                and nu0 > 0
                and all(
                    node_steps[i][1] is not None
                    and int(n.s.shape[1]) == nc0
                    and int(n.x.shape[1]) == nx0
                    and int(node_steps[i][1].shape[1]) == nu0
                    for i, n in enumerate(nodes[:horizon])
                )
            )
            if homog:
                batch = int(nodes[0].x.shape[0])
                bt = batch * horizon
                s_s = unwrap(
                    bk.cat(tuple(wrap(n.s.unsqueeze(1)) for n in nodes[:horizon]), dim=1)
                ).reshape(bt, nc0)
                z_s = unwrap(
                    bk.cat(tuple(wrap(n.z.unsqueeze(1)) for n in nodes[:horizon]), dim=1)
                ).reshape(bt, nc0)
                c_s = unwrap(
                    bk.cat(tuple(wrap(n.c_ineq.unsqueeze(1)) for n in nodes[:horizon]), dim=1)
                ).reshape(bt, nc0)
                rc_s = unwrap(
                    bk.cat(tuple(wrap(r_c_list[i].unsqueeze(1)) for i in range(horizon)), dim=1)
                ).reshape(bt, nc0)
                cx_s = unwrap(
                    bk.cat(tuple(wrap(n.C_x.unsqueeze(1)) for n in nodes[:horizon]), dim=1)
                ).reshape(bt, nc0, nx0)
                cu_s = unwrap(
                    bk.cat(tuple(wrap(n.C_u.unsqueeze(1)) for n in nodes[:horizon]), dim=1)
                ).reshape(bt, nc0, nu0)
                dx_s = unwrap(
                    bk.cat(
                        tuple(wrap(node_steps[i][0].unsqueeze(1)) for i in range(horizon)), dim=1
                    )
                ).reshape(bt, nx0, 1)
                du_s = unwrap(
                    bk.cat(
                        tuple(wrap(node_steps[i][1].unsqueeze(1)) for i in range(horizon)), dim=1
                    )
                ).reshape(bt, nu0, 1)
                cdy = unwrap(bk.bmm(wrap(cx_s), wrap(dx_s))).squeeze(-1) + unwrap(
                    bk.bmm(wrap(cu_s), wrap(du_s))
                ).squeeze(-1)
                ds_all = (-(c_s + s_s) - cdy).reshape(batch, horizon, nc0)
                dz_all = ((-rc_s - z_s * ds_all.reshape(bt, nc0)) / s_s).reshape(
                    batch, horizon, nc0
                )
                ds_out = [ds_all[:, i] for i in range(horizon)]
                dz_out = [dz_all[:, i] for i in range(horizon)]
                nt = nodes[horizon]
                if int(nt.s.shape[1]) > 0:
                    cdy_t = unwrap(
                        bk.bmm(wrap(nt.C_x), wrap(node_steps[horizon][0].unsqueeze(-1)))
                    ).squeeze(-1)
                    ds_t = -(nt.c_ineq + nt.s) - cdy_t
                    dz_t = (-r_c_list[horizon] - nt.z * ds_t) / nt.s
                    ds_out.append(ds_t)
                    dz_out.append(dz_t)
                return ds_out, dz_out
        ds_list: list[Any] = []
        dz_list: list[Any] = []
        for idx_n, (node, (dx, du), r_c) in enumerate(
            zip(nodes, node_steps, r_c_list, strict=True)
        ):
            if int(node.s.shape[1]) == 0:
                continue
            if self._has_socp():
                ds_i = node.s.new_zeros(node.s.shape)
                dz_i = node.z.new_zeros(node.z.shape)
                if self._linear_stage_idx:
                    li = self._linear_stage_idx
                    r_p_l = node.c_ineq[:, li] + node.s[:, li]
                    cdy_l = unwrap(
                        bk.bmm(wrap(node.C_x[:, li, :]), wrap(dx.unsqueeze(-1)))
                    ).squeeze(-1)
                    if du is not None:
                        cdy_l = cdy_l + unwrap(
                            bk.bmm(wrap(node.C_u[:, li, :]), wrap(du.unsqueeze(-1)))
                        ).squeeze(-1)
                    ds_l = -r_p_l - cdy_l
                    dz_l = (-r_c[:, li] - node.z[:, li] * ds_l) / node.s[:, li]
                    ds_i[:, li] = ds_l
                    dz_i[:, li] = dz_l
                stage_cache = self._socp_cache[idx_n]
                for sl, socp_h in self._socp_slices:
                    w_m, wi_m, hi_m, rnt_v, _ = stage_cache[sl]
                    ds_c, dz_c = socp_h.recover_cone_block(
                        node.c_ineq[:, sl],
                        node.s[:, sl],
                        node.C_x[:, sl, :],
                        node.C_u[:, sl, :] if du is not None else None,
                        dx,
                        du,
                        w_m,
                        wi_m,
                        hi_m,
                        rnt_v,
                    )
                    ds_i[:, sl] = ds_c
                    dz_i[:, sl] = dz_c
                ds_list.append(ds_i)
                dz_list.append(dz_i)
            else:
                r_p = node.c_ineq + node.s
                cdy = unwrap(bk.bmm(wrap(node.C_x), wrap(dx.unsqueeze(-1)))).squeeze(-1)
                if du is not None:
                    cdy = cdy + unwrap(bk.bmm(wrap(node.C_u), wrap(du.unsqueeze(-1)))).squeeze(-1)
                ds_i = -r_p - cdy
                dz_i = (-r_c - node.z * ds_i) / node.s
                ds_list.append(ds_i)
                dz_list.append(dz_i)
        return ds_list, dz_list

    def _pack_step(
        self,
        nodes: list[NodeBlock],
        node_steps: list[tuple[Any, Any]],
        edge_dlams: list[Any],
        dlam_init: Any,
        dlam_term: Any,
        ds_list: list[Any],
        dz_list: list[Any],
        s_flat: Any,
        z_flat: Any,
    ) -> LqocStep:
        wrap: Any = type(self._y_f32)
        unwrap = _BackendOps.unwrap
        b = self._batch_size
        dy = s_flat.new_zeros((b, self._ny))
        dlam = s_flat.new_zeros((b, self._ne))
        ds = unwrap(self._backend.cat(tuple(wrap(t) for t in ds_list), dim=-1))
        dz = unwrap(self._backend.cat(tuple(wrap(t) for t in dz_list), dim=-1))

        d_dir = s_flat.new_zeros((b,))
        for idx, layout in enumerate(self._node_layouts):
            dx_i, du_i = node_steps[idx]
            node = nodes[idx]
            dy[:, layout.state_slice] = dx_i
            dy[:, layout.input_slice] = du_i
            d_dir = d_dir + (node.q * dx_i).sum(dim=1) + (node.r * du_i).sum(dim=1)
            dlam[:, layout.eq_slice] = edge_dlams[idx]
            if idx in self._init_anchors and dlam_init is not None:
                dlam[:, self._init_anchors[idx]] = dlam_init
            if idx in self._term_anchors and dlam_term is not None:
                dlam[:, self._term_anchors[idx]] = dlam_term
        dx_term, _ = node_steps[-1]
        dy[:, self._x_term_slice] = dx_term
        d_dir = d_dir + (nodes[-1].q * dx_term).sum(dim=1)

        ap, ad = self._combined_step_sizes(s_flat, z_flat, ds, dz)
        if not self._has_socp():
            s_pred = (s_flat + ap.unsqueeze(-1) * ds).clamp_min(1e-12)
            z_pred = (z_flat + ad.unsqueeze(-1) * dz).clamp_min(1e-12)
            d_dir_out = float(d_dir.mean().item())
        else:
            # Clarabel/ECOS/CVXOPT combined symmetric-cone step size preserves NT symmetry
            a_comb = ap.minimum(ad)
            ap = a_comb
            ad = a_comb
            s_pred = s_flat + a_comb.unsqueeze(-1) * ds
            z_pred = z_flat + a_comb.unsqueeze(-1) * dz
            ni_st = self._ni // max(1, self._horizon)
            mu_v = self._mu_f64.unwrap().view(b, 1, 1)
            sv = s_flat.view(b, self._horizon, ni_st)
            dsv = ds.view(b, self._horizon, ni_st)
            d_bar = s_flat.new_zeros((b,))
            if self._linear_stage_idx and self._horizon > 0:
                spv = s_pred.view(b, self._horizon, ni_st)
                zpv = z_pred.view(b, self._horizon, ni_st)
                spv[:, :, self._linear_stage_idx] = spv[:, :, self._linear_stage_idx].clamp_min(
                    1e-12
                )
                zpv[:, :, self._linear_stage_idx] = zpv[:, :, self._linear_stage_idx].clamp_min(
                    1e-12
                )
                li = self._linear_stage_idx
                d_bar = d_bar - (mu_v * (dsv[:, :, li] / sv[:, :, li].clamp_min(1e-12))).sum(
                    dim=(1, 2)
                )
            for sl, _ in self._socp_slices:
                sc = sv[:, :, sl]
                dsc = dsv[:, :, sl]
                det_s = SocpConeHandling.lorentz_det(sc).clamp_min(1e-24)
                grad_det_dot = sc[:, :, 0] * dsc[:, :, 0] - (sc[:, :, 1:] * dsc[:, :, 1:]).sum(
                    dim=-1
                )
                d_bar = d_bar - (mu_v.squeeze(-1) * (grad_det_dot / det_s)).sum(dim=1)
            d_dir_out = float((a_comb * (d_dir + d_bar)).mean().item())
        comp_gap = (s_pred * z_pred).sum(dim=1) / self._barrier_degree_total()
        return LqocStep(
            dy=wrap(dy),
            dlam=wrap(dlam),
            ds=wrap(ds),
            dz=wrap(dz),
            alpha_p_max=wrap(ap),
            alpha_d_max=wrap(ad),
            comp_gap=wrap(comp_gap),
            directional_deriv=d_dir_out,
        )

    def _combined_step_sizes(self, s_flat: Any, z_flat: Any, ds: Any, dz: Any) -> tuple[Any, Any]:
        if not self._has_socp():
            return self._ftb.step_sizes(s_flat, z_flat, ds, dz)
        b_sz = self._batch_size
        ni_st = self._ni // max(1, self._horizon)
        sv = s_flat.view(b_sz, self._horizon, ni_st)
        zv = z_flat.view(b_sz, self._horizon, ni_st)
        dsv = ds.view(b_sz, self._horizon, ni_st)
        dzv = dz.view(b_sz, self._horizon, ni_st)
        ap = s_flat.new_ones((b_sz,))
        ad = z_flat.new_ones((b_sz,))
        if self._linear_stage_idx:
            li = self._linear_stage_idx
            ap_l, ad_l = self._ftb.step_sizes(
                sv[:, :, li].reshape(b_sz, -1),
                zv[:, :, li].reshape(b_sz, -1),
                dsv[:, :, li].reshape(b_sz, -1),
                dzv[:, :, li].reshape(b_sz, -1),
            )
            ap = ap.minimum(ap_l)
            ad = ad.minimum(ad_l)
        for sl, socp_h in self._socp_slices:
            for t_idx in range(self._horizon):
                ap_c, ad_c = socp_h.cone_step_sizes(
                    sv[:, t_idx, sl],
                    zv[:, t_idx, sl],
                    dsv[:, t_idx, sl],
                    dzv[:, t_idx, sl],
                    tau=self._ftb.tau,
                )
                ap = ap.minimum(ap_c)
                ad = ad.minimum(ad_c)
        return ap, ad

    def _barrier_degree_total(self) -> float:
        if not self._has_socp():
            return float(self._ni)
        deg_stage = len(self._linear_stage_idx) + sum(h.num_cones for _, h in self._socp_slices)
        return float(max(1, self._horizon * deg_stage))

    def _build_node_rc(
        self,
        nodes: list[NodeBlock],
        mu: Any,
        *,
        affine: bool = False,
        ds_aff_l: list[Any] | None = None,
        dz_aff_l: list[Any] | None = None,
        mu_corr: Any = None,
    ) -> list[Any]:
        """Build per-node complementarity RHS supporting mixed linear + SOCP Lorentz cones."""
        rc_out: list[Any] = []
        for idx_n, n in enumerate(nodes):
            ni_n = int(n.s.shape[1])
            if ni_n == 0:
                rc_out.append(n.s * n.z)
                continue
            if not self._has_socp():
                if affine:
                    rc_out.append(n.s * n.z)
                elif ds_aff_l is not None and dz_aff_l is not None and mu_corr is not None:
                    rc_meh = n.s * n.z + ds_aff_l[idx_n] * dz_aff_l[idx_n] - mu_corr.unsqueeze(-1)
                    if (
                        self._row_mehrotra_mask is not None
                        and int(self._row_mehrotra_mask.shape[0]) == ni_n
                    ):
                        m_row = self._row_mehrotra_mask.to(device=n.s.device).unsqueeze(0)
                        rc_out.append(rc_meh.where(m_row, n.s * n.z - mu.unsqueeze(-1)))
                    else:
                        rc_out.append(rc_meh)
                else:
                    rc_out.append(n.s * n.z - mu.unsqueeze(-1))
                continue
            rc_n = n.s.new_zeros(n.s.shape)
            if self._linear_stage_idx:
                li = self._linear_stage_idx
                if affine:
                    rc_n[:, li] = n.s[:, li] * n.z[:, li]
                elif ds_aff_l is not None and dz_aff_l is not None and mu_corr is not None:
                    rc_meh_l = (
                        n.s[:, li] * n.z[:, li]
                        + ds_aff_l[idx_n][:, li] * dz_aff_l[idx_n][:, li]
                        - mu_corr.unsqueeze(-1)
                    )
                    if (
                        self._row_mehrotra_mask is not None
                        and int(self._row_mehrotra_mask.shape[0]) == ni_n
                    ):
                        m_l = self._row_mehrotra_mask[li].to(device=n.s.device).unsqueeze(0)
                        rc_n[:, li] = rc_meh_l.where(
                            m_l, n.s[:, li] * n.z[:, li] - mu.unsqueeze(-1)
                        )
                    else:
                        rc_n[:, li] = rc_meh_l
                else:
                    rc_n[:, li] = n.s[:, li] * n.z[:, li] - mu.unsqueeze(-1)
            for sl, socp_h in self._socp_slices:
                w_m, wi_m, _, lam_nt = (
                    socp_h.nt_scaling(n.s[:, sl], n.z[:, sl])
                    if (affine or ds_aff_l is None)
                    else (
                        self._socp_cache[idx_n][sl][0],
                        self._socp_cache[idx_n][sl][1],
                        self._socp_cache[idx_n][sl][2],
                        self._socp_cache[idx_n][sl][4],
                    )
                )
                if affine:
                    rc_n[:, sl] = socp_h.cone_affine_rhs(lam_nt)
                elif ds_aff_l is not None and dz_aff_l is not None and mu_corr is not None:
                    rc_n[:, sl] = socp_h.cone_mehrotra_rhs(
                        lam_nt,
                        w_m,
                        wi_m,
                        ds_aff_l[idx_n][:, sl],
                        dz_aff_l[idx_n][:, sl],
                        mu_corr,
                    )
                else:
                    rc_n[:, sl] = socp_h.cone_barrier_rhs(lam_nt, mu)
            rc_out.append(rc_n)
        return rc_out

    def _compute_barrier_kkt_err(
        self,
        nodes: list[NodeBlock],
        edges: list[EdgeBlock],
        stat_list: list[tuple[Any, Any]],
        mu: Any,
    ) -> Any:
        """Compute per-batch barrier KKT error ``E_mu`` on GPU without host syncs."""
        err = mu.new_zeros((self._batch_size,))
        for n, (gx, gu) in zip(nodes, stat_list, strict=True):
            err = err.maximum(gx.abs().amax(dim=1))
            if gu is not None:
                err = err.maximum(gu.abs().amax(dim=1))
            if n.r_init is not None:
                err = err.maximum(n.r_init.abs().amax(dim=1))
            if n.r_term is not None:
                err = err.maximum(n.r_term.abs().amax(dim=1))
            if int(n.c_ineq.shape[1]) > 0:
                ineq_res = (n.c_ineq + n.s).abs().amax(dim=1)
                compl_res = (n.s * n.z - mu.unsqueeze(-1)).abs().amax(dim=1)
                err = err.maximum(ineq_res).maximum(compl_res)
        for e in edges:
            if int(e.res.shape[1]) > 0:
                err = err.maximum(e.res.abs().amax(dim=1))
        return err

    def _mcc_steps(self) -> int:
        return int(self._barrier.mcc_steps())

    def _run_gondzio_mcc(
        self,
        nodes: list[NodeBlock],
        edges: list[EdgeBlock],
        stat_list: list[tuple[Any, Any]],
        s: Any,
        z: Any,
        mu_corr: Any,
        r_c_list: list[Any],
        step_tuple: tuple[list[tuple[Any, Any]], list[Any], Any, Any],
        saved_factors: Any,
        eq_handler: Any,
        cu_stream: CuteStreamLike,
    ) -> tuple[tuple[list[tuple[Any, Any]], list[Any], Any, Any], list[Any]]:
        """Run up to ``mcc_steps()`` branchless, zero-sync Gondzio MCC corrections.

        100% ``SYNCS=0`` / CUDA-Graph capture safe: zero ``.item()``, zero early ``break``,
        independent per-batch acceptance via ``Tensor.where``.
        """
        max_corr = self._mcc_steps()
        if max_corr <= 0:
            return step_tuple, r_c_list
        wrap: Any = type(self._y_f32)
        unwrap = _BackendOps.unwrap
        beta_min = float(getattr(self._barrier, "beta_min", 0.1))
        beta_max = float(getattr(self._barrier, "beta_max", 10.0))
        gamma_mcc = float(getattr(self._barrier, "gamma_mcc", 0.1))
        lo = (beta_min * mu_corr).unsqueeze(-1)
        hi = (beta_max * mu_corr).unsqueeze(-1)

        cur_step = step_tuple
        cur_rc = r_c_list
        ds_l, dz_l = self._recover_ineq_steps(nodes, cur_step[0], cur_rc)
        ds = unwrap(self._backend.cat(tuple(wrap(t) for t in ds_l), dim=-1))
        dz = unwrap(self._backend.cat(tuple(wrap(t) for t in dz_l), dim=-1))
        ap, ad = self._ftb.step_sizes(s, z, ds, dz)
        alpha_cur = ap.minimum(ad)  # (B,) GPU tensor

        for _ in range(max_corr):
            a_trial = (alpha_cur + 0.2).clamp_max(1.0).unsqueeze(-1)
            s_t = (s + a_trial * ds).clamp_min(1e-12)
            z_t = (z + a_trial * dz).clamp_min(1e-12)
            prod_t = s_t * z_t
            v_mcc = prod_t.clamp(lo, hi) - prod_t
            offset = 0
            cand_rc: list[Any] = []
            for n, rc_i in zip(nodes, cur_rc, strict=True):
                ni_n = int(n.s.shape[1])
                if ni_n > 0:
                    v_slice = v_mcc[:, offset : offset + ni_n]
                    if self._row_mcc_mask is not None and int(self._row_mcc_mask.shape[0]) == ni_n:
                        m_row = self._row_mcc_mask.to(device=v_slice.device).unsqueeze(0)
                        v_slice = v_slice.where(m_row, v_slice.new_zeros(v_slice.shape))
                    cand_rc.append(rc_i - v_slice)
                    offset += ni_n
                else:
                    cand_rc.append(rc_i)
            cand_cond = self._condense_nodes(nodes, stat_list, cand_rc)
            if eq_handler is not None:
                cand_step = eq_handler.solve_step_with_factors(saved_factors, cand_cond, edges)
            else:
                cand_step = self._backward_pass.solve_blocks_with_factors(
                    saved_factors, cand_cond, edges, stream=cu_stream
                )
            cds_l, cdz_l = self._recover_ineq_steps(nodes, cand_step[0], cand_rc)
            cds = unwrap(self._backend.cat(tuple(wrap(t) for t in cds_l), dim=-1))
            cdz = unwrap(self._backend.cat(tuple(wrap(t) for t in cdz_l), dim=-1))
            cap, cad = self._ftb.step_sizes(s, z, cds, cdz)
            alpha_cand = cap.minimum(cad)  # (B,) GPU tensor
            accept = alpha_cand >= (alpha_cur + gamma_mcc * (1.0 - alpha_cur).clamp_min(1e-6))
            acc_2d = accept.unsqueeze(-1)

            cur_rc = [
                c_i.where(acc_2d, o_i) if int(n.s.shape[1]) > 0 else o_i
                for n, c_i, o_i in zip(nodes, cand_rc, cur_rc, strict=True)
            ]
            new_ns = [
                (
                    cdx.where(acc_2d, odx),
                    cdu.where(acc_2d, odu) if (cdu is not None and odu is not None) else odu,
                )
                for (cdx, cdu), (odx, odu) in zip(cand_step[0], cur_step[0], strict=True)
            ]
            new_ed = [
                ce.where(acc_2d, oe) for ce, oe in zip(cand_step[1], cur_step[1], strict=True)
            ]
            new_li = (
                cand_step[2].where(acc_2d, cur_step[2])
                if (cand_step[2] is not None and cur_step[2] is not None)
                else cur_step[2]
            )
            new_lt = (
                cand_step[3].where(acc_2d, cur_step[3])
                if (cand_step[3] is not None and cur_step[3] is not None)
                else cur_step[3]
            )
            cur_step = (new_ns, new_ed, new_li, new_lt)
            ds = cds.where(acc_2d, ds)
            dz = cdz.where(acc_2d, dz)
            alpha_cur = alpha_cand.where(accept, alpha_cur)
        return cur_step, cur_rc

    @staticmethod
    def _wrap_condensed_from_fused(
        nodes: list[NodeBlock],
        q_eff_mat: Any,
        r_eff_mat: Any,
        m_eff_mat: Any,
        q_eff: Any,
        r_eff: Any,
        rx_term: Any,
    ) -> list[NodeBlock]:
        horizon = len(nodes) - 1
        dt = nodes[0].Q.dtype
        qm = q_eff_mat.to(dt)
        rm = r_eff_mat.to(dt)
        mm = m_eff_mat.to(dt)
        qv = q_eff.to(dt)
        rv = r_eff.to(dt)
        out: list[NodeBlock] = [
            NodeBlock(
                node_name=nodes[i].node_name,
                x=nodes[i].x,
                u=nodes[i].u,
                s=nodes[i].s,
                z=nodes[i].z,
                Q=qm[:, i],
                R=rm[:, i],
                M=mm[:, i],
                q=qv[:, i],
                r=rv[:, i],
                c_ineq=nodes[i].c_ineq,
                C_x=nodes[i].C_x,
                C_u=nodes[i].C_u,
                cost=nodes[i].cost,
                has_init_anchor=nodes[i].has_init_anchor,
                r_init=nodes[i].r_init,
                has_term_anchor=nodes[i].has_term_anchor,
                r_term=nodes[i].r_term,
            )
            for i in range(horizon)
        ]
        nt = nodes[horizon]
        out.append(
            NodeBlock(
                node_name=nt.node_name,
                x=nt.x,
                u=nt.u,
                s=nt.s,
                z=nt.z,
                Q=nt.Q,
                R=nt.R,
                M=nt.M,
                q=rx_term.to(dt),
                r=None,
                c_ineq=nt.c_ineq,
                C_x=nt.C_x,
                C_u=nt.C_u,
                cost=nt.cost,
                has_init_anchor=nt.has_init_anchor,
                r_init=nt.r_init,
                has_term_anchor=nt.has_term_anchor,
                r_term=nt.r_term,
            )
        )
        return out

    def _run_fused_gondzio_mcc(
        self,
        nodes: list[NodeBlock],
        edges: list[EdgeBlock],
        lam_init: Any,
        lam_term: Any,
        cx_f: Any,
        cu_f: Any,
        s_f: Any,
        z_f: Any,
        c_f: Any,
        mu_corr: Any,
        rc_f: Any,
        step_tuple: tuple[list[tuple[Any, Any]], list[Any], Any, Any],
        ds_f: Any,
        dz_f: Any,
        ap_f: Any,
        ad_f: Any,
        saved_factors: Any,
        eq_handler: Any,
        cu_stream: CuteStreamLike,
    ) -> tuple[tuple[list[tuple[Any, Any]], list[Any], Any, Any], Any, Any, Any, Any]:
        """Branchless ``SYNCS=0`` Gondzio MCC using fused RHS-only + recover+FTB kernels."""
        max_corr = self._mcc_steps()
        if max_corr <= 0:
            return step_tuple, ds_f, dz_f, ap_f, ad_f
        bk = self._backend
        unwrap = _BackendOps.unwrap
        wrap: Any = type(self._y_f32)
        horizon = len(edges)
        beta_min = float(getattr(self._barrier, "beta_min", 0.1))
        beta_max = float(getattr(self._barrier, "beta_max", 10.0))
        gamma_mcc = float(getattr(self._barrier, "gamma_mcc", 0.1))
        mu_f = mu_corr.double().view(self._batch_size, 1, 1)
        lo = beta_min * mu_f
        hi = beta_max * mu_f
        ni = int(s_f.shape[2])

        cur_step = step_tuple
        cur_rc = rc_f.clone()
        cur_ds = ds_f.clone()
        cur_dz = dz_f.clone()
        cur_ap = ap_f.clone()
        cur_ad = ad_f.clone()
        alpha_cur = cur_ap.minimum(cur_ad)

        for _ in range(max_corr):
            a_trial = (alpha_cur + 0.2).clamp_max(1.0).view(self._batch_size, 1, 1)
            s_t = (s_f + a_trial * cur_ds).clamp_min(1e-12)
            z_t = (z_f + a_trial * cur_dz).clamp_min(1e-12)
            prod_t = s_t * z_t
            v_mcc = prod_t.clamp(lo, hi) - prod_t
            if self._row_mcc_mask is not None and int(self._row_mcc_mask.shape[0]) == ni:
                m_row = self._row_mcc_mask.to(device=v_mcc.device).view(1, 1, ni)
                v_mcc = v_mcc.where(m_row, v_mcc.new_zeros(v_mcc.shape))
            cand_rc = cur_rc - v_mcc
            qm, rm, mm, qv, rv, rxt, _, _ = self.run_fused_ipm_step(
                nodes, edges, lam_init, lam_term, cand_rc, rhs_only=True, stream=cu_stream
            )
            cand_cond = self._wrap_condensed_from_fused(nodes, qm, rm, mm, qv, rv, rxt)
            if eq_handler is not None:
                cand_step = eq_handler.solve_step_with_factors(saved_factors, cand_cond, edges)
            else:
                cand_step = self._backward_pass.solve_blocks_with_factors(
                    saved_factors, cand_cond, edges, stream=cu_stream
                )
            dx_c = self._stack_f32(bk, wrap, unwrap, [x for x, _ in cand_step[0][:horizon]])
            du_c = self._stack_f32(bk, wrap, unwrap, [u for _, u in cand_step[0][:horizon]])
            cds, cdz, cap, cad = self.run_fused_recover_ftb(
                dx_c, du_c, cx_f, cu_f, s_f, z_f, c_f, cand_rc, stream=cu_stream
            )
            alpha_cand = cap.minimum(cad)
            accept = alpha_cand >= (alpha_cur + gamma_mcc * (1.0 - alpha_cur).clamp_min(1e-6))
            acc_2d = accept.unsqueeze(-1)
            acc_3d = accept.view(self._batch_size, 1, 1)

            cur_rc = cand_rc.where(acc_3d, cur_rc)
            cur_ds = cds.where(acc_3d, cur_ds)
            cur_dz = cdz.where(acc_3d, cur_dz)
            cur_ap = cap.where(accept, cur_ap)
            cur_ad = cad.where(accept, cur_ad)
            alpha_cur = alpha_cand.where(accept, alpha_cur)
            new_ns = [
                (
                    cdx.where(acc_2d, odx),
                    cdu.where(acc_2d, odu) if (cdu is not None and odu is not None) else odu,
                )
                for (cdx, cdu), (odx, odu) in zip(cand_step[0], cur_step[0], strict=True)
            ]
            new_ed = [
                ce.where(acc_2d, oe) for ce, oe in zip(cand_step[1], cur_step[1], strict=True)
            ]
            new_li = (
                cand_step[2].where(acc_2d, cur_step[2])
                if (cand_step[2] is not None and cur_step[2] is not None)
                else cur_step[2]
            )
            new_lt = (
                cand_step[3].where(acc_2d, cur_step[3])
                if (cand_step[3] is not None and cur_step[3] is not None)
                else cur_step[3]
            )
            cur_step = (new_ns, new_ed, new_li, new_lt)
        return cur_step, cur_ds, cur_dz, cur_ap, cur_ad

    def make_aot_bce_runners(self, stream_box: dict[str, Any]) -> tuple[Any, Any]:
        """Build zero-alloc AOT ``SmemLdltF64`` + ``TwistedBt`` runners bound to ``stream_box``."""
        art_ldlt = self._get_ipm_aot("sym_ldlt_f64", AotSymmetricLdltF64Kernel)
        art_tbt = self._get_ipm_aot("twisted_bt_f32", AotTwistedBtKernel)
        runners = _AotBceRunners(art_ldlt, art_tbt, stream_box, compile_fn=self._get_ipm_aot)
        return runners.ldlt_f64, runners.tbt_f32

    def make_aot_hardware_runners(self, stream_box: dict[str, Any]) -> dict[str, Any]:
        """Build ALL zero-alloc AOT hardware-dispatch + unified factor-reuse runners."""
        art_ldlt = self._get_ipm_aot("sym_ldlt_f64", AotSymmetricLdltF64Kernel)
        art_tbt = self._get_ipm_aot("twisted_bt_f32", AotTwistedBtKernel)
        runners = _AotBceRunners(art_ldlt, art_tbt, stream_box, compile_fn=self._get_ipm_aot)
        return {
            "ldlt_f64": runners.ldlt_f64,
            "smem_ldlt_f32": runners.smem_ldlt_f32,
            "blocked_ldlt": runners.blocked_ldlt,
            "tbt_f32": runners.tbt_f32,
            "pbcr_f32": runners.pbcr_f32,
            "fss_f32": runners.fss_f32,
            "smem_bucket_factor": runners.smem_bucket_factor,
            "smem_ldlt_factor": runners.smem_ldlt_factor,
            "smem_ldlt_rhs_f32": runners.smem_ldlt_rhs_f32,
            "ldlt_factor_f64": runners.ldlt_factor_f64,
            "ldlt_rhs_f64": runners.ldlt_rhs_f64,
            "tbt_factor_f32": runners.tbt_factor_f32,
            "tbt_rhs_f32": runners.tbt_rhs_f32,
            "tbt_factor_f64": runners.tbt_factor_f64,
            "tbt_rhs_f64": runners.tbt_rhs_f64,
            "kkt_res_f64": runners.kkt_res_f64,
            "smem_bucket_factor_f64": runners.smem_bucket_factor_f64,
            "fss_f64": runners.fss_f64,
            "bce_assemble_rhs_f64": runners.bce_assemble_rhs_f64,
            "bce_recover_primal_f64": runners.bce_recover_primal_f64,
            "bce_assemble_rhs_f32": runners.bce_assemble_rhs_f32,
            "bce_recover_primal_f32": runners.bce_recover_primal_f32,
        }

    def _should_use_stacked_socp(self, nodes: list[NodeBlock]) -> bool:
        if not self._has_socp() or not self._can_use_stacked_bce():
            return False
        horizon = len(nodes) - 1
        if horizon <= 0 or int(nodes[-1].s.shape[1]) != 0:
            return False
        nx0 = int(nodes[0].Q.shape[1])
        nu0 = int(nodes[0].R.shape[1]) if nodes[0].R is not None else 0
        ni0 = int(nodes[0].s.shape[1])
        if nx0 <= 0 or nu0 <= 0 or ni0 <= 0 or nx0 > 128 or nu0 > 128 or ni0 > 256:
            return False
        return all(
            int(nd.Q.shape[1]) == nx0
            and nd.R is not None
            and int(nd.R.shape[1]) == nu0
            and int(nd.s.shape[1]) == ni0
            for nd in nodes[:horizon]
        )

    def _compute_stacked_barrier_kkt_err(
        self,
        stk: dict[str, Any],
        ws: dict[str, Any],
        s_3d: Any,
        z_3d: Any,
        mu: Any,
    ) -> Any:
        """Compute per-batch barrier KKT error ``E_mu`` on pre-stacked GPU tensors (zero sync)."""
        b = int(s_3d.shape[0])
        mu_3d = mu.double().view(b, 1, 1)
        err = mu.new_zeros((b,))
        err = err.maximum(ws["rx"].abs().amax(dim=(1, 2)))
        err = err.maximum(ws["ru"].abs().amax(dim=(1, 2)))
        err = err.maximum(ws["rx_term"].abs().amax(dim=1))
        if stk["r_init"] is not None:
            err = err.maximum(stk["r_init"].abs().amax(dim=1))
        if stk["r_term"] is not None:
            err = err.maximum(stk["r_term"].abs().amax(dim=1))
        err = err.maximum((stk["c_ineq"] + s_3d).abs().amax(dim=(1, 2)))
        err = err.maximum((s_3d * z_3d - mu_3d).abs().amax(dim=(1, 2)))
        return err.maximum(stk["res_e"].abs().amax(dim=(1, 2)))

    def _can_use_stacked_bce(self) -> bool:
        bp = self._backward_pass
        return (
            isinstance(bp, BlockCyclicElimination)
            and "factor_and_solve_blocks" not in vars(bp)
            and "solve_blocks_with_factors" not in vars(bp)
        )

    def pack_stacked_ipm_inputs(
        self,
        nodes: list[NodeBlock],
        edges: list[EdgeBlock],
        lam_init: Any,
        lam_term: Any,
    ) -> dict[str, Any]:
        """Pack stage/edge lists into contiguous ``(B, T, ...)`` FP64 buffers ONCE."""
        bk = self._backend
        unwrap = _BackendOps.unwrap
        wrap: Any = type(self._y_f32)
        t = len(edges)
        return {
            "q_mat": self._stack_f32(bk, wrap, unwrap, [n.Q for n in nodes[:t]]),
            "r_mat": self._stack_f32(bk, wrap, unwrap, [n.R for n in nodes[:t]]),
            "m_mat": self._stack_f32(bk, wrap, unwrap, [n.M for n in nodes[:t]]),
            "q_vec": self._stack_f32(bk, wrap, unwrap, [n.q for n in nodes[:t]]),
            "r_vec": self._stack_f32(bk, wrap, unwrap, [n.r for n in nodes[:t]]),
            "q_term_mat": nodes[t].Q.double().contiguous(),
            "q_term_vec": nodes[t].q.double().contiguous(),
            "jsrc": self._stack_f32(bk, wrap, unwrap, [e.J_src for e in edges]),
            "jdst": self._stack_f32(bk, wrap, unwrap, [e.J_dst for e in edges]),
            "ju": self._stack_f32(bk, wrap, unwrap, [e.J_u for e in edges]),
            "res_e": self._stack_f32(bk, wrap, unwrap, [e.res for e in edges]),
            "cx": self._stack_f32(bk, wrap, unwrap, [n.C_x for n in nodes[:t]]),
            "cu": self._stack_f32(bk, wrap, unwrap, [n.C_u for n in nodes[:t]]),
            "c_ineq": self._stack_f32(bk, wrap, unwrap, [n.c_ineq for n in nodes[:t]]),
            "lam": self._stack_f32(bk, wrap, unwrap, [e.lam for e in edges]),
            "lam_init": lam_init.double().contiguous() if lam_init is not None else None,
            "lam_term": lam_term.double().contiguous() if lam_term is not None else None,
            "r_init": nodes[0].r_init.double().contiguous() if nodes[0].has_init_anchor else None,
            "r_term": nodes[t].r_term.double().contiguous() if nodes[t].has_term_anchor else None,
        }

    def run_stacked_ipm_graph_step(
        self,
        stk: dict[str, Any],
        s_3d: Any,
        z_3d: Any,
        mu: Any,
        *,
        mehrotra: bool,
        primal_reg: float = 1e-10,
        dual_reg: float = 1e-10,
        stream: CuteStreamLike,
    ) -> tuple[Any, Any, Any, Any, Any, Any, Any, Any]:
        """Unified zero-``cat``, zero-``.item()``, ``SYNCS=0`` stacked AOT IPM step.

        Runs:
        1. ``AotFusedIpmStationarityF64Kernel`` (1 launch)
        2. ``AotFusedIpmCondenseF64Kernel`` (1 launch)
        3. ``BlockCyclicElimination.factor_and_solve_stacked`` (``AotSymmetricLdltF64Kernel`` +
           ``AotTwistedBtKernel`` + FP64 IR, zero ``bk.cat`` over ``T``)
        4. ``AotFusedIpmRecoverFtbF64Kernel`` (1 launch)
        5. (Mehrotra) ``AotFusedIpmCondenseRhsOnlyF64Kernel`` + ``solve_stacked_with_factors`` +
           ``AotFusedIpmRecoverFtbF64Kernel`` (0 Hessian work, 0 refactorizations!)
        6. (Gondzio MCC) branchless per-batch ``.where`` loop (0 extra factorizations!)

        Returns ``(dx_all, du_all, dx_term, lam_all, ds_all, dz_all, ap, ad)``.
        """
        bp = self._backward_pass
        assert isinstance(bp, BlockCyclicElimination)
        b = self._batch_size
        t = int(stk["q_mat"].shape[1])
        nx = int(stk["q_mat"].shape[2])
        nu = int(stk["r_mat"].shape[2])
        ni = int(s_3d.shape[2])
        ws = self._ensure_fused_ws(b, t, nx, nu, ni, s_3d)
        rho_f = (
            self._row_rho_vec.double().contiguous()
            if self._row_rho_vec is not None
            else ws["rho_zero"]
        )
        li_f = stk["lam_init"] if stk["lam_init"] is not None else ws["zero_init"]
        lt_f = stk["lam_term"] if stk["lam_term"] is not None else ws["zero_term"]

        stat_art = self._get_ipm_aot("ipm_stat_f64", AotFusedIpmStationarityF64Kernel)
        cond_art = self._get_ipm_aot("ipm_cond_f64", AotFusedIpmCondenseF64Kernel)
        rhs_art = self._get_ipm_aot("ipm_rhs_f64", AotFusedIpmCondenseRhsOnlyF64Kernel)
        rec_art = self._get_ipm_aot("ipm_rec_f64", AotFusedIpmRecoverFtbF64Kernel)

        stat_art(
            stk["q_vec"],
            stk["r_vec"],
            stk["q_term_vec"],
            stk["jsrc"],
            stk["jdst"],
            stk["ju"],
            stk["cx"],
            stk["cu"],
            stk["lam"],
            li_f,
            lt_f,
            z_3d,
            ws["rx"],
            ws["ru"],
            ws["rx_term"],
            stream=stream,
        )
        mu_3d = mu.double().view(b, 1, 1)
        if self._barrier.requires_barrier_kkt_err():
            self._last_barrier_kkt_err = self._compute_stacked_barrier_kkt_err(
                stk, ws, s_3d, z_3d, mu
            )
        rc_init = (s_3d * z_3d).contiguous() if mehrotra else (s_3d * z_3d - mu_3d).contiguous()
        cond_art(
            stk["q_mat"],
            stk["r_mat"],
            stk["m_mat"],
            ws["rx"],
            ws["ru"],
            stk["cx"],
            stk["cu"],
            s_3d,
            z_3d,
            stk["c_ineq"],
            rc_init,
            rho_f,
            ws["q_eff_mat"],
            ws["r_eff_mat"],
            ws["m_eff_mat"],
            ws["q_eff"],
            ws["r_eff"],
            stream=stream,
        )
        (dx_a, du_a, dxt_a, lam_a), saved = bp.factor_and_solve_stacked(
            ws["q_eff_mat"],
            ws["r_eff_mat"],
            ws["m_eff_mat"],
            ws["q_eff"],
            ws["r_eff"],
            stk["q_term_mat"],
            ws["rx_term"],
            stk["jsrc"],
            stk["ju"],
            stk["jdst"],
            stk["res_e"],
            r_init=stk["r_init"],
            r_term=stk["r_term"],
            primal_reg=primal_reg,
            dual_reg=dual_reg,
            stream=stream,
        )
        rec_art(
            dx_a.contiguous(),
            du_a.contiguous(),
            stk["cx"],
            stk["cu"],
            s_3d,
            z_3d,
            stk["c_ineq"],
            rc_init,
            rho_f,
            ws["tau_buf"],
            ws["ds"],
            ws["dz"],
            ws["alpha_p"],
            ws["alpha_d"],
            stream=stream,
        )
        if not mehrotra:
            return dx_a, du_a, dxt_a, lam_a, ws["ds"], ws["dz"], ws["alpha_p"], ws["alpha_d"]

        ds_a = ws["ds"].clone()
        dz_a = ws["dz"].clone()
        gap = (s_3d * z_3d).sum(dim=(1, 2)) / float(self._ni)
        s_aff = (s_3d + ws["alpha_p"].view(b, 1, 1) * ds_a).clamp_min(1e-12)
        z_aff = (z_3d + ws["alpha_d"].view(b, 1, 1) * dz_a).clamp_min(1e-12)
        gap_aff = (s_aff * z_aff).sum(dim=(1, 2)) / float(self._ni)
        self._last_sigma_t = ((gap_aff / gap.clamp_min(1e-12)) ** 3).clamp(0.0, 0.5).double()
        mu_corr = self._barrier.mehrotra_mu(gap.double(), gap_aff.double())
        rc_meh = s_3d * z_3d + ds_a * dz_a - mu_corr.double().view(b, 1, 1)
        if self._row_mehrotra_mask is not None and int(self._row_mehrotra_mask.shape[0]) == ni:
            m_row = self._row_mehrotra_mask.to(device=rc_meh.device).view(1, 1, ni)
            rc_f = rc_meh.where(m_row, s_3d * z_3d - mu_3d).contiguous()
        else:
            rc_f = rc_meh.contiguous()

        rhs_art(
            ws["rx"],
            ws["ru"],
            stk["cx"],
            stk["cu"],
            s_3d,
            z_3d,
            stk["c_ineq"],
            rc_f,
            rho_f,
            ws["q_eff"],
            ws["r_eff"],
            stream=stream,
        )
        dx_c, du_c, dxt_c, lam_c = bp.solve_stacked_with_factors(
            saved,
            ws["q_eff"],
            ws["r_eff"],
            ws["rx_term"],
            stk["res_e"],
            r_init=stk["r_init"],
            r_term=stk["r_term"],
            stream=stream,
        )
        rec_art(
            dx_c.contiguous(),
            du_c.contiguous(),
            stk["cx"],
            stk["cu"],
            s_3d,
            z_3d,
            stk["c_ineq"],
            rc_f,
            rho_f,
            ws["tau_buf"],
            ws["ds"],
            ws["dz"],
            ws["alpha_p"],
            ws["alpha_d"],
            stream=stream,
        )
        max_corr = self._mcc_steps()
        if max_corr <= 0:
            return dx_c, du_c, dxt_c, lam_c, ws["ds"], ws["dz"], ws["alpha_p"], ws["alpha_d"]

        beta_min = float(getattr(self._barrier, "beta_min", 0.1))
        beta_max = float(getattr(self._barrier, "beta_max", 10.0))
        gamma_mcc = float(getattr(self._barrier, "gamma_mcc", 0.1))
        mu_f = mu_corr.double().view(b, 1, 1)
        lo = beta_min * mu_f
        hi = beta_max * mu_f

        cur_dx, cur_du, cur_dxt, cur_lam = dx_c.clone(), du_c.clone(), dxt_c.clone(), lam_c.clone()
        cur_rc = rc_f.clone()
        cur_ds, cur_dz = ws["ds"].clone(), ws["dz"].clone()
        cur_ap, cur_ad = ws["alpha_p"].clone(), ws["alpha_d"].clone()
        alpha_cur = cur_ap.minimum(cur_ad)
        for _ in range(max_corr):
            a_trial = (alpha_cur + 0.2).clamp_max(1.0).view(b, 1, 1)
            prod_t = (s_3d + a_trial * cur_ds).clamp_min(1e-12) * (
                z_3d + a_trial * cur_dz
            ).clamp_min(1e-12)
            v_mcc = prod_t.clamp(lo, hi) - prod_t
            if self._row_mcc_mask is not None and int(self._row_mcc_mask.shape[0]) == ni:
                m_row = self._row_mcc_mask.to(device=v_mcc.device).view(1, 1, ni)
                v_mcc = v_mcc.where(m_row, v_mcc.new_zeros(v_mcc.shape))
            cand_rc = (cur_rc - v_mcc).contiguous()
            rhs_art(
                ws["rx"],
                ws["ru"],
                stk["cx"],
                stk["cu"],
                s_3d,
                z_3d,
                stk["c_ineq"],
                cand_rc,
                rho_f,
                ws["q_eff"],
                ws["r_eff"],
                stream=stream,
            )
            cdx, cdu, cdxt, clam = bp.solve_stacked_with_factors(
                saved,
                ws["q_eff"],
                ws["r_eff"],
                ws["rx_term"],
                stk["res_e"],
                r_init=stk["r_init"],
                r_term=stk["r_term"],
                stream=stream,
            )
            rec_art(
                cdx.contiguous(),
                cdu.contiguous(),
                stk["cx"],
                stk["cu"],
                s_3d,
                z_3d,
                stk["c_ineq"],
                cand_rc,
                rho_f,
                ws["tau_buf"],
                ws["ds"],
                ws["dz"],
                ws["alpha_p"],
                ws["alpha_d"],
                stream=stream,
            )
            alpha_cand = ws["alpha_p"].minimum(ws["alpha_d"])
            accept = alpha_cand >= (alpha_cur + gamma_mcc * (1.0 - alpha_cur).clamp_min(1e-6))
            acc_2d = accept.unsqueeze(-1)
            acc_3d = accept.view(b, 1, 1)
            cur_rc = cand_rc.where(acc_3d, cur_rc)
            cur_dx = cdx.where(acc_3d, cur_dx)
            cur_du = cdu.where(acc_3d, cur_du)
            cur_dxt = cdxt.where(acc_2d, cur_dxt)
            cur_lam = clam.where(acc_3d, cur_lam)
            cur_ds = ws["ds"].where(acc_3d, cur_ds)
            cur_dz = ws["dz"].where(acc_3d, cur_dz)
            cur_ap = ws["alpha_p"].where(accept, cur_ap)
            cur_ad = ws["alpha_d"].where(accept, cur_ad)
            alpha_cur = alpha_cand.where(accept, alpha_cur)
        return cur_dx, cur_du, cur_dxt, cur_lam, cur_ds, cur_dz, cur_ap, cur_ad

    def _socp_condense_and_rc_batched(
        self,
        s_bt: Any,
        z_bt: Any,
        c_bt: Any,
        cx_bt: Any,
        cu_bt: Any,
        rx_bt: Any,
        ru_bt: Any,
        rc_bt: Any,
        *,
        rhs_only: bool,
        cone_cache: dict[slice, tuple[Any, ...]],
    ) -> tuple[Any, Any, Any, Any, Any]:
        """Batched ``(B*T)`` mixed linear + SOCP condensation (zero Python ``T`` loop)."""
        bt = int(s_bt.shape[0])
        nx = int(cx_bt.shape[2])
        nu = int(cu_bt.shape[2])
        dq_acc = s_bt.new_zeros((bt, nx, nx)) if not rhs_only else None
        dr_acc = s_bt.new_zeros((bt, nu, nu)) if not rhs_only else None
        dm_acc = s_bt.new_zeros((bt, nx, nu)) if not rhs_only else None
        qv_eff = rx_bt.clone()
        rv_eff = ru_bt.clone()

        if self._linear_stage_idx:
            li = self._lin_sel
            sl_l, zl_l, cl_l, rcl_l = s_bt[:, li], z_bt[:, li], c_bt[:, li], rc_bt[:, li]
            if self._row_rho_vec is not None and int(self._row_rho_vec.shape[0]) == int(
                s_bt.shape[1]
            ):
                rho_l = self._row_rho_vec[li].to(device=sl_l.device, dtype=sl_l.dtype).unsqueeze(0)
                denom_l = sl_l + rho_l * zl_l
            else:
                denom_l = sl_l
            rhs_l = (zl_l * (cl_l + sl_l) - rcl_l) / denom_l
            cxl = cx_bt[:, li, :]
            cul = cu_bt[:, li, :]
            cxlt = cxl.transpose(-1, -2)
            cult = cul.transpose(-1, -2)
            qv_eff = qv_eff + (cxlt @ rhs_l.unsqueeze(-1)).squeeze(-1)
            rv_eff = rv_eff + (cult @ rhs_l.unsqueeze(-1)).squeeze(-1)
            if not rhs_only:
                sig_l = (zl_l / denom_l).unsqueeze(1)
                assert dq_acc is not None
                assert dr_acc is not None
                assert dm_acc is not None
                dq_acc = dq_acc + ((cxlt * sig_l) @ cxl)
                dr_acc = dr_acc + ((cult * sig_l) @ cul)
                dm_acc = dm_acc + ((cxlt * sig_l) @ cul)

        for sl, socp_h in self._socp_slices:
            if not rhs_only:
                dq_c, dr_c, dm_c, dq_vc, dr_vc, w_m, wi_m, hi_m, rnt_v, lam_v = (
                    socp_h.condense_cone_block(
                        s_bt[:, sl],
                        z_bt[:, sl],
                        c_bt[:, sl],
                        cx_bt[:, sl, :],
                        cu_bt[:, sl, :],
                        rc_bt[:, sl],
                        rho_reg=0.0,
                    )
                )
                assert dq_acc is not None
                assert dr_acc is not None
                assert dm_acc is not None
                dq_acc = dq_acc + dq_c
                dr_acc = dr_acc + dr_c
                dm_acc = dm_acc + dm_c
                qv_eff = qv_eff + dq_vc
                rv_eff = rv_eff + dr_vc
                cone_cache[sl] = (w_m, wi_m, hi_m, rnt_v, lam_v)
            else:
                w_m, wi_m, hi_m, _, lam_v = cone_cache[sl]
                dq_vc, dr_vc, rnt_v = socp_h.condense_cone_rhs_only(
                    c_bt[:, sl],
                    s_bt[:, sl],
                    cx_bt[:, sl, :],
                    cu_bt[:, sl, :],
                    w_m,
                    wi_m,
                    hi_m,
                    lam_v,
                    rc_bt[:, sl],
                )
                qv_eff = qv_eff + dq_vc
                rv_eff = rv_eff + dr_vc
                cone_cache[sl] = (w_m, wi_m, hi_m, rnt_v, lam_v)

        return dq_acc, dr_acc, dm_acc, qv_eff, rv_eff

    def _socp_recover_and_ftb_batched(
        self,
        s_bt: Any,
        z_bt: Any,
        c_bt: Any,
        cx_bt: Any,
        cu_bt: Any,
        dx_bt: Any,
        du_bt: Any,
        rc_bt: Any,
        cone_cache: dict[slice, tuple[Any, ...]],
        b: int,
        t: int,
    ) -> tuple[Any, Any, Any, Any]:
        """Batched ``(B*T)`` mixed linear + SOCP step recovery & exact Lorentz FTB (zero sync)."""
        ni_st = int(s_bt.shape[1])
        ds_bt = s_bt.new_zeros(s_bt.shape)
        dz_bt = z_bt.new_zeros(z_bt.shape)
        ap = s_bt.new_ones((b,))
        ad = z_bt.new_ones((b,))
        if self._linear_stage_idx:
            li = self._lin_sel
            r_p_l = c_bt[:, li] + s_bt[:, li]
            cdy_l = (cx_bt[:, li, :] @ dx_bt.unsqueeze(-1)).squeeze(-1) + (
                cu_bt[:, li, :] @ du_bt.unsqueeze(-1)
            ).squeeze(-1)
            ds_l = -r_p_l - cdy_l
            dz_l = (-rc_bt[:, li] - z_bt[:, li] * ds_l) / s_bt[:, li]
            ds_bt[:, li] = ds_l
            dz_bt[:, li] = dz_l
            ap_l, ad_l = self._ftb.step_sizes(
                s_bt[:, li].reshape(b, -1),
                z_bt[:, li].reshape(b, -1),
                ds_l.reshape(b, -1),
                dz_l.reshape(b, -1),
            )
            ap = ap.minimum(ap_l)
            ad = ad.minimum(ad_l)
        for sl, socp_h in self._socp_slices:
            w_m, wi_m, hi_m, rnt_v, _ = cone_cache[sl]
            ds_c, dz_c = socp_h.recover_cone_block(
                c_bt[:, sl],
                s_bt[:, sl],
                cx_bt[:, sl, :],
                cu_bt[:, sl, :],
                dx_bt,
                du_bt,
                w_m,
                wi_m,
                hi_m,
                rnt_v,
            )
            ds_bt[:, sl] = ds_c
            dz_bt[:, sl] = dz_c
            ap_c = socp_h.step_size_cone(s_bt[:, sl], ds_c, tau=self._ftb.tau)
            ad_c = socp_h.step_size_cone(z_bt[:, sl], dz_c, tau=self._ftb.tau)
            ap = ap.minimum(ap_c.view(b, t).amin(dim=1))
            ad = ad.minimum(ad_c.view(b, t).amin(dim=1))
        return ds_bt.view(b, t, ni_st), dz_bt.view(b, t, ni_st), ap, ad

    def run_stacked_socp_graph_step(
        self,
        stk: dict[str, Any],
        s_3d: Any,
        z_3d: Any,
        mu: Any,
        *,
        mehrotra: bool = True,
        primal_reg: float = 1e-10,
        dual_reg: float = 1e-10,
        stream: CuteStreamLike,
    ) -> tuple[Any, Any, Any, Any, Any, Any, Any, Any]:
        """Unified zero-``T``-loop, zero-``.item()``, ``SYNCS=0`` batched SOCP + linear AOT step."""
        bp = self._backward_pass
        assert isinstance(bp, BlockCyclicElimination)
        b = int(s_3d.shape[0])
        t = int(s_3d.shape[1])
        ni_st = int(s_3d.shape[2])
        bt = b * t
        nx = int(stk["q_mat"].shape[2])
        nu = int(stk["r_mat"].shape[2])
        ws = self._ensure_fused_ws(b, t, nx, nu, ni_st, s_3d)
        li_f = stk["lam_init"] if stk["lam_init"] is not None else ws["zero_init"]
        lt_f = stk["lam_term"] if stk["lam_term"] is not None else ws["zero_term"]

        stat_art = self._get_ipm_aot("ipm_stat_f64", AotFusedIpmStationarityF64Kernel)
        stat_art(
            stk["q_vec"],
            stk["r_vec"],
            stk["q_term_vec"],
            stk["jsrc"],
            stk["jdst"],
            stk["ju"],
            stk["cx"],
            stk["cu"],
            stk["lam"],
            li_f,
            lt_f,
            z_3d,
            ws["rx"],
            ws["ru"],
            ws["rx_term"],
            stream=stream,
        )
        s_bt = s_3d.reshape(bt, ni_st)
        z_bt = z_3d.reshape(bt, ni_st)
        c_bt = stk["c_ineq"].reshape(bt, ni_st)
        cx_bt = stk["cx"].reshape(bt, ni_st, nx)
        cu_bt = stk["cu"].reshape(bt, ni_st, nu)
        rx_bt = ws["rx"].reshape(bt, nx)
        ru_bt = ws["ru"].reshape(bt, nu)
        mu_bt = mu.double().view(b, 1, 1).expand(b, t, 1).reshape(bt, 1)
        if self._barrier.requires_barrier_kkt_err():
            self._last_barrier_kkt_err = self._compute_stacked_barrier_kkt_err(
                stk, ws, s_3d, z_3d, mu
            )

        if self._can_use_fused_socp3d():
            rho_f = (
                self._row_rho_vec.double().contiguous()
                if self._row_rho_vec is not None
                else ws["rho_zero"]
            )
            mu_f64 = mu.double().contiguous()
            s_c = s_3d.double().contiguous()
            z_c = z_3d.double().contiguous()
            c_c = stk["c_ineq"].double().contiguous()
            mode_step = ws["mode_aff"] if mehrotra else ws["mode_bar"]
            cond_art = self._get_ipm_aot("socp3d_condense_f64", AotFusedSocpCondenseF64Kernel)
            cond_art(
                stk["q_mat"],
                stk["r_mat"],
                stk["m_mat"],
                ws["rx"],
                ws["ru"],
                stk["cx"],
                stk["cu"],
                s_c,
                z_c,
                c_c,
                mu_f64,
                rho_f,
                ws["cone_offsets"],
                ws["row_is_cone"],
                mode_step,
                ws["q_eff_mat"],
                ws["r_eff_mat"],
                ws["m_eff_mat"],
                ws["q_eff"],
                ws["r_eff"],
                ws["cone_cache"],
                stream=stream,
            )
            (dx_a, du_a, dxt_a, lam_a), saved = bp.factor_and_solve_stacked(
                ws["q_eff_mat"],
                ws["r_eff_mat"],
                ws["m_eff_mat"],
                ws["q_eff"],
                ws["r_eff"],
                stk["q_term_mat"],
                ws["rx_term"],
                stk["jsrc"],
                stk["ju"],
                stk["jdst"],
                stk["res_e"],
                r_init=stk["r_init"],
                r_term=stk["r_term"],
                primal_reg=primal_reg,
                dual_reg=dual_reg,
                stream=stream,
            )
            rec_art = self._get_ipm_aot("socp3d_recover_ftb_f64", AotFusedSocpRecoverFtbF64Kernel)
            rec_art(
                dx_a.contiguous(),
                du_a.contiguous(),
                stk["cx"],
                stk["cu"],
                s_c,
                z_c,
                c_c,
                ws["zero_ds"],
                ws["zero_ds"],
                mu_f64,
                rho_f,
                ws["tau_buf"],
                ws["cone_offsets"],
                ws["row_is_cone"],
                mode_step,
                ws["cone_cache"],
                ws["ds"],
                ws["dz"],
                ws["alpha_p"],
                ws["alpha_d"],
                stream=stream,
            )
            if not mehrotra:
                return dx_a, du_a, dxt_a, lam_a, ws["ds"], ws["dz"], ws["alpha_p"], ws["alpha_d"]

            ws["ds_a"].copy_(ws["ds"])
            ws["dz_a"].copy_(ws["dz"])
            deg_tot = self._barrier_degree_total()
            gap = (s_c * z_c).sum(dim=(1, 2)) / deg_tot
            s_aff = s_c + ws["alpha_p"].view(b, 1, 1) * ws["ds_a"]
            z_aff = z_c + ws["alpha_d"].view(b, 1, 1) * ws["dz_a"]
            gap_aff = ((s_aff * z_aff).sum(dim=(1, 2)) / deg_tot).clamp_min(0.0)
            mu_corr = self._barrier.mehrotra_mu(gap, gap_aff).double().contiguous()

            rhs_art = self._get_ipm_aot("socp3d_rhs_only_f64", AotFusedSocpCondenseRhsOnlyF64Kernel)
            rhs_art(
                ws["rx"],
                ws["ru"],
                stk["cx"],
                stk["cu"],
                s_c,
                z_c,
                c_c,
                ws["ds_a"],
                ws["dz_a"],
                mu_corr,
                rho_f,
                ws["cone_offsets"],
                ws["row_is_cone"],
                ws["cone_cache"],
                ws["q_eff"],
                ws["r_eff"],
                stream=stream,
            )
            dx_c, du_c, dxt_c, lam_c = bp.solve_stacked_with_factors(
                saved,
                ws["q_eff"],
                ws["r_eff"],
                ws["rx_term"],
                stk["res_e"],
                r_init=stk["r_init"],
                r_term=stk["r_term"],
                stream=stream,
            )
            rec_art(
                dx_c.contiguous(),
                du_c.contiguous(),
                stk["cx"],
                stk["cu"],
                s_c,
                z_c,
                c_c,
                ws["ds_a"],
                ws["dz_a"],
                mu_corr,
                rho_f,
                ws["tau_buf"],
                ws["cone_offsets"],
                ws["row_is_cone"],
                ws["mode_meh"],
                ws["cone_cache"],
                ws["ds"],
                ws["dz"],
                ws["alpha_p"],
                ws["alpha_d"],
                stream=stream,
            )
            return dx_c, du_c, dxt_c, lam_c, ws["ds"], ws["dz"], ws["alpha_p"], ws["alpha_d"]

        rc_aff = s_bt.new_zeros((bt, ni_st))
        cone_cache: dict[slice, tuple[Any, ...]] = {}
        if self._linear_stage_idx:
            li = self._lin_sel
            rc_aff[:, li] = (
                s_bt[:, li] * z_bt[:, li] if mehrotra else (s_bt[:, li] * z_bt[:, li] - mu_bt)
            )
        for sl, socp_h in self._socp_slices:
            w_m, wi_m, _, lam_nt = socp_h.nt_scaling(s_bt[:, sl], z_bt[:, sl])
            rc_aff[:, sl] = (
                socp_h.cone_affine_rhs(lam_nt)
                if mehrotra
                else socp_h.cone_barrier_rhs(lam_nt, mu_bt.squeeze(-1))
            )
            cone_cache[sl] = (w_m, wi_m, wi_m, lam_nt, lam_nt)

        dq, dr, dm, qv, rv = self._socp_condense_and_rc_batched(
            s_bt,
            z_bt,
            c_bt,
            cx_bt,
            cu_bt,
            rx_bt,
            ru_bt,
            rc_aff,
            rhs_only=False,
            cone_cache=cone_cache,
        )
        assert dq is not None
        assert dr is not None
        assert dm is not None
        (dx_a, du_a, dxt_a, lam_a), saved = bp.factor_and_solve_stacked(
            stk["q_mat"] + dq.view(b, t, nx, nx),
            stk["r_mat"] + dr.view(b, t, nu, nu),
            stk["m_mat"] + dm.view(b, t, nx, nu),
            qv.view(b, t, nx),
            rv.view(b, t, nu),
            stk["q_term_mat"],
            ws["rx_term"],
            stk["jsrc"],
            stk["ju"],
            stk["jdst"],
            stk["res_e"],
            r_init=stk["r_init"],
            r_term=stk["r_term"],
            primal_reg=primal_reg,
            dual_reg=dual_reg,
            stream=stream,
        )
        ds_a, dz_a, ap_a, ad_a = self._socp_recover_and_ftb_batched(
            s_bt,
            z_bt,
            c_bt,
            cx_bt,
            cu_bt,
            dx_a.reshape(bt, nx),
            du_a.reshape(bt, nu),
            rc_aff,
            cone_cache,
            b,
            t,
        )
        if not mehrotra:
            return dx_a, du_a, dxt_a, lam_a, ds_a, dz_a, ap_a, ad_a

        deg_tot = self._barrier_degree_total()
        gap = (s_3d * z_3d).sum(dim=(1, 2)) / deg_tot
        s_aff = s_3d + ap_a.view(b, 1, 1) * ds_a
        z_aff = z_3d + ad_a.view(b, 1, 1) * dz_a
        gap_aff = ((s_aff * z_aff).sum(dim=(1, 2)) / deg_tot).clamp_min(0.0)
        mu_corr = self._barrier.mehrotra_mu(gap, gap_aff)
        mu_corr_bt = mu_corr.view(b, 1, 1).expand(b, t, 1).reshape(bt, 1)

        rc_c = s_bt.new_zeros((bt, ni_st))
        if self._linear_stage_idx:
            li = self._lin_sel
            rc_c[:, li] = (
                s_bt[:, li] * z_bt[:, li]
                + ds_a.reshape(bt, ni_st)[:, li] * dz_a.reshape(bt, ni_st)[:, li]
                - mu_corr_bt
            )
            _ = mu_bt
        for sl, socp_h in self._socp_slices:
            w_m, wi_m, _, _, lam_nt = cone_cache[sl]
            rc_c[:, sl] = socp_h.cone_mehrotra_rhs(
                lam_nt,
                w_m,
                wi_m,
                ds_a.reshape(bt, ni_st)[:, sl],
                dz_a.reshape(bt, ni_st)[:, sl],
                mu_corr_bt.squeeze(-1),
            )
        _, _, _, qv_c, rv_c = self._socp_condense_and_rc_batched(
            s_bt,
            z_bt,
            c_bt,
            cx_bt,
            cu_bt,
            rx_bt,
            ru_bt,
            rc_c,
            rhs_only=True,
            cone_cache=cone_cache,
        )
        dx_c, du_c, dxt_c, lam_c = bp.solve_stacked_with_factors(
            saved,
            qv_c.view(b, t, nx),
            rv_c.view(b, t, nu),
            ws["rx_term"],
            stk["res_e"],
            r_init=stk["r_init"],
            r_term=stk["r_term"],
            stream=stream,
        )
        ds_c, dz_c, ap_c, ad_c = self._socp_recover_and_ftb_batched(
            s_bt,
            z_bt,
            c_bt,
            cx_bt,
            cu_bt,
            dx_c.reshape(bt, nx),
            du_c.reshape(bt, nu),
            rc_c,
            cone_cache,
            b,
            t,
        )
        return dx_c, du_c, dxt_c, lam_c, ds_c, dz_c, ap_c, ad_c

    def _solve_fused_step_impl(
        self,
        nodes: list[NodeBlock],
        edges: list[EdgeBlock],
        lam_init: Any,
        lam_term: Any,
        s: Any,
        z: Any,
        mu: Any,
        *,
        primal_reg: float,
        dual_reg: float,
        mehrotra: bool,
        eq_handler: Any,
        stream: CuteStreamLike,
    ) -> LqocStep:
        """Execute full fused FP32 CuTeDSL IPM step (stat+cond+factor+rec+rhs_only+MCC)."""
        bk = self._backend
        unwrap = _BackendOps.unwrap
        wrap: Any = type(self._y_f32)
        b = self._batch_size
        horizon = len(edges)
        ni_st = int(nodes[0].s.shape[1])
        s_3d = s.view(b, horizon, ni_st).double()
        z_3d = z.view(b, horizon, ni_st).double()
        c_3d = self._stack_f32(bk, wrap, unwrap, [n.c_ineq for n in nodes[:horizon]])
        mu_3d = mu.double().view(b, 1, 1)

        if mehrotra:
            rc_aff_f = (s_3d * z_3d).contiguous()
            qm, rm, mm, qv, rv, rxt, cx_f, cu_f = self.run_fused_ipm_step(
                nodes, edges, lam_init, lam_term, rc_aff_f, rhs_only=False, stream=stream
            )
            cond_aff = self._wrap_condensed_from_fused(nodes, qm, rm, mm, qv, rv, rxt)
            if eq_handler is not None:
                (ns_aff, _, _, _), saved_f = eq_handler.factor_and_solve_step(
                    bk,
                    cond_aff,
                    edges,
                    primal_reg=primal_reg,
                    dual_reg=dual_reg,
                    backward_pass=self._backward_pass,
                )
            else:
                (ns_aff, _, _, _), saved_f = self._backward_pass.factor_and_solve_blocks(
                    cond_aff, edges, primal_reg=primal_reg, dual_reg=dual_reg, stream=stream
                )
            dx_a = self._stack_f32(bk, wrap, unwrap, [x for x, _ in ns_aff[:horizon]])
            du_a = self._stack_f32(bk, wrap, unwrap, [u for _, u in ns_aff[:horizon]])
            ds_a_raw, dz_a_raw, ap_a, ad_a = self.run_fused_recover_ftb(
                dx_a, du_a, cx_f, cu_f, s_3d, z_3d, c_3d, rc_aff_f, stream=stream
            )
            ds_a = ds_a_raw.clone()
            dz_a = dz_a_raw.clone()
            gap = (s_3d * z_3d).sum(dim=(1, 2)) / float(self._ni)
            s_aff = (s_3d + ap_a.view(b, 1, 1) * ds_a).clamp_min(1e-12)
            z_aff = (z_3d + ad_a.view(b, 1, 1) * dz_a).clamp_min(1e-12)
            gap_aff = (s_aff * z_aff).sum(dim=(1, 2)) / float(self._ni)
            self._last_sigma_t = ((gap_aff / gap.clamp_min(1e-12)) ** 3).clamp(0.0, 0.5).double()
            mu_corr = self._barrier.mehrotra_mu(gap.double(), gap_aff.double())
            rc_meh_f = s_3d * z_3d + ds_a * dz_a - mu_corr.double().view(b, 1, 1)
            if (
                self._row_mehrotra_mask is not None
                and int(self._row_mehrotra_mask.shape[0]) == ni_st
            ):
                m_row = self._row_mehrotra_mask.to(device=rc_meh_f.device).view(1, 1, ni_st)
                rc_f = rc_meh_f.where(m_row, s_3d * z_3d - mu_3d).contiguous()
            else:
                rc_f = rc_meh_f.contiguous()
            qm, rm, mm, qv, rv, rxt, _, _ = self.run_fused_ipm_step(
                nodes, edges, lam_init, lam_term, rc_f, rhs_only=True, stream=stream
            )
            cond = self._wrap_condensed_from_fused(nodes, qm, rm, mm, qv, rv, rxt)
            if eq_handler is not None:
                step_tuple = eq_handler.solve_step_with_factors(saved_f, cond, edges)
            else:
                step_tuple = self._backward_pass.solve_blocks_with_factors(
                    saved_f, cond, edges, stream=stream
                )
            dx_c = self._stack_f32(bk, wrap, unwrap, [x for x, _ in step_tuple[0][:horizon]])
            du_c = self._stack_f32(bk, wrap, unwrap, [u for _, u in step_tuple[0][:horizon]])
            ds_f, dz_f, ap_f, ad_f = self.run_fused_recover_ftb(
                dx_c, du_c, cx_f, cu_f, s_3d, z_3d, c_3d, rc_f, stream=stream
            )
            step_tuple, ds_f, dz_f, ap_f, ad_f = self._run_fused_gondzio_mcc(
                nodes,
                edges,
                lam_init,
                lam_term,
                cx_f,
                cu_f,
                s_3d,
                z_3d,
                c_3d,
                mu_corr,
                rc_f,
                step_tuple,
                ds_f,
                dz_f,
                ap_f,
                ad_f,
                saved_f,
                eq_handler,
                stream,
            )
            node_steps, edge_dlams, dlam_init, dlam_term = step_tuple
        else:
            rc_f = (s_3d * z_3d - mu_3d).contiguous()
            qm, rm, mm, qv, rv, rxt, cx_f, cu_f = self.run_fused_ipm_step(
                nodes, edges, lam_init, lam_term, rc_f, rhs_only=False, stream=stream
            )
            cond = self._wrap_condensed_from_fused(nodes, qm, rm, mm, qv, rv, rxt)
            if eq_handler is not None:
                node_steps, edge_dlams, dlam_init, dlam_term = eq_handler.solve_step(
                    bk,
                    cond,
                    edges,
                    primal_reg=primal_reg,
                    dual_reg=dual_reg,
                    backward_pass=self._backward_pass,
                )
            else:
                node_steps, edge_dlams, dlam_init, dlam_term = self._backward_pass.solve_blocks(
                    cond, edges, primal_reg=primal_reg, dual_reg=dual_reg, stream=stream
                )
            dx_c = self._stack_f32(bk, wrap, unwrap, [x for x, _ in node_steps[:horizon]])
            du_c = self._stack_f32(bk, wrap, unwrap, [u for _, u in node_steps[:horizon]])
            ds_f, dz_f, ap_f, ad_f = self.run_fused_recover_ftb(
                dx_c, du_c, cx_f, cu_f, s_3d, z_3d, c_3d, rc_f, stream=stream
            )

        ds_l = [ds_f[:, i].double() for i in range(horizon)]
        dz_l = [dz_f[:, i].double() for i in range(horizon)]
        return self._pack_step(
            nodes, node_steps, edge_dlams, dlam_init, dlam_term, ds_l, dz_l, s, z
        )

    def _solve_block_step(
        self,
        *,
        primal_reg: float,
        dual_reg: float,
        mehrotra: bool = False,
        stream: CuteStreamLike,
    ) -> LqocStep:
        cu_stream = self._backend.current_stream(stream)
        b, ny, ne, ni = self._batch_size, self._ny, self._ne, self._ni
        wrap: Any = type(self._y_f32)
        unwrap = _BackendOps.unwrap
        y = self._y_f64.unwrap().view(b, ny)
        lam = self._lam_f64.unwrap().view(b, ne)
        s = self._s_f64.unwrap().view(b, ni)
        z = self._z_f64.unwrap().view(b, ni)
        if not self._has_socp():
            s = s.clamp_min(1e-12)
            z = z.clamp_min(1e-12)
        elif self._linear_stage_idx and self._horizon > 0:
            ni_st = ni // self._horizon
            s = s.clone()
            z = z.clone()
            sv = s.view(b, self._horizon, ni_st)
            zv = z.view(b, self._horizon, ni_st)
            sv[:, :, self._linear_stage_idx] = sv[:, :, self._linear_stage_idx].clamp_min(1e-12)
            zv[:, :, self._linear_stage_idx] = zv[:, :, self._linear_stage_idx].clamp_min(1e-12)
        mu = self._mu_f64.unwrap()

        nodes, edges, lam_init, lam_term = self.build_blocks(
            wrap(y), wrap(lam), wrap(s), wrap(z), stream=cu_stream
        )
        if self._should_use_fused_ipm(nodes):
            if self._can_use_stacked_bce():
                b_sz = self._batch_size
                t_len = len(edges)
                ni_st = int(nodes[0].s.shape[1])
                stk = self.pack_stacked_ipm_inputs(nodes, edges, lam_init, lam_term)
                dx_a, du_a, dxt_a, lam_a, ds_a, dz_a, _, _ = self.run_stacked_ipm_graph_step(
                    stk,
                    s.view(b_sz, t_len, ni_st).double().contiguous(),
                    z.view(b_sz, t_len, ni_st).double().contiguous(),
                    mu,
                    mehrotra=mehrotra,
                    primal_reg=primal_reg,
                    dual_reg=dual_reg,
                    stream=cu_stream,
                )
                has_i = nodes[0].has_init_anchor
                has_t = nodes[t_len].has_term_anchor
                off = 1 if has_i else 0
                ns_out = [(dx_a[:, i], du_a[:, i]) for i in range(t_len)] + [(dxt_a, None)]
                ed_out = [lam_a[:, off + i] for i in range(t_len)]
                dli = lam_a[:, 0] if has_i else None
                dlt = lam_a[:, off + t_len] if has_t else None
                ds_l = [ds_a[:, i] for i in range(t_len)]
                dz_l = [dz_a[:, i] for i in range(t_len)]
                return self._pack_step(nodes, ns_out, ed_out, dli, dlt, ds_l, dz_l, s, z)
            if not self._barrier.requires_barrier_kkt_err():
                return self._solve_fused_step_impl(
                    nodes,
                    edges,
                    lam_init,
                    lam_term,
                    s,
                    z,
                    mu,
                    primal_reg=primal_reg,
                    dual_reg=dual_reg,
                    mehrotra=mehrotra,
                    eq_handler=None,
                    stream=cu_stream,
                )
        elif self._should_use_stacked_socp(nodes):
            b_sz = self._batch_size
            t_len = len(edges)
            ni_st = int(nodes[0].s.shape[1])
            stk = self.pack_stacked_ipm_inputs(nodes, edges, lam_init, lam_term)
            dx_a, du_a, dxt_a, lam_a, ds_a, dz_a, _, _ = self.run_stacked_socp_graph_step(
                stk,
                s.view(b_sz, t_len, ni_st).double().contiguous(),
                z.view(b_sz, t_len, ni_st).double().contiguous(),
                mu,
                mehrotra=mehrotra,
                primal_reg=primal_reg,
                dual_reg=dual_reg,
                stream=cu_stream,
            )
            has_i = nodes[0].has_init_anchor
            has_t = nodes[t_len].has_term_anchor
            off = 1 if has_i else 0
            ns_out = [(dx_a[:, i], du_a[:, i]) for i in range(t_len)] + [(dxt_a, None)]
            ed_out = [lam_a[:, off + i] for i in range(t_len)]
            dli = lam_a[:, 0] if has_i else None
            dlt = lam_a[:, off + t_len] if has_t else None
            ds_l = [ds_a[:, i] for i in range(t_len)]
            dz_l = [dz_a[:, i] for i in range(t_len)]
            return self._pack_step(nodes, ns_out, ed_out, dli, dlt, ds_l, dz_l, s, z)
        stat_list = self._stationarity_per_node(nodes, edges, lam_init, lam_term)
        if self._barrier.requires_barrier_kkt_err():
            self._last_barrier_kkt_err = self._compute_barrier_kkt_err(nodes, edges, stat_list, mu)

        if mehrotra:
            rc_aff = self._build_node_rc(nodes, mu, affine=True)
            cond_aff = self._condense_nodes(nodes, stat_list, rc_aff)
            (ns_aff, _, _, _), saved_factors = self._backward_pass.factor_and_solve_blocks(
                cond_aff, edges, primal_reg=primal_reg, dual_reg=dual_reg, stream=cu_stream
            )
            ds_aff_l, dz_aff_l = self._recover_ineq_steps(nodes, ns_aff, rc_aff)
            ds_aff = unwrap(self._backend.cat(tuple(wrap(t) for t in ds_aff_l), dim=-1))
            dz_aff = unwrap(self._backend.cat(tuple(wrap(t) for t in dz_aff_l), dim=-1))
            ap_aff, ad_aff = self._combined_step_sizes(s, z, ds_aff, dz_aff)
            deg_tot = self._barrier_degree_total()
            gap = (s * z).sum(dim=1) / deg_tot
            s_aff = s + ap_aff.unsqueeze(-1) * ds_aff
            z_aff = z + ad_aff.unsqueeze(-1) * dz_aff
            if not self._has_socp():
                s_aff = s_aff.clamp_min(1e-12)
                z_aff = z_aff.clamp_min(1e-12)
            gap_aff = ((s_aff * z_aff).sum(dim=1) / deg_tot).clamp_min(0.0)
            self._last_sigma_t = ((gap_aff / gap.clamp_min(1e-12)) ** 3).clamp(0.0, 0.5)
            mu_corr = self._barrier.mehrotra_mu(gap, gap_aff)
            r_c_list = self._build_node_rc(
                nodes, mu, ds_aff_l=ds_aff_l, dz_aff_l=dz_aff_l, mu_corr=mu_corr
            )
            condensed = self._condense_nodes(nodes, stat_list, r_c_list)
            step_tuple = self._backward_pass.solve_blocks_with_factors(
                saved_factors, condensed, edges, stream=cu_stream
            )
            if not self._has_socp():
                step_tuple, r_c_list = self._run_gondzio_mcc(
                    nodes,
                    edges,
                    stat_list,
                    s,
                    z,
                    mu_corr,
                    r_c_list,
                    step_tuple,
                    saved_factors,
                    None,
                    cu_stream,
                )
            node_steps, edge_dlams, dlam_init, dlam_term = step_tuple
        else:
            r_c_list = self._build_node_rc(nodes, mu)
            condensed = self._condense_nodes(nodes, stat_list, r_c_list)
            node_steps, edge_dlams, dlam_init, dlam_term = self._backward_pass.solve_blocks(
                condensed, edges, primal_reg=primal_reg, dual_reg=dual_reg, stream=cu_stream
            )
        ds_list, dz_list = self._recover_ineq_steps(nodes, node_steps, r_c_list)
        return self._pack_step(
            nodes, node_steps, edge_dlams, dlam_init, dlam_term, ds_list, dz_list, s, z
        )

    def apply_step(
        self,
        step: LqocStep,
        alpha_p: float,
        alpha_d: float,
        *,
        stream: CuteStreamLike,
    ) -> None:
        cu_stream = self._backend.current_stream(stream)
        b = self._batch_size
        mu_prev = (
            self._mu_f64.unwrap().clone() if self._barrier.requires_barrier_kkt_err() else None
        )
        self._dy_f64.unwrap().copy_(_BackendOps.unwrap(step.dy).reshape(-1).double())
        self._dlam_f64.unwrap().copy_(_BackendOps.unwrap(step.dlam).reshape(-1).double())
        self._ds_f64.unwrap().copy_(_BackendOps.unwrap(step.ds).reshape(-1).double())
        self._dz_f64.unwrap().copy_(_BackendOps.unwrap(step.dz).reshape(-1).double())
        self._alpha_p_f64.unwrap().copy_((_BackendOps.unwrap(step.alpha_p_max) * alpha_p).double())
        self._alpha_d_f64.unwrap().copy_((_BackendOps.unwrap(step.alpha_d_max) * alpha_d).double())
        self._gap_f64.unwrap().copy_(_BackendOps.unwrap(step.comp_gap).double())

        lam_arg = self._lam_f64.unwrap().view(b, self._ne) if self._ne > 0 else self._dummy_eq_f64
        dlam_arg = (
            self._dlam_f64.unwrap().view(b, self._ne) if self._ne > 0 else self._dummy_deq_f64
        )
        s_arg = self._s_f64.unwrap().view(b, self._ni) if self._ni > 0 else self._dummy_ineq_s_f64
        z_arg = self._z_f64.unwrap().view(b, self._ni) if self._ni > 0 else self._dummy_ineq_z_f64
        ds_arg = self._ds_f64.unwrap().view(b, self._ni) if self._ni > 0 else self._dummy_ds_f64
        dz_arg = self._dz_f64.unwrap().view(b, self._ni) if self._ni > 0 else self._dummy_dz_f64

        upd_art = self._get_ipm_aot("sqp_ipm_f64", AotSqpIpmF64Kernel)
        upd_art(
            self._y_f64.unwrap().view(b, self._ny),
            lam_arg,
            s_arg,
            z_arg,
            self._mu_f64.unwrap(),
            self._dy_f64.unwrap().view(b, self._ny),
            dlam_arg,
            ds_arg,
            dz_arg,
            self._alpha_p_f64.unwrap(),
            self._alpha_d_f64.unwrap(),
            self._gap_f64.unwrap(),
            self._params_f64,
            self._row_is_cone_i32,
            stream=cu_stream,
        )
        if mu_prev is not None:
            if self._last_barrier_kkt_err is None:
                raise ValueError(
                    "BarrierUpdate(strategy='monotone') requires compute_step() "
                    "to populate barrier_kkt_err before apply_step()"
                )
            mu_next = self._barrier.next_mu(
                mu_prev,
                self._gap_f64.unwrap(),
                barrier_kkt_err=self._last_barrier_kkt_err,
            )
            self._mu_f64.unwrap().copy_(mu_next.double())
        self._y_f32.unwrap().copy_(self._y_f64.unwrap().float())
        self._lam_f32.unwrap().copy_(self._lam_f64.unwrap().float())
        self._s_f32.unwrap().copy_(self._s_f64.unwrap().float())
        self._z_f32.unwrap().copy_(self._z_f64.unwrap().float())
        self._mu_f32.unwrap().copy_(self._mu_f64.unwrap().float())
        self._gpu_launches += 1

    def is_converged(self, metrics: LqocEval) -> bool:
        return (
            metrics.max_eq_res < self._spec.eq_tol
            and metrics.max_ineq_viol <= self._spec.ineq_tol
            and metrics.max_compl < 1e-5
            and metrics.max_stat_res < self._spec.stat_tol
        )

    def gpu_kernel_launches(self) -> int:
        return self._gpu_launches

    def inspected_nodes(self) -> tuple[str, ...]:
        return self._inspected_nodes

    def current_primal(self) -> CuteTensorLike:
        wrap: Any = type(self._y_f32)
        return wrap(self._y_f64.unwrap().view(self._batch_size, self._ny).clone())

    def set_primal(self, y_new: CuteTensorLike) -> None:
        self._y_f64.unwrap().copy_(_BackendOps.unwrap(y_new).reshape(-1).double())
        self._y_f32.unwrap().copy_(self._y_f64.unwrap().float())

    def build_result(
        self,
        *,
        iterations: int,
        converged: bool,
        metrics: LqocEval,
    ) -> OptimizationResult:
        wrap: Any = type(self._y_f32)
        b = self._batch_size
        return OptimizationResult(
            formulation_name=self._formulation.name,
            batch_size=b,
            primal=wrap(self._y_f32.unwrap().view(b, self._ny).clone()),
            duals_eq=wrap(self._lam_f32.unwrap().view(b, self._ne).clone()),
            slacks=wrap(self._s_f32.unwrap().view(b, self._ni).clone()),
            duals_ineq=wrap(self._z_f32.unwrap().view(b, self._ni).clone()),
            barrier_mu=wrap(self._mu_f32.unwrap().clone()),
            cost=wrap(self._cost_f32.unwrap().clone()),
            metrics=ConvergenceMetrics(
                iterations=iterations,
                gpu_kernel_launches=self._gpu_launches,
                converged=converged,
                max_eq_res=metrics.max_eq_res,
                max_ineq_viol=metrics.max_ineq_viol,
                min_slack=metrics.min_slack,
                min_dual_ineq=metrics.min_dual_ineq,
                max_compl=metrics.max_compl,
                max_stat_res=metrics.max_stat_res,
            ),
            node_layouts=self._node_layouts,
        )


class SubBlockSolver(_BaseFormulationLqocSolver, ContractBase):
    """Generic node/edge LQOC sub-block solver driven by ``ConstraintHandlingSpec``.

    Replaces redundant per-algorithm subclasses (such as the deleted ``HippoSubBlockSolver``):
    - ``ConstraintHandlingSpec.nullspace_ipm()`` executes ``NullSpaceProjection`` + ``ExplicitIpm``.
    - ``ConstraintHandlingSpec.nullspace_ipm(implicit=True)`` executes ``NullSpaceProjection`` +
      ``ImplicitIpm`` (Mehrotra).
    - ``ConstraintHandlingSpec.pmm()`` executes ``PmmEquality`` + ``PmmInequality``.
    """

    def __init__(
        self,
        spec: SqpIpmSpec,
        formulation: ProblemFormulation,
        *,
        backend: BlockLinalgBackend | None = None,
        constraint_handling: Any = None,
        require_implicit: bool = False,
        kernel: SqpIpmKernel | None = None,
        backward_pass: BackwardPassBlockElimination | None = None,
        barrier_update: BarrierUpdate | PiqpParamUpdate | None = None,
        fraction_to_boundary: FractionToBoundary | None = None,
    ) -> None:
        resolved_bu: BarrierUpdate | PiqpParamUpdate | None = barrier_update
        sub_socp: list[tuple[slice, SocpConeHandling]] = []
        if constraint_handling is not None:
            in_h = getattr(constraint_handling, "inequality", None)
            if isinstance(in_h, SocpConeHandling):
                sub_socp.append((slice(0, in_h.total_dim), in_h))
            if resolved_bu is None:
                if isinstance(in_h, PiqpInequality):
                    resolved_bu = in_h.param_update
                else:
                    in_bu = getattr(in_h, "barrier_update", None)
                    if isinstance(in_bu, (BarrierUpdate, PiqpParamUpdate)):
                        resolved_bu = in_bu
        super().__init__(
            spec,
            formulation,
            backend=backend,
            require_implicit=require_implicit,
            kernel=kernel,
            backward_pass=backward_pass,
            barrier_update=resolved_bu,
            fraction_to_boundary=fraction_to_boundary,
            socp_slices=sub_socp,
        )
        self._constraint_handling = constraint_handling
        self._using_custom_bp = backward_pass is not None
        self._null_space_projection_calls = 0
        self._last_proj_res = 0.0

    @property
    def constraint_handling(self) -> Any:
        return self._constraint_handling

    def set_backward_pass(self, backward_pass: BackwardPassBlockElimination) -> None:
        """Replace the active backward-pass elimination solver (used by ``LqOptimizer``)."""
        self._backward_pass = backward_pass

    @property
    def reduced_nullspace_calls(self) -> int:
        eq_h = (
            getattr(self._constraint_handling, "equality", None)
            if self._constraint_handling is not None
            else None
        )
        return int(getattr(eq_h, "reduced_nullspace_calls", self._null_space_projection_calls))

    @property
    def null_space_projection_calls(self) -> int:
        return self.reduced_nullspace_calls

    @property
    def last_proj_res(self) -> float:
        eq_h = (
            getattr(self._constraint_handling, "equality", None)
            if self._constraint_handling is not None
            else None
        )
        return float(getattr(eq_h, "last_particular_res", self._last_proj_res))

    def null_space_project(
        self,
        dy_raw: CuteTensorLike,
        A_eq: CuteTensorLike,
        r_eq: CuteTensorLike,
        *,
        reg: float = 0.0,
    ) -> CuteTensorLike:
        """Project ``dy_raw`` onto ``A_eq dy + r_eq = 0`` via ``NullSpaceProjector``."""
        self._null_space_projection_calls += 1
        eq_handler = (
            getattr(self._constraint_handling, "equality", None)
            if self._constraint_handling is not None
            else None
        )
        project_fn: Any = getattr(eq_handler, "project", None)
        if callable(project_fn):
            out_h: Any = project_fn(self._backend, dy_raw=dy_raw, A_eq=A_eq, res_eq=r_eq, reg=reg)
            return out_h
        return NullSpaceProjector.project(
            self._backend,
            dy_raw=dy_raw,
            A_eq=A_eq,
            res_eq=r_eq,
            reg=reg,
        )

    def _uses_null_space(self) -> bool:
        if self._constraint_handling is None:
            return True
        eq_h = getattr(self._constraint_handling, "equality", None)
        kind_fn = getattr(eq_h, "kind", None)
        return bool(callable(kind_fn) and kind_fn() == "null_space_projection")

    def _uses_mehrotra(self) -> bool:
        if self._constraint_handling is None:
            return False
        in_h = getattr(self._constraint_handling, "inequality", None)
        fn = getattr(in_h, "uses_mehrotra", None)
        return bool(callable(fn) and fn())

    def _solve_polymorphic_step(
        self,
        eq_handler: Any,
        *,
        primal_reg: float,
        dual_reg: float,
        mehrotra: bool,
        stream: CuteStreamLike,
    ) -> LqocStep:
        """Dispatch purely polymorphically via ``EqualityHandling.solve_step``."""
        cu_stream = self._backend.current_stream(stream)
        b, ny, ne, ni = self._batch_size, self._ny, self._ne, self._ni
        wrap: Any = type(self._y_f32)
        unwrap = _BackendOps.unwrap
        bp = self._backward_pass

        y = self._y_f64.unwrap().view(b, ny)
        lam = self._lam_f64.unwrap().view(b, ne)
        s = self._s_f64.unwrap().view(b, ni)
        z = self._z_f64.unwrap().view(b, ni)
        if not self._has_socp():
            s = s.clamp_min(1e-12)
            z = z.clamp_min(1e-12)
        elif self._linear_stage_idx and self._horizon > 0:
            ni_st = ni // self._horizon
            s = s.clone()
            z = z.clone()
            sv = s.view(b, self._horizon, ni_st)
            zv = z.view(b, self._horizon, ni_st)
            sv[:, :, self._linear_stage_idx] = sv[:, :, self._linear_stage_idx].clamp_min(1e-12)
            zv[:, :, self._linear_stage_idx] = zv[:, :, self._linear_stage_idx].clamp_min(1e-12)
        mu = self._mu_f64.unwrap()

        nodes, edges, lam_init, lam_term = self.build_blocks(
            wrap(y), wrap(lam), wrap(s), wrap(z), stream=cu_stream
        )
        if self._should_use_fused_ipm(nodes):
            if self._can_use_stacked_bce() and (
                eq_handler is None or eq_handler.supports_stacked_bce()
            ):
                b_sz = self._batch_size
                t_len = len(edges)
                ni_st = int(nodes[0].s.shape[1])
                stk = self.pack_stacked_ipm_inputs(nodes, edges, lam_init, lam_term)
                dx_a, du_a, dxt_a, lam_a, ds_a, dz_a, _, _ = self.run_stacked_ipm_graph_step(
                    stk,
                    s.view(b_sz, t_len, ni_st).double().contiguous(),
                    z.view(b_sz, t_len, ni_st).double().contiguous(),
                    mu,
                    mehrotra=mehrotra,
                    primal_reg=primal_reg,
                    dual_reg=dual_reg,
                    stream=cu_stream,
                )
                if eq_handler is not None:
                    eq_handler.record_stacked_solve(0.0)
                has_i = nodes[0].has_init_anchor
                has_t = nodes[t_len].has_term_anchor
                off = 1 if has_i else 0
                ns_out = [(dx_a[:, i], du_a[:, i]) for i in range(t_len)] + [(dxt_a, None)]
                ed_out = [lam_a[:, off + i] for i in range(t_len)]
                dli = lam_a[:, 0] if has_i else None
                dlt = lam_a[:, off + t_len] if has_t else None
                ds_l = [ds_a[:, i] for i in range(t_len)]
                dz_l = [dz_a[:, i] for i in range(t_len)]
                return self._pack_step(nodes, ns_out, ed_out, dli, dlt, ds_l, dz_l, s, z)
            if not self._barrier.requires_barrier_kkt_err():
                return self._solve_fused_step_impl(
                    nodes,
                    edges,
                    lam_init,
                    lam_term,
                    s,
                    z,
                    mu,
                    primal_reg=primal_reg,
                    dual_reg=dual_reg,
                    mehrotra=mehrotra,
                    eq_handler=eq_handler,
                    stream=cu_stream,
                )
        elif self._should_use_stacked_socp(nodes) and (
            eq_handler is None or eq_handler.supports_stacked_bce()
        ):
            b_sz = self._batch_size
            t_len = len(edges)
            ni_st = int(nodes[0].s.shape[1])
            stk = self.pack_stacked_ipm_inputs(nodes, edges, lam_init, lam_term)
            dx_a, du_a, dxt_a, lam_a, ds_a, dz_a, _, _ = self.run_stacked_socp_graph_step(
                stk,
                s.view(b_sz, t_len, ni_st).double().contiguous(),
                z.view(b_sz, t_len, ni_st).double().contiguous(),
                mu,
                mehrotra=mehrotra,
                primal_reg=primal_reg,
                dual_reg=dual_reg,
                stream=cu_stream,
            )
            if eq_handler is not None:
                eq_handler.record_stacked_solve(0.0)
            has_i = nodes[0].has_init_anchor
            has_t = nodes[t_len].has_term_anchor
            off = 1 if has_i else 0
            ns_out = [(dx_a[:, i], du_a[:, i]) for i in range(t_len)] + [(dxt_a, None)]
            ed_out = [lam_a[:, off + i] for i in range(t_len)]
            dli = lam_a[:, 0] if has_i else None
            dlt = lam_a[:, off + t_len] if has_t else None
            ds_l = [ds_a[:, i] for i in range(t_len)]
            dz_l = [dz_a[:, i] for i in range(t_len)]
            return self._pack_step(nodes, ns_out, ed_out, dli, dlt, ds_l, dz_l, s, z)
        stat_list = self._stationarity_per_node(nodes, edges, lam_init, lam_term)
        if self._barrier.requires_barrier_kkt_err():
            self._last_barrier_kkt_err = self._compute_barrier_kkt_err(nodes, edges, stat_list, mu)

        if mehrotra:
            rc_aff = self._build_node_rc(nodes, mu, affine=True)
            cond_aff = self._condense_nodes(nodes, stat_list, rc_aff)
            (ns_aff, _, _, _), saved_eq = eq_handler.factor_and_solve_step(
                self._backend,
                cond_aff,
                edges,
                primal_reg=primal_reg,
                dual_reg=dual_reg,
                backward_pass=bp,
            )
            ds_aff_l, dz_aff_l = self._recover_ineq_steps(nodes, ns_aff, rc_aff)
            ds_aff = unwrap(self._backend.cat(tuple(wrap(t) for t in ds_aff_l), dim=-1))
            dz_aff = unwrap(self._backend.cat(tuple(wrap(t) for t in dz_aff_l), dim=-1))
            ap_aff, ad_aff = self._combined_step_sizes(s, z, ds_aff, dz_aff)
            deg_tot = self._barrier_degree_total()
            gap = (s * z).sum(dim=1) / deg_tot
            s_aff = s + ap_aff.unsqueeze(-1) * ds_aff
            z_aff = z + ad_aff.unsqueeze(-1) * dz_aff
            if not self._has_socp():
                s_aff = s_aff.clamp_min(1e-12)
                z_aff = z_aff.clamp_min(1e-12)
            gap_aff = ((s_aff * z_aff).sum(dim=1) / deg_tot).clamp_min(0.0)
            self._last_sigma_t = ((gap_aff / gap.clamp_min(1e-12)) ** 3).clamp(0.0, 0.5)
            mu_corr = self._barrier.mehrotra_mu(gap, gap_aff)
            r_c_list = self._build_node_rc(
                nodes, mu, ds_aff_l=ds_aff_l, dz_aff_l=dz_aff_l, mu_corr=mu_corr
            )
            condensed = self._condense_nodes(nodes, stat_list, r_c_list)
            step_tuple = eq_handler.solve_step_with_factors(saved_eq, condensed, edges)
            if not self._has_socp():
                step_tuple, r_c_list = self._run_gondzio_mcc(
                    nodes,
                    edges,
                    stat_list,
                    s,
                    z,
                    mu_corr,
                    r_c_list,
                    step_tuple,
                    saved_eq,
                    eq_handler,
                    cu_stream,
                )
            node_steps, edge_dlams, dlam_init, dlam_term = step_tuple
        else:
            r_c_list = self._build_node_rc(nodes, mu)
            condensed = self._condense_nodes(nodes, stat_list, r_c_list)
            node_steps, edge_dlams, dlam_init, dlam_term = eq_handler.solve_step(
                self._backend,
                condensed,
                edges,
                primal_reg=primal_reg,
                dual_reg=dual_reg,
                backward_pass=bp,
            )
        ds_list, dz_list = self._recover_ineq_steps(nodes, node_steps, r_c_list)
        return self._pack_step(
            nodes, node_steps, edge_dlams, dlam_init, dlam_term, ds_list, dz_list, s, z
        )

    def compute_step(self, *, stream: CuteStreamLike) -> LqocStep:
        if self._constraint_handling is not None:
            ev = self.evaluate_current(stream=stream)
            kkt_norm = max(ev.max_eq_res, max(0.0, ev.max_ineq_viol), ev.max_compl)
            in_h = self._constraint_handling.inequality
            eq_h = self._constraint_handling.equality
            if isinstance(in_h, PiqpInequality):
                sigma_val = (
                    float(self._last_sigma_t.mean().item())
                    if self._last_sigma_t is not None
                    else None
                )
                primal_reg = float(in_h.primal_reg(kkt_norm, sigma=sigma_val))
                if isinstance(eq_h, PmmEquality):
                    eq_h.set_delta(in_h.param_update.delta)
                    dual_reg = float(in_h.param_update.delta)
                else:
                    dual_reg = float(eq_h.dual_reg(kkt_norm))
            else:
                primal_reg = float(in_h.primal_reg(kkt_norm))
                dual_reg = float(eq_h.dual_reg(kkt_norm))
            return self._solve_polymorphic_step(
                eq_h,
                primal_reg=primal_reg,
                dual_reg=dual_reg,
                mehrotra=self._uses_mehrotra(),
                stream=stream,
            )

        return self._solve_block_step(
            primal_reg=1e-10,
            dual_reg=1e-10,
            mehrotra=self._uses_mehrotra(),
            stream=stream,
        )


class CompositeSubBlockSolver(_BaseFormulationLqocSolver, ContractBase):
    """Multi-block coordinator dispatching ``formulation.funcs`` by declared ``solver_kind()``."""

    def __init__(
        self,
        spec: SqpIpmSpec,
        formulation: ProblemFormulation,
        *,
        backend: BlockLinalgBackend | None = None,
        default_kind: str = "hippo",
        kernel: SqpIpmKernel | None = None,
        backward_pass: BackwardPassBlockElimination | None = None,
        constraint_handlers: dict[str, Any] | None = None,
        constraint_slices: dict[str, slice] | None = None,
    ) -> None:
        self._constraint_handlers: dict[str, Any] = dict(constraint_handlers or {})
        self._constraint_slices: dict[str, slice] = dict(constraint_slices or {})
        self._eq_handlers: list[Any] = []
        self._ineq_handlers: list[tuple[str, Any]] = []
        resolved_bu: BarrierUpdate | PiqpParamUpdate | None = None
        comp_socp: list[tuple[slice, SocpConeHandling]] = []
        for name, h in self._constraint_handlers.items():
            if hasattr(h, "dual_reg"):
                self._eq_handlers.append(h)
            if hasattr(h, "primal_reg"):
                self._ineq_handlers.append((name, h))
                if isinstance(h, SocpConeHandling) and name in self._constraint_slices:
                    comp_socp.append((self._constraint_slices[name], h))
                in_bu = (
                    h.param_update
                    if isinstance(h, PiqpInequality)
                    else getattr(h, "barrier_update", None)
                )
                if isinstance(in_bu, (BarrierUpdate, PiqpParamUpdate)) and (
                    resolved_bu is None or in_bu.mcc_steps() >= resolved_bu.mcc_steps()
                ):
                    resolved_bu = in_bu
        super().__init__(
            spec,
            formulation,
            backend=backend,
            require_implicit=False,
            kernel=kernel,
            backward_pass=backward_pass,
            barrier_update=resolved_bu,
            socp_slices=comp_socp,
        )
        self._default_kind = default_kind
        self._assigned: dict[str, str] = {}
        for key, fn in formulation.funcs.items():
            if isinstance(fn, (DynamicsFunc, ImplicitDynamicsFunc, ConstraintFunc)):
                declared = fn.solver_kind()
                if declared is not None:
                    self._assigned[key] = declared
                elif isinstance(fn, ImplicitDynamicsFunc):
                    self._assigned[key] = "implicit_pdipm"
                else:
                    self._assigned[key] = default_kind
        self._has_implicit = any(v == "implicit_pdipm" for v in self._assigned.values()) or any(
            bool(h.uses_mehrotra()) for _, h in self._ineq_handlers
        )
        self._has_pmm = any(v == "pmm" for v in self._assigned.values())
        self._rho = 1e-4 if self._has_pmm else 1e-10
        self._delta = 1e-4 if self._has_pmm else 1e-10

    def assigned_kinds(self) -> dict[str, str]:
        return dict(self._assigned)

    def constraint_handlers(self) -> dict[str, Any]:
        return dict(self._constraint_handlers)

    def constraint_slices(self) -> dict[str, slice]:
        return dict(self._constraint_slices)

    def rho_vector(self) -> Any:
        return self._row_rho_vec

    def mehrotra_mask(self) -> Any:
        return self._row_mehrotra_mask

    def mcc_mask(self) -> Any:
        return self._row_mcc_mask

    def _update_slice_vectors(self, kkt_norm: float) -> tuple[float, float]:
        """Update per-row ``rho_vec``, ``mehrotra_mask``, and ``mcc_mask`` from slices."""
        primal_reg = self._rho
        dual_reg = self._delta
        if self._has_pmm:
            self._rho = max(1e-10, min(self._rho, 1e-2 * kkt_norm))
            self._delta = max(1e-10, min(self._delta, 1e-2 * kkt_norm))
            primal_reg = self._rho
            dual_reg = self._delta
        for eh in self._eq_handlers:
            dual_reg = max(dual_reg, float(eh.dual_reg(kkt_norm)))

        # Compute per-handler primal regularization.
        per_reg: list[tuple[str, Any, float]] = []
        for name, ih in self._ineq_handlers:
            r_val = float(ih.primal_reg(kkt_norm))
            per_reg.append((name, ih, r_val))
            primal_reg = max(primal_reg, r_val)

        if not self._constraint_slices or self._ni <= 0 or self._horizon <= 0:
            return primal_reg, dual_reg

        ni_stage = self._ni // max(1, self._horizon)
        if ni_stage <= 0:
            return primal_reg, dual_reg
        ref_t = self._s_f32.unwrap()
        rho_vec = ref_t.new_full((ni_stage,), 1e-10, dtype=ref_t.dtype)
        meh_mask = ref_t.new_zeros((ni_stage,), dtype=bool)
        mcc_mask = ref_t.new_zeros((ni_stage,), dtype=bool)
        for name, ih, r_val in per_reg:
            sl = self._constraint_slices.get(name)
            if sl is None:
                continue
            rho_vec[sl] = r_val
            if bool(ih.uses_mehrotra()):
                meh_mask[sl] = True
            if int(ih.mcc_steps()) > 0:
                mcc_mask[sl] = True
        self._row_rho_vec = rho_vec
        self._row_mehrotra_mask = meh_mask
        self._row_mcc_mask = mcc_mask
        return 1e-10, dual_reg

    def compute_step(self, *, stream: CuteStreamLike) -> LqocStep:
        primal_reg = self._rho
        dual_reg = self._delta
        if self._has_pmm or self._eq_handlers or self._ineq_handlers:
            ev = self.evaluate_current(stream=stream)
            kkt_norm = max(ev.max_eq_res, max(0.0, ev.max_ineq_viol), ev.max_compl)
            primal_reg, dual_reg = self._update_slice_vectors(kkt_norm)
        return self._solve_block_step(
            primal_reg=primal_reg,
            dual_reg=dual_reg,
            mehrotra=self._has_implicit,
            stream=stream,
        )


__all__ = [
    "CompositeSubBlockSolver",
    "LqocBaseState",
    "StateMigrator",
    "SubBlockSolver",
]
