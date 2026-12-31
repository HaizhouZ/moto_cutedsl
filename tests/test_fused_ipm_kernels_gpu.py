"""GPU verification and CudaGraphRunner benchmarks for fused IPM CuTeDSL kernels."""

from __future__ import annotations

from typing import Any

import pytest
import torch
from kCuteDSL.aot import AotCompiler, CudaGraphRunner, CudaStream

from moto_cutedsl.optimizers.fused import (
    AotFusedIpmCondenseKernel,
    AotFusedIpmCondenseRhsOnlyKernel,
    AotFusedIpmRecoverFtbKernel,
    AotFusedIpmStationarityKernel,
)
from moto_cutedsl.optimizers.fused.spec import FusedPipelineSpec

pytestmark = pytest.mark.xdist_group("gpu_serial")

_CONFIGS = (
    ("Go2_T8", 12, 12, 24, 8),
    ("Go2_T32", 12, 12, 24, 32),
    ("G1_T16", 24, 18, 36, 16),
)
_BATCHES = (1, 4, 32)


def _rel_err(got: torch.Tensor, ref: torch.Tensor) -> float:
    diff = (got.double() - ref.double()).abs().max().item()
    scale = max(1.0, ref.double().abs().max().item())
    return float(diff / scale)


def _make_rho(ni: int, mode: str, gen: torch.Generator) -> torch.Tensor:
    if mode == "ipm":
        return torch.zeros(ni, dtype=torch.float32, device="cuda")
    # Mixed PMM + IPM: half zero, half positive regularization.
    rho = torch.zeros(ni, dtype=torch.float32, device="cuda")
    rho[ni // 2 :] = (
        torch.rand(ni - ni // 2, dtype=torch.float32, device="cuda", generator=gen) * 0.4 + 0.01
    )
    return rho


def _ref_stationarity(
    q: torch.Tensor,
    r: torch.Tensor,
    q_term: torch.Tensor,
    j_src: torch.Tensor,
    j_dst: torch.Tensor,
    j_u: torch.Tensor,
    c_x: torch.Tensor,
    c_u: torch.Tensor,
    lam: torch.Tensor,
    lam_init: torch.Tensor,
    lam_term: torch.Tensor,
    z: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    q64, r64, qt64 = q.double(), r.double(), q_term.double()
    js64, jd64, ju64 = j_src.double(), j_dst.double(), j_u.double()
    cx64, cu64 = c_x.double(), c_u.double()
    lam64, li64, lt64, z64 = lam.double(), lam_init.double(), lam_term.double(), z.double()

    rx = q64 + torch.einsum("btji,btj->bti", js64, lam64) + torch.einsum("btki,btk->bti", cx64, z64)
    rx[:, 0, :] = rx[:, 0, :] + li64
    if q.shape[1] > 1:
        rx[:, 1:, :] = rx[:, 1:, :] + torch.einsum("btji,btj->bti", jd64[:, :-1], lam64[:, :-1])

    ru = r64 + torch.einsum("btju,btj->btu", ju64, lam64) + torch.einsum("btku,btk->btu", cu64, z64)
    rx_term = qt64 + torch.einsum("bji,bj->bi", jd64[:, -1], lam64[:, -1]) + lt64
    return rx, ru, rx_term


def _ref_condense(
    q_mat: torch.Tensor,
    r_mat: torch.Tensor,
    m_mat: torch.Tensor,
    rx: torch.Tensor,
    ru: torch.Tensor,
    c_x: torch.Tensor,
    c_u: torch.Tensor,
    s: torch.Tensor,
    z: torch.Tensor,
    c_ineq: torch.Tensor,
    r_c: torch.Tensor,
    rho_vec: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    cx64, cu64 = c_x.double(), c_u.double()
    s64, z64, ci64, rc64 = s.double(), z.double(), c_ineq.double(), r_c.double()
    rho64 = rho_vec.double()[None, None, :]

    denom = s64 + rho64 * z64
    sigma = z64 / denom
    rhs = (z64 * (ci64 + s64) - rc64) / denom

    q_eff_mat = q_mat.double() + torch.einsum("btki,btk,btkj->btij", cx64, sigma, cx64)
    r_eff_mat = r_mat.double() + torch.einsum("btku,btk,btkv->btuv", cu64, sigma, cu64)
    m_eff_mat = m_mat.double() + torch.einsum("btki,btk,btku->btiu", cx64, sigma, cu64)
    q_eff = rx.double() + torch.einsum("btki,btk->bti", cx64, rhs)
    r_eff = ru.double() + torch.einsum("btku,btk->btu", cu64, rhs)
    return q_eff_mat, r_eff_mat, m_eff_mat, q_eff, r_eff


def _ref_recover_ftb(
    dx: torch.Tensor,
    du: torch.Tensor,
    c_x: torch.Tensor,
    c_u: torch.Tensor,
    s: torch.Tensor,
    z: torch.Tensor,
    c_ineq: torch.Tensor,
    r_c: torch.Tensor,
    rho_vec: torch.Tensor,
    tau: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    dx64, du64 = dx.double(), du.double()
    cx64, cu64 = c_x.double(), c_u.double()
    s64, z64, ci64, rc64 = s.double(), z.double(), c_ineq.double(), r_c.double()
    rho64 = rho_vec.double()[None, None, :]

    ds = (
        -(ci64 + s64)
        - torch.einsum("btki,bti->btk", cx64, dx64)
        - torch.einsum("btku,btu->btk", cu64, du64)
    )
    dz = (-rc64 - z64 * ds) / (s64 + rho64 * z64)

    inf = torch.full_like(ds, float("inf"))
    cand_p = torch.where(ds < 0.0, (-tau * s64) / ds, inf)
    cand_d = torch.where(dz < 0.0, (-tau * z64) / dz, inf)
    alpha_p = torch.clamp(cand_p.flatten(1).min(dim=1).values, max=1.0)
    alpha_d = torch.clamp(cand_d.flatten(1).min(dim=1).values, max=1.0)
    return ds, dz, alpha_p, alpha_d


def _bench_graph_ms(runner: CudaGraphRunner, stream: CudaStream, iters: int = 200) -> float:
    torch.cuda.synchronize()
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    ext = torch.cuda.ExternalStream(stream.handle)
    with torch.cuda.stream(ext):
        for _ in range(20):
            runner.replay()
        start.record(ext)
        for _ in range(iters):
            runner.replay()
        end.record(ext)
    torch.cuda.synchronize()
    return float(start.elapsed_time(end) / iters)


@pytest.fixture(scope="module")
def aot_ipm_kernels() -> tuple[Any, Any, Any, Any]:
    if not torch.cuda.is_available():
        return (None, None, None, None)
    compiler = AotCompiler()
    spec = FusedPipelineSpec()
    return (
        compiler.compile(AotFusedIpmStationarityKernel(spec)),
        compiler.compile(AotFusedIpmCondenseKernel(spec)),
        compiler.compile(AotFusedIpmCondenseRhsOnlyKernel(spec)),
        compiler.compile(AotFusedIpmRecoverFtbKernel(spec)),
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(("name", "nx", "nu", "ni", "horizon"), _CONFIGS)
@pytest.mark.parametrize("batch", _BATCHES)
@pytest.mark.parametrize("rho_mode", ["ipm", "mixed_pmm"])
def test_fused_ipm_kernels_accuracy_vs_fp64(
    aot_ipm_kernels: tuple[Any, Any, Any, Any],
    name: str,
    nx: int,
    nu: int,
    ni: int,
    horizon: int,
    batch: int,
    rho_mode: str,
) -> None:
    k_stat, k_cond, k_rhs, k_rec = aot_ipm_kernels
    stream = CudaStream.create()
    with torch.cuda.stream(torch.cuda.ExternalStream(stream.handle)):
        gen = torch.Generator(device="cuda").manual_seed(42 + batch * 17 + horizon)

        def randn(*shape: int) -> torch.Tensor:
            return torch.randn(shape, dtype=torch.float32, device="cuda", generator=gen)

        q = randn(batch, horizon, nx)
        r = randn(batch, horizon, nu)
        q_term = randn(batch, nx)
        j_src = randn(batch, horizon, nx, nx) * 0.5
        j_dst = randn(batch, horizon, nx, nx) * 0.5
        j_u = randn(batch, horizon, nx, nu) * 0.5
        c_x = randn(batch, horizon, ni, nx) * 0.5
        c_u = randn(batch, horizon, ni, nu) * 0.5
        lam = randn(batch, horizon, nx)
        lam_init = randn(batch, nx)
        lam_term = randn(batch, nx)
        z = (
            torch.rand((batch, horizon, ni), dtype=torch.float32, device="cuda", generator=gen)
            + 0.1
        )
        s = (
            torch.rand((batch, horizon, ni), dtype=torch.float32, device="cuda", generator=gen)
            + 0.1
        )
        c_ineq = randn(batch, horizon, ni) * 0.5
        r_c = randn(batch, horizon, ni) * 0.5
        rho_vec = _make_rho(ni, rho_mode, gen)

        q_mat = randn(batch, horizon, nx, nx)
        q_mat = 0.5 * (q_mat + q_mat.transpose(-1, -2))
        r_mat = randn(batch, horizon, nu, nu)
        r_mat = 0.5 * (r_mat + r_mat.transpose(-1, -2))
        m_mat = randn(batch, horizon, nx, nu)
        dx = randn(batch, horizon, nx)
        du = randn(batch, horizon, nu)
        tau = 0.995
        tau_buf = torch.tensor([tau], dtype=torch.float32, device="cuda")

        # 1. Stationarity
        rx = torch.empty_like(q)
        ru = torch.empty_like(r)
        rx_term = torch.empty_like(q_term)
        k_stat(
            q,
            r,
            q_term,
            j_src,
            j_dst,
            j_u,
            c_x,
            c_u,
            lam,
            lam_init,
            lam_term,
            z,
            rx,
            ru,
            rx_term,
            stream=stream,
        )
        # 2. Full condense
        q_eff_mat = torch.empty_like(q_mat)
        r_eff_mat = torch.empty_like(r_mat)
        m_eff_mat = torch.empty_like(m_mat)
        q_eff = torch.empty_like(rx)
        r_eff = torch.empty_like(ru)
        k_cond(
            q_mat,
            r_mat,
            m_mat,
            rx,
            ru,
            c_x,
            c_u,
            s,
            z,
            c_ineq,
            r_c,
            rho_vec,
            q_eff_mat,
            r_eff_mat,
            m_eff_mat,
            q_eff,
            r_eff,
            stream=stream,
        )
        # 3. RHS-only condense
        q_eff_ro = torch.empty_like(rx)
        r_eff_ro = torch.empty_like(ru)
        k_rhs(rx, ru, c_x, c_u, s, z, c_ineq, r_c, rho_vec, q_eff_ro, r_eff_ro, stream=stream)
        # 4. Recover + FTB
        ds = torch.empty_like(s)
        dz = torch.empty_like(z)
        alpha_p = torch.empty(batch, dtype=torch.float32, device="cuda")
        alpha_d = torch.empty(batch, dtype=torch.float32, device="cuda")
        k_rec(
            dx,
            du,
            c_x,
            c_u,
            s,
            z,
            c_ineq,
            r_c,
            rho_vec,
            tau_buf,
            ds,
            dz,
            alpha_p,
            alpha_d,
            stream=stream,
        )
        torch.cuda.synchronize()

        ref_rx, ref_ru, ref_rxt = _ref_stationarity(
            q, r, q_term, j_src, j_dst, j_u, c_x, c_u, lam, lam_init, lam_term, z
        )
        ref_qem, ref_rem, ref_mem, ref_qe, ref_re = _ref_condense(
            q_mat, r_mat, m_mat, ref_rx, ref_ru, c_x, c_u, s, z, c_ineq, r_c, rho_vec
        )
        ref_ds, ref_dz, ref_ap, ref_ad = _ref_recover_ftb(
            dx, du, c_x, c_u, s, z, c_ineq, r_c, rho_vec, tau
        )

        errs = {
            "rx": _rel_err(rx, ref_rx),
            "ru": _rel_err(ru, ref_ru),
            "rx_term": _rel_err(rx_term, ref_rxt),
            "Q_eff": _rel_err(q_eff_mat, ref_qem),
            "R_eff": _rel_err(r_eff_mat, ref_rem),
            "M_eff": _rel_err(m_eff_mat, ref_mem),
            "q_eff": _rel_err(q_eff, ref_qe),
            "r_eff": _rel_err(r_eff, ref_re),
            "q_eff_ro": _rel_err(q_eff_ro, ref_qe),
            "r_eff_ro": _rel_err(r_eff_ro, ref_re),
            "ds": _rel_err(ds, ref_ds),
            "dz": _rel_err(dz, ref_dz),
            "alpha_p": _rel_err(alpha_p, ref_ap),
            "alpha_d": _rel_err(alpha_d, ref_ad),
        }
        for k_name, err in errs.items():
            assert err < 1e-4, f"{name} B={batch} rho={rho_mode} {k_name} rel_err={err:.3e}"
        worst_name, worst_err = max(errs.items(), key=lambda item: item[1])
        print(
            f"  [acc] {name:7s} B={batch:2d} rho={rho_mode:9s} worst={worst_name} ({worst_err:.2e})"
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_fused_ipm_max_dims_and_alpha_clamp(
    aot_ipm_kernels: tuple[Any, Any, Any, Any],
) -> None:
    """Exercise max dims (nx=64, nu=64, ni=128) general condense path and alpha=1.0 clamp."""
    k_stat, k_cond, k_rhs, k_rec = aot_ipm_kernels
    stream = CudaStream.create()
    with torch.cuda.stream(torch.cuda.ExternalStream(stream.handle)):
        gen = torch.Generator(device="cuda").manual_seed(99)

        batch, horizon, nx, nu, ni = 2, 2, 64, 64, 128

        def randn(*shape: int) -> torch.Tensor:
            return torch.randn(shape, dtype=torch.float32, device="cuda", generator=gen)

        q = randn(batch, horizon, nx)
        r = randn(batch, horizon, nu)
        q_term = randn(batch, nx)
        j_src = randn(batch, horizon, nx, nx) * 0.25
        j_dst = randn(batch, horizon, nx, nx) * 0.25
        j_u = randn(batch, horizon, nx, nu) * 0.25
        c_x = randn(batch, horizon, ni, nx) * 0.25
        c_u = randn(batch, horizon, ni, nu) * 0.25
        lam = randn(batch, horizon, nx)
        lam_init = randn(batch, nx)
        lam_term = randn(batch, nx)
        z = (
            torch.rand((batch, horizon, ni), dtype=torch.float32, device="cuda", generator=gen)
            + 0.5
        )
        s = (
            torch.rand((batch, horizon, ni), dtype=torch.float32, device="cuda", generator=gen)
            + 0.5
        )
        # Force strictly positive ds and dz so alpha_p == alpha_d == 1.0 exactly.
        c_ineq = -(s + 1.0)
        r_c = -(z * 2.0 + 1.0)
        dx = torch.zeros((batch, horizon, nx), dtype=torch.float32, device="cuda")
        du = torch.zeros((batch, horizon, nu), dtype=torch.float32, device="cuda")
        rho_vec = _make_rho(ni, "mixed_pmm", gen)
        q_mat = randn(batch, horizon, nx, nx)
        r_mat = randn(batch, horizon, nu, nu)
        m_mat = randn(batch, horizon, nx, nu)
        tau_buf = torch.tensor([0.995], dtype=torch.float32, device="cuda")

        rx = torch.empty_like(q)
        ru = torch.empty_like(r)
        rx_term = torch.empty_like(q_term)
        k_stat(
            q,
            r,
            q_term,
            j_src,
            j_dst,
            j_u,
            c_x,
            c_u,
            lam,
            lam_init,
            lam_term,
            z,
            rx,
            ru,
            rx_term,
            stream=stream,
        )
        q_eff_mat = torch.empty_like(q_mat)
        r_eff_mat = torch.empty_like(r_mat)
        m_eff_mat = torch.empty_like(m_mat)
        q_eff = torch.empty_like(rx)
        r_eff = torch.empty_like(ru)
        k_cond(
            q_mat,
            r_mat,
            m_mat,
            rx,
            ru,
            c_x,
            c_u,
            s,
            z,
            c_ineq,
            r_c,
            rho_vec,
            q_eff_mat,
            r_eff_mat,
            m_eff_mat,
            q_eff,
            r_eff,
            stream=stream,
        )
        q_eff_ro = torch.empty_like(rx)
        r_eff_ro = torch.empty_like(ru)
        k_rhs(rx, ru, c_x, c_u, s, z, c_ineq, r_c, rho_vec, q_eff_ro, r_eff_ro, stream=stream)
        ds = torch.empty_like(s)
        dz = torch.empty_like(z)
        alpha_p = torch.empty(batch, dtype=torch.float32, device="cuda")
        alpha_d = torch.empty(batch, dtype=torch.float32, device="cuda")
        k_rec(
            dx,
            du,
            c_x,
            c_u,
            s,
            z,
            c_ineq,
            r_c,
            rho_vec,
            tau_buf,
            ds,
            dz,
            alpha_p,
            alpha_d,
            stream=stream,
        )
        torch.cuda.synchronize()

        ref_rx, ref_ru, ref_rxt = _ref_stationarity(
            q, r, q_term, j_src, j_dst, j_u, c_x, c_u, lam, lam_init, lam_term, z
        )
        ref_qem, ref_rem, ref_mem, ref_qe, ref_re = _ref_condense(
            q_mat, r_mat, m_mat, ref_rx, ref_ru, c_x, c_u, s, z, c_ineq, r_c, rho_vec
        )
        ref_ds, ref_dz, ref_ap, ref_ad = _ref_recover_ftb(
            dx, du, c_x, c_u, s, z, c_ineq, r_c, rho_vec, 0.995
        )

        assert _rel_err(rx, ref_rx) < 1e-4
        assert _rel_err(ru, ref_ru) < 1e-4
        assert _rel_err(rx_term, ref_rxt) < 1e-4
        assert _rel_err(q_eff_mat, ref_qem) < 1e-4
        assert _rel_err(r_eff_mat, ref_rem) < 1e-4
        assert _rel_err(m_eff_mat, ref_mem) < 1e-4
        assert _rel_err(q_eff, ref_qe) < 1e-4
        assert _rel_err(r_eff, ref_re) < 1e-4
        assert _rel_err(q_eff_ro, ref_qe) < 1e-4
        assert _rel_err(r_eff_ro, ref_re) < 1e-4
        assert _rel_err(ds, ref_ds) < 1e-4
        assert _rel_err(dz, ref_dz) < 1e-4
        assert _rel_err(alpha_p, ref_ap) < 1e-6
        assert _rel_err(alpha_d, ref_ad) < 1e-6
        assert torch.all(alpha_p == 1.0)
        assert torch.all(alpha_d == 1.0)


def _run_graph_case(
    aot_ipm_kernels: tuple[Any, Any, Any, Any],
    stream: CudaStream,
    name: str,
    nx: int,
    nu: int,
    ni: int,
    horizon: int,
    batch: int,
) -> None:
    k_stat, k_cond, k_rhs, k_rec = aot_ipm_kernels
    gen = torch.Generator(device="cuda").manual_seed(7 + batch)

    def randn(*shape: int) -> torch.Tensor:
        return torch.randn(shape, dtype=torch.float32, device="cuda", generator=gen)

    q = randn(batch, horizon, nx)
    r = randn(batch, horizon, nu)
    q_term = randn(batch, nx)
    j_src = randn(batch, horizon, nx, nx) * 0.5
    j_dst = randn(batch, horizon, nx, nx) * 0.5
    j_u = randn(batch, horizon, nx, nu) * 0.5
    c_x = randn(batch, horizon, ni, nx) * 0.5
    c_u = randn(batch, horizon, ni, nu) * 0.5
    lam = randn(batch, horizon, nx)
    lam_init = randn(batch, nx)
    lam_term = randn(batch, nx)
    z = torch.rand((batch, horizon, ni), dtype=torch.float32, device="cuda", generator=gen) + 0.1
    s = torch.rand((batch, horizon, ni), dtype=torch.float32, device="cuda", generator=gen) + 0.1
    c_ineq = randn(batch, horizon, ni) * 0.5
    r_c = randn(batch, horizon, ni) * 0.5
    rho_vec = _make_rho(ni, "mixed_pmm", gen)
    q_mat = randn(batch, horizon, nx, nx)
    r_mat = randn(batch, horizon, nu, nu)
    m_mat = randn(batch, horizon, nx, nu)
    dx = randn(batch, horizon, nx)
    du = randn(batch, horizon, nu)
    tau_buf = torch.tensor([0.995], dtype=torch.float32, device="cuda")

    rx = torch.empty_like(q)
    ru = torch.empty_like(r)
    rx_term = torch.empty_like(q_term)
    q_eff_mat = torch.empty_like(q_mat)
    r_eff_mat = torch.empty_like(r_mat)
    m_eff_mat = torch.empty_like(m_mat)
    q_eff = torch.empty_like(rx)
    r_eff = torch.empty_like(ru)
    q_eff_ro = torch.empty_like(rx)
    r_eff_ro = torch.empty_like(ru)
    ds = torch.empty_like(s)
    dz = torch.empty_like(z)
    alpha_p = torch.empty(batch, dtype=torch.float32, device="cuda")
    alpha_d = torch.empty(batch, dtype=torch.float32, device="cuda")

    r_stat = CudaGraphRunner(stream=stream)
    r_stat.capture(
        lambda _s=None: k_stat(
            q,
            r,
            q_term,
            j_src,
            j_dst,
            j_u,
            c_x,
            c_u,
            lam,
            lam_init,
            lam_term,
            z,
            rx,
            ru,
            rx_term,
            stream=stream,
        )
    )
    r_cond = CudaGraphRunner(stream=stream)
    r_cond.capture(
        lambda _s=None: k_cond(
            q_mat,
            r_mat,
            m_mat,
            rx,
            ru,
            c_x,
            c_u,
            s,
            z,
            c_ineq,
            r_c,
            rho_vec,
            q_eff_mat,
            r_eff_mat,
            m_eff_mat,
            q_eff,
            r_eff,
            stream=stream,
        )
    )
    r_rhs = CudaGraphRunner(stream=stream)
    r_rhs.capture(
        lambda _s=None: k_rhs(
            rx, ru, c_x, c_u, s, z, c_ineq, r_c, rho_vec, q_eff_ro, r_eff_ro, stream=stream
        )
    )
    r_rec = CudaGraphRunner(stream=stream)
    r_rec.capture(
        lambda _s=None: k_rec(
            dx,
            du,
            c_x,
            c_u,
            s,
            z,
            c_ineq,
            r_c,
            rho_vec,
            tau_buf,
            ds,
            dz,
            alpha_p,
            alpha_d,
            stream=stream,
        )
    )

    t_stat = _bench_graph_ms(r_stat, stream)
    t_cond = _bench_graph_ms(r_cond, stream)
    t_rhs = _bench_graph_ms(r_rhs, stream)
    t_rec = _bench_graph_ms(r_rec, stream)
    print(
        f"  {name} B={batch:2d} | stat={t_stat:.4f} ms | condense={t_cond:.4f} ms "
        f"| rhs_only={t_rhs:.4f} ms | recover_ftb={t_rec:.4f} ms"
    )

    # Spot-check post-replay accuracy against FP64 reference.
    ref_rx, ref_ru, ref_rxt = _ref_stationarity(
        q, r, q_term, j_src, j_dst, j_u, c_x, c_u, lam, lam_init, lam_term, z
    )
    ref_qem, ref_rem, ref_mem, ref_qe, ref_re = _ref_condense(
        q_mat, r_mat, m_mat, ref_rx, ref_ru, c_x, c_u, s, z, c_ineq, r_c, rho_vec
    )
    ref_ds, ref_dz, ref_ap, ref_ad = _ref_recover_ftb(
        dx, du, c_x, c_u, s, z, c_ineq, r_c, rho_vec, 0.995
    )
    assert _rel_err(rx, ref_rx) < 1e-4
    assert _rel_err(ru, ref_ru) < 1e-4
    assert _rel_err(rx_term, ref_rxt) < 1e-4
    assert _rel_err(q_eff_mat, ref_qem) < 1e-4
    assert _rel_err(r_eff_mat, ref_rem) < 1e-4
    assert _rel_err(m_eff_mat, ref_mem) < 1e-4
    assert _rel_err(q_eff, ref_qe) < 1e-4
    assert _rel_err(r_eff, ref_re) < 1e-4
    assert _rel_err(q_eff_ro, ref_qe) < 1e-4
    assert _rel_err(r_eff_ro, ref_re) < 1e-4
    assert _rel_err(ds, ref_ds) < 1e-4
    assert _rel_err(dz, ref_dz) < 1e-4
    assert _rel_err(alpha_p, ref_ap) < 1e-4
    assert _rel_err(alpha_d, ref_ad) < 1e-4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_fused_ipm_cuda_graph_capture_and_benchmark(
    aot_ipm_kernels: tuple[Any, Any, Any, Any],
) -> None:
    """Verify CudaGraphRunner capture/replay (SYNCS=0) & report RTX 4090 latencies."""
    stream = CudaStream.create()
    with torch.cuda.stream(torch.cuda.ExternalStream(stream.handle)):
        print("\n[RTX 4090 CudaGraphRunner Standalone Fused IPM Kernel Latencies (ms)]")
        for name, nx, nu, ni, horizon in (("Go2_T32", 12, 12, 24, 32), ("G1_T16", 24, 18, 36, 16)):
            for batch in _BATCHES:
                _run_graph_case(aot_ipm_kernels, stream, name, nx, nu, ni, horizon, batch)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_aot_symmetric_ldlt_f64_and_unified_ipm_convergence() -> None:
    """Verify AotSymmetricLdltF64Kernel (< 1e-12) and unified stacked AOT IPM convergence."""
    from kCuteDSL.aot import AotCompiler
    from tests.test_friction_cone_ipm_gpu import build_friction_cone_formulation
    from tests.torch_backend import TorchCudaBlockLinalgBackend

    from moto_cutedsl import (
        ConstraintHandlingSpec,
        FilterLineSearchGlobalization,
        GondzioBarrier,
        LqOptimizer,
        MehrotraBarrier,
    )
    from moto_cutedsl.backward_pass import BlockCyclicElimination
    from moto_cutedsl.optimizers.fused import (
        AotSymmetricLdltF64Kernel,
        FusedPipelineSpec,
    )
    from moto_cutedsl.optimizers.sqp import SqpIpmSpec

    compiler = AotCompiler()
    art = compiler.compile(AotSymmetricLdltF64Kernel(FusedPipelineSpec()))
    stream = CudaStream.create()
    with torch.cuda.stream(torch.cuda.ExternalStream(stream.handle)):
        gen = torch.Generator(device="cuda").manual_seed(77)
        for bt, n_dim, k_rhs in ((256, 24, 73), (512, 42, 91)):
            raw = torch.randn((bt, n_dim, n_dim), dtype=torch.float64, device="cuda", generator=gen)
            a_mat = raw @ raw.transpose(-1, -2) + 2.0 * torch.eye(
                n_dim, dtype=torch.float64, device="cuda"
            )
            b_mat = torch.randn(
                (bt, n_dim, k_rhs), dtype=torch.float64, device="cuda", generator=gen
            )
            out = torch.empty_like(b_mat)
            art(a_mat, b_mat, out, stream=stream)
            ref = torch.linalg.solve(a_mat, b_mat)
            torch.cuda.synchronize()
            rel = float(((out - ref).abs() / ref.abs().clamp_min(1.0)).max().item())
            assert rel < 1e-12, f"AotSymmetricLdltF64Kernel rel_err={rel:.2e}"

    for horizon, nx, n_feet, n_tau in ((8, 12, 2, 6), (32, 12, 2, 6), (16, 24, 2, 12)):
        for bu in (MehrotraBarrier(), GondzioBarrier(max_corrections=2)):
            form, nu, ni = build_friction_cone_formulation(
                batch_size=32, horizon=horizon, nx=nx, n_feet=n_feet, n_tau=n_tau
            )
            spec = SqpIpmSpec(
                batch_size=32,
                horizon=horizon,
                state_dim=nx,
                input_dim=nu,
                eq_dim=horizon * nx,
                ineq_dim=horizon * ni,
                max_sqp_iters=60,
                mu_init=0.5,
                eq_tol=1e-5,
                ineq_tol=1e-5,
                stat_tol=1e-4,
            )
            bk = TorchCudaBlockLinalgBackend()
            bp = BlockCyclicElimination(bk, precision_mode="mixed_fp32_ir", ir_iters=1)
            opt = LqOptimizer(
                spec,
                form,
                backend=bk,
                constraint_handling=ConstraintHandlingSpec.implicit_pdipm(barrier=bu),
                globalization=FilterLineSearchGlobalization(),
                backward_pass=bp,
            )
            res = opt.solve()
            assert res.is_converged(), f"unified AOT failed: {res.metrics}"
            assert res.metrics.max_eq_res <= 1e-5
            assert res.metrics.max_ineq_viol <= 1e-5
            assert res.metrics.max_compl <= 1e-4
            assert res.metrics.max_stat_res <= 1e-4


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_g1_29dof_tiny_mpc_and_hardware_dispatch_gpu() -> None:
    """Verify g1_29dof (ny=99 SmemLdltNarrow), tiny_mpc (PersistentBcr), and HardwareSpec plan."""
    from moto_cutedsl import (
        FactorGraph,
        FilterLineSearchGlobalization,
        HardwareSpec,
        ImplicitIpm,
        MehrotraBarrier,
        NullSpaceProjection,
        SolverConfig,
    )
    from moto_cutedsl.backward_pass import BlockCyclicElimination
    from moto_cutedsl.optimizers.fused import ScheduleOptimizer

    dev = torch.device("cuda")
    cfg = SolverConfig(
        tol=1e-5,
        eq_tol=1e-5,
        stat_tol=1e-4,
        max_iters=40,
        globalization=FilterLineSearchGlobalization(),
    )

    # 1. g1_29dof constrained OCP (nx=70, nu=29, ny=99 > 64 -> AotSmemLdltNarrowKernel + IR)
    b1, t1, nx1, nu1 = 2, 8, 70, 29
    dt1 = 0.02
    a1 = torch.eye(nx1, dtype=torch.float64, device=dev)
    for i in range(nu1):
        a1[i, 35 + i] = dt1
    b1_mat = torch.zeros((nx1, nu1), dtype=torch.float64, device=dev)
    for j in range(nu1):
        b1_mat[35 + j, j] = dt1 * 0.5
    q1 = torch.eye(nx1, dtype=torch.float64, device=dev) * 2.0
    r1 = torch.eye(nu1, dtype=torch.float64, device=dev) * 0.2
    x0_1 = torch.zeros((b1, nx1), dtype=torch.float64, device=dev)
    x0_1[:, :3] = 0.05
    c_u1 = torch.cat(
        (
            torch.eye(18, nu1, dtype=torch.float64, device=dev),
            -torch.eye(18, nu1, dtype=torch.float64, device=dev),
        ),
        dim=0,
    )
    d_u1 = torch.full((36,), -1.5, dtype=torch.float64, device=dev)

    g1 = FactorGraph("g1_29dof_ipm", batch_size=b1)
    xs1 = g1.syms("x", t1 + 1, nx1)
    us1 = g1.syms("u", t1, nu1)
    g1.minimize(
        0.5 * (xs1[:-1].T @ q1 @ xs1[:-1])
        + 0.5 * (us1.T @ r1 @ us1)
        + 0.5 * (xs1[-1].T @ q1 @ xs1[-1])
    )
    g1.subject_to(xs1[0] == x0_1, name="init")
    g1.subject_to(
        a1 @ xs1[:-1] + b1_mat @ us1 - xs1[1:] == 0,
        handling=NullSpaceProjection(),
        name="dyn",
    )
    g1.subject_to(
        c_u1 @ us1 + d_u1 <= 0.0,
        handling=ImplicitIpm(barrier=MehrotraBarrier()),
        name="tau",
    )
    hw_default = HardwareSpec()
    comp1 = g1.compile(config=cfg, hw=hw_default)
    assert comp1.plan == ScheduleOptimizer.plan_dispatch(
        b1, horizon=t1, nx=nx1, nu=nu1, dtype="float32", hw=hw_default
    )
    sol1 = comp1.solve()
    assert sol1.converged, (
        f"g1_29dof failed: it={sol1.iterations} eq={sol1.max_eq_residual:.2e} "
        f"compl={sol1.max_compl_residual:.2e} stat={sol1.max_stat_residual:.2e}"
    )

    # 2. tiny_mpc constrained OCP (nx=4, nu=2, T=16, m*nx^2 <= 2048 -> AotPersistentBcrKernel)
    b2, t2, nx2, nu2 = 4, 16, 4, 2
    a2 = torch.eye(nx2, dtype=torch.float64, device=dev)
    a2[0, 2] = 0.05
    a2[1, 3] = 0.05
    b2_mat = torch.zeros((nx2, nu2), dtype=torch.float64, device=dev)
    b2_mat[2, 0] = 0.05
    b2_mat[3, 1] = 0.05
    q2 = torch.eye(nx2, dtype=torch.float64, device=dev) * 4.0
    r2 = torch.eye(nu2, dtype=torch.float64, device=dev) * 0.1
    x0_2 = torch.tensor([[0.4, -0.3, 0.0, 0.0]], dtype=torch.float64, device=dev).expand(b2, nx2)
    c_u2 = torch.cat(
        (
            torch.eye(nu2, dtype=torch.float64, device=dev),
            -torch.eye(nu2, dtype=torch.float64, device=dev),
        ),
        dim=0,
    )
    d_u2 = torch.full((2 * nu2,), -2.0, dtype=torch.float64, device=dev)

    g2 = FactorGraph("tiny_mpc_pbcr", batch_size=b2)
    xs2 = g2.syms("x", t2 + 1, nx2)
    us2 = g2.syms("u", t2, nu2)
    g2.minimize(
        0.5 * (xs2[:-1].T @ q2 @ xs2[:-1])
        + 0.5 * (us2.T @ r2 @ us2)
        + 0.5 * (xs2[-1].T @ q2 @ xs2[-1])
    )
    g2.subject_to(xs2[0] == x0_2, name="init")
    g2.subject_to(
        a2 @ xs2[:-1] + b2_mat @ us2 - xs2[1:] == 0,
        handling=NullSpaceProjection(),
        name="dyn",
    )
    g2.subject_to(
        c_u2 @ us2 + d_u2 <= 0.0,
        handling=ImplicitIpm(barrier=MehrotraBarrier()),
        name="u_box",
    )
    comp2: Any = g2.compile(config=cfg, hw=hw_default)
    assert comp2.plan == ScheduleOptimizer.plan_dispatch(
        b2, horizon=t2, nx=nx2, nu=nu2, dtype="float32", hw=hw_default
    )
    pbcr_hits = [0]
    orig_make = comp2.solver.make_aot_hardware_runners

    def _spy_make(stream_box: dict[str, Any]) -> dict[str, Any]:
        runners = orig_make(stream_box)
        orig_pbcr = runners["pbcr_f32"]

        def _spy_pbcr(d: Any, l_m: Any, u_m: Any, r_v: Any) -> Any:
            pbcr_hits[0] += 1
            return orig_pbcr(d, l_m, u_m, r_v)

        runners["pbcr_f32"] = _spy_pbcr
        return runners

    comp2.solver.make_aot_hardware_runners = _spy_make
    sol2 = comp2.solve()
    assert sol2.converged, (
        f"tiny_mpc failed: it={sol2.iterations} eq={sol2.max_eq_residual:.2e} "
        f"compl={sol2.max_compl_residual:.2e} stat={sol2.max_stat_residual:.2e}"
    )
    assert pbcr_hits[0] > 0, "Expected AotPersistentBcrKernel (pbcr_f32) to be dispatched"
    assert BlockCyclicElimination._persistent_bcr_runner is None  # pyright: ignore[reportPrivateUsage]

    # 3. Alternate HardwareSpec propagates directly into CompiledConstrainedGraph.plan
    hw_small = HardwareSpec(sms=40, max_smem_optin=48 * 1024, device_name="SmallGPU")
    comp_small = g2.compile(config=cfg, hw=hw_small)
    assert comp_small.plan == ScheduleOptimizer.plan_dispatch(
        b2, horizon=t2, nx=nx2, nu=nu2, dtype="float32", hw=hw_small
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_unified_factor_reuse_and_kkt_ir_kernels_gpu() -> None:
    """Verify numerical parity of all 17 unified factor-reuse, Schur, RHS, and KKT-IR kernels."""
    from kCuteDSL.aot import AotCompiler, CudaStream

    from moto_cutedsl.optimizers.fused import (
        AotBceAssembleRhsF32Kernel,
        AotBceAssembleRhsF64Kernel,
        AotBceRecoverPrimalF32Kernel,
        AotBceRecoverPrimalF64Kernel,
        AotFusedSchurScatterF64Kernel,
        AotKktResidualF64Kernel,
        AotSmemBucketFactorF64Kernel,
        AotSmemBucketFactorNarrowKernel,
        AotSmemBucketFactorWideKernel,
        AotSmemLdltFactorF32Kernel,
        AotSmemLdltRhsOnlyF32Kernel,
        AotSymmetricLdltFactorF64Kernel,
        AotSymmetricLdltRhsOnlyF64Kernel,
        AotTwistedBtFactorF64Kernel,
        AotTwistedBtFactorKernel,
        AotTwistedBtRhsOnlyF64Kernel,
        AotTwistedBtRhsOnlyKernel,
    )

    dev = torch.device("cuda")
    st = CudaStream.current()
    comp = AotCompiler()
    torch.manual_seed(7)

    # 1. FP64 bucket factor, Schur scatter, RHS assembly, primal recovery & LDLT RHS-only
    bsz, h_len, nx, nu = 4, 8, 12, 12
    bt, na, kr, m_len = bsz * h_len, nx + nu, 1 + 2 * nx, h_len + 1
    npk = na * (na + 1) // 2
    q_b = torch.randn(bt, nx, nx, dtype=torch.float64, device=dev)
    q_b = q_b @ q_b.transpose(-1, -2) + 2.0 * torch.eye(nx, dtype=torch.float64, device=dev)
    r_b = torch.randn(bt, nu, nu, dtype=torch.float64, device=dev)
    r_b = r_b @ r_b.transpose(-1, -2) + 2.0 * torch.eye(nu, dtype=torch.float64, device=dev)
    m_b = torch.randn(bt, nx, nu, dtype=torch.float64, device=dev) * 0.1
    g_x = torch.randn(bt, nx, dtype=torch.float64, device=dev)
    g_u = torch.randn(bt, nu, dtype=torch.float64, device=dev)
    e_in = torch.randn(bt, nx, nx, dtype=torch.float64, device=dev)
    jsrc = torch.randn(bt, nx, nx, dtype=torch.float64, device=dev)
    ju = torch.randn(bt, nx, nu, dtype=torch.float64, device=dev)

    h_full = torch.cat(
        (torch.cat((q_b, m_b), dim=-1), torch.cat((m_b.transpose(-1, -2), r_b), dim=-1)),
        dim=-2,
    )
    g_s = torch.cat((g_x, g_u), dim=-1)
    e_in_s = torch.cat((e_in, torch.zeros(bt, nx, nu, dtype=torch.float64, device=dev)), dim=-1)
    e_out_s = torch.cat((jsrc, ju), dim=-1)
    rhs_s = torch.cat((g_s.unsqueeze(-1), e_in_s.transpose(-1, -2), e_out_s.transpose(-1, -2)), -1)
    sol_ref64 = torch.linalg.solve(h_full, rhs_s)

    sol64 = torch.empty(bt, na, kr, dtype=torch.float64, device=dev)
    ld64 = torch.empty(bt, npk, dtype=torch.float64, device=dev)
    id64 = torch.empty(bt, na, dtype=torch.float64, device=dev)
    art_bkt64 = comp.compile(
        AotSmemBucketFactorF64Kernel(AotSmemBucketFactorF64Kernel.default_spec())
    )
    art_bkt64(q_b, r_b, m_b, g_x, g_u, e_in, jsrc, ju, sol64, ld64, id64, stream=st)
    assert float((sol64 - sol_ref64).abs().max().item()) < 1e-12

    g_new = torch.randn(bt, na, dtype=torch.float64, device=dev)
    sol_rhs64 = torch.empty(bt, na, dtype=torch.float64, device=dev)
    art_rhs64 = comp.compile(
        AotSymmetricLdltRhsOnlyF64Kernel(AotSymmetricLdltRhsOnlyF64Kernel.default_spec())
    )
    art_rhs64(ld64, id64, g_new, sol_rhs64, stream=st)
    assert (
        float((sol_rhs64 - torch.linalg.solve(h_full, g_new.unsqueeze(-1)).squeeze(-1)).abs().max())
        < 1e-12
    )

    sol_l64 = torch.empty(bt, na, kr, dtype=torch.float64, device=dev)
    ld_l64 = torch.empty(bt, npk, dtype=torch.float64, device=dev)
    id_l64 = torch.empty(bt, na, dtype=torch.float64, device=dev)
    art_fac64 = comp.compile(
        AotSymmetricLdltFactorF64Kernel(AotSymmetricLdltFactorF64Kernel.default_spec())
    )
    art_fac64(h_full.contiguous(), rhs_s.contiguous(), sol_l64, ld_l64, id_l64, stream=st)
    assert float((sol_l64 - sol_ref64).abs().max().item()) < 1e-12

    # Schur scatter FP64
    d_out = torch.zeros(bsz, m_len, nx, nx, dtype=torch.float64, device=dev)
    r_out = torch.zeros(bsz, m_len, nx, dtype=torch.float64, device=dev)
    l_s = torch.zeros(bsz, m_len, nx, nx, dtype=torch.float64, device=dev)
    d_in = torch.zeros(bsz, m_len, nx, nx, dtype=torch.float64, device=dev)
    r_in = torch.zeros(bsz, m_len, nx, dtype=torch.float64, device=dev)
    u_s = torch.zeros(bsz, m_len, nx, nx, dtype=torch.float64, device=dev)
    art_fss64 = comp.compile(
        AotFusedSchurScatterF64Kernel(AotFusedSchurScatterF64Kernel.default_spec())
    )
    art_fss64(
        jsrc.view(bsz, h_len, nx, nx),
        ju.view(bsz, h_len, nx, nu),
        e_in.view(bsz, h_len, nx, nx),
        sol64.view(bsz, h_len, na, kr),
        d_out,
        r_out,
        l_s,
        d_in,
        r_in,
        u_s,
        stream=st,
    )
    op = (e_out_s @ sol64).view(bsz, h_len, nx, kr)
    ip = (e_in @ sol64[:, :nx, :]).view(bsz, h_len, nx, kr)
    assert float((r_out[:, 1:] - op[:, :, :, 0]).abs().max().item()) < 1e-12
    assert float((l_s[:, 1:] - op[:, :, :, 1 : 1 + nx]).abs().max().item()) < 1e-12
    assert float((d_out[:, 1:] - op[:, :, :, 1 + nx :]).abs().max().item()) < 1e-12
    assert float((r_in[:, :h_len] - ip[:, :, :, 0]).abs().max().item()) < 1e-12
    assert float((d_in[:, :h_len] - ip[:, :, :, 1 : 1 + nx]).abs().max().item()) < 1e-12
    assert float((u_s[:, :h_len] - ip[:, :, :, 1 + nx :]).abs().max().item()) < 1e-12

    # RHS assembly & primal recovery (FP64 + FP32)
    e_in_t = torch.randn(bsz, nx, nx, dtype=torch.float64, device=dev)
    hg_s = sol64[:, :, 0].view(bsz, h_len, na).contiguous()
    hg_t = torch.randn(bsz, nx, dtype=torch.float64, device=dev)
    res_e = torch.randn(bsz, h_len, nx, dtype=torch.float64, device=dev)
    r_init = torch.randn(bsz, nx, dtype=torch.float64, device=dev)
    rhs_a64 = torch.empty(bsz, m_len, nx, dtype=torch.float64, device=dev)
    art_asm64 = comp.compile(AotBceAssembleRhsF64Kernel(AotBceAssembleRhsF64Kernel.default_spec()))
    art_asm64(
        jsrc.view(bsz, h_len, nx, nx),
        ju.view(bsz, h_len, nx, nu),
        e_in.view(bsz, h_len, nx, nx),
        e_in_t,
        hg_s,
        hg_t,
        res_e,
        r_init,
        rhs_a64,
        stream=st,
    )
    r_ref = torch.zeros(bsz, m_len, nx, dtype=torch.float64, device=dev)
    r_out_r = (e_out_s @ hg_s.view(bt, na, 1)).squeeze(-1).view(bsz, h_len, nx)
    r_in_r = (e_in_s @ hg_s.view(bt, na, 1)).squeeze(-1).view(bsz, h_len, nx)
    r_ref[:, 1:] = res_e - r_out_r
    r_ref[:, 1:h_len] -= r_in_r[:, 1:]
    r_ref[:, 0] = r_init - r_in_r[:, 0]
    r_ref[:, h_len] -= (e_in_t @ hg_t.unsqueeze(-1)).squeeze(-1)
    assert float((rhs_a64 - r_ref).abs().max().item()) < 1e-12

    rhs_a32 = torch.empty(bsz, m_len, nx, dtype=torch.float32, device=dev)
    art_asm32 = comp.compile(AotBceAssembleRhsF32Kernel(AotBceAssembleRhsF32Kernel.default_spec()))
    art_asm32(
        jsrc.float().view(bsz, h_len, nx, nx),
        ju.float().view(bsz, h_len, nx, nu),
        e_in.float().view(bsz, h_len, nx, nx),
        e_in_t.float(),
        hg_s.float(),
        hg_t.float(),
        res_e.float(),
        r_init.float(),
        rhs_a32,
        stream=st,
    )
    assert float((rhs_a32 - r_ref.float()).abs().max().item()) < 1e-5

    hi_s = sol64[:, :, 1 : 1 + nx].view(bsz, h_len, na, nx).contiguous()
    ho_s = sol64[:, :, 1 + nx :].view(bsz, h_len, na, nx).contiguous()
    hi_t = torch.randn(bsz, nx, nx, dtype=torch.float64, device=dev)
    lam_r = torch.randn(bsz, m_len, nx, dtype=torch.float64, device=dev)
    dx64 = torch.empty(bsz, h_len, nx, dtype=torch.float64, device=dev)
    du64 = torch.empty(bsz, h_len, nu, dtype=torch.float64, device=dev)
    dxt64 = torch.empty(bsz, nx, dtype=torch.float64, device=dev)
    art_rec64 = comp.compile(
        AotBceRecoverPrimalF64Kernel(AotBceRecoverPrimalF64Kernel.default_spec())
    )
    art_rec64(hg_s, hi_s, ho_s, hg_t, hi_t, lam_r, dx64, du64, dxt64, stream=st)
    dy_ref = (
        -hg_s
        - (hi_s.view(bt, na, nx) @ lam_r[:, :h_len].reshape(bt, nx, 1)).view(bsz, h_len, na)
        - (ho_s.view(bt, na, nx) @ lam_r[:, 1:].reshape(bt, nx, 1)).view(bsz, h_len, na)
    )
    dxt_ref = -hg_t - (hi_t @ lam_r[:, h_len].unsqueeze(-1)).squeeze(-1)
    assert float((dx64 - dy_ref[:, :, :nx]).abs().max().item()) < 1e-12
    assert float((du64 - dy_ref[:, :, nx:]).abs().max().item()) < 1e-12
    assert float((dxt64 - dxt_ref).abs().max().item()) < 1e-12

    dx32 = torch.empty(bsz, h_len, nx, dtype=torch.float32, device=dev)
    du32 = torch.empty(bsz, h_len, nu, dtype=torch.float32, device=dev)
    dxt32 = torch.empty(bsz, nx, dtype=torch.float32, device=dev)
    art_rec32 = comp.compile(
        AotBceRecoverPrimalF32Kernel(AotBceRecoverPrimalF32Kernel.default_spec())
    )
    art_rec32(
        hg_s.float(),
        hi_s.float(),
        ho_s.float(),
        hg_t.float(),
        hi_t.float(),
        lam_r.float(),
        dx32,
        du32,
        dxt32,
        stream=st,
    )
    assert float((dx32 - dy_ref[:, :, :nx].float()).abs().max().item()) < 1e-5
    assert float((du32 - dy_ref[:, :, nx:].float()).abs().max().item()) < 1e-5
    assert float((dxt32 - dxt_ref.float()).abs().max().item()) < 1e-5

    # 2. FP32 bucket factor narrow & wide + LDLT factor/rhs-only
    sol32 = torch.empty(bt, na, kr, dtype=torch.float32, device=dev)
    ld32 = torch.empty(bt, npk, dtype=torch.float32, device=dev)
    id32 = torch.empty(bt, na, dtype=torch.float32, device=dev)
    art_bn = comp.compile(
        AotSmemBucketFactorNarrowKernel(AotSmemBucketFactorNarrowKernel.default_spec())
    )
    art_bn(
        q_b.float(),
        r_b.float(),
        m_b.float(),
        g_x.float(),
        g_u.float(),
        e_in.float(),
        jsrc.float(),
        ju.float(),
        sol32,
        ld32,
        id32,
        stream=st,
    )
    assert float((sol32 - sol_ref64.float()).abs().max().item()) < 1e-5

    sol_l32 = torch.empty(bt, na, kr, dtype=torch.float32, device=dev)
    ld_l32 = torch.empty(bt, npk, dtype=torch.float32, device=dev)
    id_l32 = torch.empty(bt, na, dtype=torch.float32, device=dev)
    art_fl32 = comp.compile(AotSmemLdltFactorF32Kernel(AotSmemLdltFactorF32Kernel.default_spec()))
    art_fl32(
        h_full.float().contiguous(), rhs_s.float().contiguous(), sol_l32, ld_l32, id_l32, stream=st
    )
    assert float((sol_l32 - sol_ref64.float()).abs().max().item()) < 1e-5

    sol_r32 = torch.empty(bt, na, dtype=torch.float32, device=dev)
    art_rl32 = comp.compile(AotSmemLdltRhsOnlyF32Kernel(AotSmemLdltRhsOnlyF32Kernel.default_spec()))
    art_rl32(ld32, id32, g_new.float(), sol_r32, stream=st)
    assert (
        float(
            (sol_r32 - torch.linalg.solve(h_full, g_new.unsqueeze(-1)).squeeze(-1).float())
            .abs()
            .max()
        )
        < 1e-5
    )

    # Wide bucket (ny=132 > 128)
    bw, nxw, nuw = 2, 68, 64
    naw, krw = nxw + nuw, 1 + 2 * nxw
    npkw = naw * (naw + 1) // 2
    qw = (
        torch.eye(nxw, dtype=torch.float32, device=dev)
        .unsqueeze(0)
        .expand(bw, nxw, nxw)
        .contiguous()
        * 3.0
    )
    rw = (
        torch.eye(nuw, dtype=torch.float32, device=dev)
        .unsqueeze(0)
        .expand(bw, nuw, nuw)
        .contiguous()
        * 2.0
    )
    mw = torch.randn(bw, nxw, nuw, dtype=torch.float32, device=dev) * 0.01
    gxw = torch.randn(bw, nxw, dtype=torch.float32, device=dev)
    guw = torch.randn(bw, nuw, dtype=torch.float32, device=dev)
    eiw = torch.randn(bw, nxw, nxw, dtype=torch.float32, device=dev) * 0.1
    jsw = torch.randn(bw, nxw, nxw, dtype=torch.float32, device=dev) * 0.1
    juw = torch.randn(bw, nxw, nuw, dtype=torch.float32, device=dev) * 0.1
    solw = torch.empty(bw, naw, krw, dtype=torch.float32, device=dev)
    ldw = torch.empty(bw, npkw, dtype=torch.float32, device=dev)
    idw = torch.empty(bw, naw, dtype=torch.float32, device=dev)
    art_bw = comp.compile(
        AotSmemBucketFactorWideKernel(AotSmemBucketFactorWideKernel.default_spec())
    )
    art_bw(qw, rw, mw, gxw, guw, eiw, jsw, juw, solw, ldw, idw, stream=st)
    hw_mat = torch.cat((torch.cat((qw, mw), -1), torch.cat((mw.transpose(-1, -2), rw), -1)), -2)
    rhs_w = torch.cat(
        (
            torch.cat((gxw, guw), -1).unsqueeze(-1),
            torch.cat(
                (eiw, torch.zeros(bw, nxw, nuw, dtype=torch.float32, device=dev)), -1
            ).transpose(-1, -2),
            torch.cat((jsw, juw), -1).transpose(-1, -2),
        ),
        -1,
    )
    assert float((solw - torch.linalg.solve(hw_mat, rhs_w)).abs().max().item()) < 1e-5

    # 3. Twisted Block-Thomas factor & RHS-only (FP64 + FP32)
    npk_x = nx * (nx + 1) // 2
    d_t = (
        torch.eye(nx, dtype=torch.float64, device=dev)
        .view(1, 1, nx, nx)
        .expand(bsz, m_len, nx, nx)
        .contiguous()
        * 5.0
    )
    l_t = torch.randn(bsz, m_len, nx, nx, dtype=torch.float64, device=dev) * 0.05
    u_t = l_t.transpose(-1, -2).contiguous()
    # Zero unused off-diagonals and align symmetric tridiagonal blocks
    l_t[:, 0] = 0.0
    u_t[:, -1] = 0.0
    u_t[:, :-1] = l_t[:, 1:].transpose(-1, -2)
    r_t = torch.randn(bsz, m_len, nx, dtype=torch.float64, device=dev)
    r_t2 = torch.randn(bsz, m_len, nx, dtype=torch.float64, device=dev)

    w64 = torch.empty(bsz, m_len, nx, nx, dtype=torch.float64, device=dev)
    y64 = torch.empty(bsz, m_len, nx, dtype=torch.float64, device=dev)
    md64 = torch.empty(bsz, 2, nx, nx, dtype=torch.float64, device=dev)
    mr64 = torch.empty(bsz, 2, nx, dtype=torch.float64, device=dev)
    ld_t64 = torch.empty(bsz, m_len, npk_x, dtype=torch.float64, device=dev)
    id_t64 = torch.empty(bsz, m_len, nx, dtype=torch.float64, device=dev)
    x64 = torch.empty(bsz, m_len, nx, dtype=torch.float64, device=dev)
    art_tbf64 = comp.compile(
        AotTwistedBtFactorF64Kernel(AotTwistedBtFactorF64Kernel.default_spec())
    )
    art_tbr64 = comp.compile(
        AotTwistedBtRhsOnlyF64Kernel(AotTwistedBtRhsOnlyF64Kernel.default_spec())
    )
    art_tbf64(d_t, l_t, u_t, r_t, w64, y64, md64, mr64, ld_t64, id_t64, x64, stream=st)
    res1_64 = torch.einsum("bmij,bmj->bmi", d_t, x64)
    res1_64[:, 1:] += torch.einsum("bmij,bmj->bmi", l_t[:, 1:], x64[:, :-1])
    res1_64[:, :-1] += torch.einsum("bmij,bmj->bmi", u_t[:, :-1], x64[:, 1:])
    assert float((res1_64 - r_t).abs().max().item()) < 1e-12
    art_tbr64(l_t, u_t, ld_t64, id_t64, w64, r_t2, y64, mr64, x64, stream=st)
    res2_64 = torch.einsum("bmij,bmj->bmi", d_t, x64)
    res2_64[:, 1:] += torch.einsum("bmij,bmj->bmi", l_t[:, 1:], x64[:, :-1])
    res2_64[:, :-1] += torch.einsum("bmij,bmj->bmi", u_t[:, :-1], x64[:, 1:])
    assert float((res2_64 - r_t2).abs().max().item()) < 1e-12

    w32 = w64.float().clone()
    y32 = y64.float().clone()
    md32 = md64.float().clone()
    mr32 = mr64.float().clone()
    ld_t32 = ld_t64.float().clone()
    id_t32 = id_t64.float().clone()
    x32 = x64.float().clone()
    art_tbf32 = comp.compile(AotTwistedBtFactorKernel(AotTwistedBtFactorKernel.default_spec()))
    art_tbr32 = comp.compile(AotTwistedBtRhsOnlyKernel(AotTwistedBtRhsOnlyKernel.default_spec()))
    art_tbf32(
        d_t.float(),
        l_t.float(),
        u_t.float(),
        r_t.float(),
        w32,
        y32,
        md32,
        mr32,
        ld_t32,
        id_t32,
        x32,
        stream=st,
    )
    res1_32 = torch.einsum("bmij,bmj->bmi", d_t.float(), x32)
    res1_32[:, 1:] += torch.einsum("bmij,bmj->bmi", l_t.float()[:, 1:], x32[:, :-1])
    res1_32[:, :-1] += torch.einsum("bmij,bmj->bmi", u_t.float()[:, :-1], x32[:, 1:])
    assert float((res1_32 - r_t.float()).abs().max().item()) < 1e-5
    art_tbr32(
        l_t.float(), u_t.float(), ld_t32, id_t32, w32, r_t2.float(), y32, mr32, x32, stream=st
    )
    res2_32 = torch.einsum("bmij,bmj->bmi", d_t.float(), x32)
    res2_32[:, 1:] += torch.einsum("bmij,bmj->bmi", l_t.float()[:, 1:], x32[:, :-1])
    res2_32[:, :-1] += torch.einsum("bmij,bmj->bmi", u_t.float()[:, :-1], x32[:, 1:])
    assert float((res2_32 - r_t2.float()).abs().max().item()) < 1e-5

    # 4. Full-KKT residual kernel (FP64)
    q_m = q_b.view(bsz, h_len, nx, nx).contiguous()
    r_m = r_b.view(bsz, h_len, nu, nu).contiguous()
    m_m = m_b.view(bsz, h_len, nx, nu).contiguous()
    qv = g_x.view(bsz, h_len, nx).contiguous()
    rv = g_u.view(bsz, h_len, nu).contiguous()
    qt_m = (
        torch.eye(nx, dtype=torch.float64, device=dev).unsqueeze(0).expand(bsz, nx, nx).contiguous()
        * 4.0
    )
    jdst = torch.randn(bsz, h_len, nx, nx, dtype=torch.float64, device=dev)
    dx_k = torch.randn(bsz, h_len, nx, dtype=torch.float64, device=dev)
    du_k = torch.randn(bsz, h_len, nu, dtype=torch.float64, device=dev)
    dxt_k = torch.randn(bsz, nx, dtype=torch.float64, device=dev)
    reg_b = torch.tensor([1e-6, 1e-7], dtype=torch.float64, device=dev)
    fl_b = torch.tensor([1, 0], dtype=torch.int32, device=dev)
    rqx = torch.empty(bsz, h_len, nx, dtype=torch.float64, device=dev)
    rru = torch.empty(bsz, h_len, nu, dtype=torch.float64, device=dev)
    rqt = torch.empty(bsz, nx, dtype=torch.float64, device=dev)
    rdyn = torch.empty(bsz, h_len, nx, dtype=torch.float64, device=dev)
    ri_o = torch.empty(bsz, nx, dtype=torch.float64, device=dev)
    rt_o = torch.empty(bsz, nx, dtype=torch.float64, device=dev)
    art_kkt = comp.compile(AotKktResidualF64Kernel(AotKktResidualF64Kernel.default_spec()))
    art_kkt(
        q_m,
        r_m,
        m_m,
        qv,
        rv,
        qt_m,
        hg_t,
        jsrc.view(bsz, h_len, nx, nx),
        ju.view(bsz, h_len, nx, nu),
        jdst,
        res_e,
        r_init,
        torch.zeros(bsz, nx, dtype=torch.float64, device=dev),
        reg_b,
        fl_b,
        dx_k,
        du_k,
        dxt_k,
        lam_r,
        rqx,
        rru,
        rqt,
        rdyn,
        ri_o,
        rt_o,
        stream=st,
    )
    dx_next = torch.cat((dx_k[:, 1:], dxt_k.unsqueeze(1)), dim=1)
    ed_ref = (
        (jsrc.view(bsz, h_len, nx, nx) @ dx_k.unsqueeze(-1)).squeeze(-1)
        + (ju.view(bsz, h_len, nx, nu) @ du_k.unsqueeze(-1)).squeeze(-1)
        + (jdst @ dx_next.unsqueeze(-1)).squeeze(-1)
        - 1e-7 * lam_r[:, 1:]
    )
    assert float((rdyn - (res_e + ed_ref)).abs().max().item()) < 1e-12
    ri_ref = r_init + dx_k[:, 0] - 1e-7 * lam_r[:, 0]
    assert float((ri_o - ri_ref).abs().max().item()) < 1e-12
