"""Live RTX 4090 GPU tests for native Lorentz-cone ``SocpConeHandling``."""

from __future__ import annotations

import math

import pytest
import torch

from moto_cutedsl.constraint_handling import (
    AdaptiveLoqoBarrier,
    FractionToBoundary,
    GondzioBarrier,
    MehrotraBarrier,
    SocpConeHandling,
)

pytestmark = pytest.mark.xdist_group("gpu_serial")

_DEVICE = torch.device("cuda")
_DTYPE = torch.float64
_SKIP_NO_CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _random_interior_cone(
    gen: torch.Generator, batch: int, dim: int, margin: float = 0.5
) -> torch.Tensor:
    """Sample strictly interior Lorentz-cone vectors ``u in int(Q^dim)``."""
    u1 = torch.randn((batch, dim - 1), generator=gen, dtype=_DTYPE).to(_DEVICE)
    u1_norm = torch.linalg.vector_norm(u1, dim=-1, keepdim=True)
    extra = torch.rand((batch, 1), generator=gen, dtype=_DTYPE).to(_DEVICE) * 2.0 + margin
    u0 = u1_norm + extra
    return torch.cat((u0, u1), dim=-1)


def _solve_batched_socp_qp(
    handler: SocpConeHandling,
    h_mat: torch.Tensor,
    g_vec: torch.Tensor,
    c_mat: torch.Tensor,
    d_vec: torch.Tensor,
    *,
    max_iters: int = 40,
    tol: float = 1e-10,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, float]:
    """Solve batched SOCP-constrained QP via NT scaling + Mehrotra predictor-corrector.

    Solves:
        min_x  0.5 x^T H x + g^T x
        s.t.   c(x) + s = 0,   c(x) = C x + d,   s in Q^{d_1} x ... x Q^{d_m}.
    """
    bsz, nx = g_vec.shape
    total_dim = handler.total_dim
    x = torch.zeros((bsz, nx), dtype=_DTYPE, device=_DEVICE)
    c0 = (c_mat @ x.unsqueeze(-1)).squeeze(-1) + d_vec
    s, z = handler.initial_cone_point(c0, eps=1.0)

    final_kkt = float("inf")
    iters_used = 0
    for it in range(1, max_iters + 1):
        iters_used = it
        c_val = (c_mat @ x.unsqueeze(-1)).squeeze(-1) + d_vec
        r_p = c_val + s
        r_d = (
            (h_mat @ x.unsqueeze(-1)).squeeze(-1)
            + g_vec
            + (c_mat.transpose(-1, -2) @ z.unsqueeze(-1)).squeeze(-1)
        )
        gap = handler.cone_gap(s, z)
        kkt = torch.maximum(
            r_p.abs().amax(dim=-1),
            torch.maximum(r_d.abs().amax(dim=-1), gap / float(handler.num_cones)),
        )
        final_kkt = float(kkt.amax().item())
        if final_kkt < tol:
            break

        # Build condensed Newton system across all cones using saved NT factors.
        kkt_h = h_mat.clone()
        dq_aff_total = torch.zeros_like(x)
        saved: list[tuple[int, int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
        offset = 0
        for dim in handler.cone_dims:
            s_b = s[:, offset : offset + dim]
            z_b = z[:, offset : offset + dim]
            c_b = c_val[:, offset : offset + dim]
            cx_b = c_mat[:, offset : offset + dim, :]
            _, _, _, lam_init = handler.nt_scaling(s_b, z_b)
            r_c_aff = handler.cone_affine_rhs(lam_init)
            d_q, _, _, dq_vec, _, w_mat, w_inv, h_inv, _, lam_nt = handler.condense_cone_block(
                s_b, z_b, c_b, cx_b, None, r_c_aff
            )
            kkt_h = kkt_h + d_q
            dq_aff_total = dq_aff_total + dq_vec
            saved.append((offset, dim, w_mat, w_inv, h_inv, lam_nt))
            offset += dim

        # Predictor solve (affine scaling).
        dx_aff = torch.linalg.solve(kkt_h, -(r_d + dq_aff_total).unsqueeze(-1)).squeeze(-1)
        ds_aff = torch.zeros_like(s)
        dz_aff = torch.zeros_like(z)
        for offset, dim, w_mat, w_inv, h_inv, lam_nt in saved:
            c_b = c_val[:, offset : offset + dim]
            s_b = s[:, offset : offset + dim]
            cx_b = c_mat[:, offset : offset + dim, :]
            r_c_aff = handler.cone_affine_rhs(lam_nt)
            r_nt_aff = -handler.jordan_prod(handler.jordan_inv(lam_nt), r_c_aff)
            ds_b, dz_b = handler.recover_cone_block(
                c_b, s_b, cx_b, None, dx_aff, None, w_mat, w_inv, h_inv, r_nt_aff
            )
            ds_aff[:, offset : offset + dim] = ds_b
            dz_aff[:, offset : offset + dim] = dz_b

        ap_aff, ad_aff = handler.cone_step_sizes(s, z, ds_aff, dz_aff)
        gap_aff = handler.cone_gap(
            s + ap_aff.unsqueeze(-1) * ds_aff, z + ad_aff.unsqueeze(-1) * dz_aff
        )
        num_c = float(handler.num_cones)
        mu_corr = handler.barrier_update.mehrotra_mu(gap / num_c, gap_aff / num_c)

        # Corrector RHS-only solve reusing saved NT scaling factors (zero refactorization).
        dq_corr_total = torch.zeros_like(x)
        r_nt_list: list[torch.Tensor] = []
        for offset, dim, w_mat, w_inv, h_inv, lam_nt in saved:
            c_b = c_val[:, offset : offset + dim]
            s_b = s[:, offset : offset + dim]
            cx_b = c_mat[:, offset : offset + dim, :]
            ds_aff_b = ds_aff[:, offset : offset + dim]
            dz_aff_b = dz_aff[:, offset : offset + dim]
            r_c_corr = handler.cone_mehrotra_rhs(lam_nt, w_mat, w_inv, ds_aff_b, dz_aff_b, mu_corr)
            dq_vec, _, r_nt_corr = handler.condense_cone_rhs_only(
                c_b, s_b, cx_b, None, w_mat, w_inv, h_inv, lam_nt, r_c_corr
            )
            dq_corr_total = dq_corr_total + dq_vec
            r_nt_list.append(r_nt_corr)

        dx = torch.linalg.solve(kkt_h, -(r_d + dq_corr_total).unsqueeze(-1)).squeeze(-1)
        ds = torch.zeros_like(s)
        dz = torch.zeros_like(z)
        for (offset, dim, w_mat, w_inv, h_inv, _), r_nt_corr in zip(saved, r_nt_list, strict=True):
            c_b = c_val[:, offset : offset + dim]
            s_b = s[:, offset : offset + dim]
            cx_b = c_mat[:, offset : offset + dim, :]
            ds_b, dz_b = handler.recover_cone_block(
                c_b, s_b, cx_b, None, dx, None, w_mat, w_inv, h_inv, r_nt_corr
            )
            ds[:, offset : offset + dim] = ds_b
            dz[:, offset : offset + dim] = dz_b

        ap, ad = handler.cone_step_sizes(s, z, ds, dz)
        alpha = torch.minimum(ap, ad)
        x = x + alpha.unsqueeze(-1) * dx
        s = s + alpha.unsqueeze(-1) * ds
        z = z + alpha.unsqueeze(-1) * dz

    assert x.shape == (bsz, nx)
    assert s.shape == (bsz, total_dim)
    assert z.shape == (bsz, total_dim)
    return x, s, z, iters_used, final_kkt


def test_socp_constructor_and_metadata() -> None:
    handler = SocpConeHandling(
        cone_dims=(3, 5),
        barrier=GondzioBarrier(max_corrections=2),
        fraction_to_boundary=FractionToBoundary(tau=0.99),
        reg=1e-9,
    )
    assert handler.cone_dims == (3, 5)
    assert handler.total_dim == 8
    assert handler.num_cones == 2
    assert handler.kind() == "socp_cone"
    assert handler.uses_mehrotra() is True
    assert handler.mcc_steps() == 2
    assert handler.primal_reg(1.0) == pytest.approx(1e-9)
    assert handler.fraction_to_boundary.tau == pytest.approx(0.99)

    loqo_handler = SocpConeHandling(cone_dims=(3,), barrier=AdaptiveLoqoBarrier())
    assert loqo_handler.uses_mehrotra() is False
    assert loqo_handler.mcc_steps() == 0

    with pytest.raises(ValueError, match="at least one"):
        SocpConeHandling(cone_dims=())
    with pytest.raises(ValueError, match=">= 2"):
        SocpConeHandling(cone_dims=(1,))
    with pytest.raises(ValueError, match="> 0"):
        SocpConeHandling(reg=0.0)


@_SKIP_NO_CUDA
@pytest.mark.parametrize("dim", [2, 3, 5, 8])
def test_jordan_algebra_identities_gpu(dim: int) -> None:
    gen = torch.Generator(device="cpu").manual_seed(100 + dim)
    u = _random_interior_cone(gen, 32, dim)
    v = _random_interior_cone(gen, 32, dim)
    e = torch.zeros_like(u)
    e[:, 0] = 1.0

    # Identity: u o e == u
    assert (SocpConeHandling.jordan_prod(u, e) - u).abs().max().item() < 1e-13
    # Commutativity: u o v == v o u
    uv = SocpConeHandling.jordan_prod(u, v)
    vu = SocpConeHandling.jordan_prod(v, u)
    assert (uv - vu).abs().max().item() < 1e-13
    # Power-associativity: u o (u o u) == (u o u) o u
    u2 = SocpConeHandling.jordan_prod(u, u)
    assert (
        SocpConeHandling.jordan_prod(u, u2) - SocpConeHandling.jordan_prod(u2, u)
    ).abs().max().item() < 1e-12
    # Inverse: u o u^{-1} == e
    u_inv = SocpConeHandling.jordan_inv(u)
    assert (SocpConeHandling.jordan_prod(u, u_inv) - e).abs().max().item() < 1e-13
    # Determinant positivity on interior
    assert (SocpConeHandling.lorentz_det(u) > 0.0).all().item()


@_SKIP_NO_CUDA
@pytest.mark.parametrize("cone_dims", [(3,), (3, 5)])
def test_nt_scaling_and_condensation_identities_gpu(cone_dims: tuple[int, ...]) -> None:
    gen = torch.Generator(device="cpu").manual_seed(42 + sum(cone_dims))
    batch = 24
    for d in cone_dims:
        s = _random_interior_cone(gen, batch, d)
        z = _random_interior_cone(gen, batch, d)
        # Include exact w1 == 0 edge case on row 0.
        s[0] = torch.zeros(d, dtype=_DTYPE, device=_DEVICE)
        s[0, 0] = 2.5
        z[0] = torch.zeros(d, dtype=_DTYPE, device=_DEVICE)
        z[0, 0] = 0.4

        w_mat, w_inv, w_inv2, lam_nt = SocpConeHandling.nt_scaling(s, z)
        eye = torch.eye(d, dtype=_DTYPE, device=_DEVICE).unsqueeze(0).expand(batch, d, d)

        wz = (w_mat @ z.unsqueeze(-1)).squeeze(-1)
        winv_s = (w_inv @ s.unsqueeze(-1)).squeeze(-1)
        assert (wz - winv_s).abs().max().item() < 1e-12
        assert (wz - lam_nt).abs().max().item() < 1e-12
        assert (w_mat @ w_inv - eye).abs().max().item() < 1e-12
        assert (w_inv2 - w_inv @ w_inv).abs().max().item() < 1e-12
        assert (w_mat - w_mat.transpose(-1, -2)).abs().max().item() < 1e-12
        assert (w_inv - w_inv.transpose(-1, -2)).abs().max().item() < 1e-12

        # Check closed-form regularized inverse H_inv = (W^2 + rho_reg * I)^{-1}.
        handler = SocpConeHandling(cone_dims=cone_dims)
        nx, nu = 4, 2
        c_b = torch.randn((batch, d), generator=gen, dtype=_DTYPE).to(_DEVICE)
        cx_b = torch.randn((batch, d, nx), generator=gen, dtype=_DTYPE).to(_DEVICE)
        cu_b = torch.randn((batch, d, nu), generator=gen, dtype=_DTYPE).to(_DEVICE)
        r_c = handler.cone_affine_rhs(lam_nt)

        for rho_reg in (0.0, 1e-4, 2.5):
            (
                d_q,
                d_r,
                d_m,
                dq_vec,
                dr_vec,
                w_out,
                winv_out,
                h_inv,
                r_nt,
                lam_out,
            ) = handler.condense_cone_block(s, z, c_b, cx_b, cu_b, r_c, rho_reg=rho_reg)
            h_exact = w_out @ w_out + rho_reg * eye
            assert (h_exact @ h_inv - eye).abs().max().item() < 1e-12
            assert d_r is not None
            assert d_m is not None
            assert dr_vec is not None
            assert (d_q - d_q.transpose(-1, -2)).abs().max().item() < 1e-12
            assert (d_r - d_r.transpose(-1, -2)).abs().max().item() < 1e-12

            dq_rhs, dr_rhs, r_nt_rhs = handler.condense_cone_rhs_only(
                c_b, s, cx_b, cu_b, w_out, winv_out, h_inv, lam_out, r_c
            )
            assert (dq_rhs - dq_vec).abs().max().item() < 1e-12
            assert dr_rhs is not None
            assert (dr_rhs - dr_vec).abs().max().item() < 1e-12
            assert (r_nt_rhs - r_nt).abs().max().item() < 1e-12

        # Terminal-node path (cu_b=None).
        _, d_r_t, d_m_t, dq_t, dr_t, w_t, winv_t, hinv_t, rnt_t, lam_t = (
            handler.condense_cone_block(s, z, c_b, cx_b, None, r_c)
        )
        assert d_r_t is None
        assert d_m_t is None
        assert dr_t is None
        dq_t2, dr_t2, _ = handler.condense_cone_rhs_only(
            c_b, s, cx_b, None, w_t, winv_t, hinv_t, lam_t, r_c
        )
        assert dr_t2 is None
        assert (dq_t2 - dq_t).abs().max().item() < 1e-12
        dx_rand = torch.randn((batch, nx), generator=gen, dtype=_DTYPE).to(_DEVICE)
        ds_rec, dz_rec = handler.recover_cone_block(
            c_b, s, cx_b, None, dx_rand, None, w_t, winv_t, hinv_t, rnt_t
        )
        # Verify linearized complementarity: lam_nt o (W^{-1} ds + W dz) + r_c == 0.
        comp_lin = handler.jordan_prod(
            lam_t,
            (winv_t @ ds_rec.unsqueeze(-1)).squeeze(-1) + (w_t @ dz_rec.unsqueeze(-1)).squeeze(-1),
        )
        assert (comp_lin + r_c).abs().max().item() < 1e-11


@_SKIP_NO_CUDA
def test_step_size_cone_exact_boundary_and_negative_transverse_gpu() -> None:
    tau = 0.995
    handler = SocpConeHandling(cone_dims=(3,), fraction_to_boundary=FractionToBoundary(tau=tau))

    v = torch.tensor(
        [
            [2.0, 0.5, -0.4],
            [3.0, -1.2, -0.8],
            [1.5, -0.3, 0.2],
            [2.0, 0.0, 0.0],
        ],
        dtype=_DTYPE,
        device=_DEVICE,
    )
    dv = torch.tensor(
        [
            [-1.0, -2.5, -1.8],  # hits boundary with negative fx, fy
            [-4.0, -3.0, -2.0],  # hits boundary rapidly
            [2.0, 0.5, -0.3],  # stays strictly interior -> alpha == 1.0
            [0.5, -0.1, -0.1],  # stays strictly interior -> alpha == 1.0
        ],
        dtype=_DTYPE,
        device=_DEVICE,
    )
    alpha = handler.step_size_cone(v, dv, tau=tau)
    assert alpha.shape == (4,)

    # First two hit boundary: det(v + (alpha/tau) * dv) == 0 to machine precision.
    boundary_pts = v[:2] + (alpha[:2] / tau).unsqueeze(-1) * dv[:2]
    det_boundary = handler.lorentz_det(boundary_pts)
    rel_scale = (v[:2, 0] * v[:2, 0]).clamp_min(1.0)
    assert (det_boundary.abs() / rel_scale).max().item() < 1e-11
    assert (alpha[:2] < 1.0).all().item()

    # Remaining stay interior: exact alpha == 1.0.
    assert torch.allclose(alpha[2:], torch.ones(2, dtype=_DTYPE, device=_DEVICE), atol=1e-15)

    # Multi-cone minimum step size check.
    multi = SocpConeHandling(cone_dims=(3, 5), fraction_to_boundary=FractionToBoundary(tau=tau))
    s_tail = torch.cat(
        (v[:, :1] + 2.0, v[:, 1:], torch.zeros((4, 2), dtype=_DTYPE, device=_DEVICE)),
        dim=-1,
    )
    s_m = torch.cat((v, s_tail), dim=-1)
    ds_m = torch.cat((dv, torch.zeros((4, 5), dtype=_DTYPE, device=_DEVICE)), dim=-1)
    ap_m, ad_m = multi.cone_step_sizes(s_m, s_m, ds_m, torch.zeros_like(s_m))
    assert torch.allclose(ap_m, alpha, atol=1e-14)
    assert torch.allclose(ad_m, torch.ones(4, dtype=_DTYPE, device=_DEVICE), atol=1e-14)

    # Initial point lifts infeasible constraint values strictly inside Q^d.
    c_infeas = torch.tensor([[1.0, 2.0, -3.0], [-5.0, -1.0, 1.0]], dtype=_DTYPE, device=_DEVICE)
    s0, z0 = handler.initial_cone_point(c_infeas, eps=0.5)
    assert (handler.lorentz_det(s0) > 0.0).all().item()
    assert (handler.lorentz_det(z0) > 0.0).all().item()


@_SKIP_NO_CUDA
def test_socp_3d_friction_cone_qp_diagonal_exact_gpu() -> None:
    """Solve batched 3D friction-cone projection QP including +-45 deg diagonal targets."""
    mu_fric = 0.5
    handler = SocpConeHandling(
        cone_dims=(3,),
        barrier=MehrotraBarrier(mu_min=1e-12),
        fraction_to_boundary=FractionToBoundary(tau=0.995),
    )

    # Variables x = (fz, fx, fy); c(x) = (-mu*fz, -fx, -fy) so s = (mu*fz, fx, fy) in Q^3.
    f_des = torch.tensor(
        [
            [10.0, 6.0, 6.0],  # +45 deg, active friction boundary
            [10.0, -6.0, -6.0],  # -45 deg, negative transverse components
            [10.0, 1.0, -1.5],  # strictly interior feasible target
            [10.0, 6.0 * math.sqrt(3.0), -6.0],  # -30 deg, active boundary
        ],
        dtype=_DTYPE,
        device=_DEVICE,
    )
    bsz = f_des.shape[0]
    h_mat = torch.eye(3, dtype=_DTYPE, device=_DEVICE).unsqueeze(0).expand(bsz, 3, 3).clone()
    g_vec = -f_des
    c_diag = torch.tensor([-mu_fric, -1.0, -1.0], dtype=_DTYPE, device=_DEVICE)
    c_mat = torch.diag(c_diag).unsqueeze(0).expand(bsz, 3, 3).clone()
    d_vec = torch.zeros((bsz, 3), dtype=_DTYPE, device=_DEVICE)

    x_sol, s_sol, z_sol, iters, final_kkt = _solve_batched_socp_qp(
        handler, h_mat, g_vec, c_mat, d_vec, max_iters=40, tol=1e-10
    )

    assert final_kkt < 1e-9
    assert iters <= 20
    # Strict interiority maintained on both primal slack and dual multiplier.
    assert (handler.lorentz_det(s_sol) > 0.0).all().item()
    assert (handler.lorentz_det(z_sol) > 0.0).all().item()

    # Exact closed-form Euclidean projection onto the 3D Lorentz friction cone:
    # For r_des = ||f_xy|| > mu * fz_des:
    #   fz* = (fz_des + mu * r_des) / (1 + mu^2), f_xy* = (mu * fz* / r_des) * f_xy_des.
    fz_des = f_des[:, 0]
    fxy_des = f_des[:, 1:]
    r_des = torch.linalg.vector_norm(fxy_des, dim=-1)
    active = r_des > mu_fric * fz_des
    fz_act = (fz_des + mu_fric * r_des) / (1.0 + mu_fric * mu_fric)
    fxy_act = (mu_fric * fz_act / r_des.clamp_min(1e-12)).unsqueeze(-1) * fxy_des
    x_exact = torch.empty_like(f_des)
    x_exact[:, 0] = fz_act.where(active, fz_des)
    x_exact[:, 1:] = fxy_act.where(active.unsqueeze(-1), fxy_des)

    max_err = (x_sol - x_exact).abs().max().item()
    assert max_err < 1e-6, f"Expected exact radial cone match < 1e-6, got {max_err}"

    # Explicitly confirm diagonal solution hits circular boundary sqrt(fx^2 + fy^2) == mu * fz.
    radial_45 = torch.linalg.vector_norm(x_sol[0, 1:], dim=-1).item()
    assert abs(radial_45 - mu_fric * x_sol[0, 0].item()) < 1e-7


@_SKIP_NO_CUDA
def test_fused_socp3d_and_sqp_ipm_f64_parity_gpu() -> None:
    """Exact FP64 parity (< 1e-12) for 3 fused 3D SOCP kernels + AotSqpIpmF64Kernel."""
    from kCuteDSL.aot import AotCompiler, CudaStream

    from moto_cutedsl.optimizers.fused import (
        AotFusedSocpCondenseF64Kernel,
        AotFusedSocpCondenseRhsOnlyF64Kernel,
        AotFusedSocpRecoverFtbF64Kernel,
        FusedPipelineSpec,
    )
    from moto_cutedsl.optimizers.sqp import AotSqpIpmF64Kernel, SqpIpmSpec

    compiler = AotCompiler()
    k_cond = compiler.compile(AotFusedSocpCondenseF64Kernel(FusedPipelineSpec()))
    k_rhs = compiler.compile(AotFusedSocpCondenseRhsOnlyF64Kernel(FusedPipelineSpec()))
    k_rec = compiler.compile(AotFusedSocpRecoverFtbF64Kernel(FusedPipelineSpec()))
    k_upd = compiler.compile(AotSqpIpmF64Kernel(SqpIpmSpec()))
    stream = CudaStream.create()

    b, t, nx, nu, ni, nc = 4, 8, 12, 12, 18, 2
    gen = torch.Generator(device="cuda").manual_seed(123)
    gen_cpu = torch.Generator().manual_seed(123)

    def _randn(*shape: int) -> torch.Tensor:
        return torch.randn(shape, dtype=torch.float64, device="cuda", generator=gen)

    with torch.cuda.stream(torch.cuda.ExternalStream(stream.handle)):
        q_mat = _randn(b, t, nx, nx)
        q_mat = q_mat @ q_mat.transpose(-1, -2) + torch.eye(nx, dtype=_DTYPE, device=_DEVICE)
        r_mat = _randn(b, t, nu, nu)
        r_mat = r_mat @ r_mat.transpose(-1, -2) + torch.eye(nu, dtype=_DTYPE, device=_DEVICE)
        m_mat = _randn(b, t, nx, nu) * 0.1
        rx = _randn(b, t, nx)
        ru = _randn(b, t, nu)
        c_x = _randn(b, t, ni, nx) * 0.2
        c_u = _randn(b, t, ni, nu) * 0.2
        c_ineq = _randn(b, t, ni) * 0.1
        dx = _randn(b, t, nx) * 0.1
        du = _randn(b, t, nu) * 0.1
        ds_a = _randn(b, t, ni) * 0.05
        dz_a = _randn(b, t, ni) * 0.05
        s = torch.empty((b, t, ni), dtype=_DTYPE, device=_DEVICE)
        z = torch.empty((b, t, ni), dtype=_DTYPE, device=_DEVICE)
        for ci in range(nc):
            s[:, :, 3 * ci : 3 * ci + 3] = _random_interior_cone(gen_cpu, b * t, 3).view(b, t, 3)
            z[:, :, 3 * ci : 3 * ci + 3] = _random_interior_cone(gen_cpu, b * t, 3).view(b, t, 3)
        s[:, :, 6:] = torch.rand((b, t, 12), dtype=_DTYPE, device=_DEVICE, generator=gen) + 0.2
        z[:, :, 6:] = torch.rand((b, t, 12), dtype=_DTYPE, device=_DEVICE, generator=gen) + 0.2

        mu_vec = torch.full((b,), 0.25, dtype=_DTYPE, device=_DEVICE)
        rho_vec = torch.zeros((ni,), dtype=_DTYPE, device=_DEVICE)
        rho_vec[12:] = 0.05
        tau_buf = torch.tensor([0.995], dtype=_DTYPE, device=_DEVICE)
        cone_offsets = torch.tensor([0, 3], dtype=torch.int32, device=_DEVICE)
        row_is_cone = torch.zeros((ni,), dtype=torch.int32, device=_DEVICE)
        row_is_cone[:6] = 1
        mode_bar = torch.tensor([0], dtype=torch.int32, device=_DEVICE)
        mode_meh = torch.tensor([2], dtype=torch.int32, device=_DEVICE)
        q_eff_m = torch.empty_like(q_mat)
        r_eff_m = torch.empty_like(r_mat)
        m_eff_m = torch.empty_like(m_mat)
        q_eff = torch.empty_like(rx)
        r_eff = torch.empty_like(ru)
        q_eff_ro = torch.empty_like(rx)
        r_eff_ro = torch.empty_like(ru)
        cone_cache = torch.zeros((b, t, nc, 33), dtype=_DTYPE, device=_DEVICE)
        ds_out = torch.empty_like(s)
        dz_out = torch.empty_like(z)
        ap_out = torch.empty((b,), dtype=_DTYPE, device=_DEVICE)
        ad_out = torch.empty((b,), dtype=_DTYPE, device=_DEVICE)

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
            mu_vec,
            rho_vec,
            cone_offsets,
            row_is_cone,
            mode_bar,
            q_eff_m,
            r_eff_m,
            m_eff_m,
            q_eff,
            r_eff,
            cone_cache,
            stream=stream,
        )
        k_rhs(
            rx,
            ru,
            c_x,
            c_u,
            s,
            z,
            c_ineq,
            ds_a,
            dz_a,
            mu_vec,
            rho_vec,
            cone_offsets,
            row_is_cone,
            cone_cache,
            q_eff_ro,
            r_eff_ro,
            stream=stream,
        )
        k_rec(
            dx,
            du,
            c_x,
            c_u,
            s,
            z,
            c_ineq,
            ds_a,
            dz_a,
            mu_vec,
            rho_vec,
            tau_buf,
            cone_offsets,
            row_is_cone,
            mode_meh,
            cone_cache,
            ds_out,
            dz_out,
            ap_out,
            ad_out,
            stream=stream,
        )
        # Reference check via SocpConeHandling + linear rows
        socp = SocpConeHandling(cone_dims=(3,), fraction_to_boundary=FractionToBoundary(tau=0.995))
        bt = b * t
        s_bt = s.view(bt, ni)
        z_bt = z.view(bt, ni)
        c_bt = c_ineq.view(bt, ni)
        cx_bt = c_x.view(bt, ni, nx)
        cu_bt = c_u.view(bt, ni, nu)
        dx_bt = dx.view(bt, nx)
        du_bt = du.view(bt, nu)
        sig_l = z_bt[:, 6:] / (s_bt[:, 6:] + rho_vec[6:] * z_bt[:, 6:])
        rc_l = s_bt[:, 6:] * z_bt[:, 6:] - mu_vec.view(b, 1).expand(b, t).reshape(bt, 1)
        rc_l_m = rc_l + ds_a.view(bt, ni)[:, 6:] * dz_a.view(bt, ni)[:, 6:]
        rhs_l = (z_bt[:, 6:] * (c_bt[:, 6:] + s_bt[:, 6:]) - rc_l) / (
            s_bt[:, 6:] + rho_vec[6:] * z_bt[:, 6:]
        )
        rhs_lm = (z_bt[:, 6:] * (c_bt[:, 6:] + s_bt[:, 6:]) - rc_l_m) / (
            s_bt[:, 6:] + rho_vec[6:] * z_bt[:, 6:]
        )
        ref_q = q_mat.view(bt, nx, nx) + cx_bt[:, 6:].transpose(-1, -2) @ (
            sig_l.unsqueeze(-1) * cx_bt[:, 6:]
        )
        ref_r = r_mat.view(bt, nu, nu) + cu_bt[:, 6:].transpose(-1, -2) @ (
            sig_l.unsqueeze(-1) * cu_bt[:, 6:]
        )
        ref_m = m_mat.view(bt, nx, nu) + cx_bt[:, 6:].transpose(-1, -2) @ (
            sig_l.unsqueeze(-1) * cu_bt[:, 6:]
        )
        ref_qv = rx.view(bt, nx) + (cx_bt[:, 6:].transpose(-1, -2) @ rhs_l.unsqueeze(-1)).squeeze(
            -1
        )
        ref_rv = ru.view(bt, nu) + (cu_bt[:, 6:].transpose(-1, -2) @ rhs_l.unsqueeze(-1)).squeeze(
            -1
        )
        ref_qvm = rx.view(bt, nx) + (cx_bt[:, 6:].transpose(-1, -2) @ rhs_lm.unsqueeze(-1)).squeeze(
            -1
        )
        ref_rvm = ru.view(bt, nu) + (cu_bt[:, 6:].transpose(-1, -2) @ rhs_lm.unsqueeze(-1)).squeeze(
            -1
        )
        ref_ds = torch.empty((bt, ni), dtype=_DTYPE, device=_DEVICE)
        ref_dz = torch.empty((bt, ni), dtype=_DTYPE, device=_DEVICE)
        ref_ds[:, 6:] = (
            -(c_bt[:, 6:] + s_bt[:, 6:])
            - (cx_bt[:, 6:] @ dx_bt.unsqueeze(-1)).squeeze(-1)
            - (cu_bt[:, 6:] @ du_bt.unsqueeze(-1)).squeeze(-1)
        )
        ref_dz[:, 6:] = (-rc_l_m - z_bt[:, 6:] * ref_ds[:, 6:]) / (
            s_bt[:, 6:] + rho_vec[6:] * z_bt[:, 6:]
        )
        ap_ref = (
            ((-0.995 * s_bt[:, 6:]) / ref_ds[:, 6:].where(ref_ds[:, 6:] < 0, -1e30))
            .where(ref_ds[:, 6:] < 0, 1.0)
            .view(b, t, 12)
            .amin(dim=(1, 2))
        )
        ad_ref = (
            ((-0.995 * z_bt[:, 6:]) / ref_dz[:, 6:].where(ref_dz[:, 6:] < 0, -1e30))
            .where(ref_dz[:, 6:] < 0, 1.0)
            .view(b, t, 12)
            .amin(dim=(1, 2))
        )
        for ci in range(nc):
            sl = slice(3 * ci, 3 * ci + 3)
            w_m, wi_m, _, lam_nt = socp.nt_scaling(s_bt[:, sl], z_bt[:, sl])
            rc_c = socp.cone_barrier_rhs(lam_nt, mu_vec.view(b, 1).expand(b, t).reshape(bt))
            dq_c, dr_c, dm_c, dqv_c, drv_c, w_o, wi_o, hi_o, _rnt_o, lam_o = (
                socp.condense_cone_block(
                    s_bt[:, sl], z_bt[:, sl], c_bt[:, sl], cx_bt[:, sl], cu_bt[:, sl], rc_c
                )
            )
            ref_q = ref_q + dq_c
            assert dr_c is not None
            assert dm_c is not None
            assert drv_c is not None
            ref_r = ref_r + dr_c
            ref_m = ref_m + dm_c
            ref_qv = ref_qv + dqv_c
            ref_rv = ref_rv + drv_c
            rc_cm = socp.cone_mehrotra_rhs(
                lam_nt,
                w_m,
                wi_m,
                ds_a.view(bt, ni)[:, sl],
                dz_a.view(bt, ni)[:, sl],
                mu_vec.view(b, 1).expand(b, t).reshape(bt),
            )
            dqvm_c, drvm_c, rntm_c = socp.condense_cone_rhs_only(
                c_bt[:, sl], s_bt[:, sl], cx_bt[:, sl], cu_bt[:, sl], w_o, wi_o, hi_o, lam_o, rc_cm
            )
            assert drvm_c is not None
            ref_qvm = ref_qvm + dqvm_c
            ref_rvm = ref_rvm + drvm_c
            dsc, dzc = socp.recover_cone_block(
                c_bt[:, sl],
                s_bt[:, sl],
                cx_bt[:, sl],
                cu_bt[:, sl],
                dx_bt,
                du_bt,
                w_o,
                wi_o,
                hi_o,
                rntm_c,
            )
            ref_ds[:, sl] = dsc
            ref_dz[:, sl] = dzc
            ap_ref = ap_ref.minimum(
                socp.step_size_cone(s_bt[:, sl], dsc, tau=0.995).view(b, t).amin(dim=1)
            )
            ad_ref = ad_ref.minimum(
                socp.step_size_cone(z_bt[:, sl], dzc, tau=0.995).view(b, t).amin(dim=1)
            )

        torch.cuda.synchronize()
        assert (q_eff_m.view(bt, nx, nx) - ref_q).abs().max().item() < 1e-12
        assert (r_eff_m.view(bt, nu, nu) - ref_r).abs().max().item() < 1e-12
        assert (m_eff_m.view(bt, nx, nu) - ref_m).abs().max().item() < 1e-12
        assert (q_eff.view(bt, nx) - ref_qv).abs().max().item() < 1e-12
        assert (r_eff.view(bt, nu) - ref_rv).abs().max().item() < 1e-12
        assert (q_eff_ro.view(bt, nx) - ref_qvm).abs().max().item() < 1e-12
        assert (r_eff_ro.view(bt, nu) - ref_rvm).abs().max().item() < 1e-12
        assert (ds_out.view(bt, ni) - ref_ds).abs().max().item() < 1e-12
        assert (dz_out.view(bt, ni) - ref_dz).abs().max().item() < 1e-12
        assert (ap_out - ap_ref).abs().max().item() < 1e-12
        assert (ad_out - ad_ref).abs().max().item() < 1e-12

        # Verify AotSqpIpmF64Kernel preserves negative transverse cone rows & clamps linear rows.
        y_u = _randn(b, 8)
        lam_u = _randn(b, 4)
        s_u = torch.ones((b, t * ni), dtype=_DTYPE, device=_DEVICE)
        z_u = torch.ones((b, t * ni), dtype=_DTYPE, device=_DEVICE)
        s_u.view(b, t, ni)[:, :, 1] = -0.3  # negative transverse cone row
        z_u.view(b, t, ni)[:, :, 2] = -0.4
        dy_u = _randn(b, 8)
        dlam_u = _randn(b, 4)
        ds_u = torch.zeros_like(s_u)
        dz_u = torch.zeros_like(z_u)
        ds_u.view(b, t, ni)[:, :, 1] = -0.5  # push cone row further negative
        ds_u.view(b, t, ni)[:, :, 6:] = -5.0  # push linear rows below 0
        dz_u.view(b, t, ni)[:, :, 2] = -0.6
        dz_u.view(b, t, ni)[:, :, 6:] = -5.0
        mu_u = torch.full((b,), 0.5, dtype=_DTYPE, device=_DEVICE)
        ap_u = torch.full((b,), 0.8, dtype=_DTYPE, device=_DEVICE)
        ad_u = torch.full((b,), 0.9, dtype=_DTYPE, device=_DEVICE)
        gap_u = torch.full((b,), 1.0, dtype=_DTYPE, device=_DEVICE)
        params = torch.tensor([1e-8, 0.5, 0.2], dtype=_DTYPE, device=_DEVICE)
        k_upd(
            y_u,
            lam_u,
            s_u,
            z_u,
            mu_u,
            dy_u,
            dlam_u,
            ds_u,
            dz_u,
            ap_u,
            ad_u,
            gap_u,
            params,
            row_is_cone,
            stream=stream,
        )
        torch.cuda.synchronize()
        assert torch.allclose(
            s_u.view(b, t, ni)[:, :, 1],
            torch.full((b, t), -0.7, dtype=_DTYPE, device=_DEVICE),
            atol=1e-14,
        )
        assert torch.allclose(
            z_u.view(b, t, ni)[:, :, 2],
            torch.full((b, t), -0.94, dtype=_DTYPE, device=_DEVICE),
            atol=1e-14,
        )
        assert float(s_u.view(b, t, ni)[:, :, 6:].min().item()) == 1e-12
        assert float(z_u.view(b, t, ni)[:, :, 6:].min().item()) == 1e-12
        assert torch.allclose(mu_u, torch.full((b,), 0.2, dtype=_DTYPE, device=_DEVICE), atol=1e-14)


@_SKIP_NO_CUDA
def test_g1_socp_3d_convergence_gpu() -> None:
    """Verify G1/socp_3d (nx=24, nu=18, T=16) converges via fused 3D SOCP + FP64 state."""
    from moto_cutedsl import (
        FactorGraph,
        FilterLineSearchGlobalization,
        HardwareSpec,
        ImplicitIpm,
        NullSpaceProjection,
        SolverConfig,
    )

    batch, horizon, nx, n_feet, n_tau = 4, 16, 24, 2, 12
    nu = 3 * n_feet + n_tau
    mu_fric = 0.6
    tau_max = 1.8
    dt = 0.04
    a_mat = torch.eye(nx, dtype=_DTYPE, device=_DEVICE)
    half = nx // 2
    for i in range(half):
        a_mat[i, half + i] = dt
    b_mat = torch.zeros((nx, nu), dtype=_DTYPE, device=_DEVICE)
    for j in range(nu):
        b_mat[half + (j % half), j] = 0.08 * dt
    x_ref = torch.zeros((batch, nx), dtype=_DTYPE, device=_DEVICE)
    x_ref[:, 0] = 0.6
    x_ref[:, 1] = 0.4
    x0 = torch.zeros((batch, nx), dtype=_DTYPE, device=_DEVICE)
    gen = torch.Generator(device=_DEVICE).manual_seed(42)
    x0[:, :2] = torch.randn((batch, 2), dtype=_DTYPE, device=_DEVICE, generator=gen) * 0.05
    q_diag = torch.full((nx,), 8.0, dtype=_DTYPE, device=_DEVICE)
    q_diag[:2] = 60.0
    qt_diag = torch.full((nx,), 12.0, dtype=_DTYPE, device=_DEVICE)
    qt_diag[:2] = 80.0
    q_mat = torch.diag(q_diag)
    qt_mat = torch.diag(qt_diag)
    r_mat = torch.diag(torch.full((nu,), 0.05, dtype=_DTYPE, device=_DEVICE))
    c_socp = torch.zeros((3 * n_feet, nu), dtype=_DTYPE, device=_DEVICE)
    for f in range(n_feet):
        c_socp[3 * f + 0, 3 * f + 2] = -mu_fric
        c_socp[3 * f + 1, 3 * f + 0] = -1.0
        c_socp[3 * f + 2, 3 * f + 1] = -1.0
    c_tau = torch.zeros((2 * n_tau, nu), dtype=_DTYPE, device=_DEVICE)
    for j in range(n_tau):
        c_tau[2 * j, 3 * n_feet + j] = 1.0
        c_tau[2 * j + 1, 3 * n_feet + j] = -1.0
    b_tau = torch.full((2 * n_tau,), -tau_max, dtype=_DTYPE, device=_DEVICE)

    g = FactorGraph("g1_socp_3d", batch_size=batch)
    xs = g.syms("x", horizon + 1, nx)
    us = g.syms("u", horizon, nu)
    q_lin = -(x_ref @ q_mat).unsqueeze(1).expand(batch, horizon, nx)
    qt_lin = -(x_ref @ qt_mat)
    g.minimize(
        0.5 * (xs[:-1].T @ q_mat @ xs[:-1])
        + q_lin @ xs[:-1]
        + 0.5 * (us.T @ r_mat @ us)
        + 0.5 * (xs[-1].T @ qt_mat @ xs[-1])
        + qt_lin @ xs[-1]
    )
    g.subject_to(xs[0] == x0, name="init")
    g.subject_to(
        a_mat @ xs[:-1] + b_mat @ us - xs[1:] == 0,
        handling=NullSpaceProjection(),
        name="dyn",
    )
    g.subject_to(
        c_socp @ us <= 0.0,
        handling=SocpConeHandling(cone_dims=(3,) * n_feet),
        name="fric_socp",
    )
    g.subject_to(
        c_tau @ us + b_tau <= 0.0,
        handling=ImplicitIpm(barrier=MehrotraBarrier()),
        name="tau",
    )
    cfg = SolverConfig(
        tol=1e-5,
        eq_tol=1e-5,
        stat_tol=1e-4,
        max_iters=80,
        globalization=FilterLineSearchGlobalization(),
    )
    sol = g.compile(config=cfg, hw=HardwareSpec()).solve()
    assert sol.converged, (
        f"G1/socp_3d failed: iters={sol.iterations} eq={sol.max_eq_residual:.2e} "
        f"compl={sol.max_compl_residual:.2e} stat={sol.max_stat_residual:.2e}"
    )
    assert sol.max_compl_residual < 1e-5
    u_sol = sol(us)
    for f in range(n_feet):
        fx = u_sol[:, :, 3 * f + 0]
        fy = u_sol[:, :, 3 * f + 1]
        fz = u_sol[:, :, 3 * f + 2]
        rv = float((torch.sqrt(fx * fx + fy * fy) - mu_fric * fz).max().item())
        assert rv <= 1e-5, f"foot {f} radial violation {rv:.2e}"
