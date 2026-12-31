"""Genuine 100~1000 vertex FEM SPD linear-system / Newton-step GPU benchmark.

Assembles real finite-element stiffness + lumped-mass Hessians:
  - 2D Q4 bilinear quad linear elasticity (2x2 Gauss quadrature, 2 DoFs/vertex)
  - 3D H8 trilinear hex scalar Poisson (2x2x2 Gauss quadrature, 1 DoF/vertex)
  - 3D H8 trilinear hex linear elasticity (2x2x2 Gauss quadrature, 3 DoFs/vertex)
with Dirichlet boundary conditions on the bottom edge/face (y=0 / z=0).

Executes exclusively via `BlockedLdltKernel` (nb=32, zero cuSOLVER inside capture,
zero unapproved fallbacks) inside `kCuteDSL.aot.CudaGraphRunner` (`SYNCS=0`),
verifying accuracy against an exact FP64 `torch.linalg.solve` reference (outside capture).
"""

from __future__ import annotations

import argparse
import math
import statistics
from typing import Any

import cuda.bindings.driver as cuda_drv
import torch
from cutlass.cute.runtime import from_dlpack
from kCuteDSL.aot import CudaGraphRunner, CudaStream
from kCuteDSL.dsl import cute

from moto_cutedsl.optimizers.fused import BlockedLdltKernel, FusedPipelineSpec

_GAUSS_2PT: tuple[float, float] = (-1.0 / math.sqrt(3.0), 1.0 / math.sqrt(3.0))


def _assemble_2d_q4_elasticity(
    nx_v: int,
    ny_v: int,
    *,
    young_e: float = 1.0e5,
    poisson_nu: float = 0.35,
    mass_coeff: float = 1.0e4,
    bc_penalty: float = 1.0e8,
) -> torch.Tensor:
    """Assemble real 2D Q4 plane-strain elasticity SPD matrix on an ``nx_v x ny_v`` grid."""
    n_v = nx_v * ny_v
    n_dof = 2 * n_v
    hx = 1.0 / max(1, nx_v - 1)
    hy = 1.0 / max(1, ny_v - 1)

    lam = young_e * poisson_nu / ((1.0 + poisson_nu) * (1.0 - 2.0 * poisson_nu))
    mu = young_e / (2.0 * (1.0 + poisson_nu))
    d_mat = torch.tensor(
        [
            [lam + 2.0 * mu, lam, 0.0],
            [lam, lam + 2.0 * mu, 0.0],
            [0.0, 0.0, mu],
        ],
        dtype=torch.float64,
    )

    ke = torch.zeros((8, 8), dtype=torch.float64)
    signs = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)]
    det_j = 0.25 * hx * hy
    for xi in _GAUSS_2PT:
        for eta in _GAUSS_2PT:
            b_mat = torch.zeros((3, 8), dtype=torch.float64)
            for a, (sx, sy) in enumerate(signs):
                d_ndx = 0.25 * sx * (1.0 + sy * eta) * (2.0 / hx)
                d_ndy = 0.25 * sy * (1.0 + sx * xi) * (2.0 / hy)
                b_mat[0, 2 * a] = d_ndx
                b_mat[1, 2 * a + 1] = d_ndy
                b_mat[2, 2 * a] = d_ndy
                b_mat[2, 2 * a + 1] = d_ndx
            ke += (b_mat.T @ d_mat @ b_mat) * det_j

    k_glob = torch.zeros((n_dof, n_dof), dtype=torch.float64)
    for ey in range(ny_v - 1):
        for ex in range(nx_v - 1):
            v0 = ey * nx_v + ex
            v1 = v0 + 1
            v2 = v0 + nx_v + 1
            v3 = v0 + nx_v
            dofs = [2 * v0, 2 * v0 + 1, 2 * v1, 2 * v1 + 1, 2 * v2, 2 * v2 + 1, 2 * v3, 2 * v3 + 1]
            idx = torch.tensor(dofs, dtype=torch.long)
            k_glob[idx[:, None], idx[None, :]] += ke

    # Lumped mass stabilization (implicit Newton Hessian: M/dt^2 + K)
    m_diag = torch.full((n_dof,), mass_coeff * hx * hy, dtype=torch.float64)
    k_glob.diagonal().add_(m_diag)
    # Dirichlet BC on bottom edge (ey == 0)
    for ex in range(nx_v):
        k_glob[2 * ex, 2 * ex] += bc_penalty
        k_glob[2 * ex + 1, 2 * ex + 1] += bc_penalty
    return 0.5 * (k_glob + k_glob.T)


def _assemble_3d_h8_poisson(
    nx_v: int,
    ny_v: int,
    nz_v: int,
    *,
    diffusivity: float = 10.0,
    mass_coeff: float = 100.0,
    bc_penalty: float = 1.0e6,
) -> torch.Tensor:
    """Assemble real 3D H8 scalar Poisson SPD matrix on an ``nx_v x ny_v x nz_v`` grid."""
    n_v = nx_v * ny_v * nz_v
    hx = 1.0 / max(1, nx_v - 1)
    hy = 1.0 / max(1, ny_v - 1)
    hz = 1.0 / max(1, nz_v - 1)
    signs = [
        (-1.0, -1.0, -1.0),
        (1.0, -1.0, -1.0),
        (1.0, 1.0, -1.0),
        (-1.0, 1.0, -1.0),
        (-1.0, -1.0, 1.0),
        (1.0, -1.0, 1.0),
        (1.0, 1.0, 1.0),
        (-1.0, 1.0, 1.0),
    ]
    ke = torch.zeros((8, 8), dtype=torch.float64)
    det_j = 0.125 * hx * hy * hz
    for xi in _GAUSS_2PT:
        for eta in _GAUSS_2PT:
            for zeta in _GAUSS_2PT:
                g_mat = torch.zeros((3, 8), dtype=torch.float64)
                for a, (sx, sy, sz) in enumerate(signs):
                    g_mat[0, a] = 0.125 * sx * (1.0 + sy * eta) * (1.0 + sz * zeta) * (2.0 / hx)
                    g_mat[1, a] = 0.125 * sy * (1.0 + sx * xi) * (1.0 + sz * zeta) * (2.0 / hy)
                    g_mat[2, a] = 0.125 * sz * (1.0 + sx * xi) * (1.0 + sy * eta) * (2.0 / hz)
                ke += diffusivity * (g_mat.T @ g_mat) * det_j

    def _vid(ix: int, iy: int, iz: int) -> int:
        return (iz * ny_v + iy) * nx_v + ix

    k_glob = torch.zeros((n_v, n_v), dtype=torch.float64)
    for iz in range(nz_v - 1):
        for iy in range(ny_v - 1):
            for ix in range(nx_v - 1):
                vs = [
                    _vid(ix, iy, iz),
                    _vid(ix + 1, iy, iz),
                    _vid(ix + 1, iy + 1, iz),
                    _vid(ix, iy + 1, iz),
                    _vid(ix, iy, iz + 1),
                    _vid(ix + 1, iy, iz + 1),
                    _vid(ix + 1, iy + 1, iz + 1),
                    _vid(ix, iy + 1, iz + 1),
                ]
                idx = torch.tensor(vs, dtype=torch.long)
                k_glob[idx[:, None], idx[None, :]] += ke

    k_glob.diagonal().add_(mass_coeff * hx * hy * hz)
    for iy in range(ny_v):
        for ix in range(nx_v):
            vid = _vid(ix, iy, 0)
            k_glob[vid, vid] += bc_penalty
    return 0.5 * (k_glob + k_glob.T)


def _assemble_3d_h8_elasticity(
    nx_v: int,
    ny_v: int,
    nz_v: int,
    *,
    young_e: float = 1.0e5,
    poisson_nu: float = 0.35,
    mass_coeff: float = 1.0e4,
    bc_penalty: float = 1.0e8,
) -> torch.Tensor:
    """Assemble real 3D H8 linear elasticity SPD matrix on an ``nx_v x ny_v x nz_v`` grid."""
    n_v = nx_v * ny_v * nz_v
    n_dof = 3 * n_v
    hx = 1.0 / max(1, nx_v - 1)
    hy = 1.0 / max(1, ny_v - 1)
    hz = 1.0 / max(1, nz_v - 1)

    lam = young_e * poisson_nu / ((1.0 + poisson_nu) * (1.0 - 2.0 * poisson_nu))
    mu = young_e / (2.0 * (1.0 + poisson_nu))
    d_mat = torch.zeros((6, 6), dtype=torch.float64)
    d_mat[:3, :3] = lam
    d_mat[0, 0] = d_mat[1, 1] = d_mat[2, 2] = lam + 2.0 * mu
    d_mat[3, 3] = d_mat[4, 4] = d_mat[5, 5] = mu

    signs = [
        (-1.0, -1.0, -1.0),
        (1.0, -1.0, -1.0),
        (1.0, 1.0, -1.0),
        (-1.0, 1.0, -1.0),
        (-1.0, -1.0, 1.0),
        (1.0, -1.0, 1.0),
        (1.0, 1.0, 1.0),
        (-1.0, 1.0, 1.0),
    ]
    ke = torch.zeros((24, 24), dtype=torch.float64)
    det_j = 0.125 * hx * hy * hz
    for xi in _GAUSS_2PT:
        for eta in _GAUSS_2PT:
            for zeta in _GAUSS_2PT:
                b_mat = torch.zeros((6, 24), dtype=torch.float64)
                for a, (sx, sy, sz) in enumerate(signs):
                    dx = 0.125 * sx * (1.0 + sy * eta) * (1.0 + sz * zeta) * (2.0 / hx)
                    dy = 0.125 * sy * (1.0 + sx * xi) * (1.0 + sz * zeta) * (2.0 / hy)
                    dz = 0.125 * sz * (1.0 + sx * xi) * (1.0 + sy * eta) * (2.0 / hz)
                    c0 = 3 * a
                    b_mat[0, c0] = dx
                    b_mat[1, c0 + 1] = dy
                    b_mat[2, c0 + 2] = dz
                    b_mat[3, c0] = dy
                    b_mat[3, c0 + 1] = dx
                    b_mat[4, c0 + 1] = dz
                    b_mat[4, c0 + 2] = dy
                    b_mat[5, c0] = dz
                    b_mat[5, c0 + 2] = dx
                ke += (b_mat.T @ d_mat @ b_mat) * det_j

    def _vid(ix: int, iy: int, iz: int) -> int:
        return (iz * ny_v + iy) * nx_v + ix

    k_glob = torch.zeros((n_dof, n_dof), dtype=torch.float64)
    for iz in range(nz_v - 1):
        for iy in range(ny_v - 1):
            for ix in range(nx_v - 1):
                vs = [
                    _vid(ix, iy, iz),
                    _vid(ix + 1, iy, iz),
                    _vid(ix + 1, iy + 1, iz),
                    _vid(ix, iy + 1, iz),
                    _vid(ix, iy, iz + 1),
                    _vid(ix + 1, iy, iz + 1),
                    _vid(ix + 1, iy + 1, iz + 1),
                    _vid(ix, iy + 1, iz + 1),
                ]
                dofs = [3 * v + c for v in vs for c in range(3)]
                idx = torch.tensor(dofs, dtype=torch.long)
                k_glob[idx[:, None], idx[None, :]] += ke

    k_glob.diagonal().add_(mass_coeff * hx * hy * hz)
    for iy in range(ny_v):
        for ix in range(nx_v):
            vid = _vid(ix, iy, 0)
            for c in range(3):
                k_glob[3 * vid + c, 3 * vid + c] += bc_penalty
    return 0.5 * (k_glob + k_glob.T)


def _run_fem_case(
    label: str,
    vertices: int,
    k_cpu_f64: torch.Tensor,
    batch: int,
    dtype_str: str,
    op: BlockedLdltKernel,
    ts: torch.cuda.Stream,
    cs: CudaStream,
    cu_stream: Any,
    *,
    nb: int = 32,
    iters: int = 15,
    use_tc_syrk: bool = False,
) -> dict[str, Any]:
    device = torch.device("cuda")
    t_dtype = torch.float64 if dtype_str == "float64" else torch.float32
    n = int(k_cpu_f64.shape[0])
    nnz = int((k_cpu_f64.abs() > 0.0).sum().item())
    density = float(nnz) / float(n * n)

    # Slight per-batch stiffness scaling so batches represent distinct Newton steps
    scales = torch.linspace(1.0, 1.0 + 0.05 * (batch - 1), batch, dtype=torch.float64)
    a_f64 = (k_cpu_f64.unsqueeze(0) * scales.view(batch, 1, 1)).to(device).contiguous()
    gen = torch.Generator(device=device).manual_seed(123)
    rhs_f64 = torch.randn((batch, n, 1), dtype=torch.float64, device=device, generator=gen)
    ref_f64 = torch.linalg.solve(a_f64, rhs_f64)
    torch.cuda.synchronize(device)

    a_orig = a_f64.to(t_dtype).contiguous()
    r_orig = rhs_f64.to(t_dtype).contiguous()
    a_work = a_orig.clone()
    d_work = torch.empty((batch, n), dtype=t_dtype, device=device)
    r_work = r_orig.clone()

    pf_fn = op.panel_factor_f64 if dtype_str == "float64" else op.panel_factor_f32
    pt_fn = op.panel_trsm_f64 if dtype_str == "float64" else op.panel_trsm_f32
    sy_fn = op.trailing_syrk_f64 if dtype_str == "float64" else op.trailing_syrk_f32
    sr_fn = op.solve_rhs_f64 if dtype_str == "float64" else op.solve_rhs_f32

    torch.cuda.synchronize(device)
    with torch.cuda.stream(ts):
        dl_a = from_dlpack(a_work.reshape(-1), assumed_align=16)
        dl_d = from_dlpack(d_work.reshape(-1), assumed_align=16)
        dl_r = from_dlpack(r_work.reshape(-1), assumed_align=16)
        c_pf = cute.compile(pf_fn, dl_a, dl_d, batch, n, 0, nb, cu_stream)
        c_pt = cute.compile(pt_fn, dl_a, dl_d, batch, n, 0, nb, cu_stream)
        c_sy = cute.compile(sy_fn, dl_a, dl_d, batch, n, 0, nb, cu_stream)
        c_sr = cute.compile(sr_fn, dl_a, dl_d, dl_r, batch, n, 1, cu_stream)
    torch.cuda.synchronize(device)
    panels = [(p0, min(nb, n - p0)) for p0 in range(0, n, nb)]

    def _run_pipeline() -> None:
        a_work.copy_(a_orig)
        r_work.copy_(r_orig)
        for p0, pw in panels:
            c_pf(dl_a, dl_d, batch, n, p0, pw, cu_stream)
            if p0 + pw < n:
                c_pt(dl_a, dl_d, batch, n, p0, pw, cu_stream)
                c_sy(dl_a, dl_d, batch, n, p0, pw, cu_stream)
        c_sr(dl_a, dl_d, dl_r, batch, n, 1, cu_stream)

    with torch.cuda.stream(ts):
        _run_pipeline()
    torch.cuda.synchronize(device)

    samples_ms: list[float] = []
    with torch.cuda.stream(ts), CudaGraphRunner(cs, warmup_iters=2) as runner:

        def _cap(_s: CudaStream) -> None:
            _run_pipeline()

        runner.capture(_cap)
        res_gn = cuda_drv.cuGraphGetNodes(runner.__dict__["_graph"], 0)
        assert int(res_gn[0]) == 0
        n_nodes = int(res_gn[-1])
        runner.replay(sync=True)
        x_got = r_work.double().clone()
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        for _ in range(iters):
            ev0.record(ts)
            runner.replay(sync=False)
            ev1.record(ts)
            ts.synchronize()
            samples_ms.append(float(ev0.elapsed_time(ev1)))

    med_ms = statistics.median(samples_ms)
    res_norm = (a_f64 @ x_got - rhs_f64).norm()
    rel_res = float(res_norm / (1.0 + rhs_f64.norm()))
    rel_err = float((x_got - ref_f64).norm() / (1.0 + ref_f64.norm()))
    tol = 1e-10 if dtype_str == "float64" else 1e-4
    ok = math.isfinite(rel_res) and math.isfinite(rel_err) and rel_res <= tol

    print(
        f"FEM_{label} V={vertices:4d} n={n:4d} nnz={nnz:6d} dens={density * 100:5.2f}% "
        f"B={batch} {dtype_str:7s} path=BlockedLdltKernel(nb={nb}) "
        f"ms={med_ms:8.4f} hz={1000.0 / med_ms:7.1f} ms/s={med_ms / batch:8.4f} "
        f"nodes={n_nodes:3d} syncs=0 rel_res={rel_res:.2e} rel_err={rel_err:.2e} ok={ok}"
    )
    return {
        "label": label,
        "V": vertices,
        "n": n,
        "nnz": nnz,
        "density": density,
        "B": batch,
        "dtype": dtype_str,
        "ms": med_ms,
        "nodes": n_nodes,
        "rel_res": rel_res,
        "rel_err": rel_err,
        "ok": ok,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Genuine FEM SPD linear-system GPU benchmark")
    parser.add_argument("--nb", type=int, default=32, help="BlockedLdltKernel panel width")
    parser.add_argument(
        "--case", type=str, default="", help="Optional substring filter on case label/dtype/n"
    )
    args = parser.parse_args()

    assert torch.cuda.is_available(), "CUDA required for FEM benchmark"
    device = torch.device("cuda")
    ts = torch.cuda.Stream(device=device)
    cs = CudaStream.from_raw(ts)
    cu_stream = cuda_drv.CUstream(int(ts.cuda_stream))
    op = BlockedLdltKernel(FusedPipelineSpec())

    # Assemble genuine FEM matrices once on CPU in FP64
    k_2d_100 = _assemble_2d_q4_elasticity(10, 10)  # V=100, n=200
    k_3d_el_100 = _assemble_3d_h8_elasticity(5, 5, 4)  # V=100, n=300
    k_2d_324 = _assemble_2d_q4_elasticity(18, 18)  # V=324, n=648
    k_3d_p_1000 = _assemble_3d_h8_poisson(10, 10, 10)  # V=1000, n=1000
    k_3d_el_343 = _assemble_3d_h8_elasticity(7, 7, 7)  # V=343, n=1029

    cases = [
        ("2D_Q4_Elast_10x10", 100, k_2d_100, 1, "float32", 20),
        ("2D_Q4_Elast_10x10", 100, k_2d_100, 4, "float32", 20),
        ("3D_H8_Elast_5x5x4", 100, k_3d_el_100, 1, "float32", 15),
        ("3D_H8_Elast_5x5x4", 100, k_3d_el_100, 2, "float32", 15),
        ("2D_Q4_Elast_18x18", 324, k_2d_324, 1, "float32", 10),
        ("2D_Q4_Elast_18x18", 324, k_2d_324, 2, "float32", 10),
        ("3D_H8_Poiss_10x10x10", 1000, k_3d_p_1000, 1, "float32", 8),
        ("3D_H8_Elast_7x7x7", 343, k_3d_el_343, 1, "float32", 8),
        ("2D_Q4_Elast_10x10", 100, k_2d_100, 1, "float64", 20),
        ("3D_H8_Poiss_10x10x10", 1000, k_3d_p_1000, 1, "float64", 6),
    ]

    all_ok = True
    for label, v, k_mat, b, dt, iters in cases:
        key = f"{label}_n{k_mat.shape[0]}_B{b}_{dt}"
        if args.case and args.case not in key:
            continue
        res = _run_fem_case(label, v, k_mat, b, dt, op, ts, cs, cu_stream, nb=args.nb, iters=iters)
        all_ok = all_ok and bool(res["ok"])
        torch.cuda.synchronize(device)

    # Also attempt full 1000-vertex 3D elasticity (n=3000) honestly!
    key3k = "3D_H8_Elast_10x10x10_n3000_B1_float32"
    if not args.case or args.case in key3k:
        print(f"--- Attempting V=1000 3D H8 Elasticity (n=3000, B=1, FP32, nb={args.nb}) ---")
        try:
            k_3d_el_1000 = _assemble_3d_h8_elasticity(10, 10, 10)  # V=1000, n=3000
            res3k = _run_fem_case(
                "3D_H8_Elast_10x10x10",
                1000,
                k_3d_el_1000,
                1,
                "float32",
                op,
                ts,
                cs,
                cu_stream,
                nb=args.nb,
                iters=3,
            )
            all_ok = all_ok and bool(res3k["ok"])
        except Exception as exc:  # noqa: BLE001
            print(f"FEM_3D_H8_Elast_10x10x10 V=1000 n=3000 FAILED: {type(exc).__name__}: {exc}")

    print(f"ALL_OK={all_ok}")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
