"""User-facing RTX 4090 friction-cone + torque-limit IPM benchmark (``SYNCS=0`` CUDA Graph).

Fair apples-to-apples comparison: **EVERY** preset uses the exact same
``FilterLineSearchGlobalization()`` across orthogonal ``(preset, mehrotra, barrier_strategy)``
combinations on:
- Go2 stance pyramid friction cone + torque limits (``T=8`` and ``T=32``, ``B=1, 4, 32``)
- G1 29-DoF dual-foot pyramid friction cone + torque limits (``T=16``, ``B=1, 4, 32``)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

import torch
from kCuteDSL.aot import CudaGraphRunner, CudaStream

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tests.test_friction_cone_ipm_gpu import build_friction_cone_formulation  # noqa: E402
from tests.torch_backend import TorchCudaBlockLinalgBackend  # noqa: E402

from moto_cutedsl import (  # noqa: E402
    AdaptiveLoqoBarrier,
    ConstraintHandlingSpec,
    FactorGraph,
    FilterLineSearchGlobalization,
    GondzioBarrier,
    HardwareSpec,
    ImplicitIpm,
    LqOptimizer,
    MehrotraBarrier,
    MonotoneBarrier,
    NullSpaceProjection,
    SocpConeHandling,
    SolverConfig,
)
from moto_cutedsl.backward_pass import BlockCyclicElimination  # noqa: E402
from moto_cutedsl.optimizers.sqp import SqpIpmSpec  # noqa: E402


def _bench_graph_step(
    *,
    batch_size: int,
    horizon: int,
    nx: int,
    n_feet: int,
    n_tau: int,
    preset_name: str,
    ch: ConstraintHandlingSpec,
    glob: Any,
    iters: int = 20,
) -> dict[str, Any]:
    form, nu, ni = build_friction_cone_formulation(
        batch_size=batch_size,
        horizon=horizon,
        nx=nx,
        n_feet=n_feet,
        n_tau=n_tau,
    )
    spec = SqpIpmSpec(
        batch_size=batch_size,
        horizon=horizon,
        state_dim=nx,
        input_dim=nu,
        eq_dim=horizon * nx,
        ineq_dim=horizon * ni,
        max_sqp_iters=80,
        mu_init=0.5,
        eq_tol=1e-5,
        ineq_tol=1e-5,
        stat_tol=1e-4,
    )
    bk = TorchCudaBlockLinalgBackend()
    bp = BlockCyclicElimination(bk, precision_mode="fp64")
    opt = LqOptimizer(
        spec,
        form,
        backend=bk,
        constraint_handling=ch,
        globalization=glob(),
        backward_pass=bp,
    )
    # 1) Measure single-step CUDA Graph replay latency (SYNCS=0, zero .item())
    stream = CudaStream.create()
    t_stream = torch.cuda.ExternalStream(stream.handle)
    torch.cuda.synchronize()
    runner = CudaGraphRunner(stream=stream)
    lq = opt._lqoc
    is_mehrotra = lq._uses_mehrotra()
    eq_h = ch.equality

    y0 = lq._y_f32.unwrap().view(batch_size, lq._ny).double()
    lam0 = lq._lam_f32.unwrap().view(batch_size, lq._ne).double()
    s0 = lq._s_f32.unwrap().view(batch_size, lq._ni).double().clamp_min(1e-12)
    z0 = lq._z_f32.unwrap().view(batch_size, lq._ni).double().clamp_min(1e-12)
    mu0 = lq._mu_f32.unwrap().double()
    wrap: Any = type(lq._y_f32)
    unwrap = lambda h: h.unwrap() if hasattr(h, "unwrap") else h  # noqa: E731

    def _cap(_s: CudaStream) -> None:
        with torch.cuda.stream(t_stream):
            nodes, edges, lam_i, lam_t = lq.build_blocks(
                wrap(y0), wrap(lam0), wrap(s0), wrap(z0), stream=_s
            )
            stats = lq._stationarity_per_node(nodes, edges, lam_i, lam_t)
            if is_mehrotra:
                rc_aff = [n.s * n.z for n in nodes]
                cond_aff = lq._condense_nodes(nodes, stats, rc_aff)
                (ns_aff, _, _, _), saved_eq = eq_h.factor_and_solve_step(
                    bk, cond_aff, edges, backward_pass=bp
                )
                ds_al, dz_al = lq._recover_ineq_steps(nodes, ns_aff, rc_aff)
                ds_a = unwrap(bk.cat(tuple(wrap(t) for t in ds_al), dim=-1))
                dz_a = unwrap(bk.cat(tuple(wrap(t) for t in dz_al), dim=-1))
                ap_a, ad_a = lq._ftb.step_sizes(s0, z0, ds_a, dz_a)
                gap = (s0 * z0).sum(dim=1) / float(lq._ni)
                gap_a = (
                    (s0 + ap_a.unsqueeze(-1) * ds_a).clamp_min(1e-12)
                    * (z0 + ad_a.unsqueeze(-1) * dz_a).clamp_min(1e-12)
                ).sum(dim=1) / float(lq._ni)
                mu_c = lq._barrier.mehrotra_mu(gap, gap_a)
                rc_l = [
                    n.s * n.z + ds_i * dz_i - mu_c.unsqueeze(-1)
                    for n, ds_i, dz_i in zip(nodes[:-1], ds_al, dz_al, strict=True)
                ] + [nodes[-1].s * nodes[-1].z]
                cond = lq._condense_nodes(nodes, stats, rc_l)
                step_tuple = eq_h.solve_step_with_factors(saved_eq, cond, edges)
                if lq._mcc_steps() > 0:
                    step_tuple, rc_l = lq._run_gondzio_mcc(
                        nodes,
                        edges,
                        stats,
                        s0,
                        z0,
                        mu_c,
                        rc_l,
                        step_tuple,
                        saved_eq,
                        eq_h,
                        _s,
                    )
                lq._recover_ineq_steps(nodes, step_tuple[0], rc_l)
            else:
                rc_l = [
                    (n.s * n.z - mu0.unsqueeze(-1)) if int(n.s.shape[1]) > 0 else n.s * n.z
                    for n in nodes
                ]
                cond = lq._condense_nodes(nodes, stats, rc_l)
                ns, _, _, _ = eq_h.solve_step(bk, cond, edges, backward_pass=bp)
                lq._recover_ineq_steps(nodes, ns, rc_l)

    runner.capture(_cap)
    for _ in range(3):
        runner.replay(sync=False)
    torch.cuda.synchronize()
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    ev0.record(t_stream)
    for _ in range(iters):
        runner.replay(sync=False)
    ev1.record(t_stream)
    torch.cuda.synchronize()
    step_ms = float(ev0.elapsed_time(ev1)) / iters

    # 2) Measure full convergence metrics
    bk2 = TorchCudaBlockLinalgBackend()
    opt2 = LqOptimizer(
        spec,
        form,
        backend=bk2,
        constraint_handling=ch,
        globalization=glob(),
        backward_pass=BlockCyclicElimination(bk2, precision_mode="fp64"),
    )
    res = opt2.solve()
    m = res.metrics
    return {
        "preset": preset_name,
        "batch": batch_size,
        "horizon": horizon,
        "nx": nx,
        "nu": nu,
        "ni": ni,
        "step_ms": step_ms,
        "total_est_ms": step_ms * m.iterations,
        "converged": res.is_converged(),
        "iters": m.iterations,
        "eq": m.max_eq_res,
        "ineq": m.max_ineq_viol,
        "compl": m.max_compl,
        "stat": m.max_stat_res,
    }


def _print_rows(rows: list[dict[str, Any]], *, markdown: bool) -> None:
    if markdown:
        print(
            "| Scenario | `B` | `T` | `nx/nu/ni` | `step_ms` (Graph) | `iters` "
            "| `total_est_ms` | `conv` | `eq` | `ineq` | `compl` | `stat` |"
        )
        print("|---|---:|---:|---|---:|---:|---:|:---:|---:|---:|---:|---:|")
    for r in rows:
        if markdown:
            print(
                f"| `{r['preset']}` | {r['batch']} | {r['horizon']} "
                f"| `{r['nx']}/{r['nu']}/{r['ni']}` | **{r['step_ms']:.3f}** | {r['iters']} "
                f"| {r['total_est_ms']:.2f} | {'PASS' if r['converged'] else 'FAIL'} "
                f"| `{r['eq']:.1e}` | `{r['ineq']:.1e}` | `{r['compl']:.1e}` | `{r['stat']:.1e}` |"
            )
        else:
            print(
                f"{r['preset']:30s} B={r['batch']:2d} T={r['horizon']:2d} "
                f"step={r['step_ms']:.3f}ms iters={r['iters']:2d} "
                f"tot={r['total_est_ms']:6.2f}ms conv={r['converged']!s:5s} "
                f"eq={r['eq']:.1e} ineq={r['ineq']:.1e} "
                f"compl={r['compl']:.1e} stat={r['stat']:.1e}"
            )


def run_ipm_suite(*, markdown: bool = False) -> list[dict[str, Any]]:
    """Run fair apples-to-apples IPM benchmark (identical ``FilterLineSearchGlobalization``)."""
    shared_glob = FilterLineSearchGlobalization
    presets: list[tuple[str, ConstraintHandlingSpec]] = [
        ("nullspace_monotone", ConstraintHandlingSpec.nullspace_ipm(barrier=MonotoneBarrier())),
        ("nullspace_loqo", ConstraintHandlingSpec.nullspace_ipm(barrier=AdaptiveLoqoBarrier())),
        ("nullspace_mehrotra", ConstraintHandlingSpec.nullspace_ipm(barrier=MehrotraBarrier())),
        (
            "nullspace_gondzio2",
            ConstraintHandlingSpec.nullspace_ipm(barrier=GondzioBarrier(max_corrections=2)),
        ),
        ("implicit_monotone", ConstraintHandlingSpec.implicit_pdipm(barrier=MonotoneBarrier())),
        ("implicit_mehrotra", ConstraintHandlingSpec.implicit_pdipm(barrier=MehrotraBarrier())),
        (
            "implicit_gondzio2",
            ConstraintHandlingSpec.implicit_pdipm(barrier=GondzioBarrier(max_corrections=2)),
        ),
        ("pmm", ConstraintHandlingSpec.pmm()),
        ("piqp", ConstraintHandlingSpec.piqp(rho_init=1e-6, delta_init=1e-6)),
    ]
    scenarios: list[tuple[str, int, int, int, int, tuple[int, ...]]] = [
        ("Go2", 8, 12, 2, 6, (1, 4, 32)),
        ("Go2", 32, 12, 2, 6, (1, 4, 32)),
        ("G1", 16, 24, 2, 12, (1, 4, 32)),
    ]
    rows: list[dict[str, Any]] = []
    for label, horizon, nx, n_feet, n_tau, batches in scenarios:
        for bsz in batches:
            for pname, ch in presets:
                rows.append(
                    _bench_graph_step(
                        batch_size=bsz,
                        horizon=horizon,
                        nx=nx,
                        n_feet=n_feet,
                        n_tau=n_tau,
                        preset_name=f"{label}/{pname}",
                        ch=ch,
                        glob=shared_glob,
                    )
                )
    _print_rows(rows, markdown=markdown)
    return rows


def _bench_unified_pair(
    *,
    label: str,
    batch_size: int,
    horizon: int,
    nx: int,
    n_feet: int,
    n_tau: int,
    preset_name: str,
    ch: ConstraintHandlingSpec,
    iters: int = 20,
) -> dict[str, Any]:
    """Benchmark unfused FP64 vs universal stacked AOT CuTeDSL across ANY preset (``SYNCS=0``)."""
    form, nu, ni = build_friction_cone_formulation(
        batch_size=batch_size,
        horizon=horizon,
        nx=nx,
        n_feet=n_feet,
        n_tau=n_tau,
    )
    spec = SqpIpmSpec(
        batch_size=batch_size,
        horizon=horizon,
        state_dim=nx,
        input_dim=nu,
        eq_dim=horizon * nx,
        ineq_dim=horizon * ni,
        max_sqp_iters=80,
        mu_init=0.5,
        eq_tol=1e-5,
        ineq_tol=1e-5,
        stat_tol=1e-4,
    )
    base_row = _bench_graph_step(
        batch_size=batch_size,
        horizon=horizon,
        nx=nx,
        n_feet=n_feet,
        n_tau=n_tau,
        preset_name=f"{label}/{preset_name}",
        ch=ch,
        glob=FilterLineSearchGlobalization,
        iters=iters,
    )
    bk = TorchCudaBlockLinalgBackend()
    bp = BlockCyclicElimination(bk, precision_mode="mixed_fp32_ir", ir_iters=1)
    opt = LqOptimizer(
        spec,
        form,
        backend=bk,
        constraint_handling=ch,
        globalization=FilterLineSearchGlobalization(),
        backward_pass=bp,
    )
    stream = CudaStream.create()
    t_stream = torch.cuda.ExternalStream(stream.handle)
    torch.cuda.synchronize()
    from moto_cutedsl.solver.model import _AotBceRunnerScope

    lq: Any = opt._lqoc
    is_meh = bool(lq._uses_mehrotra())
    in_h = ch.inequality
    eq_h = ch.equality
    p_reg = float(in_h.primal_reg(1.0))
    d_reg = float(eq_h.dual_reg(1.0))
    wrap: Any = type(lq._y_f32)
    y0 = lq._y_f64.unwrap().view(batch_size, lq._ny)
    lam0 = lq._lam_f64.unwrap().view(batch_size, lq._ne)
    s0 = lq._s_f64.unwrap().view(batch_size, lq._ni).clamp_min(1e-12)
    z0 = lq._z_f64.unwrap().view(batch_size, lq._ni).clamp_min(1e-12)
    mu0 = lq._mu_f64.unwrap()
    s_3d = s0.view(batch_size, horizon, ni).contiguous()
    z_3d = z0.view(batch_size, horizon, ni).contiguous()
    runner = CudaGraphRunner(stream=stream)
    with _AotBceRunnerScope(lq, stream):
        with torch.cuda.stream(t_stream):
            nodes, edges, lam_i, lam_t = lq.build_blocks(
                wrap(y0), wrap(lam0), wrap(s0), wrap(z0), stream=stream
            )
            stk = lq.pack_stacked_ipm_inputs(nodes, edges, lam_i, lam_t)

        def _cap(_s: CudaStream) -> None:
            with torch.cuda.stream(t_stream):
                lq.run_stacked_ipm_graph_step(
                    stk,
                    s_3d,
                    z_3d,
                    mu0,
                    mehrotra=is_meh,
                    primal_reg=p_reg,
                    dual_reg=d_reg,
                    stream=_s,
                )

        with torch.cuda.stream(t_stream):
            lq.run_stacked_ipm_graph_step(
                stk,
                s_3d,
                z_3d,
                mu0,
                mehrotra=is_meh,
                primal_reg=p_reg,
                dual_reg=d_reg,
                stream=stream,
            )
        torch.cuda.synchronize()
        runner.capture(_cap)
        for _ in range(3):
            runner.replay(sync=False)
        torch.cuda.synchronize()
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record(t_stream)
        for _ in range(iters):
            runner.replay(sync=False)
        ev1.record(t_stream)
        torch.cuda.synchronize()
        aot_ms = float(ev0.elapsed_time(ev1)) / iters

    bk2 = TorchCudaBlockLinalgBackend()
    opt2 = LqOptimizer(
        spec,
        form,
        backend=bk2,
        constraint_handling=ch,
        globalization=FilterLineSearchGlobalization(),
        backward_pass=BlockCyclicElimination(bk2, precision_mode="mixed_fp32_ir", ir_iters=1),
    )
    res = opt2.solve()
    m = res.metrics
    return {
        "scenario": label,
        "batch": batch_size,
        "horizon": horizon,
        "preset": preset_name,
        "base_ms": base_row["step_ms"],
        "aot_ms": aot_ms,
        "speedup": base_row["step_ms"] / max(aot_ms, 1e-9),
        "converged": res.is_converged(),
        "iters": m.iterations,
        "eq": m.max_eq_res,
        "compl": m.max_compl,
        "stat": m.max_stat_res,
    }


def run_unified_suite(*, markdown: bool = False, quick: bool = False) -> list[dict[str, Any]]:
    """Run universal stacked AOT CuTeDSL vs unfused FP64 across ALL 9 presets."""
    all_presets: list[tuple[str, ConstraintHandlingSpec]] = [
        ("nullspace_monotone", ConstraintHandlingSpec.nullspace_ipm(barrier=MonotoneBarrier())),
        ("nullspace_loqo", ConstraintHandlingSpec.nullspace_ipm(barrier=AdaptiveLoqoBarrier())),
        ("nullspace_mehrotra", ConstraintHandlingSpec.nullspace_ipm(barrier=MehrotraBarrier())),
        (
            "nullspace_gondzio2",
            ConstraintHandlingSpec.nullspace_ipm(barrier=GondzioBarrier(max_corrections=2)),
        ),
        ("implicit_monotone", ConstraintHandlingSpec.implicit_pdipm(barrier=MonotoneBarrier())),
        ("implicit_mehrotra", ConstraintHandlingSpec.implicit_pdipm(barrier=MehrotraBarrier())),
        (
            "implicit_gondzio2",
            ConstraintHandlingSpec.implicit_pdipm(barrier=GondzioBarrier(max_corrections=2)),
        ),
        ("pmm", ConstraintHandlingSpec.pmm()),
        ("piqp", ConstraintHandlingSpec.piqp(rho_init=1e-6, delta_init=1e-6)),
    ]
    scenarios: list[tuple[str, int, int, int, int, tuple[int, ...]]] = (
        [("Go2", 8, 12, 2, 6, (32,))]
        if quick
        else [
            ("Go2", 8, 12, 2, 6, (1, 4, 32)),
            ("Go2", 32, 12, 2, 6, (1, 4, 32)),
            ("G1", 16, 24, 2, 12, (1, 4, 32)),
        ]
    )
    rows: list[dict[str, Any]] = []
    for label, horizon, nx, n_feet, n_tau, batches in scenarios:
        for bsz in batches:
            for pname, ch in all_presets:
                rows.append(
                    _bench_unified_pair(
                        label=label,
                        batch_size=bsz,
                        horizon=horizon,
                        nx=nx,
                        n_feet=n_feet,
                        n_tau=n_tau,
                        preset_name=pname,
                        ch=ch,
                    )
                )
    if markdown:
        print(
            "| Scenario | `B` | `T` | Preset | Unfused FP64 (`ms`) | **Universal AOT (`ms`)** "
            "| **Speedup** | `conv` | `iters` | `eq` | `compl` | `stat` |"
        )
        print("|---|---:|---:|---|---:|---:|---:|:---:|---:|---:|---:|---:|")
        for r in rows:
            print(
                f"| `{r['scenario']}` | {r['batch']} | {r['horizon']} | `{r['preset']}` "
                f"| {r['base_ms']:.3f} | **{r['aot_ms']:.3f}** | **{r['speedup']:.2f}x** "
                f"| {'PASS' if r['converged'] else 'FAIL'} | {r['iters']} "
                f"| `{r['eq']:.1e}` | `{r['compl']:.1e}` | `{r['stat']:.1e}` |"
            )
    else:
        for r in rows:
            print(
                f"{r['scenario']:4s} B={r['batch']:2d} T={r['horizon']:2d} "
                f"{r['preset']:20s} base={r['base_ms']:.3f}ms aot={r['aot_ms']:.3f}ms "
                f"({r['speedup']:.2f}x) conv={r['converged']!s:5s} it={r['iters']:2d} "
                f"eq={r['eq']:.1e} compl={r['compl']:.1e} stat={r['stat']:.1e}"
            )
    return rows


def _build_socp_graph(
    *,
    batch_size: int,
    horizon: int,
    nx: int,
    n_feet: int,
    n_tau: int,
    mu_fric: float = 0.6,
    tau_max: float = 1.8,
) -> tuple[FactorGraph, Any, Any]:
    dev = torch.device("cuda")
    nu = 3 * n_feet + n_tau
    dt = 0.04
    a_mat = torch.eye(nx, dtype=torch.float64, device=dev)
    half = nx // 2
    for i in range(half):
        a_mat[i, half + i] = dt
    b_mat = torch.zeros((nx, nu), dtype=torch.float64, device=dev)
    for j in range(nu):
        b_mat[half + (j % half), j] = 0.08 * dt
    x_ref = torch.zeros((batch_size, nx), dtype=torch.float64, device=dev)
    x_ref[:, 0] = 0.6
    x_ref[:, 1] = 0.4
    x0 = torch.zeros((batch_size, nx), dtype=torch.float64, device=dev)
    gen = torch.Generator(device=dev).manual_seed(42)
    x0[:, :2] = torch.randn((batch_size, 2), dtype=torch.float64, device=dev, generator=gen) * 0.05
    q_diag = torch.full((nx,), 8.0, dtype=torch.float64, device=dev)
    q_diag[:2] = 60.0
    qt_diag = torch.full((nx,), 12.0, dtype=torch.float64, device=dev)
    qt_diag[:2] = 80.0
    r_mat = torch.diag(torch.full((nu,), 0.05, dtype=torch.float64, device=dev))
    q_mat = torch.diag(q_diag)
    qt_mat = torch.diag(qt_diag)

    c_socp = torch.zeros((3 * n_feet, nu), dtype=torch.float64, device=dev)
    for f in range(n_feet):
        c_socp[3 * f + 0, 3 * f + 2] = -mu_fric
        c_socp[3 * f + 1, 3 * f + 0] = -1.0
        c_socp[3 * f + 2, 3 * f + 1] = -1.0
    c_tau = torch.zeros((2 * n_tau, nu), dtype=torch.float64, device=dev)
    for j in range(n_tau):
        c_tau[2 * j, 3 * n_feet + j] = 1.0
        c_tau[2 * j + 1, 3 * n_feet + j] = -1.0
    b_tau = torch.full((2 * n_tau,), -tau_max, dtype=torch.float64, device=dev)

    g = FactorGraph(f"socp_{horizon}_{batch_size}", batch_size=batch_size)
    xs = g.syms("x", horizon + 1, nx)
    us = g.syms("u", horizon, nu)
    q_lin = -(x_ref @ q_mat).unsqueeze(1).expand(batch_size, horizon, nx)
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
        a_mat @ xs[:-1] + b_mat @ us - xs[1:] == 0, handling=NullSpaceProjection(), name="dyn"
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
    return g, xs, us


def run_socp_suite(*, markdown: bool = False, quick: bool = False) -> list[dict[str, Any]]:
    """Run native 3D Lorentz ``SocpConeHandling`` vs 6-face pyramid comparison."""
    mu_fric = 0.6
    scenarios: list[tuple[str, int, int, int, int, tuple[int, ...]]] = (
        [("Go2", 8, 12, 2, 6, (1, 4))]
        if quick
        else [
            ("Go2", 8, 12, 2, 6, (1, 4, 32)),
            ("G1", 16, 24, 2, 12, (1, 4, 32)),
        ]
    )
    rows: list[dict[str, Any]] = []
    for label, horizon, nx, n_feet, n_tau, batches in scenarios:
        for bsz in batches:
            g, _xs, us = _build_socp_graph(
                batch_size=bsz,
                horizon=horizon,
                nx=nx,
                n_feet=n_feet,
                n_tau=n_tau,
                mu_fric=mu_fric,
            )
            cfg = SolverConfig(
                tol=1e-5,
                eq_tol=1e-5,
                stat_tol=1e-4,
                max_iters=80,
                globalization=FilterLineSearchGlobalization(),
            )
            comp: Any = g.compile(config=cfg, hw=HardwareSpec())
            stream = CudaStream.create()
            t_stream = torch.cuda.ExternalStream(stream.handle)
            torch.cuda.synchronize()
            from moto_cutedsl.solver.model import _AotBceRunnerScope

            s_obj: Any = comp.solver
            ni_st = 3 * n_feet + 2 * n_tau
            wrap: Any = type(s_obj._y_f32)
            y0 = s_obj._y_f64.unwrap().view(bsz, s_obj._ny)
            lam0 = s_obj._lam_f64.unwrap().view(bsz, s_obj._ne)
            s0 = s_obj._s_f64.unwrap().view(bsz, s_obj._ni)
            z0 = s_obj._z_f64.unwrap().view(bsz, s_obj._ni)
            mu0 = s_obj._mu_f64.unwrap()
            s_3d = s0.view(bsz, horizon, ni_st).contiguous()
            z_3d = z0.view(bsz, horizon, ni_st).contiguous()
            runner = CudaGraphRunner(stream=stream)
            with _AotBceRunnerScope(s_obj, stream):
                with torch.cuda.stream(t_stream):
                    nodes, edges, lam_i, lam_t = s_obj.build_blocks(
                        wrap(y0), wrap(lam0), wrap(s0), wrap(z0), stream=stream
                    )
                    stk = s_obj.pack_stacked_ipm_inputs(nodes, edges, lam_i, lam_t)

                def _cap(
                    _s: CudaStream,
                    _ts: Any = t_stream,
                    _so: Any = s_obj,
                    _stk: Any = stk,
                    _s3: Any = s_3d,
                    _z3: Any = z_3d,
                    _m0: Any = mu0,
                ) -> None:
                    with torch.cuda.stream(_ts):
                        _so.run_stacked_socp_graph_step(
                            _stk, _s3, _z3, _m0, mehrotra=True, stream=_s
                        )

                with torch.cuda.stream(t_stream):
                    s_obj.run_stacked_socp_graph_step(
                        stk, s_3d, z_3d, mu0, mehrotra=True, stream=stream
                    )
                torch.cuda.synchronize()
                runner.capture(_cap)
                for _ in range(3):
                    runner.replay(sync=False)
                torch.cuda.synchronize()
                ev0 = torch.cuda.Event(enable_timing=True)
                ev1 = torch.cuda.Event(enable_timing=True)
                ev0.record(t_stream)
                for _ in range(10):
                    runner.replay(sync=False)
                ev1.record(t_stream)
                torch.cuda.synchronize()
                step_ms = float(ev0.elapsed_time(ev1)) / 10.0

            sol = comp.solve()
            u_sol = sol(us)
            rad_viol = -1e9
            for f in range(n_feet):
                fx = u_sol[:, :, 3 * f + 0]
                fy = u_sol[:, :, 3 * f + 1]
                fz = u_sol[:, :, 3 * f + 2]
                v = float((torch.sqrt(fx * fx + fy * fy) - mu_fric * fz).max().item())
                rad_viol = max(rad_viol, v)
            rows.append(
                {
                    "mode": f"{label}/socp_3d",
                    "batch": bsz,
                    "horizon": horizon,
                    "ni_stage": ni_st,
                    "step_ms": step_ms,
                    "iters": sol.iterations,
                    "converged": sol.converged,
                    "radial_viol": rad_viol,
                    "eq": sol.max_eq_residual,
                    "compl": sol.max_compl_residual,
                    "stat": sol.max_stat_residual,
                }
            )
    if markdown:
        print(
            "| Mode | `B` | `T` | `ni_stage` | `step_ms` (Graph) | `iters` "
            "| `conv` | `radial_viol` | `eq` | `compl` | `stat` |"
        )
        print("|---|---:|---:|---:|---:|---:|:---:|---:|---:|---:|---:|")
        for r in rows:
            print(
                f"| `{r['mode']}` | {r['batch']} | {r['horizon']} | {r['ni_stage']} "
                f"| **{r['step_ms']:.3f}** | {r['iters']} | {'PASS' if r['converged'] else 'FAIL'} "
                f"| `{r['radial_viol']:.1e}` | `{r['eq']:.1e}` | `{r['compl']:.1e}` "
                f"| `{r['stat']:.1e}` |"
            )
    else:
        for r in rows:
            print(
                f"{r['mode']:16s} B={r['batch']:2d} T={r['horizon']:2d} "
                f"step={r['step_ms']:.3f}ms it={r['iters']:2d} conv={r['converged']!s:5s} "
                f"rad={r['radial_viol']:.1e} eq={r['eq']:.1e} "
                f"compl={r['compl']:.1e} stat={r['stat']:.1e}"
            )
    return rows


def run_hardware_suite(*, markdown: bool = False, quick: bool = False) -> list[dict[str, Any]]:
    """Benchmark ``g1_29dof`` (``ny=99``) and ``tiny_mpc`` (``nx=4``) under CUDA Graph."""
    from moto_cutedsl.solver.model import _AotBceRunnerScope

    dev = torch.device("cuda")
    cfg = SolverConfig(
        tol=1e-5,
        eq_tol=1e-5,
        stat_tol=1e-4,
        max_iters=40,
        globalization=FilterLineSearchGlobalization(),
    )
    cases: list[tuple[str, int, int, int, int]] = (
        [("g1_29dof", 4, 16, 70, 29), ("tiny_mpc", 16, 16, 4, 2)]
        if quick
        else [
            ("g1_29dof", 1, 16, 70, 29),
            ("g1_29dof", 4, 16, 70, 29),
            ("g1_29dof", 32, 16, 70, 29),
            ("tiny_mpc", 1, 16, 4, 2),
            ("tiny_mpc", 16, 16, 4, 2),
            ("tiny_mpc", 128, 16, 4, 2),
        ]
    )
    rows: list[dict[str, Any]] = []
    for name, bsz, horizon, nx, nu in cases:
        dt = 0.02 if name == "g1_29dof" else 0.05
        a_m = torch.eye(nx, dtype=torch.float64, device=dev)
        b_m = torch.zeros((nx, nu), dtype=torch.float64, device=dev)
        if name == "g1_29dof":
            for i in range(nu):
                a_m[i, 35 + i] = dt
                b_m[35 + i, i] = dt * 0.5
            q_m = torch.eye(nx, dtype=torch.float64, device=dev) * 2.0
            r_m = torch.eye(nu, dtype=torch.float64, device=dev) * 0.2
            x0 = torch.zeros((bsz, nx), dtype=torch.float64, device=dev)
            x0[:, :3] = 0.05
            c_u = torch.cat(
                (
                    torch.eye(18, nu, dtype=torch.float64, device=dev),
                    -torch.eye(18, nu, dtype=torch.float64, device=dev),
                ),
                dim=0,
            )
            d_u = torch.full((36,), -1.5, dtype=torch.float64, device=dev)
        else:
            a_m[0, 2] = dt
            a_m[1, 3] = dt
            b_m[2, 0] = dt
            b_m[3, 1] = dt
            q_m = torch.eye(nx, dtype=torch.float64, device=dev) * 4.0
            r_m = torch.eye(nu, dtype=torch.float64, device=dev) * 0.1
            x0 = torch.tensor([[0.4, -0.3, 0.0, 0.0]], dtype=torch.float64, device=dev).expand(
                bsz, nx
            )
            c_u = torch.cat(
                (
                    torch.eye(nu, dtype=torch.float64, device=dev),
                    -torch.eye(nu, dtype=torch.float64, device=dev),
                ),
                dim=0,
            )
            d_u = torch.full((2 * nu,), -2.0, dtype=torch.float64, device=dev)

        g = FactorGraph(f"hw_{name}_{bsz}", batch_size=bsz)
        xs = g.syms("x", horizon + 1, nx)
        us = g.syms("u", horizon, nu)
        g.minimize(
            0.5 * (xs[:-1].T @ q_m @ xs[:-1])
            + 0.5 * (us.T @ r_m @ us)
            + 0.5 * (xs[-1].T @ q_m @ xs[-1])
        )
        g.subject_to(xs[0] == x0, name="init")
        g.subject_to(
            a_m @ xs[:-1] + b_m @ us - xs[1:] == 0, handling=NullSpaceProjection(), name="dyn"
        )
        g.subject_to(
            c_u @ us + d_u <= 0.0,
            handling=ImplicitIpm(barrier=MehrotraBarrier()),
            name="u_box",
        )
        comp: Any = g.compile(config=cfg, hw=HardwareSpec())
        s_obj: Any = comp.solver
        stream = CudaStream.create()
        t_stream = torch.cuda.ExternalStream(stream.handle)
        torch.cuda.synchronize()
        wrap: Any = type(s_obj._y_f32)
        y0 = s_obj._y_f64.unwrap().view(bsz, s_obj._ny)
        lam0 = s_obj._lam_f64.unwrap().view(bsz, s_obj._ne)
        s0 = s_obj._s_f64.unwrap().view(bsz, s_obj._ni)
        z0 = s_obj._z_f64.unwrap().view(bsz, s_obj._ni)
        mu0 = s_obj._mu_f64.unwrap()
        ni_st = s_obj._ni // horizon
        s_3d = s0.view(bsz, horizon, ni_st).contiguous()
        z_3d = z0.view(bsz, horizon, ni_st).contiguous()
        runner = CudaGraphRunner(stream=stream)
        with _AotBceRunnerScope(s_obj, stream):
            with torch.cuda.stream(t_stream):
                nodes, edges, lam_i, lam_t = s_obj.build_blocks(
                    wrap(y0), wrap(lam0), wrap(s0), wrap(z0), stream=stream
                )
                stk = s_obj.pack_stacked_ipm_inputs(nodes, edges, lam_i, lam_t)

            def _cap(
                _s: CudaStream,
                _ts: Any = t_stream,
                _so: Any = s_obj,
                _stk: Any = stk,
                _s3: Any = s_3d,
                _z3: Any = z_3d,
                _m0: Any = mu0,
            ) -> None:
                with torch.cuda.stream(_ts):
                    _so.run_stacked_ipm_graph_step(_stk, _s3, _z3, _m0, mehrotra=True, stream=_s)

            with torch.cuda.stream(t_stream):
                s_obj.run_stacked_ipm_graph_step(stk, s_3d, z_3d, mu0, mehrotra=True, stream=stream)
            torch.cuda.synchronize()
            runner.capture(_cap)
            for _ in range(3):
                runner.replay(sync=False)
            torch.cuda.synchronize()
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record(t_stream)
            for _ in range(15):
                runner.replay(sync=False)
            ev1.record(t_stream)
            torch.cuda.synchronize()
            step_ms = float(ev0.elapsed_time(ev1)) / 15.0

        sol = comp.solve()
        rows.append(
            {
                "scenario": name,
                "batch": bsz,
                "horizon": horizon,
                "nx": nx,
                "nu": nu,
                "step_ms": step_ms,
                "iters": sol.iterations,
                "converged": sol.converged,
                "eq": sol.max_eq_residual,
                "compl": sol.max_compl_residual,
                "stat": sol.max_stat_residual,
                "backend": comp.plan.solver_backend if hasattr(comp.plan, "solver_backend") else "",
            }
        )
    if markdown:
        print(
            "| Scenario | `B` | `T` | `nx, nu` | `step_ms` (Graph) | `iters` "
            "| `conv` | `eq` | `compl` | `stat` |"
        )
        print("|---|---:|---:|---|---:|---:|:---:|---:|---:|---:|")
        for r in rows:
            print(
                f"| `{r['scenario']}` | {r['batch']} | {r['horizon']} "
                f"| `({r['nx']}, {r['nu']})` | **{r['step_ms']:.3f}** | {r['iters']} "
                f"| {'PASS' if r['converged'] else 'FAIL'} "
                f"| `{r['eq']:.1e}` | `{r['compl']:.1e}` | `{r['stat']:.1e}` |"
            )
    else:
        for r in rows:
            print(
                f"{r['scenario']:10s} B={r['batch']:3d} T={r['horizon']:2d} "
                f"step={r['step_ms']:.3f}ms it={r['iters']:2d} conv={r['converged']!s:5s} "
                f"eq={r['eq']:.1e} compl={r['compl']:.1e} stat={r['stat']:.1e}"
            )
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Friction-cone + torque-limit IPM benchmark")
    ap.add_argument(
        "--mode",
        choices=("baseline", "unified", "socp", "hardware", "all"),
        default="all",
        help="Benchmark suite mode",
    )
    ap.add_argument("--markdown", action="store_true", help="Emit Markdown table rows")
    ap.add_argument("--quick", action="store_true", help="Run reduced Go2 smoke set")
    args = ap.parse_args()
    if args.mode in ("unified", "all"):
        run_unified_suite(markdown=args.markdown, quick=args.quick)
    if args.mode in ("socp", "all"):
        run_socp_suite(markdown=args.markdown, quick=args.quick)
    if args.mode in ("hardware", "all"):
        run_hardware_suite(markdown=args.markdown, quick=args.quick)
    if args.mode in ("baseline", "all"):
        run_ipm_suite(markdown=args.markdown)


if __name__ == "__main__":
    main()
