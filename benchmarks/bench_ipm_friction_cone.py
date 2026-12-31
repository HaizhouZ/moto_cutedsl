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
    FilterLineSearchGlobalization,
    GondzioBarrier,
    LqOptimizer,
    MehrotraBarrier,
    MonotoneBarrier,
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
    lq = opt._lqoc  # noqa: SLF001
    is_mehrotra = lq._uses_mehrotra()  # noqa: SLF001
    eq_h = ch.equality

    y0 = lq._y_f32.unwrap().view(batch_size, lq._ny).double()  # noqa: SLF001
    lam0 = lq._lam_f32.unwrap().view(batch_size, lq._ne).double()  # noqa: SLF001
    s0 = lq._s_f32.unwrap().view(batch_size, lq._ni).double().clamp_min(1e-12)  # noqa: SLF001
    z0 = lq._z_f32.unwrap().view(batch_size, lq._ni).double().clamp_min(1e-12)  # noqa: SLF001
    mu0 = lq._mu_f32.unwrap().double()  # noqa: SLF001
    wrap: Any = type(lq._y_f32)  # noqa: SLF001
    unwrap = lambda h: h.unwrap() if hasattr(h, "unwrap") else h  # noqa: E731

    def _cap(_s: CudaStream) -> None:
        with torch.cuda.stream(t_stream):
            nodes, edges, lam_i, lam_t = lq.build_blocks(
                wrap(y0), wrap(lam0), wrap(s0), wrap(z0), stream=_s
            )
            stats = lq._stationarity_per_node(nodes, edges, lam_i, lam_t)  # noqa: SLF001
            if is_mehrotra:
                rc_aff = [n.s * n.z for n in nodes]
                cond_aff = lq._condense_nodes(nodes, stats, rc_aff)  # noqa: SLF001
                (ns_aff, _, _, _), saved_eq = eq_h.factor_and_solve_step(
                    bk, cond_aff, edges, backward_pass=bp
                )
                ds_al, dz_al = lq._recover_ineq_steps(nodes, ns_aff, rc_aff)  # noqa: SLF001
                ds_a = unwrap(bk.cat(tuple(wrap(t) for t in ds_al), dim=-1))
                dz_a = unwrap(bk.cat(tuple(wrap(t) for t in dz_al), dim=-1))
                ap_a, ad_a = lq._ftb.step_sizes(s0, z0, ds_a, dz_a)  # noqa: SLF001
                gap = (s0 * z0).sum(dim=1) / float(lq._ni)  # noqa: SLF001
                gap_a = (
                    (s0 + ap_a.unsqueeze(-1) * ds_a).clamp_min(1e-12)
                    * (z0 + ad_a.unsqueeze(-1) * dz_a).clamp_min(1e-12)
                ).sum(dim=1) / float(lq._ni)  # noqa: SLF001
                mu_c = lq._barrier.mehrotra_mu(gap, gap_a)  # noqa: SLF001
                rc_l = [
                    n.s * n.z + ds_i * dz_i - mu_c.unsqueeze(-1)
                    for n, ds_i, dz_i in zip(nodes[:-1], ds_al, dz_al, strict=True)
                ] + [nodes[-1].s * nodes[-1].z]
                cond = lq._condense_nodes(nodes, stats, rc_l)  # noqa: SLF001
                step_tuple = eq_h.solve_step_with_factors(saved_eq, cond, edges)
                if lq._mcc_steps() > 0:  # noqa: SLF001
                    step_tuple, rc_l = lq._run_gondzio_mcc(  # noqa: SLF001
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
                lq._recover_ineq_steps(nodes, step_tuple[0], rc_l)  # noqa: SLF001
            else:
                rc_l = [
                    (n.s * n.z - mu0.unsqueeze(-1)) if int(n.s.shape[1]) > 0 else n.s * n.z
                    for n in nodes
                ]
                cond = lq._condense_nodes(nodes, stats, rc_l)  # noqa: SLF001
                ns, _, _, _ = eq_h.solve_step(bk, cond, edges, backward_pass=bp)
                lq._recover_ineq_steps(nodes, ns, rc_l)  # noqa: SLF001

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
                f"tot={r['total_est_ms']:6.2f}ms conv={str(r['converged']):5s} "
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


def main() -> None:
    ap = argparse.ArgumentParser(description="Friction-cone + torque-limit IPM benchmark")
    ap.add_argument("--markdown", action="store_true", help="Emit Markdown table rows")
    args = ap.parse_args()
    run_ipm_suite(markdown=args.markdown)


if __name__ == "__main__":
    main()
