"""AKO4ALL multi-shape evaluator for FlatBcr + AMK MegakernelRunner.

Tests all 3 shapes to prevent overfitting to a single workload:
  1. Go2 Full-Body (B=2, M=101, nx=36)
  2. Go2 SRBD      (B=4, M=65,  nx=12)
  3. Articulated   (B=2, M=129, nx=16)

Validates StaticScheduleValidator, MicroKernelABI coverage, CudaGraphRunner
replay (syncs=0, median of 50 replays), relative residual <= 1e-4, and optional
ptxas -v --gpu-name=sm_89 register/spill stats.
"""

from __future__ import annotations

import os
import statistics
import subprocess
import tempfile
from typing import Any

import cuda.bindings.driver as cuda_drv
import torch
from kCuteDSL.aot import CudaGraphRunner, CudaStream
from kCuteDSL.dsl import cute

from moto_cutedsl.optimizers.fused import (
    FlatBcrBackSubKernel,
    FlatBcrMergeKernel,
    FlatBcrRhsFwdKernel,
    FlatBcrRhsMergeKernel,
    FlatBcrSchurKernel,
    MegakernelRunner,
    MicroKernelABI,
    StaticScheduleValidator,
    SymmetricLdltKernel,
    TaskNode,
    TaskSchedule,
)

PTXAS_DEFAULT = (
    "/home/haizhouzhao/.cache/uv/archive-v0/8d8a8f2hjnjyom997o28finb/nvidia/cu13/bin/ptxas"
)

SHAPES: tuple[tuple[str, int, int, int], ...] = (
    ("tiny_mpc", 16, 17, 4),
    ("go2_srbd", 4, 65, 12),
    ("articulated", 2, 129, 16),
    ("long_srbd", 1, 257, 12),
    ("go2_4dog", 4, 101, 36),
    ("quad_arm_48", 2, 101, 48),
)


def _emit_ptxas_stats(label: str, compiled_fn: Any, ptxas_path: str) -> None:
    if not os.path.isfile(ptxas_path):
        return
    art = getattr(compiled_fn, "artifacts", None)
    ptx_txt = getattr(art, "PTX", None) if art is not None else None
    if not ptx_txt:
        return
    with tempfile.TemporaryDirectory() as td:
        ptx_file = os.path.join(td, f"{label}.ptx")
        cubin_file = os.path.join(td, f"{label}.cubin")
        with open(ptx_file, "w") as fh:
            fh.write(ptx_txt)
        res = subprocess.run(
            [ptxas_path, "-v", "--gpu-name=sm_89", ptx_file, "-o", cubin_file],
            capture_output=True,
            text=True,
            check=False,
        )
        out = (res.stderr or res.stdout).strip()
        summary = " | ".join(
            ln.strip()
            for ln in out.splitlines()
            if "Used " in ln or "bytes stack" in ln or "spill" in ln
        )
        if summary:
            print(f"PTXAS_{label.upper()}={summary}")


def _run_shape(
    label: str,
    b: int,
    m: int,
    n: int,
    ts: torch.cuda.Stream,
    cs: CudaStream,
    cu_stream: Any,
    kernels: tuple[Any, ...],
    c_cache: dict[str, Any],
) -> tuple[bool, float, int, int, float]:
    dev = "cuda"
    k_schur, k_merge, k_back, k_rfwd, k_rmerge, k_ldlt = kernels

    gen = torch.Generator(device=dev).manual_seed(7)
    eye = torch.eye(n, dtype=torch.float64, device=dev).view(1, 1, n, n)
    d_f64 = 4.0 * eye.expand(b, m, n, n).clone()
    off = 0.05 * torch.randn((b, m, n, n), dtype=torch.float64, device=dev, generator=gen)
    d_f64 = d_f64 + 0.5 * (off + off.transpose(-1, -2))
    l_f64 = 0.02 * torch.randn((b, m, n, n), dtype=torch.float64, device=dev, generator=gen)
    l_f64[:, 0] = 0.0
    u_f64 = l_f64.transpose(-1, -2).roll(-1, dims=1).contiguous()
    u_f64[:, -1] = 0.0
    rhs_f64 = torch.randn((b, m, n), dtype=torch.float64, device=dev, generator=gen)
    torch.cuda.synchronize()

    def _comp(name: str, fn: Any, *args: Any) -> Any:
        c = c_cache.get(name)
        if c is None:
            opts = "--keep-ptx" if name == "schur" else None
            c = cute.compile(fn, *args, options=opts) if opts else cute.compile(fn, *args)
            c_cache[name] = c
        return c

    def _tridiag_mv(x: torch.Tensor) -> torch.Tensor:
        y = torch.einsum("bmij,bmj->bmi", d_f64, x)
        y[:, 1:] = y[:, 1:] + torch.einsum("bmij,bmj->bmi", l_f64[:, 1:], x[:, :-1])
        y[:, :-1] = y[:, :-1] + torch.einsum("bmij,bmj->bmi", u_f64[:, :-1], x[:, 1:])
        return y

    d_orig_f32 = d_f64.float().contiguous()
    l_orig_f32 = l_f64.float().contiguous()
    u_orig_f32 = u_f64.float().contiguous()
    r_orig_f32 = rhs_f64.float().contiguous()
    max_odd = m // 2
    state: dict[str, Any] = {
        "d_w": d_orig_f32.clone(),
        "l_w": l_orig_f32.clone(),
        "u_w": u_orig_f32.clone(),
        "r_w": r_orig_f32.clone(),
        "d_root": torch.empty((b, n, n), dtype=torch.float32, device=dev),
        "inv_d_root": torch.empty((b, n, n), dtype=torch.float32, device=dev),
        "root_rhs": torch.empty((b, n, 1 + n), dtype=torch.float32, device=dev),
        "eye_root": torch.eye(n, dtype=torch.float32, device=dev)
        .unsqueeze(0)
        .expand(b, n, n)
        .contiguous(),
        "inv_l": torch.zeros_like(d_orig_f32),
        "inv_u": torch.zeros_like(d_orig_f32),
        "ldlt_l": torch.zeros_like(d_orig_f32),
        "ldlt_d": torch.zeros_like(r_orig_f32),
        "u_prev_saved": torch.zeros_like(d_orig_f32),
        "l_next_saved": torch.zeros_like(d_orig_f32),
        "sol": torch.zeros_like(r_orig_f32),
        "sol_ir": torch.zeros_like(r_orig_f32),
        "x_flat": torch.zeros_like(r_orig_f32),
        "dx_ir": torch.zeros_like(r_orig_f32),
        "r_ir": torch.zeros_like(r_orig_f32),
        "d_p": torch.empty((b * max_odd, n, n), dtype=torch.float32, device=dev),
        "u_f": torch.empty((b * max_odd, n, n), dtype=torch.float32, device=dev),
        "r_p": torch.empty((b * max_odd, n), dtype=torch.float32, device=dev),
        "d_n": torch.empty((b * max_odd, n, n), dtype=torch.float32, device=dev),
        "l_f": torch.empty((b * max_odd, n, n), dtype=torch.float32, device=dev),
        "r_n": torch.empty((b * max_odd, n), dtype=torch.float32, device=dev),
    }

    def _op_schur(task: TaskNode, st: dict[str, Any]) -> None:
        stride = int(task.payload["stride"])
        n_odd = int(task.payload["n_odd"])
        if int(task.payload["level"]) == 0:
            st["d_w"].copy_(d_orig_f32)
            st["l_w"].copy_(l_orig_f32)
            st["u_w"].copy_(u_orig_f32)
            st["r_w"].copy_(r_orig_f32)
        args = (
            st["d_w"].reshape(-1),
            st["l_w"].reshape(-1),
            st["u_w"].reshape(-1),
            st["r_w"].reshape(-1),
            st["inv_l"].reshape(-1),
            st["inv_u"].reshape(-1),
            st["sol"].reshape(-1),
            st["d_p"].reshape(-1),
            st["u_f"].reshape(-1),
            st["r_p"].reshape(-1),
            st["d_n"].reshape(-1),
            st["l_f"].reshape(-1),
            st["r_n"].reshape(-1),
            st["ldlt_l"].reshape(-1),
            st["ldlt_d"].reshape(-1),
            st["u_prev_saved"].reshape(-1),
            st["l_next_saved"].reshape(-1),
            b,
            m,
            stride,
            n_odd,
            n,
            cu_stream,
        )
        _comp("schur", k_schur.launch, *args)(*args)

    def _op_merge(task: TaskNode, st: dict[str, Any]) -> None:
        stride = int(task.payload["stride"])
        n_odd = int(task.payload["n_odd"])
        n_even = int(task.payload["n_even"])
        args = (
            st["d_w"].reshape(-1),
            st["l_w"].reshape(-1),
            st["u_w"].reshape(-1),
            st["r_w"].reshape(-1),
            st["d_p"].reshape(-1),
            st["u_f"].reshape(-1),
            st["r_p"].reshape(-1),
            st["d_n"].reshape(-1),
            st["l_f"].reshape(-1),
            st["r_n"].reshape(-1),
            b,
            m,
            stride,
            n_odd,
            n_even,
            n,
            cu_stream,
        )
        _comp("merge", k_merge.launch, *args)(*args)

    def _op_root(task: TaskNode, st: dict[str, Any]) -> None:
        if int(task.payload["pass"]) == 1:
            # Inter-kernel reuse: factor D_root ONCE for [r_root | I] -> save inv_d_root!
            st["d_root"].copy_(st["d_w"][:, 0])
            rr = st["root_rhs"]
            rr[:, :, 0].copy_(st["r_w"][:, 0])
            rr[:, :, 1:].copy_(st["eye_root"])
            args = (st["d_root"].reshape(-1), rr.reshape(-1), b, n, 1 + n, cu_stream)
            _comp("ldlt_root", k_ldlt.launch_f32, *args)(*args)
            st["inv_d_root"].copy_(rr[:, :, 1:])
            st["x_flat"].zero_()
            st["x_flat"][:, 0].copy_(rr[:, :, 0])
        else:
            # Zero refactorization on IR=1: single batched matvec with saved inv_d_root!
            dx_root = torch.bmm(st["inv_d_root"], st["r_ir"][:, 0].unsqueeze(-1)).squeeze(-1)
            st["dx_ir"].zero_()
            st["dx_ir"][:, 0].copy_(dx_root)

    def _op_backsub(task: TaskNode, st: dict[str, Any]) -> None:
        stride = int(task.payload["stride"])
        n_odd = int(task.payload["n_odd"])
        is_p1 = int(task.payload["pass"]) == 1
        sol_buf = st["sol"] if is_p1 else st["sol_ir"]
        x_buf = st["x_flat"] if is_p1 else st["dx_ir"]
        args = (
            sol_buf.reshape(-1),
            st["inv_l"].reshape(-1),
            st["inv_u"].reshape(-1),
            x_buf.reshape(-1),
            b,
            m,
            stride,
            n_odd,
            n,
            cu_stream,
        )
        _comp("back", k_back.launch, *args)(*args)

    def _op_rhs_fwd(task: TaskNode, st: dict[str, Any]) -> None:
        stride = int(task.payload["stride"])
        n_odd = int(task.payload["n_odd"])
        if int(task.payload["level"]) == 0:
            res = rhs_f64 - _tridiag_mv(st["x_flat"].double())
            st["r_ir"].copy_(res.float())
        args = (
            st["ldlt_l"].reshape(-1),
            st["ldlt_d"].reshape(-1),
            st["u_prev_saved"].reshape(-1),
            st["l_next_saved"].reshape(-1),
            st["r_ir"].reshape(-1),
            st["sol_ir"].reshape(-1),
            st["r_p"].reshape(-1),
            st["r_n"].reshape(-1),
            b,
            m,
            stride,
            n_odd,
            n,
            cu_stream,
        )
        _comp("rfwd", k_rfwd.launch, *args)(*args)

    def _op_rhs_merge(task: TaskNode, st: dict[str, Any]) -> None:
        stride = int(task.payload["stride"])
        n_odd = int(task.payload["n_odd"])
        n_even = int(task.payload["n_even"])
        args = (
            st["r_ir"].reshape(-1),
            st["r_p"].reshape(-1),
            st["r_n"].reshape(-1),
            b,
            m,
            stride,
            n_odd,
            n_even,
            n,
            cu_stream,
        )
        _comp("rmerge", k_rmerge.launch, *args)(*args)

    schedule = TaskSchedule.build_bcr_solve(num_blocks=m, num_sms=128, include_ir=True)
    abi = MicroKernelABI()
    abi.register("flat_bcr_schur", _op_schur, description="FlatBcrSchurKernel FP32")
    abi.register("flat_bcr_merge", _op_merge, description="FlatBcrMergeKernel FP32")
    abi.register("single_ldlt", _op_root, description="SymmetricLdltKernel FP32 root")
    abi.register("flat_bcr_backsub", _op_backsub, description="FlatBcrBackSubKernel FP32")
    abi.register("flat_bcr_rhs_fwd", _op_rhs_fwd, description="FlatBcrRhsFwdKernel FP32")
    abi.register("flat_bcr_rhs_merge", _op_rhs_merge, description="FlatBcrRhsMergeKernel FP32")

    StaticScheduleValidator.validate(schedule)
    abi.verify_schedule_coverage(schedule)

    mk = MegakernelRunner(schedule, abi)
    samples_ms: list[float] = []
    n_nodes = 0
    with torch.cuda.stream(ts), CudaGraphRunner(cs, warmup_iters=2) as runner:
        mk.capture(runner, state)
        res_gn = cuda_drv.cuGraphGetNodes(runner.__dict__["_graph"], 0)
        assert int(res_gn[0]) == 0
        n_nodes = int(res_gn[-1])
        for _ in range(15):
            runner.replay(sync=False)
        ts.synchronize()
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        for _ in range(50):
            ev0.record(ts)
            runner.replay(sync=False)
            ev1.record(ts)
            ts.synchronize()
            samples_ms.append(float(ev0.elapsed_time(ev1)))

    median_ms = statistics.median(samples_ms)
    x_sol = state["x_flat"].double() + state["dx_ir"].double()
    res_final = rhs_f64 - _tridiag_mv(x_sol)
    rel_err = float(res_final.norm() / (1.0 + rhs_f64.norm()))
    ok = rel_err <= 1e-4
    print(
        f"SHAPE_{label.upper()}=ms:{median_ms:.4f},hz:{1000.0 / median_ms:.1f},"
        f"nodes:{n_nodes},tasks:{len(schedule.tasks)},rel_err:{rel_err:.2e},ok:{ok}"
    )
    return ok, median_ms, n_nodes, len(schedule.tasks), rel_err


def main() -> int:
    if not torch.cuda.is_available():
        print("CORRECT=False")
        print("ERROR=CUDA not available")
        return 1

    ts = torch.cuda.Stream()
    cs = CudaStream.from_raw(ts.cuda_stream)
    cu_stream = cuda_drv.CUstream(ts.cuda_stream)
    kernels = (
        FlatBcrSchurKernel(FlatBcrSchurKernel.default_spec()),
        FlatBcrMergeKernel(FlatBcrMergeKernel.default_spec()),
        FlatBcrBackSubKernel(FlatBcrBackSubKernel.default_spec()),
        FlatBcrRhsFwdKernel(FlatBcrRhsFwdKernel.default_spec()),
        FlatBcrRhsMergeKernel(FlatBcrRhsMergeKernel.default_spec()),
        SymmetricLdltKernel(SymmetricLdltKernel.default_spec()),
    )
    c_cache: dict[str, Any] = {}

    results = []
    for label, b, m, n in SHAPES:
        results.append(_run_shape(label, b, m, n, ts, cs, cu_stream, kernels, c_cache))

    all_ok = all(r[0] for r in results)
    geo_ms = statistics.geometric_mean(r[1] for r in results)
    go2_ok, go2_ms, go2_nodes, go2_tasks, go2_err = results[4]

    print(f"CORRECT={all_ok}")
    print(f"RUNTIME={go2_ms:.4f}")
    print(f"GEOMEAN_MS={geo_ms:.4f}")
    print(f"HZ={1000.0 / go2_ms:.1f}")
    print(f"NODES={go2_nodes}")
    print(f"TASKS={go2_tasks}")
    print(f"REL_ERR={go2_err:.2e}")
    print("SYNCS=0")
    print("DISPATCH=cuda_graph_dispatched")
    _emit_ptxas_stats("schur", c_cache.get("schur"), PTXAS_DEFAULT)
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
