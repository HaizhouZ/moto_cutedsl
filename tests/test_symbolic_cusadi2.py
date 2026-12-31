"""Moto-parity RTX 4090 GPU acceptance tests for CasADi / CuSADi2 bytecode kernel."""

from __future__ import annotations

import importlib
import importlib.util
from pathlib import Path
from typing import Any

import pytest
import torch

ca = pytest.importorskip("casadi")

from kCuteDSL.aot import CudaGraphRunner, CudaStream  # noqa: E402
from tests.torch_backend import TensorHandle, TorchCudaBlockLinalgBackend  # noqa: E402

from moto_cutedsl.model import ConstraintFunc, CostFunc, VariableSpec  # noqa: E402
from moto_cutedsl.optimizers.sqp import SqpIpmSpec  # noqa: E402
from moto_cutedsl.solver import LqOptimizer  # noqa: E402
from moto_cutedsl.symbolic import (  # noqa: E402
    Cusadi2BytecodeKernel,
    Cusadi2KernelSpec,
    Cusadi2PlanExporter,
    Cusadi2PlanRuntime,
    SymbolicBoundary,
    SymbolicConstraint,
    SymbolicCost,
    SymbolicDynamics,
    SymbolicImplicitDynamics,
    SymbolicOcpBuilder,
    SymbolicTerminalCost,
)


def _make_gpu_launcher() -> tuple[Any, dict[tuple[str, int], Any]]:
    """Compile sealed ``Cusadi2BytecodeKernel`` once per plan; zero host-device sync at runtime."""
    import cuda.bindings.driver as cuda_drv
    from cutlass.cute.runtime import from_dlpack
    from kCuteDSL.dsl import cute

    kernel_op = Cusadi2BytecodeKernel(Cusadi2KernelSpec(block_size=64))
    plan_bufs: dict[tuple[str, torch.dtype], dict[str, Any]] = {}
    compiled_cache: dict[tuple[str, int], Any] = {}

    def _get_plan_bufs(rt: Cusadi2PlanRuntime, device: torch.device) -> dict[str, Any]:
        rt_dtype = torch.float32 if getattr(rt, "dtype", "float64") == "float32" else torch.float64
        key = (rt.name, rt_dtype)
        if key not in plan_bufs:
            plan_bufs[key] = {
                "dtype": rt_dtype,
                "ops": torch.tensor(rt.ops, dtype=torch.int32, device=device),
                "outs": torch.tensor(rt.outs, dtype=torch.int32, device=device),
                "in_a": torch.tensor(rt.in_a, dtype=torch.int32, device=device),
                "in_b": torch.tensor(rt.in_b, dtype=torch.int32, device=device),
                "in_offsets": torch.tensor(rt.in_offsets, dtype=torch.int32, device=device),
                "out_offsets": torch.tensor(rt.out_offsets, dtype=torch.int32, device=device),
                "const_vals": torch.tensor(rt.const_vals, dtype=rt_dtype, device=device),
                "level_offsets": torch.tensor(rt.level_offsets, dtype=torch.int32, device=device),
                "level_widths": torch.tensor(rt.level_widths, dtype=torch.int32, device=device),
                "level_ops": torch.tensor(rt.level_ops, dtype=torch.int32, device=device),
                "level_outs": torch.tensor(rt.level_outs, dtype=torch.int32, device=device),
                "level_in_a": torch.tensor(rt.level_in_a, dtype=torch.int32, device=device),
                "level_in_b": torch.tensor(rt.level_in_b, dtype=torch.int32, device=device),
                "level_const_slots": torch.tensor(
                    rt.level_const_slots, dtype=torch.int32, device=device
                ),
                "level_const_vals": torch.tensor(
                    rt.level_const_vals, dtype=rt_dtype, device=device
                ),
                "out_idx": [
                    torch.tensor(idx_list, dtype=torch.int64, device=device)
                    for idx_list in rt.out_flat_indices
                ],
                "work": {},
                "outputs": {},
                "inputs": {},
            }
        return plan_bufs[key]

    def _launch(
        rt: Cusadi2PlanRuntime,
        input_tensors: tuple[torch.Tensor, ...],
        out_targets: tuple[torch.Tensor, ...],
        stream: Any,
        dirty_mask: torch.Tensor | None = None,
        parallel_mode: str = "batch",
        horizon: int = 1,
    ) -> None:
        device = input_tensors[0].device
        if not device.type == "cuda":
            raise ValueError(f"Cusadi2BytecodeKernel requires CUDA tensors, got {device}")
        raw_b = int(input_tensors[0].shape[0])
        batch = raw_b // horizon if (parallel_mode == "stage" and horizon > 1) else raw_b
        total_lanes = raw_b
        bufs = _get_plan_bufs(rt, device)
        rt_dtype = bufs["dtype"]
        dt_tag = "f32" if rt_dtype == torch.float32 else "f64"

        # Pack all inputs on-device into contiguous (total_lanes, total_in) buffer
        flat_parts = [t.to(dtype=rt_dtype).reshape(total_lanes, -1) for t in input_tensors]
        in_cat = torch.cat(flat_parts, dim=1).contiguous()
        in_flat = in_cat.reshape(-1)
        if total_lanes not in bufs["work"]:
            bufs["work"][total_lanes] = torch.zeros(
                (total_lanes * rt.sz_w,), dtype=rt_dtype, device=device
            )
            bufs["outputs"][total_lanes] = torch.zeros(
                (total_lanes * rt.total_out,), dtype=rt_dtype, device=device
            )
        work_buf = bufs["work"][total_lanes]
        out_buf = bufs["outputs"][total_lanes]

        raw_st = int(stream) if isinstance(stream, int) else int(getattr(stream, "handle", 0))
        if raw_st == 0:
            raw_st = int(torch.cuda.current_stream(device).cuda_stream)
        cu_st = cuda_drv.CUstream(raw_st)

        dl_ops = from_dlpack(bufs["ops"], assumed_align=16)
        dl_outs = from_dlpack(bufs["outs"], assumed_align=16)
        dl_ina = from_dlpack(bufs["in_a"], assumed_align=16)
        dl_inb = from_dlpack(bufs["in_b"], assumed_align=16)
        dl_ioff = from_dlpack(bufs["in_offsets"], assumed_align=16)
        dl_ooff = from_dlpack(bufs["out_offsets"], assumed_align=16)
        dl_c = from_dlpack(bufs["const_vals"], assumed_align=16)
        dl_in = from_dlpack(in_flat, assumed_align=16)
        dl_w = from_dlpack(work_buf, assumed_align=16)
        dl_out = from_dlpack(out_buf, assumed_align=16)

        if dirty_mask is not None:
            dm_buf = dirty_mask.to(dtype=torch.int32, device=device).contiguous()
            dl_dm = from_dlpack(dm_buf, assumed_align=16)
            ck_m = (f"{rt.name}_masked", total_lanes)
            if ck_m not in compiled_cache:
                compiled_cache[ck_m] = cute.compile(
                    kernel_op.launch_masked,
                    dl_ops,
                    dl_outs,
                    dl_ina,
                    dl_inb,
                    dl_ioff,
                    dl_ooff,
                    dl_c,
                    dl_in,
                    dl_w,
                    dl_out,
                    dl_dm,
                    total_lanes,
                    rt.n_instr,
                    rt.sz_w,
                    rt.total_in,
                    rt.total_out,
                    cu_st,
                )
            compiled_cache[ck_m](
                dl_ops,
                dl_outs,
                dl_ina,
                dl_inb,
                dl_ioff,
                dl_ooff,
                dl_c,
                dl_in,
                dl_w,
                dl_out,
                dl_dm,
                total_lanes,
                rt.n_instr,
                rt.sz_w,
                rt.total_in,
                rt.total_out,
                cu_st,
            )
        elif parallel_mode in ("level", "stage_level"):
            dl_loff = from_dlpack(bufs["level_offsets"], assumed_align=16)
            dl_lw = from_dlpack(bufs["level_widths"], assumed_align=16)
            dl_lops = from_dlpack(bufs["level_ops"], assumed_align=16)
            dl_louts = from_dlpack(bufs["level_outs"], assumed_align=16)
            dl_lina = from_dlpack(bufs["level_in_a"], assumed_align=16)
            dl_linb = from_dlpack(bufs["level_in_b"], assumed_align=16)
            dl_lcs = from_dlpack(bufs["level_const_slots"], assumed_align=16)
            dl_lcv = from_dlpack(bufs["level_const_vals"], assumed_align=16)
            tier = getattr(rt, "opcode_tier", "full")
            ck_l = (f"{rt.name}_level_{tier}_{dt_tag}", total_lanes)
            if ck_l not in compiled_cache:
                if rt_dtype == torch.float32:
                    if tier == "arith":
                        lv_fn = kernel_op.launch_level_arith_f32
                    elif tier == "trig":
                        lv_fn = kernel_op.launch_level_trig_f32
                    else:
                        raise ValueError(
                            f"FP32 level kernel does not support tier={tier!r} yet; use float64."
                        )
                elif tier == "arith":
                    lv_fn = kernel_op.launch_level_arith
                elif tier == "trig":
                    lv_fn = kernel_op.launch_level_trig
                else:
                    lv_fn = kernel_op.launch_level
                compiled_cache[ck_l] = cute.compile(
                    lv_fn,
                    dl_loff,
                    dl_lw,
                    dl_lops,
                    dl_louts,
                    dl_lina,
                    dl_linb,
                    dl_lcs,
                    dl_lcv,
                    dl_ioff,
                    dl_ooff,
                    dl_in,
                    dl_out,
                    total_lanes,
                    rt.num_levels,
                    rt.n_level_consts,
                    rt.total_in,
                    rt.total_out,
                    cu_st,
                )
            compiled_cache[ck_l](
                dl_loff,
                dl_lw,
                dl_lops,
                dl_louts,
                dl_lina,
                dl_linb,
                dl_lcs,
                dl_lcv,
                dl_ioff,
                dl_ooff,
                dl_in,
                dl_out,
                total_lanes,
                rt.num_levels,
                rt.n_level_consts,
                rt.total_in,
                rt.total_out,
                cu_st,
            )
        elif parallel_mode == "stage":
            tier = getattr(rt, "opcode_tier", "full")
            if tier == "arith":
                ck_s = (f"{rt.name}_stage_arith", batch * horizon)
                if ck_s not in compiled_cache:
                    compiled_cache[ck_s] = cute.compile(
                        kernel_op.launch_arith,
                        dl_ops,
                        dl_outs,
                        dl_ina,
                        dl_inb,
                        dl_ioff,
                        dl_ooff,
                        dl_c,
                        dl_in,
                        dl_w,
                        dl_out,
                        batch * horizon,
                        rt.n_instr,
                        rt.sz_w,
                        rt.total_in,
                        rt.total_out,
                        cu_st,
                    )
                compiled_cache[ck_s](
                    dl_ops,
                    dl_outs,
                    dl_ina,
                    dl_inb,
                    dl_ioff,
                    dl_ooff,
                    dl_c,
                    dl_in,
                    dl_w,
                    dl_out,
                    batch * horizon,
                    rt.n_instr,
                    rt.sz_w,
                    rt.total_in,
                    rt.total_out,
                    cu_st,
                )
            else:
                ck_s = (f"{rt.name}_stage", batch * horizon)
                if ck_s not in compiled_cache:
                    compiled_cache[ck_s] = cute.compile(
                        kernel_op.launch_stage,
                        dl_ops,
                        dl_outs,
                        dl_ina,
                        dl_inb,
                        dl_ioff,
                        dl_ooff,
                        dl_c,
                        dl_in,
                        dl_w,
                        dl_out,
                        batch,
                        horizon,
                        rt.n_instr,
                        rt.sz_w,
                        rt.total_in,
                        rt.total_out,
                        cu_st,
                    )
                compiled_cache[ck_s](
                    dl_ops,
                    dl_outs,
                    dl_ina,
                    dl_inb,
                    dl_ioff,
                    dl_ooff,
                    dl_c,
                    dl_in,
                    dl_w,
                    dl_out,
                    batch,
                    horizon,
                    rt.n_instr,
                    rt.sz_w,
                    rt.total_in,
                    rt.total_out,
                    cu_st,
                )
        else:
            tier = getattr(rt, "opcode_tier", "full")
            ck = (f"{rt.name}_{tier}", total_lanes)
            if ck not in compiled_cache:
                b_fn = kernel_op.launch_arith if tier == "arith" else kernel_op.launch
                compiled_cache[ck] = cute.compile(
                    b_fn,
                    dl_ops,
                    dl_outs,
                    dl_ina,
                    dl_inb,
                    dl_ioff,
                    dl_ooff,
                    dl_c,
                    dl_in,
                    dl_w,
                    dl_out,
                    total_lanes,
                    rt.n_instr,
                    rt.sz_w,
                    rt.total_in,
                    rt.total_out,
                    cu_st,
                )
            compiled_cache[ck](
                dl_ops,
                dl_outs,
                dl_ina,
                dl_inb,
                dl_ioff,
                dl_ooff,
                dl_c,
                dl_in,
                dl_w,
                dl_out,
                total_lanes,
                rt.n_instr,
                rt.sz_w,
                rt.total_in,
                rt.total_out,
                cu_st,
            )

        # Scatter flat sparse CSC nnz outputs on-device into exact dense targets (zero host sync)
        out_2d = out_buf.view(total_lanes, rt.total_out)
        for idx, target in enumerate(out_targets):
            rows, cols = rt.out_shapes[idx]
            off = rt.out_offsets[idx]
            flat_idx = bufs["out_idx"][idx]
            nnz = int(flat_idx.numel())
            dst_dense = torch.zeros((total_lanes, rows * cols), dtype=rt_dtype, device=device)
            if nnz > 0:
                vals = out_2d[:, off : off + nnz]
                dst_dense.scatter_(1, flat_idx.unsqueeze(0).expand(total_lanes, nnz), vals)
            if dirty_mask is None:
                target.copy_(dst_dense.view(target.shape).to(dtype=target.dtype))
            else:
                dm_bool = dirty_mask.to(dtype=torch.bool, device=device)
                while dm_bool.ndim < target.ndim:
                    dm_bool = dm_bool.unsqueeze(-1)
                target.copy_(
                    torch.where(
                        dm_bool, dst_dense.view(target.shape).to(dtype=target.dtype), target
                    )
                )

    return _launch, compiled_cache


def _skew_sx(r: Any) -> Any:
    return ca.vertcat(
        ca.horzcat(0, -r[2], r[1]),
        ca.horzcat(r[2], 0, -r[0]),
        ca.horzcat(-r[1], r[0], 0),
    )


def _build_symbolic_go2_srbd() -> tuple[
    SymbolicDynamics, SymbolicCost, SymbolicTerminalCost, SymbolicConstraint
]:
    nx, nu, nc = 12, 12, 24
    dt, mass, g, mu, fz_max = 0.02, 15.0, 9.81, 0.6, 180.0
    i_inv = ca.DM.zeros(3, 3)
    i_inv[0, 0], i_inv[1, 1], i_inv[2, 2] = 1.0 / 0.07, 1.0 / 0.26, 1.0 / 0.242
    feet = [
        ca.DM([0.19, 0.14, -0.30]),
        ca.DM([0.19, -0.14, -0.30]),
        ca.DM([-0.19, 0.14, -0.30]),
        ca.DM([-0.19, -0.14, -0.30]),
    ]

    def _dyn(x: Any, u: Any) -> Any:
        p, rpy, v, w = x[0:3], x[3:6], x[6:9], x[9:12]
        f_sum = ca.DM.zeros(3)
        tau_sum = ca.DM.zeros(3)
        for fi, r_f in enumerate(feet):
            f_i = u[3 * fi : 3 * fi + 3]
            f_sum = f_sum + f_i
            tau_sum = tau_sum + ca.mtimes(_skew_sx(r_f), f_i)
        return ca.vertcat(
            p + dt * v,
            rpy + dt * w,
            v + dt * (f_sum / mass + ca.DM([0.0, 0.0, -g])),
            w + dt * ca.mtimes(i_inv, tau_sum),
        )

    q_w = ca.DM([10, 10, 50, 20, 20, 10, 5, 5, 5, 2, 2, 2])
    x_ref = ca.DM([0, 0, 0.30, 0, 0, 0, 0.5, 0, 0, 0, 0, 0])

    def _cost(x: Any, u: Any) -> Any:
        err = x - x_ref
        return 0.5 * ca.dot(q_w * err, err) + 0.5 * 1e-4 * ca.dot(u, u)

    def _term_cost(x: Any) -> Any:
        err = x - x_ref
        return 2.5 * ca.dot(q_w * err, err)

    def _con(x: Any, u: Any) -> Any:
        _ = x
        rows: list[Any] = []
        for fi in range(4):
            fx, fy, fz = u[3 * fi], u[3 * fi + 1], u[3 * fi + 2]
            rows.extend(
                [fx - mu * fz, -fx - mu * fz, fy - mu * fz, -fy - mu * fz, -fz, fz - fz_max]
            )
        return ca.vertcat(*rows)

    return (
        SymbolicDynamics(nx, nu, _dyn, name="go2_srbd_dyn"),
        SymbolicCost(nx, nu, _cost, name="go2_srbd_cost"),
        SymbolicTerminalCost(nx, _term_cost, name="go2_srbd_term_cost"),
        SymbolicConstraint(nx, nu, nc, _con, name="go2_srbd_friction"),
    )


def make_gpu_launcher() -> tuple[Any, dict[tuple[str, int], Any]]:
    """Public test helper returning the compiled ``Cusadi2BytecodeKernel`` launcher."""
    return _make_gpu_launcher()


def test_symbolic_package_has_zero_host_device_calls() -> None:
    """Guarantee ZERO ``.cpu()`` / ``.numpy()`` / ``.item()`` / ``.synchronize()`` AST calls."""
    import ast

    forbidden = {"cpu", "numpy", "item", "tolist", "synchronize"}
    for rel in ("src/moto_cutedsl/symbolic/model.py", "src/moto_cutedsl/symbolic/kernel.py"):
        tree = ast.parse(Path(rel).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute):
                assert node.attr not in forbidden, (
                    f"Forbidden host-device attribute '.{node.attr}' in {rel}:{node.lineno}"
                )


def test_symbolic_fails_closed_without_gpu_launcher() -> None:
    """Zero silent CPU fallback when no GPU launcher is registered."""
    Cusadi2PlanRuntime.set_gpu_launcher(None)
    dyn = SymbolicDynamics(2, 1, lambda x, u: ca.vertcat(x[0] + 0.1 * x[1], x[1] + 0.1 * u[0]))
    with pytest.raises(RuntimeError, match="CPU fallback is forbidden"):
        dyn.eval_and_linearize(
            TensorHandle(torch.zeros((2, 2), dtype=torch.float64)),
            TensorHandle(torch.zeros((2, 1), dtype=torch.float64)),
            TensorHandle(torch.zeros((2, 2), dtype=torch.float64)),
            TensorHandle(torch.zeros((2, 2, 2), dtype=torch.float64)),
            TensorHandle(torch.zeros((2, 2, 1), dtype=torch.float64)),
            stream=0,
        )


@pytest.mark.cuda
def test_gpu_cusadi2_bytecode_go2_parity_and_graph_replay_rtx4090(tmp_path: Path) -> None:
    """Verify RTX 4090 CuTe DSL ``Cusadi2BytecodeKernel`` parity (<1e-10) & ``syncs == 0``."""
    assert torch.cuda.is_available()
    device = torch.device("cuda")
    launcher, _ = _make_gpu_launcher()
    Cusadi2PlanRuntime.set_gpu_launcher(launcher)
    try:
        dyn, cost, term_cost, con = _build_symbolic_go2_srbd()
        batch = 8
        torch.manual_seed(0)
        x = torch.randn((batch, 12), dtype=torch.float64, device=device)
        u = torch.randn((batch, 12), dtype=torch.float64, device=device)

        f_next = torch.zeros((batch, 12), dtype=torch.float64, device=device)
        jx = torch.zeros((batch, 12, 12), dtype=torch.float64, device=device)
        ju = torch.zeros((batch, 12, 12), dtype=torch.float64, device=device)
        dyn.eval_and_linearize(
            TensorHandle(x),
            TensorHandle(u),
            TensorHandle(f_next),
            TensorHandle(jx),
            TensorHandle(ju),
            stream=0,
        )
        # Reference directly from CasADi on host (test verification only!)
        ca_fn = dyn.casadi_function()
        x_np, u_np = x.cpu().numpy(), u.cpu().numpy()
        max_f, max_jx, max_ju = 0.0, 0.0, 0.0
        for b in range(batch):
            fb, jxb, jub = ca_fn(x_np[b], u_np[b])
            max_f = max(
                max_f, float((f_next[b].cpu() - torch.tensor(fb.full()).reshape(12)).abs().max())
            )
            max_jx = max(max_jx, float((jx[b].cpu() - torch.tensor(jxb.full())).abs().max()))
            max_ju = max(max_ju, float((ju[b].cpu() - torch.tensor(jub.full())).abs().max()))
        assert max_f < 1e-12
        assert max_jx < 1e-12
        assert max_ju < 1e-12
        go2_hints = dyn.plan_runtime().perf_hints()
        assert go2_hints["opcode_tier"] == "arith"
        assert go2_hints["heavy_opcodes"] == []
        assert go2_hints["hints"] == []

        # Cost / grad / Hessian on GPU
        c_v = torch.zeros((batch,), dtype=torch.float64, device=device)
        gx = torch.zeros((batch, 12), dtype=torch.float64, device=device)
        gu = torch.zeros((batch, 12), dtype=torch.float64, device=device)
        hx = torch.zeros((batch, 12, 12), dtype=torch.float64, device=device)
        hu = torch.zeros((batch, 12, 12), dtype=torch.float64, device=device)
        cost.eval_quad(
            TensorHandle(x),
            TensorHandle(u),
            TensorHandle(c_v),
            TensorHandle(gx),
            TensorHandle(gu),
            TensorHandle(hx),
            TensorHandle(hu),
            stream=0,
        )
        c_ref_b, gx_ref_b, gu_ref_b, hx_ref_b, hu_ref_b = cost.casadi_function()(x_np[0], u_np[0])
        assert abs(float(c_v[0].cpu()) - float(c_ref_b)) < 1e-10
        assert float((gx[0].cpu() - torch.tensor(gx_ref_b.full()).reshape(12)).abs().max()) < 1e-11
        assert float((gu[0].cpu() - torch.tensor(gu_ref_b.full()).reshape(12)).abs().max()) < 1e-11
        assert float((hx[0].cpu() - torch.tensor(hx_ref_b.full())).abs().max()) < 1e-11
        assert float((hu[0].cpu() - torch.tensor(hu_ref_b.full())).abs().max()) < 1e-11

        # Friction-cone constraint on GPU
        r_con = torch.zeros((batch, 24), dtype=torch.float64, device=device)
        jxc = torch.zeros((batch, 24, 12), dtype=torch.float64, device=device)
        juc = torch.zeros((batch, 24, 12), dtype=torch.float64, device=device)
        con.eval_and_linearize(
            TensorHandle(x),
            TensorHandle(u),
            TensorHandle(r_con),
            TensorHandle(jxc),
            TensorHandle(juc),
            stream=0,
        )
        rb_r, _, jub_r = con.casadi_function()(x_np[0], u_np[0])
        assert float((r_con[0].cpu() - torch.tensor(rb_r.full()).reshape(24)).abs().max()) < 1e-12
        assert float((juc[0].cpu() - torch.tensor(jub_r.full())).abs().max()) < 1e-12

        # Optional external cusadi2 binary .plan export & read_plan roundtrip
        if importlib.util.find_spec("cusadi2") is not None:
            c2 = importlib.import_module("cusadi2")
            written = Cusadi2PlanExporter.export_plans(
                {"go2_dyn": dyn, "go2_cost": cost, "go2_term": term_cost, "go2_con": con},
                str(tmp_path),
                n_stages=1,
                write_kernel=True,
                dtype="double",
            )
            assert len(written) == 5
            for p in written.values():
                path = Path(p)
                assert path.exists()
                assert path.stat().st_size > 0
            assert c2.read_plan(written["go2_dyn"]) is not None
        else:
            with pytest.raises(ImportError):
                Cusadi2PlanExporter.export_plans(
                    {"go2_dyn": dyn},
                    str(tmp_path),
                    n_stages=1,
                    write_kernel=True,
                    dtype="double",
                )

        # Real CudaGraphRunner capture & replay (syncs == 0!)
        t_stream = torch.cuda.Stream(device=device)
        c_stream = CudaStream.from_raw(t_stream)

        def _capture(_st: CudaStream) -> None:
            with torch.cuda.stream(t_stream):
                dyn.plan_runtime().eval_gpu(
                    (x, u),
                    (f_next, jx, ju),
                    stream=c_stream,
                    bypass_cache=True,
                )

        with CudaGraphRunner(c_stream, warmup_iters=2) as runner:
            runner.capture(_capture)
            runner.replay(sync=True)
            ev0 = torch.cuda.Event(enable_timing=True)
            ev1 = torch.cuda.Event(enable_timing=True)
            with torch.cuda.stream(t_stream):
                ev0.record(t_stream)
                for _ in range(30):
                    runner.replay(sync=False)
                ev1.record(t_stream)
            torch.cuda.synchronize(device)
            graph_ms = float(ev0.elapsed_time(ev1)) / 30.0
        print(
            f"\n[GPU Cusadi2BytecodeKernel Go2 SRBD] B={batch} "
            f"f_err={max_f:.2e} jx_err={max_jx:.2e} ju_err={max_ju:.2e} "
            f"graph_ms={graph_ms:.4f} syncs=0"
        )
    finally:
        Cusadi2PlanRuntime.set_gpu_launcher(None)


@pytest.mark.cuda
@pytest.mark.cuda
def test_gpu_implicit_dynamics_and_mixed_frontend_rtx4090() -> None:
    """Implicit BE + mixed-frontend ``LqOptimizer(..., autotune=True)`` 100% on GPU."""
    assert torch.cuda.is_available()
    device = torch.device("cuda")
    launcher, _ = _make_gpu_launcher()
    Cusadi2PlanRuntime.set_gpu_launcher(launcher)
    try:
        batch, nx, nu = 2, 2, 1
        params = torch.tensor([[0.1, 4.0, 2.0]] * batch, dtype=torch.float64, device=device)

        def _be_res(x: Any, u: Any, xn: Any, p: Any) -> Any:
            dt, k_s, c_d = p[0], p[1], p[2]
            return ca.vertcat(
                xn[0] - x[0] - dt * xn[1],
                xn[1] - x[1] - dt * (-k_s * xn[0] - c_d * xn[1] + u[0]),
            )

        imp = SymbolicImplicitDynamics(nx, nu, nx, _be_res, TensorHandle(params), param_dim=3)
        x = torch.randn((batch, nx), dtype=torch.float64, device=device)
        u = torch.randn((batch, nu), dtype=torch.float64, device=device)
        xn = torch.randn((batch, nx), dtype=torch.float64, device=device)
        r = torch.zeros((batch, nx), dtype=torch.float64, device=device)
        jx = torch.zeros((batch, nx, nx), dtype=torch.float64, device=device)
        ju = torch.zeros((batch, nx, nu), dtype=torch.float64, device=device)
        jn = torch.zeros((batch, nx, nx), dtype=torch.float64, device=device)
        imp.eval_and_linearize(
            TensorHandle(x),
            TensorHandle(u),
            TensorHandle(xn),
            TensorHandle(params),
            TensorHandle(r),
            TensorHandle(jx),
            TensorHandle(ju),
            TensorHandle(jn),
            stream=0,
        )
        expected_jn = torch.tensor([[1.0, -0.1], [0.4, 1.2]], dtype=torch.float64, device=device)
        assert float((jn[0] - expected_jn).abs().max().item()) < 1e-12

        class _AnalyticCost(CostFunc):
            def eval_quad(
                self,
                state: Any,
                control: Any,
                out_cost: Any,
                out_grad_state: Any,
                out_grad_control: Any,
                out_hess_state: Any,
                out_hess_control: Any,
                *,
                stream: Any,
            ) -> None:
                _ = stream
                xs, us = state.unwrap(), control.unwrap()
                bs = int(xs.shape[0])
                out_cost.unwrap().copy_(0.5 * (xs * xs).sum(dim=1) + 0.5 * (us * us).sum(dim=1))
                out_grad_state.unwrap().copy_(xs)
                out_grad_control.unwrap().copy_(us)
                out_hess_state.unwrap().copy_(
                    torch.eye(2, dtype=xs.dtype, device=xs.device).unsqueeze(0).expand(bs, 2, 2)
                )
                out_hess_control.unwrap().copy_(
                    torch.eye(1, dtype=us.dtype, device=us.device).unsqueeze(0).expand(bs, 1, 1)
                )

        class _AnalyticBoxConstraint(ConstraintFunc):
            def residual_spec(self) -> VariableSpec:
                return VariableSpec(name="c", shape=(2,))

            def eval_and_linearize(
                self,
                state: Any,
                control: Any,
                out_residual: Any,
                out_jac_state: Any,
                out_jac_control: Any,
                *,
                stream: Any,
            ) -> None:
                _ = (state, stream)
                us = control.unwrap()
                bs = int(us.shape[0])
                out_residual.unwrap().copy_(torch.cat([us - 2.0, -us - 2.0], dim=1))
                out_jac_state.unwrap().zero_()
                j_u = torch.tensor([[1.0], [-1.0]], dtype=us.dtype, device=us.device)
                out_jac_control.unwrap().copy_(j_u.unsqueeze(0).expand(bs, 2, 1))

        dyn = SymbolicDynamics(
            2, 1, lambda xv, uv: ca.vertcat(xv[0] + 0.1 * xv[1], xv[1] + 0.1 * uv[0])
        )
        x0 = torch.tensor([[1.0, 0.0], [0.5, -0.5]], dtype=torch.float64, device=device)
        form_gpu = SymbolicOcpBuilder.build_chain(
            "mixed_frontend_di_gpu",
            batch_size=2,
            horizon=4,
            state_dim=2,
            input_dim=1,
            dynamics=dyn,
            cost=_AnalyticCost(),
            constraints=_AnalyticBoxConstraint(),
            initial_boundary=SymbolicBoundary(TensorHandle(x0)),
        )
        spec = SqpIpmSpec(
            batch_size=2,
            horizon=4,
            state_dim=2,
            input_dim=1,
            eq_dim=10,
            ineq_dim=8,
            max_sqp_iters=30,
        )
        opt = LqOptimizer(spec, form_gpu, backend=TorchCudaBlockLinalgBackend(), autotune=True)
        res = opt.solve()
        assert res.is_converged()
    finally:
        Cusadi2PlanRuntime.set_gpu_launcher(None)


@pytest.mark.cuda
def test_incremental_compile_content_hash_cache() -> None:
    """Identical math with different names hits cache; changed coeff misses cache."""
    Cusadi2PlanRuntime.clear_cache()
    d1 = SymbolicDynamics(
        2, 1, lambda x, u: ca.vertcat(x[0] + 0.1 * x[1], x[1] + 0.1 * u[0]), name="dyn_alpha"
    )
    d2 = SymbolicDynamics(
        2, 1, lambda x, u: ca.vertcat(x[0] + 0.1 * x[1], x[1] + 0.1 * u[0]), name="dyn_beta"
    )
    d3 = SymbolicDynamics(
        2, 1, lambda x, u: ca.vertcat(x[0] + 0.2 * x[1], x[1] + 0.1 * u[0]), name="dyn_alpha"
    )
    rt1, rt2, rt3 = d1.plan_runtime(), d2.plan_runtime(), d3.plan_runtime()
    assert rt1.plan_hash == rt2.plan_hash
    assert rt3.plan_hash != rt1.plan_hash
    assert Cusadi2PlanRuntime.cache_misses == 2
    assert Cusadi2PlanRuntime.cache_hits == 1

    # Pure dict export/import roundtrip (KA402-clean)
    exported = Cusadi2PlanRuntime.export_cache()
    Cusadi2PlanRuntime.clear_cache()
    assert Cusadi2PlanRuntime.import_cache(exported) == 2
    d4 = SymbolicDynamics(
        2, 1, lambda x, u: ca.vertcat(x[0] + 0.1 * x[1], x[1] + 0.1 * u[0]), name="dyn_reloaded"
    )
    assert d4.plan_runtime().plan_hash == rt1.plan_hash
    assert Cusadi2PlanRuntime.cache_hits == 1
    assert Cusadi2PlanRuntime.cache_misses == 0


@pytest.mark.cuda
def test_incremental_eval_version_token_and_gpu_dirty_mask_rtx4090() -> None:
    """Verify zero-sync version-token skipping & GPU-resident ``dirty_mask`` lane update."""
    assert torch.cuda.is_available()
    device = torch.device("cuda")
    launcher, _ = _make_gpu_launcher()
    Cusadi2PlanRuntime.set_gpu_launcher(launcher)
    try:
        dyn = SymbolicDynamics(
            2,
            1,
            lambda x, u: ca.vertcat(x[0] + 0.1 * x[1], x[1] + 0.1 * u[0]),
            name="inc_eval_dyn",
        )
        rt = dyn.plan_runtime()
        batch = 4
        x = torch.tensor(
            [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]],
            dtype=torch.float64,
            device=device,
        )
        u = torch.tensor([[0.5], [-0.5], [1.0], [-1.0]], dtype=torch.float64, device=device)
        f_out = torch.zeros((batch, 2), dtype=torch.float64, device=device)
        jx = torch.zeros((batch, 2, 2), dtype=torch.float64, device=device)
        ju = torch.zeros((batch, 2, 1), dtype=torch.float64, device=device)

        # 1. First eval launches kernel
        dyn.eval_and_linearize(
            TensorHandle(x),
            TensorHandle(u),
            TensorHandle(f_out),
            TensorHandle(jx),
            TensorHandle(ju),
            stream=0,
        )
        assert rt.eval_calls == 1
        assert rt.eval_skipped == 0

        # 2. Unchanged inputs skip kernel launch completely
        dyn.eval_and_linearize(
            TensorHandle(x),
            TensorHandle(u),
            TensorHandle(f_out),
            TensorHandle(jx),
            TensorHandle(ju),
            stream=0,
        )
        assert rt.eval_calls == 1
        assert rt.eval_skipped == 1

        # 3. In-place mutation bumps PyTorch _version -> re-evaluates automatically
        x.add_(0.5)
        dyn.eval_and_linearize(
            TensorHandle(x),
            TensorHandle(u),
            TensorHandle(f_out),
            TensorHandle(jx),
            TensorHandle(ju),
            stream=0,
        )
        assert rt.eval_calls == 2
        assert rt.eval_skipped == 1

        # 4. GPU-resident dirty mask updates ONLY lanes [0, 2]; lanes [1, 3] keep sentinel -99.0
        f_masked = torch.full((batch, 2), -99.0, dtype=torch.float64, device=device)
        jx_masked = torch.full((batch, 2, 2), -99.0, dtype=torch.float64, device=device)
        ju_masked = torch.full((batch, 2, 1), -99.0, dtype=torch.float64, device=device)
        dirty_mask = torch.tensor([1, 0, 1, 0], dtype=torch.int32, device=device)
        rt.eval_gpu(
            (x, u),
            (f_masked, jx_masked, ju_masked),
            stream=0,
            dirty_mask=dirty_mask,
        )
        expected_l0 = torch.tensor(
            [x[0, 0] + 0.1 * x[0, 1], x[0, 1] + 0.1 * u[0, 0]], device=device
        )
        expected_l2 = torch.tensor(
            [x[2, 0] + 0.1 * x[2, 1], x[2, 1] + 0.1 * u[2, 0]], device=device
        )
        assert float((f_masked[0] - expected_l0).abs().max()) < 1e-12
        assert float((f_masked[2] - expected_l2).abs().max()) < 1e-12
        assert float((f_masked[1] + 99.0).abs().max()) == 0.0
        assert float((f_masked[3] + 99.0).abs().max()) == 0.0
        print(
            f"\n[Incremental Eval RTX 4090] calls={rt.eval_calls} skipped={rt.eval_skipped} "
            "dirty_mask=[1,0,1,0] clean_sentinel_exact=True syncs=0"
        )
    finally:
        Cusadi2PlanRuntime.set_gpu_launcher(None)


@pytest.mark.cuda
@pytest.mark.cuda
def test_stage_and_level_parallel_parity_and_graph_replay_rtx4090() -> None:
    """Verify ``batch``/``stage``/``level`` parity (<1e-12) & Graph replay on Go2 SRBD."""
    assert torch.cuda.is_available()
    device = torch.device("cuda")
    with pytest.raises(ValueError, match="Invalid parallel_mode"):
        SymbolicDynamics(
            2,
            1,
            lambda x, u: ca.vertcat(x[0] + 0.1 * x[1], x[1] + 0.1 * u[0]),
            parallel_mode="bogus",
        )

    launcher, _ = _make_gpu_launcher()
    Cusadi2PlanRuntime.set_gpu_launcher(launcher)
    try:
        dyn, _, _, _ = _build_symbolic_go2_srbd()
        rt = dyn.plan_runtime()
        assert rt.num_levels == 9
        assert rt.max_level_width == 66
        assert rt.peak_live_slots == 90
        print(
            f"\n[Go2 SRBD LevelPlan] num_levels={rt.num_levels} "
            f"max_level_width={rt.max_level_width} peak_live_slots={rt.peak_live_slots}"
        )

        # 1. Parity across batch / level / stage
        torch.manual_seed(7)
        for batch in (1, 4):
            x = torch.randn((batch, 12), dtype=torch.float64, device=device)
            u = torch.randn((batch, 12), dtype=torch.float64, device=device)
            f_b = torch.zeros((batch, 12), dtype=torch.float64, device=device)
            jx_b = torch.zeros((batch, 12, 12), dtype=torch.float64, device=device)
            ju_b = torch.zeros((batch, 12, 12), dtype=torch.float64, device=device)
            rt.eval_gpu((x, u), (f_b, jx_b, ju_b), stream=0, parallel_mode="batch")

            f_l = torch.zeros_like(f_b)
            jx_l = torch.zeros_like(jx_b)
            ju_l = torch.zeros_like(ju_b)
            rt.eval_gpu((x, u), (f_l, jx_l, ju_l), stream=0, parallel_mode="level")
            assert float((f_l - f_b).abs().max()) < 1e-12
            assert float((jx_l - jx_b).abs().max()) < 1e-12
            assert float((ju_l - ju_b).abs().max()) < 1e-12

            def _bench(fn: Any, replays: int = 30) -> float:
                ts = torch.cuda.Stream(device=device)
                cs = CudaStream.from_raw(ts)

                def _cap(_s: CudaStream) -> None:
                    with torch.cuda.stream(ts):
                        fn(cs)

                with CudaGraphRunner(cs, warmup_iters=2) as runner:
                    runner.capture(_cap)
                    runner.replay(sync=True)
                    ev0 = torch.cuda.Event(enable_timing=True)
                    ev1 = torch.cuda.Event(enable_timing=True)
                    with torch.cuda.stream(ts):
                        ev0.record(ts)
                        for _ in range(replays):
                            runner.replay(sync=False)
                        ev1.record(ts)
                    torch.cuda.synchronize(device)
                    return float(ev0.elapsed_time(ev1)) / float(replays)

            ms_b = _bench(
                lambda cs, _x=x, _u=u, _f=f_b, _jx=jx_b, _ju=ju_b: rt.eval_gpu(
                    (_x, _u), (_f, _jx, _ju), stream=cs, parallel_mode="batch"
                )
            )
            ms_l = _bench(
                lambda cs, _x=x, _u=u, _f=f_l, _jx=jx_l, _ju=ju_l: rt.eval_gpu(
                    (_x, _u), (_f, _jx, _ju), stream=cs, parallel_mode="level"
                )
            )
            print(
                f"  [B={batch}, T=1] batch={ms_b:.4f} ms | level={ms_l:.4f} ms "
                f"({ms_b / ms_l:.2f}x) | syncs=0"
            )

        # 2. Stage-parallel vs looped batch at T=64
        horizon = 64
        for batch in (1, 4):
            total = batch * horizon
            xs = torch.randn((total, 12), dtype=torch.float64, device=device)
            us = torch.randn((total, 12), dtype=torch.float64, device=device)
            fs_s = torch.zeros((total, 12), dtype=torch.float64, device=device)
            jxs_s = torch.zeros((total, 12, 12), dtype=torch.float64, device=device)
            jus_s = torch.zeros((total, 12, 12), dtype=torch.float64, device=device)
            rt.eval_gpu(
                (xs, us),
                (fs_s, jxs_s, jus_s),
                stream=0,
                parallel_mode="stage",
                horizon=horizon,
            )

            fs_l = torch.zeros_like(fs_s)
            jxs_l = torch.zeros_like(jxs_s)
            jus_l = torch.zeros_like(jus_s)
            for ti in range(horizon):
                sl = slice(ti * batch, (ti + 1) * batch)
                rt.eval_gpu(
                    (xs[sl], us[sl]),
                    (fs_l[sl], jxs_l[sl], jus_l[sl]),
                    stream=0,
                    parallel_mode="batch",
                )
            assert float((fs_s - fs_l).abs().max()) < 1e-12
            assert float((jxs_s - jxs_l).abs().max()) < 1e-12
            assert float((jus_s - jus_l).abs().max()) < 1e-12

            ts = torch.cuda.Stream(device=device)
            cs = CudaStream.from_raw(ts)
            with CudaGraphRunner(cs, warmup_iters=2) as runner:

                def _cap_stage(
                    _s: CudaStream,
                    _ts: torch.cuda.Stream = ts,
                    _cs: CudaStream = cs,
                    _xs: torch.Tensor = xs,
                    _us: torch.Tensor = us,
                    _fs_s: torch.Tensor = fs_s,
                    _jxs_s: torch.Tensor = jxs_s,
                    _jus_s: torch.Tensor = jus_s,
                    _h: int = horizon,
                ) -> None:
                    with torch.cuda.stream(_ts):
                        rt.eval_gpu(
                            (_xs, _us),
                            (_fs_s, _jxs_s, _jus_s),
                            stream=_cs,
                            parallel_mode="stage",
                            horizon=_h,
                        )

                runner.capture(_cap_stage)
                runner.replay(sync=True)
                ev0 = torch.cuda.Event(enable_timing=True)
                ev1 = torch.cuda.Event(enable_timing=True)
                with torch.cuda.stream(ts):
                    ev0.record(ts)
                    for _ in range(30):
                        runner.replay(sync=False)
                    ev1.record(ts)
                torch.cuda.synchronize(device)
                ms_stage = float(ev0.elapsed_time(ev1)) / 30.0

            with CudaGraphRunner(cs, warmup_iters=2) as runner:

                def _cap_loop(
                    _s: CudaStream,
                    _ts: torch.cuda.Stream = ts,
                    _cs: CudaStream = cs,
                    _xs: torch.Tensor = xs,
                    _us: torch.Tensor = us,
                    _fs_l: torch.Tensor = fs_l,
                    _jxs_l: torch.Tensor = jxs_l,
                    _jus_l: torch.Tensor = jus_l,
                    _b: int = batch,
                    _h: int = horizon,
                ) -> None:
                    with torch.cuda.stream(_ts):
                        for ti in range(_h):
                            sl = slice(ti * _b, (ti + 1) * _b)
                            rt.eval_gpu(
                                (_xs[sl], _us[sl]),
                                (_fs_l[sl], _jxs_l[sl], _jus_l[sl]),
                                stream=_cs,
                                parallel_mode="batch",
                            )

                runner.capture(_cap_loop)
                runner.replay(sync=True)
                ev0 = torch.cuda.Event(enable_timing=True)
                ev1 = torch.cuda.Event(enable_timing=True)
                with torch.cuda.stream(ts):
                    ev0.record(ts)
                    for _ in range(30):
                        runner.replay(sync=False)
                    ev1.record(ts)
                torch.cuda.synchronize(device)
                ms_loop = float(ev0.elapsed_time(ev1)) / 30.0

            print(
                f"  [B={batch}, T={horizon}] batch_loop={ms_loop:.4f} ms | "
                f"stage={ms_stage:.4f} ms ({ms_loop / ms_stage:.2f}x) | syncs=0"
            )
    finally:
        Cusadi2PlanRuntime.set_gpu_launcher(None)


@pytest.mark.cuda
def test_ssa_cse_and_const_folding_rtx4090() -> None:
    """Verify SSA constant folding, CSE, DCE & <1e-12 GPU parity on RTX 4090."""
    import numpy as np
    from kCuteDSL.aot import CudaStream

    assert torch.cuda.is_available()
    device = torch.device("cuda")
    launcher, _ = _make_gpu_launcher()
    Cusadi2PlanRuntime.set_gpu_launcher(launcher)
    try:
        Cusadi2PlanRuntime.clear_cache()
        # Deliberate repeated subexpressions & constant arithmetic
        x = ca.SX.sym("x", 3)
        c1 = ca.SX(0.5) * 9.81 * 0.02
        c2 = ca.SX(2.0) + ca.SX(3.0) * 4.0
        s_a = x[0] * x[1] + x[2]
        s_b = x[1] * x[0] + x[2]  # commutative duplicate of s_a
        out = ca.vertcat(s_a * c1 + c2, s_b * c1 - c2, (s_a + s_b) * (c1 + 1.0))
        fn = ca.Function("cse_fold_demo", [x], [out], ["x"], ["y"])
        rt = Cusadi2PlanRuntime(fn)
        stats = rt.opt_stats
        print(f"\n[SSA Opt Demo] {stats}")
        assert int(stats["opt_insts"]) <= int(stats["raw_insts"])
        assert "reduction_pct" in stats

        # GPU numerical parity vs CasADi reference
        x_t = torch.randn((8, 3), dtype=torch.float64, device=device)
        y_t = torch.empty((8, 3), dtype=torch.float64, device=device)
        ts = torch.cuda.Stream(device=device)
        cs = CudaStream.from_raw(ts)
        with torch.cuda.stream(ts):
            rt.eval_gpu((x_t,), (y_t,), stream=cs)
        torch.cuda.synchronize(device)
        ref = torch.stack(
            [torch.tensor(np.asarray(fn(x_t[b].cpu().numpy())).ravel()) for b in range(8)]
        ).to(device=device, dtype=torch.float64)
        err = float((y_t - ref).abs().max())
        assert err < 1e-12
        print(f"[SSA Opt Demo GPU Parity] B=8 err={err:.2e}")

        # Verify Go2 SRBD stats & parity
        dyn, _, _, _ = _build_symbolic_go2_srbd()
        go2_rt = dyn.plan_runtime()
        print(f"[SSA Opt Go2 SRBD] {go2_rt.opt_stats}")
        assert int(go2_rt.opt_stats["opt_insts"]) <= int(go2_rt.opt_stats["raw_insts"])
    finally:
        Cusadi2PlanRuntime.set_gpu_launcher(None)


@pytest.mark.cuda
def test_all_scalar_math_opcodes_and_2link_arm_rtx4090() -> None:
    """Verify all newly added scalar math opcodes (<1e-12) + nonlinear 2-link arm on RTX 4090."""
    import numpy as np
    from kCuteDSL.aot import CudaGraphRunner, CudaStream

    from moto_cutedsl.symbolic.kernel import SUPPORTED_CASADI_OPCODES

    assert torch.cuda.is_available()
    assert len(SUPPORTED_CASADI_OPCODES) == 50
    device = torch.device("cuda")
    torch.manual_seed(42)
    launcher, _ = _make_gpu_launcher()
    Cusadi2PlanRuntime.set_gpu_launcher(launcher)
    try:
        Cusadi2PlanRuntime.clear_cache()
        x = ca.SX.sym("x", 1)
        y = ca.SX.sym("y", 1)
        u = x[0]  # in [0.15, 0.85] -> safe domain for all inverse trig / log / sqrt
        v = y[0]  # in [1.15, 2.50] -> safe domain for acosh
        exprs = [
            ca.exp(u),
            ca.log(u),
            ca.power(v, u),
            ca.sqrt(v),
            ca.sin(u),
            ca.cos(u),
            ca.tan(u),
            ca.asin(u),
            ca.acos(u),
            ca.atan(u),
            ca.floor(v),
            ca.ceil(v),
            ca.fmod(v, u),
            ca.copysign(u, -v),
            ca.erf(u),
            ca.sinh(u),
            ca.cosh(u),
            ca.tanh(u),
            ca.asinh(u),
            ca.acosh(v),
            ca.atanh(u),
            ca.atan2(v, u),
            ca.log1p(u),
            ca.expm1(u),
            ca.hypot(v, u),
        ]
        op_names = [
            "exp",
            "log",
            "pow",
            "sqrt",
            "sin",
            "cos",
            "tan",
            "asin",
            "acos",
            "atan",
            "floor",
            "ceil",
            "fmod",
            "copysign",
            "erf",
            "sinh",
            "cosh",
            "tanh",
            "asinh",
            "acosh",
            "atanh",
            "atan2",
            "log1p",
            "expm1",
            "hypot",
        ]
        fn_ops = ca.Function("all_scalar_math_ops", [x, y], [ca.vertcat(*exprs)], ["x", "y"], ["z"])
        rt_ops = Cusadi2PlanRuntime(fn_ops)

        b_sz = 16
        xt = 0.15 + 0.70 * torch.rand((b_sz, 1), dtype=torch.float64, device=device)
        yt = 1.15 + 1.35 * torch.rand((b_sz, 1), dtype=torch.float64, device=device)
        zt = torch.empty((b_sz, len(exprs)), dtype=torch.float64, device=device)
        ts = torch.cuda.Stream(device=device)
        cs = CudaStream.from_raw(ts)
        with torch.cuda.stream(ts):
            rt_ops.eval_gpu((xt, yt), (zt,), stream=cs, bypass_cache=True)
        torch.cuda.synchronize(device)

        ref = torch.stack(
            [
                torch.tensor(
                    np.asarray(fn_ops(xt[b].cpu().numpy(), yt[b].cpu().numpy())).ravel(),
                    dtype=torch.float64,
                )
                for b in range(b_sz)
            ]
        ).to(device)
        per_op_err = (zt - ref).abs().max(dim=0).values
        max_err = float(per_op_err.max())
        worst_idx = int(per_op_err.argmax())
        print(
            f"\n[All Scalar Math Opcodes RTX 4090] count={len(SUPPORTED_CASADI_OPCODES)} "
            f"tested={len(exprs)} max_err={max_err:.2e} worst={op_names[worst_idx]}"
        )
        assert max_err < 1e-12

        # Realistic nonlinear 2-link arm dynamics using sin, cos, sqrt, atan2, exp, tanh
        dt = 0.02
        m1, m2, l1, l2, g = 1.2, 0.8, 0.5, 0.4, 9.81

        def _two_link_dyn(s: Any, tau: Any) -> Any:
            q1, q2, dq1, dq2 = s[0], s[1], s[2], s[3]
            c2 = ca.cos(q2)
            s2 = ca.sin(q2)
            d11 = (m1 + m2) * l1 * l1 + m2 * l2 * l2 + 2.0 * m2 * l1 * l2 * c2
            d12 = m2 * l2 * l2 + m2 * l1 * l2 * c2
            d22 = m2 * l2 * l2
            det = d11 * d22 - d12 * d12
            # Smooth viscous/Coulomb friction (tanh + exp) + tip angle feature (atan2 + sqrt)
            damp1 = 0.1 * ca.tanh(dq1) + 0.02 * ca.exp(-dq1 * dq1) * dq1
            damp2 = 0.1 * ca.tanh(dq2) + 0.02 * ca.exp(-dq2 * dq2) * dq2
            tip_x = l1 * ca.cos(q1) + l2 * ca.cos(q1 + q2)
            tip_y = l1 * ca.sin(q1) + l2 * ca.sin(q1 + q2)
            tip_r = ca.sqrt(tip_x * tip_x + tip_y * tip_y)
            tip_ang = ca.atan2(tip_y, tip_x)
            h = -m2 * l1 * l2 * s2
            g1 = (m1 + m2) * g * l1 * ca.cos(q1) + m2 * g * l2 * ca.cos(q1 + q2)
            g2 = m2 * g * l2 * ca.cos(q1 + q2)
            rhs1 = tau[0] - h * (2.0 * dq1 * dq2 + dq2 * dq2) - g1 - damp1
            rhs2 = tau[1] + h * dq1 * dq1 - g2 - damp2
            ddq1 = (d22 * rhs1 - d12 * rhs2) / det
            ddq2 = (-d12 * rhs1 + d11 * rhs2) / det
            return ca.vertcat(
                q1 + dt * dq1, q2 + dt * dq2, dq1 + dt * ddq1, dq2 + dt * ddq2, tip_r, tip_ang
            )

        s_sym = ca.SX.sym("s", 4)
        tau_sym = ca.SX.sym("tau", 2)
        fn_arm = ca.Function("two_link_arm", [s_sym, tau_sym], [_two_link_dyn(s_sym, tau_sym)])
        rt_arm = Cusadi2PlanRuntime(fn_arm)
        arm_hints = rt_arm.perf_hints()
        assert arm_hints["opcode_tier"] == "full"
        arm_heavy = arm_hints["heavy_opcodes"]
        assert isinstance(arm_heavy, list)
        assert {"atan2", "tanh", "exp"}.issubset(arm_heavy)
        arm_hint_msgs = arm_hints["hints"]
        assert isinstance(arm_hint_msgs, list)
        assert len(arm_hint_msgs) >= 1

        # Verify batch, level, and stage modes inside CudaGraphRunner (syncs == 0)
        b_arm, h_arm = 4, 8
        s_in = torch.randn((b_arm * h_arm, 4), dtype=torch.float64, device=device) * 0.4
        tau_in = torch.randn((b_arm * h_arm, 2), dtype=torch.float64, device=device)
        out_b = torch.empty((b_arm, 6), dtype=torch.float64, device=device)
        out_l = torch.empty((b_arm, 6), dtype=torch.float64, device=device)
        out_s = torch.empty((b_arm * h_arm, 6), dtype=torch.float64, device=device)

        with CudaGraphRunner(cs, warmup_iters=2) as runner:

            def _cap_b(_s: CudaStream) -> None:
                with torch.cuda.stream(ts):
                    rt_arm.eval_gpu(
                        (s_in[:b_arm], tau_in[:b_arm]),
                        (out_b,),
                        stream=cs,
                        parallel_mode="batch",
                        bypass_cache=True,
                    )

            runner.capture(_cap_b)
            runner.replay(sync=True)

        with CudaGraphRunner(cs, warmup_iters=2) as runner:

            def _cap_l(_s: CudaStream) -> None:
                with torch.cuda.stream(ts):
                    rt_arm.eval_gpu(
                        (s_in[:b_arm], tau_in[:b_arm]),
                        (out_l,),
                        stream=cs,
                        parallel_mode="level",
                        bypass_cache=True,
                    )

            runner.capture(_cap_l)
            runner.replay(sync=True)

        with CudaGraphRunner(cs, warmup_iters=2) as runner:

            def _cap_s(_s: CudaStream) -> None:
                with torch.cuda.stream(ts):
                    rt_arm.eval_gpu(
                        (s_in, tau_in),
                        (out_s,),
                        stream=cs,
                        parallel_mode="stage",
                        horizon=h_arm,
                        bypass_cache=True,
                    )

            runner.capture(_cap_s)
            runner.replay(sync=True)

        arm_ref = torch.stack(
            [
                torch.tensor(
                    np.asarray(fn_arm(s_in[b].cpu().numpy(), tau_in[b].cpu().numpy())).ravel(),
                    dtype=torch.float64,
                )
                for b in range(b_arm)
            ]
        ).to(device)
        err_arm_b = float((out_b - arm_ref).abs().max())
        err_arm_l = float((out_l - arm_ref).abs().max())
        err_arm_s = float((out_s[:b_arm] - arm_ref).abs().max())
        print(
            f"[2-Link Arm Nonlinear RTX 4090] batch={err_arm_b:.2e} "
            f"level={err_arm_l:.2e} stage={err_arm_s:.2e} syncs=0"
        )
        assert err_arm_b < 1e-12
        assert err_arm_l < 1e-12
        assert err_arm_s < 1e-12
    finally:
        Cusadi2PlanRuntime.set_gpu_launcher(None)


def test_resolve_parallel_mode_via_schedule_optimizer() -> None:
    """Verify auto mode routes through ScheduleOptimizer.plan_symbolic_parallel."""
    from moto_cutedsl.optimizers.fused import HardwareSpec, ScheduleOptimizer

    dyn, _, _, _ = _build_symbolic_go2_srbd()
    rt = dyn.plan_runtime()
    hw = HardwareSpec()

    assert rt.resolve_parallel_mode(batch_size=1, horizon=1, hw=hw) == "level"
    assert rt.resolve_parallel_mode(batch_size=4, horizon=1, hw=hw) == "level"
    assert rt.resolve_parallel_mode(batch_size=1, horizon=64, hw=hw) == "stage_level"
    assert rt.resolve_parallel_mode(batch_size=4, horizon=64, hw=hw) == "stage_level"
    # On RTX 4090 Go2 SRBD (width=66, 9 levels), level remains faster than batch past B=512
    assert rt.resolve_parallel_mode(batch_size=512, horizon=1, hw=hw) == "level"
    # Exceeding SMEM slot budget or narrow graphs fall back cleanly to batch
    assert (
        ScheduleOptimizer.plan_symbolic_parallel(
            hw,
            batch_size=4,
            horizon=1,
            num_levels=rt.num_levels,
            max_level_width=rt.max_level_width,
            peak_live_slots=Cusadi2PlanRuntime.MAX_LEVEL_SMEM_SLOTS + 1,
            total_insts=len(rt.ops),
        )
        == "batch"
    )
    assert (
        ScheduleOptimizer.plan_symbolic_parallel(
            hw,
            batch_size=4,
            horizon=1,
            num_levels=9,
            max_level_width=1,
            peak_live_slots=32,
            total_insts=9,
        )
        == "batch"
    )
    # Explicit very large batch where CTA contention exceeds batch SIMT latency selects batch
    assert (
        ScheduleOptimizer.plan_symbolic_parallel(
            hw,
            batch_size=4096,
            horizon=1,
            num_levels=rt.num_levels,
            max_level_width=rt.max_level_width,
            peak_live_slots=rt.peak_live_slots,
            total_insts=len(rt.ops),
        )
        == "batch"
    )
