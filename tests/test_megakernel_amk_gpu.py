"""AMK-inspired 3-layer static-scheduled megakernel tests & RTX 4090 Go2 benchmark."""

from __future__ import annotations

from typing import Any

import pytest

from moto_cutedsl.optimizers.fused import (
    CounterAssignment,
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


def test_static_schedule_validator_rejects_cyclic_deadlock() -> None:
    t0 = TaskNode(task_id=0, op_kind="flat_bcr_schur", sm_id=0, deps=(1,))
    t1 = TaskNode(task_id=1, op_kind="flat_bcr_merge", sm_id=1, deps=(0,))
    with pytest.raises(ValueError, match=r"deadlock|Cyclic"):
        TaskSchedule.from_dag([t0, t1], num_sms=2)

    raw_cyclic = TaskSchedule(tasks=(t0, t1), num_sms=2, execution_order=(0, 1))
    with pytest.raises(ValueError, match=r"deadlock|Cyclic"):
        StaticScheduleValidator.validate(raw_cyclic)


def test_static_schedule_validator_rejects_write_write_race() -> None:
    t0 = TaskNode(task_id=0, op_kind="flat_bcr_schur", sm_id=0, write_buffers=("bcr_d",))
    t1 = TaskNode(task_id=1, op_kind="flat_bcr_merge", sm_id=1, write_buffers=("bcr_d",))
    sched = TaskSchedule.from_dag([t0, t1], num_sms=2)
    with pytest.raises(ValueError, match="Write-write data race"):
        StaticScheduleValidator.validate(sched)


def test_static_schedule_validator_rejects_read_write_race() -> None:
    t0 = TaskNode(task_id=0, op_kind="flat_bcr_schur", sm_id=0, write_buffers=("bcr_x",))
    t1 = TaskNode(task_id=1, op_kind="bucketed_recovery", sm_id=1, read_buffers=("bcr_x",))
    sched = TaskSchedule.from_dag([t0, t1], num_sms=2)
    with pytest.raises(ValueError, match="Read-write data race"):
        StaticScheduleValidator.validate(sched)


def test_static_schedule_validator_rejects_unsignaled_wait_counter() -> None:
    t0 = TaskNode(task_id=0, op_kind="flat_bcr_schur", sm_id=0, write_buffers=("a",))
    t1 = TaskNode(task_id=1, op_kind="flat_bcr_merge", sm_id=1, deps=(0,), read_buffers=("a",))
    bad = TaskSchedule(
        tasks=(t0, t1),
        num_sms=2,
        execution_order=(0, 1),
        assignments=(
            CounterAssignment(task_id=0, sm_id=0, signal_counter=1, wait_counters=()),
            CounterAssignment(task_id=1, sm_id=1, signal_counter=1, wait_counters=((0, 99),)),
        ),
    )
    with pytest.raises(ValueError, match="Deadlock risk"):
        StaticScheduleValidator.validate(bad)


def test_megakernel_runner_fail_closed_missing_handler() -> None:
    sched = TaskSchedule.build_bcr_solve(num_blocks=8, include_ir=False)
    abi = MicroKernelABI()
    abi.register("flat_bcr_schur", lambda _t, _s: None)
    with pytest.raises(ValueError, match="missing required handler"):
        MegakernelRunner(sched, abi)


def test_megakernel_go2_fullbody_rtx4090() -> None:
    torch = pytest.importorskip("torch")
    assert torch.cuda.is_available()
    cuda_drv = pytest.importorskip("cuda.bindings.driver")
    from kCuteDSL.aot import CudaGraphRunner, CudaStream
    from kCuteDSL.dsl import cute

    b, m, n = 2, 101, 36
    dev = "cuda"
    ts = torch.cuda.Stream()
    cs = CudaStream.from_raw(ts.cuda_stream)
    cu_stream = cuda_drv.CUstream(ts.cuda_stream)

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

    k_schur = FlatBcrSchurKernel(FlatBcrSchurKernel.default_spec())
    k_merge = FlatBcrMergeKernel(FlatBcrMergeKernel.default_spec())
    k_back = FlatBcrBackSubKernel(FlatBcrBackSubKernel.default_spec())
    k_rfwd = FlatBcrRhsFwdKernel(FlatBcrRhsFwdKernel.default_spec())
    k_rmerge = FlatBcrRhsMergeKernel(FlatBcrRhsMergeKernel.default_spec())
    k_ldlt = SymmetricLdltKernel(SymmetricLdltKernel.default_spec())
    c_cache: dict[str, Any] = {}

    def _comp(name: str, fn: Any, *args: Any) -> Any:
        c = c_cache.get(name)
        if c is None:
            c = cute.compile(fn, *args)
            c_cache[name] = c
        return c

    def _tridiag_mv(x: Any) -> Any:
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
            st["d_root"].copy_(st["d_w"][:, 0])
            root_vec = st["r_w"][:, 0].contiguous()
            args = (st["d_root"].reshape(-1), root_vec.reshape(-1), b, n, 1, cu_stream)
            _comp("ldlt", k_ldlt.launch_f32, *args)(*args)
            st["x_flat"].zero_()
            st["x_flat"][:, 0].copy_(root_vec)
        else:
            d_r = st["d_root"].clone()
            root_vec = st["r_ir"][:, 0].contiguous()
            args = (d_r.reshape(-1), root_vec.reshape(-1), b, n, 1, cu_stream)
            _comp("ldlt", k_ldlt.launch_f32, *args)(*args)
            st["dx_ir"].zero_()
            st["dx_ir"][:, 0].copy_(root_vec)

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

    mk = MegakernelRunner(schedule, abi)
    assert mk.dispatch_mode == "cuda_graph_dispatched"

    with torch.cuda.stream(ts), CudaGraphRunner(cs, warmup_iters=2) as runner:
        mk.capture(runner, state)
        graph_handle = runner.__dict__["_graph"]
        res_gn = cuda_drv.cuGraphGetNodes(graph_handle, 0)
        assert int(res_gn[0]) == 0
        n_nodes = int(res_gn[-1])
        for _ in range(10):
            runner.replay(sync=False)
        ts.synchronize()
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        iters = 50
        ev0.record(ts)
        for _ in range(iters):
            runner.replay(sync=False)
        ev1.record(ts)
        ts.synchronize()
        ms = float(ev0.elapsed_time(ev1) / iters)

    x_sol = state["x_flat"].double() + state["dx_ir"].double()
    res_final = rhs_f64 - _tridiag_mv(x_sol)
    rel_err = float(res_final.norm() / (1.0 + rhs_f64.norm()))
    assert rel_err < 1e-6
    print(
        f"[AMK Megakernel Go2 B={b} M={m} nx={n} ir=1 RTX 4090] "
        f"dispatch={mk.dispatch_mode} tasks={len(schedule.tasks)} "
        f"graph_ms={ms:.4f} hz={1000.0 / ms:.0f} nodes={n_nodes} "
        f"rel_err={rel_err:.2e} syncs=0"
    )
