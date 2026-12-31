"""Standalone cross-platform GPU microbenchmark outputting ``HardwareSpec`` + tuning JSON.

Lives outside ``enforced_modules`` (``src/moto_cutedsl`` remains 100% pure).
Usage:
    uv run --no-sync python scripts/calibrate_hardware.py
    uv run --no-sync python scripts/calibrate_hardware.py --out profile.json --tune
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from kCuteDSL.aot import CudaGraphRunner, CudaStream

from moto_cutedsl.optimizers.fused import HardwareSpec, ScheduleAutotuner, ScheduleOptimizer


def _measure_gemm_tflops(
    device: torch.device, m: int, dtype: torch.dtype, allow_tf32: bool
) -> float:
    old = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = allow_tf32
    try:
        a = torch.randn((m, m), dtype=dtype, device=device)
        b = torch.randn((m, m), dtype=dtype, device=device)
        for _ in range(3):
            _ = a @ b
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        iters = 10
        for _ in range(iters):
            _ = a @ b
        torch.cuda.synchronize(device)
        sec = (time.perf_counter() - t0) / iters
        return (2.0 * float(m**3)) / sec / 1e12
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old


def calibrate() -> dict[str, object]:
    """Measure launch overhead, FP32/TF32/FP64 TFLOPS, HBM bandwidth, and device specs."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for hardware calibration.")
    device = torch.device("cuda")
    props = torch.cuda.get_device_properties(device)
    ts = torch.cuda.Stream(device=device)
    cs = CudaStream.from_raw(ts)

    # 1. Graph-replay launch overhead (tiny 1-element op)
    tiny = torch.ones((1,), dtype=torch.float32, device=device)
    with CudaGraphRunner(cs, warmup_iters=5) as runner:

        def _cap_tiny(_s: CudaStream) -> None:
            with torch.cuda.stream(ts):
                tiny.add_(0.0)

        runner.capture(_cap_tiny)
        runner.replay(sync=True)
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        with torch.cuda.stream(ts):
            ev0.record(ts)
            for _ in range(200):
                runner.replay(sync=False)
            ev1.record(ts)
        torch.cuda.synchronize(device)
        launch_overhead_us = (float(ev0.elapsed_time(ev1)) * 1e3) / 200.0

    # 2. Effective FP32, TF32, and FP64 GEMM throughput
    fp32_tflops = _measure_gemm_tflops(device, 2048, torch.float32, allow_tf32=False)
    tf32_tflops = _measure_gemm_tflops(device, 2048, torch.float32, allow_tf32=True)
    fp64_tflops = _measure_gemm_tflops(device, 2048, torch.float64, allow_tf32=False)

    # 3. Streaming HBM copy bandwidth (256 MB buffer)
    n_elems = 32 * 1024 * 1024
    src = torch.ones((n_elems,), dtype=torch.float64, device=device)
    dst = torch.empty_like(src)
    dst.copy_(src)
    torch.cuda.synchronize(device)
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    with torch.cuda.stream(ts):
        ev0.record(ts)
        for _ in range(10):
            dst.copy_(src)
        ev1.record(ts)
    torch.cuda.synchronize(device)
    bw_s = (float(ev0.elapsed_time(ev1)) / 10.0) * 1e-3
    hbm_bw_gbps = (2.0 * float(n_elems * 8)) / bw_s / 1e9

    smem_optin = int(
        getattr(
            props,
            "shared_memory_per_block_optin",
            getattr(props, "shared_memory_per_multiprocessor", 48 * 1024),
        )
    )
    return {
        "device_name": str(props.name),
        "cc_major": int(props.major),
        "cc_minor": int(props.minor),
        "sms": int(props.multi_processor_count),
        "smem_bytes": int(props.shared_memory_per_multiprocessor),
        "max_smem_optin": smem_optin,
        "l2_bytes": int(getattr(props, "L2_cache_size", 0)),
        "peak_bw_gbps": round(hbm_bw_gbps, 2),
        "peak_fp32_tflops": round(fp32_tflops, 2),
        "peak_tf32_tflops": round(tf32_tflops, 2),
        "peak_fp64_tflops": round(fp64_tflops, 4),
        "launch_overhead_us": round(launch_overhead_us, 3),
    }


def _build_default_tuning_table(hw: HardwareSpec) -> dict[str, dict[str, object]]:
    table: dict[str, dict[str, object]] = {}
    for label, b, t, nx, nu, het in (
        ("tiny_mpc", 16, 16, 4, 2, False),
        ("go2_srbd", 4, 64, 12, 12, False),
        ("g1_29dof", 128, 100, 70, 29, False),
        ("g1_dex_53dof", 128, 100, 118, 53, False),
        ("fem_3000", 128, 1, 3000, 0, False),
        ("hetero_256", 1, 256, 171, 0, True),
    ):
        _ = label
        plan = ScheduleOptimizer.plan_dispatch(
            b, horizon=t, nx=nx, nu=nu, heterogeneous=het, num_tasks=(256 if het else 0), hw=hw
        )
        key = ScheduleAutotuner.dispatch_cache_key(
            hw, batch=b, horizon=t, nx=nx, nu=nu, heterogeneous=het, dtype="float32"
        )
        table[key] = plan.to_dict()
    return table


def main() -> int:
    parser = argparse.ArgumentParser(description="Calibrate GPU HardwareSpec for moto_cutedsl.")
    parser.add_argument("--out", type=str, default="", help="Optional output JSON path.")
    parser.add_argument(
        "--tune", action="store_true", help="Include default cross-hardware dispatch table."
    )
    args = parser.parse_args()

    hw_dict = calibrate()
    payload: dict[str, object] = {"hardware": hw_dict}
    if args.tune:
        hw = HardwareSpec.from_dict(hw_dict)
        payload["tuning_table"] = _build_default_tuning_table(hw)

    text = json.dumps(payload, indent=2)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
