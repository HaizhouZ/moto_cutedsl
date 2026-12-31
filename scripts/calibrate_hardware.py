"""Standalone cross-platform GPU microbenchmark outputting ``HardwareSpec`` JSON.

Lives outside ``enforced_modules`` (``src/moto_cutedsl`` remains 100% pure).
Usage:
    uv run --no-sync python scripts/calibrate_hardware.py
"""

from __future__ import annotations

import json
import sys
import time

import torch
from kCuteDSL.aot import CudaGraphRunner, CudaStream


def calibrate() -> dict[str, object]:
    """Measure launch overhead, FP64 TFLOPS, HBM bandwidth, and properties on active GPU."""
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for hardware calibration.")
    device = torch.device("cuda")
    props = torch.cuda.get_device_properties(device)
    ts = torch.cuda.Stream(device=device)
    cs = CudaStream.from_raw(ts)

    # 1. Graph-replay launch overhead (tiny 1-element op)
    tiny = torch.ones((1,), dtype=torch.float64, device=device)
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

    # 2. Effective FP64 GEMM throughput (2048 x 2048 matmul)
    m = 2048
    a64 = torch.randn((m, m), dtype=torch.float64, device=device)
    b64 = torch.randn((m, m), dtype=torch.float64, device=device)
    for _ in range(3):
        _ = a64 @ b64
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    iters = 10
    for _ in range(iters):
        _ = a64 @ b64
    torch.cuda.synchronize(device)
    fp64_s = (time.perf_counter() - t0) / iters
    fp64_eff_tflops = (2.0 * float(m**3)) / fp64_s / 1e12

    # 3. Streaming HBM copy bandwidth (256 MB buffer)
    n_elems = 32 * 1024 * 1024  # 256 MB float64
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

    return {
        "device_name": props.name,
        "sms": int(props.multi_processor_count),
        "smem_bytes": int(props.shared_memory_per_multiprocessor),
        "l2_bytes": int(getattr(props, "L2_cache_size", 0)),
        "peak_bw_gbps": round(hbm_bw_gbps, 2),
        "fp64_eff_tflops": round(fp64_eff_tflops, 4),
        "launch_overhead_us": round(launch_overhead_us, 3),
    }


def main() -> int:
    result = calibrate()
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
