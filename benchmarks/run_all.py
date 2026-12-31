"""Unified user-facing benchmark CLI for ``moto_cutedsl``.

Usage:
    uv run --no-sync python benchmarks/run_all.py --suite all
    uv run --no-sync python benchmarks/run_all.py --suite ipm --markdown
    uv run --no-sync python benchmarks/run_all.py --suite fem
    uv run --no-sync python benchmarks/run_all.py --suite bcr
    uv run --no-sync python benchmarks/run_all.py --suite hetero
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _print_header() -> None:
    if not torch.cuda.is_available():
        print("ERROR: CUDA GPU required for benchmarks.", file=sys.stderr)
        sys.exit(1)
    p = torch.cuda.get_device_properties(0)
    print(f"# moto_cutedsl Benchmark Suite")
    print(
        f"- GPU: `{p.name}` (CC `{p.major}.{p.minor}`, `{p.multi_processor_count}` SMs, "
        f"`{p.total_memory / (1024**3):.2f} GiB` VRAM)"
    )
    print(f"- PyTorch: `{torch.__version__}` · CUDA: `{torch.version.cuda}`")
    print(f"- Timing: `kCuteDSL.aot.CudaGraphRunner` replay (`SYNCS=0`), CUDA Events")
    print()


def _run_script(rel_path: str) -> None:
    script = REPO_ROOT / rel_path
    print(f"\n## Running `{rel_path}`\n")
    subprocess.run([sys.executable, str(script)], cwd=REPO_ROOT, check=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run moto_cutedsl end-to-end GPU benchmarks")
    ap.add_argument(
        "--suite",
        choices=("all", "ipm", "fem", "bcr", "hetero"),
        default="all",
        help="Benchmark suite to run",
    )
    ap.add_argument("--markdown", action="store_true", help="Format IPM table as Markdown")
    args = ap.parse_args()

    _print_header()
    if args.suite in ("all", "ipm"):
        from benchmarks.bench_ipm_friction_cone import run_ipm_suite

        print("## Suite: Friction-Cone + Torque-Limit IPM (`Go2`, all 4 presets)\n")
        run_ipm_suite(markdown=args.markdown)
    if args.suite in ("all", "bcr"):
        _run_script("tools/ako/bench_flat_bcr.py")
    if args.suite in ("all", "hetero"):
        _run_script("tools/ako/bench_hetero_refill.py")
    if args.suite in ("all", "fem"):
        _run_script("tools/ako/bench_fem.py")


if __name__ == "__main__":
    main()
