"""Pytest hooks ensuring exclusive GPU tests run serially on one xdist worker."""

from __future__ import annotations

import gc
from collections.abc import Iterator

import pytest

_GPU_SERIAL_MODULES: frozenset[str] = frozenset(
    {
        "test_declarative_ocp.py",
        "test_symbolic_cusadi2.py",
        "test_gpu_full_pipeline.py",
        "test_autotuner.py",
    }
)


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Group all CUDA / Graph-replay tests onto one xdist worker (``gpu_serial``).

    Pure-CPU tests remain parallel across all workers, eliminating RTX 4090
    stream/timing contention between concurrent ``pytest-xdist`` workers.
    """
    marker = pytest.mark.xdist_group("gpu_serial")
    for item in items:
        filename = item.path.name
        if (
            filename.endswith("_gpu.py")
            or filename in _GPU_SERIAL_MODULES
            or item.get_closest_marker("cuda") is not None
        ):
            item.add_marker(marker)


@pytest.fixture(autouse=True)
def _flush_gc_around_cuda_tests(request: pytest.FixtureRequest) -> Iterator[None]:
    """Prevent deferred Python GC ``cudaFree`` calls from firing inside stream capture."""
    filename = request.path.name
    is_gpu = (
        filename.endswith("_gpu.py")
        or filename in _GPU_SERIAL_MODULES
        or request.node.get_closest_marker("cuda") is not None
    )
    if is_gpu:
        gc.collect()
    yield
    if is_gpu:
        import torch

        if torch.cuda.is_available():
            torch.cuda.set_stream(torch.cuda.default_stream())
        gc.collect()
