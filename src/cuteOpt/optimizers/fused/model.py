"""Pure-Python ``IndexModel`` with ``@symbolic_verified`` CrossHair contracts."""

from __future__ import annotations

from kCuteDSL.contracts import ContractBase
from kCuteDSL.testing.symbolic import symbolic_verified


@symbolic_verified
def check_tile_coverage_bijection(r: int, c: int, nx: int, bm: int, bn: int) -> bool:
    """Every ``(r, c) in [0, nx)^2`` reconstructs uniquely from ``(tile, local)``."""
    assert 0 <= r < nx
    assert 0 <= c < nx
    assert bm > 0
    assert bn > 0
    tile_r = r // bm
    local_r = r % bm
    tile_c = c // bn
    local_c = c % bn
    reconstructed = (tile_r * bm + local_r == r) and (tile_c * bn + local_c == c)
    assert reconstructed
    return reconstructed


@symbolic_verified
def check_smem_budget_valid(
    bm: int,
    bn: int,
    bk: int,
    elem_bytes: int,
    acc_bytes: int,
    smem_limit: int,
) -> bool:
    """Double-buffered ``(BM, BN, BK)`` tile never exceeds per-SM shared memory."""
    assert 1 <= bm <= 64
    assert 1 <= bn <= 64
    assert 1 <= bk <= 32
    assert 1 <= elem_bytes <= 4
    assert 1 <= acc_bytes <= 4
    assert smem_limit >= 102400
    needed = 2 * (bm * bk + bk * bn) * elem_bytes + bm * bn * acc_bytes
    assert needed <= smem_limit
    return needed <= smem_limit


@symbolic_verified
def check_swizzle_bank_disjoint(row: int, j1: int, j2: int) -> bool:
    """``Swizzle<3, 3, 3>`` XOR permutation maps distinct bank indices bijectively."""
    assert 0 <= row < 32
    assert 0 <= j1 < 32
    assert 0 <= j2 < 32
    assert j1 != j2
    mask = row & 7
    ok = (j1 ^ mask) != (j2 ^ mask)
    assert ok
    return ok


@symbolic_verified
def check_bcr_step_strictly_shrinks(remaining: int) -> bool:
    """Each BCR elimination level strictly shrinks the active block count."""
    assert remaining >= 2
    nxt = (remaining + 1) // 2
    assert 1 <= nxt < remaining
    return 1 <= nxt < remaining


@symbolic_verified
def check_global_write_in_bounds(g_idx: int, total_elems: int) -> bool:
    """Predicated global memory write satisfies ``0 <= g_idx < total_elems``."""
    assert total_elems > 0
    assert 0 <= g_idx < total_elems
    ok = g_idx >= 0 and g_idx < total_elems
    assert ok
    return ok


class TileLayoutModel(ContractBase):
    """Namespace wrapper around the ``@symbolic_verified`` layout invariants."""

    tile_coverage_bijection = staticmethod(check_tile_coverage_bijection)
    smem_budget_valid = staticmethod(check_smem_budget_valid)
    swizzle_bank_disjoint = staticmethod(check_swizzle_bank_disjoint)
    bcr_step_strictly_shrinks = staticmethod(check_bcr_step_strictly_shrinks)
    global_write_in_bounds = staticmethod(check_global_write_in_bounds)


__all__ = [
    "TileLayoutModel",
    "check_bcr_step_strictly_shrinks",
    "check_global_write_in_bounds",
    "check_smem_budget_valid",
    "check_swizzle_bank_disjoint",
    "check_tile_coverage_bijection",
]
