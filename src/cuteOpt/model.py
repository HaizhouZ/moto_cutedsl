"""Pure-Python symbolic contracts for ``cuteOpt`` graph and batch invariants."""

from __future__ import annotations

from kCuteDSL.testing import symbolic_verified


@symbolic_verified
def check_batched_var_shape(batch_size: int, dim0: int, dim1: int) -> None:
    """Verify batched 2D variable shape sizing invariants under Z3."""
    assert batch_size > 0
    assert dim0 > 0
    assert dim1 > 0
    total_per_problem = dim0 * dim1
    total_batched = batch_size * total_per_problem
    assert total_per_problem > 0
    assert total_batched >= total_per_problem
    assert total_batched % batch_size == 0


@symbolic_verified
def check_graph_edge_index_bounds(num_nodes: int, src_idx: int, dst_idx: int) -> None:
    """Verify directed-graph edge endpoint bounds (self-loops ``src_idx == dst_idx`` allowed)."""
    assert num_nodes > 0
    assert 0 <= src_idx < num_nodes
    assert 0 <= dst_idx < num_nodes
    is_self_loop = src_idx == dst_idx
    assert isinstance(is_self_loop, bool)
    assert src_idx >= 0
    assert dst_idx >= 0
