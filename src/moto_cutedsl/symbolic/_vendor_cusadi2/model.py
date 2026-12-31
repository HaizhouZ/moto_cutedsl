"""Minimal pure-Python extraction frontend vendored from ``johnviljoen/cusadi2`` (MIT).

Upstream repository: https://github.com/johnviljoen/cusadi2
Upstream commit:     2c54db97d4f64263601cc157060e77724b26faa3
License:             MIT (see LICENSE in this directory)

Only ``SerialProgram``, ``LevelPlan``, ``extract_serial_program``, and
``extract_level_plan`` are vendored (wrapped in ``ContractBase`` classes to satisfy
``kCuteDSL`` sealed-module rules without C++/CUDA/JAX/CMake/NVCC dependencies).
"""

from __future__ import annotations

import dataclasses
from typing import Any, ClassVar

from kCuteDSL.contracts import ContractBase

SUPPORTED_VENDOR_OPS: frozenset[int] = frozenset(
    {
        0,
        1,
        2,
        3,
        4,
        5,
        6,
        7,
        8,
        9,
        10,
        11,
        12,
        13,
        14,
        15,
        16,
        17,
        18,
        19,
        20,
        21,
        22,
        23,
        24,
        25,
        26,
        27,
        28,
        29,
        30,
        31,
        32,
        33,
        34,
        35,
        36,
        37,
        38,
        39,
        40,
        41,
        42,
        43,
        44,
        45,
        46,
        93,
        94,
        95,
    }
)


@dataclasses.dataclass
class LevelPlan(ContractBase):
    """Level-decomposed, SSA-renamed execution plan for one CasADi ``SXFunction``."""

    function_name: str
    peak_live_slots: int
    n_inputs: int
    n_outputs: int
    nnz_in: list[int]
    nnz_out: list[int]
    const_slots: list[int]
    const_vals: list[float]
    level_offsets: list[int]
    level_widths: list[int]
    node_ops: list[int]
    node_outs: list[int]
    node_in_a: list[int]
    node_in_b: list[int]

    @property
    def n_levels(self) -> int:
        return len(self.level_offsets)

    @property
    def n_nodes(self) -> int:
        return len(self.node_ops)


@dataclasses.dataclass
class SerialProgram(ContractBase):
    """CasADi instruction stream verbatim for serial / stage-parallel GPU kernels."""

    sz_w: int
    ops: list[int]
    outs: list[int]
    in_a: list[int]
    in_b: list[int]
    const_vals: list[float]

    @property
    def n_instr(self) -> int:
        return len(self.ops)


class Cusadi2VendorFrontend(ContractBase):
    """Pure-Python CasADi ``SXFunction`` -> ``SerialProgram`` / ``LevelPlan`` extractor."""

    VERSION: ClassVar[str] = "0.3.0-vendored-2c54db97"
    OP_SQ: ClassVar[int] = 11
    OP_CONST: ClassVar[int] = 44
    OP_INPUT: ClassVar[int] = 45
    OP_OUTPUT: ClassVar[int] = 46
    IO_OPS: ClassVar[tuple[int, int, int]] = (44, 45, 46)

    @classmethod
    def _check_op(cls, f: Any, k: int, op: int) -> None:
        if op not in SUPPORTED_VENDOR_OPS:
            raise ValueError(
                f"{f.name()}: instruction {k} uses unsupported opcode {op} "
                f"(supported: {sorted(SUPPORTED_VENDOR_OPS)})."
            )

    @classmethod
    def extract_serial_program(cls, f: Any) -> SerialProgram:
        """Copy ``f``'s instruction stream, order, and work slots verbatim."""
        ops: list[int] = []
        outs: list[int] = []
        in_a: list[int] = []
        in_b: list[int] = []
        consts: list[float] = []
        for k in range(int(f.n_instructions())):
            op = int(f.instruction_id(k))
            cls._check_op(f, k, op)
            inp = tuple(int(v) for v in f.instruction_input(k))
            out = tuple(int(v) for v in f.instruction_output(k))
            if op == cls.OP_CONST:
                o, a, b = out[0], len(consts), 0
                consts.append(float(f.instruction_constant(k)))
            elif op == cls.OP_INPUT:
                o, a, b = out[0], inp[0], inp[1]
            elif op == cls.OP_OUTPUT:
                o, a, b = inp[0], out[0], out[1]
            else:
                o = out[0] if out else 0
                a = inp[0] if inp else 0
                b = inp[1] if (len(inp) > 1 and op != cls.OP_SQ) else 0
            ops.append(op)
            outs.append(o)
            in_a.append(a)
            in_b.append(b)
        return SerialProgram(
            sz_w=int(f.sz_w()),
            ops=ops,
            outs=outs,
            in_a=in_a,
            in_b=in_b,
            const_vals=consts,
        )

    @classmethod
    def extract_level_plan(
        cls,
        f: Any,
        window: int | None = None,
        max_live: int | None = None,
    ) -> LevelPlan:
        """Extract an SSA-renamed, conflict-free topological ``LevelPlan``."""
        instrs: list[tuple[int, tuple[int, ...], tuple[int, ...], float]] = []
        for k in range(int(f.n_instructions())):
            op = int(f.instruction_id(k))
            cls._check_op(f, k, op)
            instrs.append(
                (
                    op,
                    tuple(int(v) for v in f.instruction_input(k)),
                    tuple(int(v) for v in f.instruction_output(k)),
                    float(f.instruction_constant(k)),
                )
            )
        if max_live is None:
            return cls._level_plan(f, instrs, window)
        n = sum(op not in cls.IO_OPS for op, _, _, _ in instrs)
        plan: LevelPlan | None = None
        for w in [None, *[1 << bit for bit in range(n.bit_length() - 1, 5, -1)]]:
            plan = cls._level_plan(f, instrs, w)
            if plan.peak_live_slots <= max_live:
                return plan
        peak = plan.peak_live_slots if plan is not None else -1
        raise ValueError(f"{f.name()}: no window fits peak_live_slots ({peak}) under {max_live}")

    @classmethod
    def _level_plan(
        cls,
        f: Any,
        instrs: list[tuple[int, tuple[int, ...], tuple[int, ...], float]],
        window: int | None,
    ) -> LevelPlan:
        slot_depth: dict[int, int] = {}
        slot_to_ssa: dict[int, int] = {}
        consts: list[tuple[int, float]] = []
        nodes: list[tuple[int, int, tuple[int, ...], int, int, int]] = []
        pending: list[tuple[int, tuple[int, ...], int, int]] = []
        ssa = 0
        floor = 1
        deepest = 0
        n_win = 0

        for op, inp, out, const in instrs:
            if op == cls.OP_CONST:
                slot_to_ssa[out[0]], slot_depth[out[0]] = ssa, 0
                consts.append((ssa, const))
                ssa += 1
            elif op == cls.OP_INPUT:
                slot_to_ssa[out[0]], slot_depth[out[0]] = ssa, floor - 1
                nodes.append((op, ssa, (), floor - 1, inp[0], inp[1]))
                ssa += 1
            elif op == cls.OP_OUTPUT:
                if inp[0] in slot_to_ssa:
                    pending.append((op, (slot_to_ssa[inp[0]],), out[0], out[1]))
            else:
                dep_slots = inp[:1] if op == cls.OP_SQ else inp[:2]
                d = max(floor, max((slot_depth.get(s, 0) for s in dep_slots), default=0) + 1)
                nodes.append((op, ssa, tuple(slot_to_ssa.get(s, -1) for s in dep_slots), d, 0, 0))
                if out:
                    slot_to_ssa[out[0]], slot_depth[out[0]] = ssa, d
                ssa += 1
                deepest = max(deepest, d)
                n_win += 1
                if window is not None and n_win == window:
                    nodes.extend(
                        (p_op, -1, deps, deepest + 1, a, b) for p_op, deps, a, b in pending
                    )
                    pending.clear()
                    floor = deepest + 1
                    n_win = 0

        nodes.extend((p_op, -1, deps, deepest + 1, a, b) for p_op, deps, a, b in pending)
        pending.clear()

        produced = [0] * ssa
        last_read = [0] * ssa
        for _, sid, dep_ssas, d, _, _ in nodes:
            if sid >= 0:
                produced[sid] = d
            for ds in dep_ssas:
                if ds >= 0 and d > last_read[ds]:
                    last_read[ds] = d
        levels: dict[int, list[tuple[int, int, tuple[int, ...], int, int, int]]] = {}
        for nd in nodes:
            levels.setdefault(nd[3], []).append(nd)
        for ns in levels.values():
            ns.sort(
                key=lambda nd: (True, nd[4], nd[5]) if nd[0] in cls.IO_OPS else (False, nd[0], 0)
            )
        free_at_level: dict[int, list[int]] = {}
        for s_id in range(ssa):
            free_at_level.setdefault(max(last_read[s_id], produced[s_id]) + 1, []).append(s_id)

        ssa_to_phys = [0] * ssa
        free_slots: list[int] = []
        next_phys = 0
        for sid, _ in consts:
            ssa_to_phys[sid] = next_phys
            next_phys += 1
        peak_live = next_phys
        for d in range(max(levels, default=-1) + 1):
            for s_id in free_at_level.get(d, []):
                free_slots.append(ssa_to_phys[s_id])
            for _, sid, _, _, _, _ in levels.get(d, []):
                if sid >= 0:
                    if free_slots:
                        ssa_to_phys[sid] = free_slots.pop()
                    else:
                        ssa_to_phys[sid] = next_phys
                        next_phys += 1
            peak_live = max(peak_live, next_phys - len(free_slots))

        level_offsets: list[int] = []
        level_widths: list[int] = []
        node_ops: list[int] = []
        node_outs: list[int] = []
        node_in_a: list[int] = []
        node_in_b: list[int] = []
        for d in sorted(levels):
            level_offsets.append(len(node_ops))
            for op, sid, dep_ssas, _, arg, elem in levels[d]:
                phys = [ssa_to_phys[ds] for ds in dep_ssas if ds >= 0]
                node_ops.append(op)
                if op in cls.IO_OPS:
                    node_outs.append(ssa_to_phys[sid] if sid >= 0 else phys[0])
                    node_in_a.append(arg)
                    node_in_b.append(elem)
                else:
                    node_outs.append(ssa_to_phys[sid])
                    node_in_a.append(phys[0] if phys else 0)
                    node_in_b.append(phys[1] if len(phys) > 1 else 0)
            level_widths.append(len(node_ops) - level_offsets[-1])

        return LevelPlan(
            function_name=str(f.name()),
            peak_live_slots=peak_live,
            n_inputs=int(f.n_in()),
            n_outputs=int(f.n_out()),
            nnz_in=[int(f.nnz_in(i)) for i in range(int(f.n_in()))],
            nnz_out=[int(f.nnz_out(i)) for i in range(int(f.n_out()))],
            const_slots=[ssa_to_phys[sid] for sid, _ in consts],
            const_vals=[float(v) for _, v in consts],
            level_offsets=level_offsets,
            level_widths=level_widths,
            node_ops=node_ops,
            node_outs=node_outs,
            node_in_a=node_in_a,
            node_in_b=node_in_b,
        )


__all__ = ["SUPPORTED_VENDOR_OPS", "Cusadi2VendorFrontend", "LevelPlan", "SerialProgram"]
