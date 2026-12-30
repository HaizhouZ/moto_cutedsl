"""Sealed GPU CuTe DSL ``@aot_kernel`` executing ``cusadi2`` ``SerialProgram`` bytecode (FP64).

One thread per batch element executes the exact CasADi scalar instruction stream directly
on GPU with zero host-device communication, zero Python loops over batch, and full
``kCuteDSL.aot.CudaGraphRunner`` capture compatibility (``syncs == 0``).
"""

from __future__ import annotations

from dataclasses import dataclass

from kCuteDSL.aot import AotSpec, SymbolicTensorSpec, SymDim, aot_kernel
from kCuteDSL.core import CuteKernel, GMemRead, GMemReadWrite, GMemWrite, KernelSpec, LaunchConfig
from kCuteDSL.dsl import cute, cutlass
from kCuteDSL.types import F64, I32, CuteStreamLike, CuteTensorLike, IndexLike

SUPPORTED_CASADI_OPCODES: frozenset[int] = frozenset(
    {
        0,  # OP_ASSIGN
        1,  # OP_ADD
        2,  # OP_SUB
        3,  # OP_MUL
        4,  # OP_DIV
        5,  # OP_NEG
        11,  # OP_SQ
        12,  # OP_TWICE
        19,  # OP_LT
        20,  # OP_LE
        21,  # OP_EQ
        22,  # OP_NE
        23,  # OP_NOT
        24,  # OP_AND
        25,  # OP_OR
        29,  # OP_FABS
        30,  # OP_SIGN
        32,  # OP_IF_ELSE_ZERO
        34,  # OP_FMIN
        35,  # OP_FMAX
        36,  # OP_INV
        44,  # OP_CONST
        45,  # OP_INPUT
        46,  # OP_OUTPUT
    }
)


@dataclass(frozen=True)
class Cusadi2KernelSpec(KernelSpec):
    """Frozen launch configuration for :class:`Cusadi2BytecodeKernel`."""

    block_size: int = 64

    def validate(self) -> None:
        if not (1 <= self.block_size <= 1024):
            raise ValueError(f"block_size must be in [1, 1024], got {self.block_size}")


@aot_kernel("cusadi2_bytecode_eval_f64")
class Cusadi2BytecodeKernel(CuteKernel[Cusadi2KernelSpec]):
    """Batched FP64 GPU interpreter for ``cusadi2`` ``SerialProgram`` bytecode."""

    @classmethod
    def default_spec(cls) -> Cusadi2KernelSpec:
        return Cusadi2KernelSpec()

    def aot_signature(self) -> AotSpec:
        n_instr = SymDim("N_instr", divisibility=1, min_value=1)
        n_const = SymDim("N_const", divisibility=1, min_value=1)
        n_io = SymDim("N_io", divisibility=1, min_value=1)
        b_in = SymDim("B_in", divisibility=1, min_value=1)
        b_work = SymDim("B_work", divisibility=1, min_value=1)
        b_out = SymDim("B_out", divisibility=1, min_value=1)
        return AotSpec(
            name="cusadi2_bytecode_eval_f64",
            tensors=(
                SymbolicTensorSpec("ops", "int32", (n_instr,), access="read"),
                SymbolicTensorSpec("outs", "int32", (n_instr,), access="read"),
                SymbolicTensorSpec("in_a", "int32", (n_instr,), access="read"),
                SymbolicTensorSpec("in_b", "int32", (n_instr,), access="read"),
                SymbolicTensorSpec("in_offsets", "int32", (n_io,), access="read"),
                SymbolicTensorSpec("out_offsets", "int32", (n_io,), access="read"),
                SymbolicTensorSpec("const_vals", "float64", (n_const,), access="read"),
                SymbolicTensorSpec("inputs", "float64", (b_in,), access="read"),
                SymbolicTensorSpec("work", "float64", (b_work,), access="readwrite"),
                SymbolicTensorSpec("outputs", "float64", (b_out,), access="write"),
            ),
        )

    def launch_config(self, n: int) -> LaunchConfig:
        if n <= 0:
            raise ValueError("batch_size must be positive")
        threads = self.spec.block_size
        blocks = (n + threads - 1) // threads
        return LaunchConfig(grid=(blocks, 1, 1), block=(threads, 1, 1), smem_bytes=0)

    @cute.jit
    def launch(
        self,
        ops: CuteTensorLike,
        outs: CuteTensorLike,
        in_a: CuteTensorLike,
        in_b: CuteTensorLike,
        in_offsets: CuteTensorLike,
        out_offsets: CuteTensorLike,
        const_vals: CuteTensorLike,
        inputs: CuteTensorLike,
        work: CuteTensorLike,
        outputs: CuteTensorLike,
        batch_size: IndexLike,
        n_instr: IndexLike,
        sz_w: IndexLike,
        total_in: IndexLike,
        total_out: IndexLike,
        stream: CuteStreamLike,
    ) -> None:
        g_ops: GMemRead[I32] = GMemRead(ops, alignment_bytes=16)
        g_outs: GMemRead[I32] = GMemRead(outs, alignment_bytes=16)
        g_ina: GMemRead[I32] = GMemRead(in_a, alignment_bytes=16)
        g_inb: GMemRead[I32] = GMemRead(in_b, alignment_bytes=16)
        g_ioff: GMemRead[I32] = GMemRead(in_offsets, alignment_bytes=16)
        g_ooff: GMemRead[I32] = GMemRead(out_offsets, alignment_bytes=16)
        g_c: GMemRead[F64] = GMemRead(const_vals, alignment_bytes=16)
        g_in: GMemRead[F64] = GMemRead(inputs, alignment_bytes=16)
        g_w: GMemReadWrite[F64] = GMemReadWrite(work, alignment_bytes=16)
        g_out: GMemWrite[F64] = GMemWrite(outputs, alignment_bytes=16)

        threads = self.spec.block_size
        blocks = (batch_size + threads - 1) // threads
        self.kernel(
            g_ops,
            g_outs,
            g_ina,
            g_inb,
            g_ioff,
            g_ooff,
            g_c,
            g_in,
            g_w,
            g_out,
            batch_size,
            n_instr,
            sz_w,
            total_in,
            total_out,
        ).launch(
            grid=(blocks, 1, 1),
            block=(threads, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel(
        self,
        ops: GMemRead[I32],
        outs: GMemRead[I32],
        in_a: GMemRead[I32],
        in_b: GMemRead[I32],
        in_offsets: GMemRead[I32],
        out_offsets: GMemRead[I32],
        const_vals: GMemRead[F64],
        inputs: GMemRead[F64],
        work: GMemReadWrite[F64],
        outputs: GMemWrite[F64],
        batch_size: IndexLike,
        n_instr: IndexLike,
        sz_w: IndexLike,
        total_in: IndexLike,
        total_out: IndexLike,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        bdim, _, _ = cute.arch.block_dim()
        gid = bidx * bdim + tidx

        if gid < batch_size:
            in_base = gid * total_in
            w_base = gid * sz_w
            out_base = gid * total_out
            zero = cutlass.Float64(0.0)
            one = cutlass.Float64(1.0)
            two = cutlass.Float64(2.0)

            pc = cutlass.Int32(0)
            while pc < n_instr:
                op = cutlass.Int32(ops.load(pc))
                o_idx = cutlass.Int32(outs.load(pc))
                a_idx = cutlass.Int32(in_a.load(pc))
                b_idx = cutlass.Int32(in_b.load(pc))

                if op == cutlass.Int32(44):  # OP_CONST
                    work.store(cutlass.Float64(const_vals.load(a_idx)), w_base + o_idx)
                elif op == cutlass.Int32(45):  # OP_INPUT
                    arg_off = cutlass.Int32(in_offsets.load(a_idx))
                    work.store(
                        cutlass.Float64(inputs.load(in_base + arg_off + b_idx)), w_base + o_idx
                    )
                elif op == cutlass.Int32(46):  # OP_OUTPUT
                    out_off = cutlass.Int32(out_offsets.load(a_idx))
                    outputs.store(
                        cutlass.Float64(work.load(w_base + o_idx)), out_base + out_off + b_idx
                    )
                else:
                    va = cutlass.Float64(work.load(w_base + a_idx))
                    vb = cutlass.Float64(work.load(w_base + b_idx))
                    res = va
                    if op == cutlass.Int32(0):  # OP_ASSIGN
                        res = va
                    elif op == cutlass.Int32(1):  # OP_ADD
                        res = va + vb
                    elif op == cutlass.Int32(2):  # OP_SUB
                        res = va - vb
                    elif op == cutlass.Int32(3):  # OP_MUL
                        res = va * vb
                    elif op == cutlass.Int32(4):  # OP_DIV
                        res = va / vb
                    elif op == cutlass.Int32(5):  # OP_NEG
                        res = -va
                    elif op == cutlass.Int32(11):  # OP_SQ
                        res = va * va
                    elif op == cutlass.Int32(12):  # OP_TWICE
                        res = two * va
                    elif op == cutlass.Int32(36):  # OP_INV
                        res = one / va
                    elif op == cutlass.Int32(29):  # OP_FABS
                        res = -va if va < zero else va
                    elif op == cutlass.Int32(30):  # OP_SIGN
                        s_pos = one if va > zero else zero
                        s_neg = one if va < zero else zero
                        res = s_pos - s_neg
                    elif op == cutlass.Int32(32):  # OP_IF_ELSE_ZERO
                        res = zero if va == zero else vb
                    elif op == cutlass.Int32(34):  # OP_FMIN
                        res = va if va < vb else vb
                    elif op == cutlass.Int32(35):  # OP_FMAX
                        res = va if va > vb else vb
                    elif op == cutlass.Int32(19):  # OP_LT
                        res = one if va < vb else zero
                    elif op == cutlass.Int32(20):  # OP_LE
                        res = one if va <= vb else zero
                    elif op == cutlass.Int32(21):  # OP_EQ
                        res = one if va == vb else zero
                    elif op == cutlass.Int32(22):  # OP_NE
                        res = one if va != vb else zero
                    elif op == cutlass.Int32(23):  # OP_NOT
                        res = one if va == zero else zero
                    elif op == cutlass.Int32(24):  # OP_AND
                        res = one if (va != zero and vb != zero) else zero
                    elif op == cutlass.Int32(25):  # OP_OR
                        res = one if (va != zero or vb != zero) else zero
                    work.store(res, w_base + o_idx)
                pc = pc + cutlass.Int32(1)

    @cute.jit
    def launch_masked(
        self,
        ops: CuteTensorLike,
        outs: CuteTensorLike,
        in_a: CuteTensorLike,
        in_b: CuteTensorLike,
        in_offsets: CuteTensorLike,
        out_offsets: CuteTensorLike,
        const_vals: CuteTensorLike,
        inputs: CuteTensorLike,
        work: CuteTensorLike,
        outputs: CuteTensorLike,
        dirty_mask: CuteTensorLike,
        batch_size: IndexLike,
        n_instr: IndexLike,
        sz_w: IndexLike,
        total_in: IndexLike,
        total_out: IndexLike,
        stream: CuteStreamLike,
    ) -> None:
        """Launch bytecode evaluation skipping clean batch lanes (``dirty_mask[b] == 0``)."""
        g_ops: GMemRead[I32] = GMemRead(ops, alignment_bytes=16)
        g_outs: GMemRead[I32] = GMemRead(outs, alignment_bytes=16)
        g_ina: GMemRead[I32] = GMemRead(in_a, alignment_bytes=16)
        g_inb: GMemRead[I32] = GMemRead(in_b, alignment_bytes=16)
        g_ioff: GMemRead[I32] = GMemRead(in_offsets, alignment_bytes=16)
        g_ooff: GMemRead[I32] = GMemRead(out_offsets, alignment_bytes=16)
        g_c: GMemRead[F64] = GMemRead(const_vals, alignment_bytes=16)
        g_in: GMemRead[F64] = GMemRead(inputs, alignment_bytes=16)
        g_w: GMemReadWrite[F64] = GMemReadWrite(work, alignment_bytes=16)
        g_out: GMemWrite[F64] = GMemWrite(outputs, alignment_bytes=16)
        g_mask: GMemRead[I32] = GMemRead(dirty_mask, alignment_bytes=16)

        threads = self.spec.block_size
        blocks = (batch_size + threads - 1) // threads
        self.kernel_masked(
            g_ops,
            g_outs,
            g_ina,
            g_inb,
            g_ioff,
            g_ooff,
            g_c,
            g_in,
            g_w,
            g_out,
            g_mask,
            batch_size,
            n_instr,
            sz_w,
            total_in,
            total_out,
        ).launch(
            grid=(blocks, 1, 1),
            block=(threads, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel_masked(
        self,
        ops: GMemRead[I32],
        outs: GMemRead[I32],
        in_a: GMemRead[I32],
        in_b: GMemRead[I32],
        in_offsets: GMemRead[I32],
        out_offsets: GMemRead[I32],
        const_vals: GMemRead[F64],
        inputs: GMemRead[F64],
        work: GMemReadWrite[F64],
        outputs: GMemWrite[F64],
        dirty_mask: GMemRead[I32],
        batch_size: IndexLike,
        n_instr: IndexLike,
        sz_w: IndexLike,
        total_in: IndexLike,
        total_out: IndexLike,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        bdim, _, _ = cute.arch.block_dim()
        gid = bidx * bdim + tidx

        if gid < batch_size:
            is_dirty = cutlass.Int32(dirty_mask.load(gid))
            if is_dirty != cutlass.Int32(0):
                in_base = gid * total_in
                w_base = gid * sz_w
                out_base = gid * total_out
                zero = cutlass.Float64(0.0)
                one = cutlass.Float64(1.0)
                two = cutlass.Float64(2.0)

                pc = cutlass.Int32(0)
                while pc < n_instr:
                    op = cutlass.Int32(ops.load(pc))
                    o_idx = cutlass.Int32(outs.load(pc))
                    a_idx = cutlass.Int32(in_a.load(pc))
                    b_idx = cutlass.Int32(in_b.load(pc))

                    if op == cutlass.Int32(44):  # OP_CONST
                        work.store(cutlass.Float64(const_vals.load(a_idx)), w_base + o_idx)
                    elif op == cutlass.Int32(45):  # OP_INPUT
                        arg_off = cutlass.Int32(in_offsets.load(a_idx))
                        work.store(
                            cutlass.Float64(inputs.load(in_base + arg_off + b_idx)),
                            w_base + o_idx,
                        )
                    elif op == cutlass.Int32(46):  # OP_OUTPUT
                        out_off = cutlass.Int32(out_offsets.load(a_idx))
                        outputs.store(
                            cutlass.Float64(work.load(w_base + o_idx)),
                            out_base + out_off + b_idx,
                        )
                    else:
                        va = cutlass.Float64(work.load(w_base + a_idx))
                        vb = cutlass.Float64(work.load(w_base + b_idx))
                        res = va
                        if op == cutlass.Int32(0):
                            res = va
                        elif op == cutlass.Int32(1):
                            res = va + vb
                        elif op == cutlass.Int32(2):
                            res = va - vb
                        elif op == cutlass.Int32(3):
                            res = va * vb
                        elif op == cutlass.Int32(4):
                            res = va / vb
                        elif op == cutlass.Int32(5):
                            res = -va
                        elif op == cutlass.Int32(11):
                            res = va * va
                        elif op == cutlass.Int32(12):
                            res = two * va
                        elif op == cutlass.Int32(36):
                            res = one / va
                        elif op == cutlass.Int32(29):
                            res = -va if va < zero else va
                        elif op == cutlass.Int32(30):
                            s_pos = one if va > zero else zero
                            s_neg = one if va < zero else zero
                            res = s_pos - s_neg
                        elif op == cutlass.Int32(32):
                            res = zero if va == zero else vb
                        elif op == cutlass.Int32(34):
                            res = va if va < vb else vb
                        elif op == cutlass.Int32(35):
                            res = va if va > vb else vb
                        elif op == cutlass.Int32(19):
                            res = one if va < vb else zero
                        elif op == cutlass.Int32(20):
                            res = one if va <= vb else zero
                        elif op == cutlass.Int32(21):
                            res = one if va == vb else zero
                        elif op == cutlass.Int32(22):
                            res = one if va != vb else zero
                        elif op == cutlass.Int32(23):
                            res = one if va == zero else zero
                        elif op == cutlass.Int32(24):
                            res = one if (va != zero and vb != zero) else zero
                        elif op == cutlass.Int32(25):
                            res = one if (va != zero or vb != zero) else zero
                        work.store(res, w_base + o_idx)
                    pc = pc + cutlass.Int32(1)

    @cute.jit
    def launch_stage(
        self,
        ops: CuteTensorLike,
        outs: CuteTensorLike,
        in_a: CuteTensorLike,
        in_b: CuteTensorLike,
        in_offsets: CuteTensorLike,
        out_offsets: CuteTensorLike,
        const_vals: CuteTensorLike,
        inputs: CuteTensorLike,
        work: CuteTensorLike,
        outputs: CuteTensorLike,
        batch_size: IndexLike,
        horizon: IndexLike,
        n_instr: IndexLike,
        sz_w: IndexLike,
        total_in: IndexLike,
        total_out: IndexLike,
        stream: CuteStreamLike,
    ) -> None:
        """Stage-parallel launch: 1 thread per ``(b, t)`` across ``batch_size * horizon``."""
        total_stages = batch_size * horizon
        self.launch(
            ops,
            outs,
            in_a,
            in_b,
            in_offsets,
            out_offsets,
            const_vals,
            inputs,
            work,
            outputs,
            total_stages,
            n_instr,
            sz_w,
            total_in,
            total_out,
            stream,
        )

    @cute.jit
    def launch_level(
        self,
        level_offsets: CuteTensorLike,
        level_widths: CuteTensorLike,
        node_ops: CuteTensorLike,
        node_outs: CuteTensorLike,
        node_in_a: CuteTensorLike,
        node_in_b: CuteTensorLike,
        const_slots: CuteTensorLike,
        const_vals: CuteTensorLike,
        in_offsets: CuteTensorLike,
        out_offsets: CuteTensorLike,
        inputs: CuteTensorLike,
        outputs: CuteTensorLike,
        batch_size: IndexLike,
        n_levels: IndexLike,
        n_consts: IndexLike,
        total_in: IndexLike,
        total_out: IndexLike,
        stream: CuteStreamLike,
    ) -> None:
        """Level-parallel launch: 1 CTA per instance, SMEM work array, ``sync_threads``/level."""
        g_loff: GMemRead[I32] = GMemRead(level_offsets, alignment_bytes=16)
        g_lw: GMemRead[I32] = GMemRead(level_widths, alignment_bytes=16)
        g_ops: GMemRead[I32] = GMemRead(node_ops, alignment_bytes=16)
        g_outs: GMemRead[I32] = GMemRead(node_outs, alignment_bytes=16)
        g_ina: GMemRead[I32] = GMemRead(node_in_a, alignment_bytes=16)
        g_inb: GMemRead[I32] = GMemRead(node_in_b, alignment_bytes=16)
        g_cs: GMemRead[I32] = GMemRead(const_slots, alignment_bytes=16)
        g_cv: GMemRead[F64] = GMemRead(const_vals, alignment_bytes=16)
        g_ioff: GMemRead[I32] = GMemRead(in_offsets, alignment_bytes=16)
        g_ooff: GMemRead[I32] = GMemRead(out_offsets, alignment_bytes=16)
        g_in: GMemRead[F64] = GMemRead(inputs, alignment_bytes=16)
        g_out: GMemWrite[F64] = GMemWrite(outputs, alignment_bytes=16)

        threads = self.spec.block_size
        self.kernel_level(
            g_loff,
            g_lw,
            g_ops,
            g_outs,
            g_ina,
            g_inb,
            g_cs,
            g_cv,
            g_ioff,
            g_ooff,
            g_in,
            g_out,
            n_levels,
            n_consts,
            total_in,
            total_out,
        ).launch(
            grid=(batch_size, 1, 1),
            block=(threads, 1, 1),
            stream=stream,
        )

    @cute.kernel
    def kernel_level(
        self,
        level_offsets: GMemRead[I32],
        level_widths: GMemRead[I32],
        node_ops: GMemRead[I32],
        node_outs: GMemRead[I32],
        node_in_a: GMemRead[I32],
        node_in_b: GMemRead[I32],
        const_slots: GMemRead[I32],
        const_vals: GMemRead[F64],
        in_offsets: GMemRead[I32],
        out_offsets: GMemRead[I32],
        inputs: GMemRead[F64],
        outputs: GMemWrite[F64],
        n_levels: IndexLike,
        n_consts: IndexLike,
        total_in: IndexLike,
        total_out: IndexLike,
    ) -> None:
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        bdim, _, _ = cute.arch.block_dim()

        # Static SMEM work array: 4096 * 8B = 32 KB (fits RTX 4090 100 KB SMEM)
        smem = cutlass.utils.SmemAllocator()
        s_work = smem.allocate_tensor(cutlass.Float64, cute.make_layout((4096,)), 16)

        in_base = bidx * total_in
        out_base = bidx * total_out
        zero = cutlass.Float64(0.0)
        one = cutlass.Float64(1.0)
        two = cutlass.Float64(2.0)

        # 1. Parallel constant preamble into SMEM
        c_idx = cutlass.Int32(tidx)
        while c_idx < n_consts:
            slot = cutlass.Int32(const_slots.load(c_idx))
            s_work[slot] = cutlass.Float64(const_vals.load(c_idx))
            c_idx = c_idx + bdim
        cute.arch.sync_threads()

        # 2. Level-parallel execution (all nodes within a level are conflict-free)
        lv = cutlass.Int32(0)
        while lv < n_levels:
            off = cutlass.Int32(level_offsets.load(lv))
            wid = cutlass.Int32(level_widths.load(lv))
            j = cutlass.Int32(tidx)
            while j < wid:
                nid = off + j
                op = cutlass.Int32(node_ops.load(nid))
                o_idx = cutlass.Int32(node_outs.load(nid))
                a_idx = cutlass.Int32(node_in_a.load(nid))
                b_idx = cutlass.Int32(node_in_b.load(nid))

                if op == cutlass.Int32(45):  # OP_INPUT
                    arg_off = cutlass.Int32(in_offsets.load(a_idx))
                    s_work[o_idx] = cutlass.Float64(inputs.load(in_base + arg_off + b_idx))
                elif op == cutlass.Int32(46):  # OP_OUTPUT
                    out_off = cutlass.Int32(out_offsets.load(a_idx))
                    outputs.store(s_work[o_idx], out_base + out_off + b_idx)
                else:
                    va = s_work[a_idx]
                    vb = s_work[b_idx]
                    res = va
                    if op == cutlass.Int32(0):
                        res = va
                    elif op == cutlass.Int32(1):
                        res = va + vb
                    elif op == cutlass.Int32(2):
                        res = va - vb
                    elif op == cutlass.Int32(3):
                        res = va * vb
                    elif op == cutlass.Int32(4):
                        res = va / vb
                    elif op == cutlass.Int32(5):
                        res = -va
                    elif op == cutlass.Int32(11):
                        res = va * va
                    elif op == cutlass.Int32(12):
                        res = two * va
                    elif op == cutlass.Int32(36):
                        res = one / va
                    elif op == cutlass.Int32(29):
                        res = -va if va < zero else va
                    elif op == cutlass.Int32(30):
                        s_pos = one if va > zero else zero
                        s_neg = one if va < zero else zero
                        res = s_pos - s_neg
                    elif op == cutlass.Int32(32):
                        res = zero if va == zero else vb
                    elif op == cutlass.Int32(34):
                        res = va if va < vb else vb
                    elif op == cutlass.Int32(35):
                        res = va if va > vb else vb
                    elif op == cutlass.Int32(19):
                        res = one if va < vb else zero
                    elif op == cutlass.Int32(20):
                        res = one if va <= vb else zero
                    elif op == cutlass.Int32(21):
                        res = one if va == vb else zero
                    elif op == cutlass.Int32(22):
                        res = one if va != vb else zero
                    elif op == cutlass.Int32(23):
                        res = one if va == zero else zero
                    elif op == cutlass.Int32(24):
                        res = one if (va != zero and vb != zero) else zero
                    elif op == cutlass.Int32(25):
                        res = one if (va != zero or vb != zero) else zero
                    s_work[o_idx] = res
                j = j + bdim
            cute.arch.sync_threads()
            lv = lv + cutlass.Int32(1)


__all__ = [
    "SUPPORTED_CASADI_OPCODES",
    "Cusadi2BytecodeKernel",
    "Cusadi2KernelSpec",
]
