"""SPIKE #6614, never landed: two stand-ins for a kernel of a two-stream
region's side branch, on the same grid, so they differ only in what they
load the card with: `spin`, compute only (a chain of fused multiply-adds in
registers, one store a program), and `stream`, memory only (a read of
`per_program` int32 a program from HBM, one store a program)."""

import triton
import triton.language as tl

#: elements a program holds at once, and its warps; the grid is
#: `PROGRAMS_PER_CU` programs a compute unit
BLOCK, WARPS, PROGRAMS_PER_CU = 1024, 4, 4


@triton.jit(do_not_specialize=["iters"])
def _spin(out_ptr, iters, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    x = offs.to(tl.float32) + pid
    for _ in range(iters):
        x = x * 0.999 + 0.001
    tl.store(out_ptr + pid * BLOCK + offs, x)


@triton.jit(do_not_specialize=["per_program"])
def _stream(src_ptr, out_ptr, per_program, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    acc = tl.zeros([BLOCK], dtype=tl.int32)
    base = src_ptr + pid.to(tl.int64) * per_program
    for i in range(0, per_program, BLOCK):
        acc += tl.load(base + i + offs)
    tl.store(out_ptr + pid * BLOCK + offs, acc)


class SideKernels:
    """`spin(iters)` and `stream(blocks, offset)` on `device`: `stream` reads
    `blocks` BLOCKs a program from `src` (int32), from element `offset` on."""

    def __init__(self, device, src):
        import torch

        cus = torch.cuda.get_device_properties(device).multi_processor_count
        self.programs = PROGRAMS_PER_CU * cus
        self.out = torch.empty(
            self.programs * BLOCK, dtype=torch.float32, device=device
        )
        self.acc = torch.empty(self.programs * BLOCK, dtype=torch.int32, device=device)
        self.src = src

    def spin(self, iters):
        _spin[(self.programs,)](self.out, iters, BLOCK=BLOCK, num_warps=WARPS)

    def stream(self, blocks, offset=0):
        per = blocks * BLOCK
        src = self.src[offset : offset + per * self.programs]
        _stream[(self.programs,)](src, self.acc, per, BLOCK=BLOCK, num_warps=WARPS)

    def stream_bytes(self, blocks) -> int:
        return blocks * BLOCK * self.programs * 4

    def max_blocks(self) -> int:
        return self.src.numel() // (BLOCK * self.programs)
