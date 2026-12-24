"""Inference-only, grouped E3 LoRA for one dense decode token per row.

Each logical Q/K/V or gate/up projection owns its own 32 ranks. The two
kernels use fixed grids regardless of routing, so a graph replay reads the
current token type on the device without host synchronization.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _project_a(
    X,
    A,
    Gate,
    Z,
    Trace,
    STRIDE_X: tl.constexpr,
    K: tl.constexpr,
    GROUPS: tl.constexpr,
    SKIP: tl.constexpr,
    DEBUG: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # One rank per CTA. Branch before loading either the input or the weights.
    pid = tl.program_id(0)
    row = pid // (GROUPS * 32)
    rank = pid % (GROUPS * 32)
    active = (rank % 32 < 8) | (tl.load(Gate + row) != 0)
    if SKIP:  # noqa: SIM102 - Compile-time guard around the device branch.
        if not active:
            if DEBUG:
                tl.store(Trace + (pid // 32) * 33 + pid % 32, 0)
            # The rank-8 B path never reads this entry.
            return
    if DEBUG:
        tl.store(Trace + (pid // 32) * 33 + pid % 32, 1)
    cols = tl.arange(0, BLOCK)
    x = tl.load(X + row * STRIDE_X + cols, mask=cols < K, other=0.0)
    a = tl.load(A + rank * K + cols, mask=cols < K, other=0.0)
    z = tl.sum(a.to(tl.float32) * x.to(tl.float32), axis=0)
    if not SKIP:
        z = tl.where(active, z, 0.0)
    tl.store(Z + pid, z)


@triton.jit
def _b_tile(
    Z,
    B,
    Y,
    Out,
    Trace,
    rowgroup,
    group,
    tile,
    N: tl.constexpr,
    R: tl.constexpr,
    BLOCK: tl.constexpr,
    DEBUG: tl.constexpr,
):
    out_idx = tile * BLOCK + tl.arange(0, BLOCK)
    ranks = tl.arange(0, R)
    z = tl.load(Z + rowgroup * 32 + ranks)
    b_idx = (group * N + out_idx[:, None]) * 32 + ranks[None, :]
    b = tl.load(B + b_idx, mask=out_idx[:, None] < N, other=0.0)
    delta = tl.sum(b.to(tl.float32) * z[None, :].to(tl.float32), axis=1)
    # Preserve the two rounding boundaries of the native BF16 implementation.
    idx = rowgroup * N + out_idx
    y = tl.load(Y + idx, mask=out_idx < N, other=0.0)
    tl.store(Out + idx, y + delta.to(tl.bfloat16), mask=out_idx < N)
    if DEBUG:  # noqa: SIM102 - Trace can be None in non-debug builds.
        if tile == 0:
            tl.store(Trace + rowgroup * 33 + 32, R)


@triton.jit
def _project_b(
    Z,
    B,
    Gate,
    Y,
    Out,
    Trace,
    N: tl.constexpr,
    GROUPS: tl.constexpr,
    SKIP: tl.constexpr,
    DEBUG: tl.constexpr,
    BLOCK: tl.constexpr,
):
    tile = tl.program_id(0)
    rowgroup = tl.program_id(1)
    group = rowgroup % GROUPS
    if SKIP:  # noqa: SIM102 - Compile-time guard around the device branch.
        # Distinct specializations prevent loads and arithmetic on ranks 8..31.
        if tl.load(Gate + rowgroup // GROUPS) == 0:
            _b_tile(Z, B, Y, Out, Trace, rowgroup, group, tile, N, 8, BLOCK, DEBUG)
            return
    _b_tile(Z, B, Y, Out, Trace, rowgroup, group, tile, N, 32, BLOCK, DEBUG)


def apply(x, a, b, y, gate, *, skip: bool, preserve_order: bool = False, trace=None):
    """Return frozen output y plus gated LoRA. Inputs must be on one GPU.

    preserve_order keeps the active 8-term reduction in one lane on the
    pinned H100/Triton 3.1 stack. Compare against skip=False, not cuBLAS.
    For diagnostics only, supply an int32 trace of shape [batch, groups, 33].
    The first 32 entries mark executed A ranks, and entry 32 is B's dot width.
    """
    if x.ndim != 3 or x.shape[1] != 1 or b.ndim != 3:
        raise ValueError("Expected single-token x and grouped b")
    batch, _, k = x.shape
    groups, n, rank = b.shape
    if (
        rank != 32
        or groups not in (1, 2, 3)
        or not (batch and k and n)
        or a.shape != (groups * 32, k)
        or y.shape != (batch, 1, groups * n)
        or gate.shape != (batch, 1)
    ):
        raise ValueError("Incompatible E3 projection shape")
    if (
        not x.is_cuda
        or x.device != torch.device("cuda", torch.cuda.current_device())
        or any(t.device != x.device for t in (a, b, y, gate))
        or any(t.dtype != torch.bfloat16 for t in (x, a, b, y))
        or gate.dtype != torch.bool
        or x.stride(-1) != 1
        or not all(t.is_contiguous() for t in (a, b, y, gate))
    ):
        raise ValueError(
            "Expected contiguous BF16 tensors and a boolean gate on the current CUDA device"
        )
    if torch.is_grad_enabled() and any(t.requires_grad for t in (x, a, b, y)):
        raise RuntimeError("E3 kernels support inference only")
    if preserve_order and (not skip or b.data_ptr() % 16):
        raise ValueError("Ordered skipping needs skip=True and 16-byte aligned B")
    debug = trace is not None
    if debug and (
        trace.shape != (batch, groups, 33)
        or trace.device != x.device
        or not trace.is_contiguous()
        or trace.dtype != torch.int32
    ):
        raise ValueError("Expected a contiguous int32 trace on the same device")
    z = x.new_empty((batch, groups, 32))
    out = torch.empty_like(y)
    _project_a[(z.numel(),)](
        x,
        a,
        gate,
        z,
        trace,
        x.stride(0),
        k,
        groups,
        skip,
        debug,
        triton.next_power_of_2(k),
        num_warps=8 if k > 4096 else 4,
    )
    # The full kernel uses four lanes per output, each accumulating 8 BF16
    # products in FP32. On ordinary rows the last three partials are zero.
    # With 128 outputs / 128 threads the rank-8 specialization keeps those
    # first eight products in a single lane, in the same order. A 64-output
    # tile splits them across two lanes and rounds a different partial sum.
    # Keep the old tile as an explicit drift control.
    block = 128 if preserve_order else 64
    _project_b[(triton.cdiv(n, block), batch * groups)](
        z,
        b,
        gate,
        y,
        out,
        trace,
        n,
        groups,
        skip,
        debug,
        block,
        num_warps=4,
    )
    return out
