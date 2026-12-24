"""Triton decode-kernel invariants on synthetic and actual Phi projection shapes."""

import pytest
import torch
from torch.nn import functional as F

pytest.importorskip("triton")
from recovery import lora_kernels

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")


def native(x, a, b, y, gate):
    """Native hard-gated E3 projection, with the frozen projection precomputed."""
    z = F.linear(x, a).unflatten(-1, (b.shape[0], 32))
    z = torch.cat((z[..., :8], z[..., 8:] * gate[..., None, None]), dim=-1)
    if b.shape[0] == 1:
        return y + F.linear(z.squeeze(-2), b[0])
    delta = torch.bmm(z.squeeze(1).transpose(0, 1), b.transpose(1, 2))
    return y + delta.transpose(0, 1).reshape_as(y)


def test_decode_only_rejects_wrong_shapes():
    x = torch.empty((1, 1, 8))
    a = torch.empty((64, 8))
    b = torch.empty((2, 8, 32))
    y = torch.empty((1, 1, 16))
    gate = torch.empty((1, 1), dtype=torch.bool)
    with pytest.raises(ValueError, match="single-token"):
        lora_kernels.apply(x.expand(1, 3, 8), a, b, y, gate, skip=True)
    with pytest.raises(ValueError, match="shape"):
        lora_kernels.apply(x, a[:32], b, y, gate, skip=False)
    with pytest.raises(ValueError, match="shape"):
        lora_kernels.apply(x, a, b, y, gate[0], skip=False)
    with pytest.raises(ValueError, match="CUDA"):
        lora_kernels.apply(x, a, b, y, gate, skip=False)


@cuda
@pytest.mark.parametrize("groups", [1, 2, 3])
@pytest.mark.parametrize("skip", [False, True])
def test_ranks_per_row_and_group(groups, skip):
    # Copy every rank to a distinct output. Small integers are exactly BF16.
    x = torch.eye(4, device="cuda", dtype=torch.bfloat16).unsqueeze(1)
    x[3].zero_()  # Padding-like input, still carrying its frozen residual.
    a = torch.arange(groups * 32, device="cuda", dtype=x.dtype)[:, None] + 1
    a = a.expand(-1, 4).contiguous()
    b = torch.eye(32, device="cuda", dtype=x.dtype).expand(groups, -1, -1).contiguous()
    y = torch.ones((4, 1, groups * 32), device="cuda", dtype=x.dtype)
    gate = torch.tensor([[False], [True], [False], [False]], device="cuda")
    trace = torch.full((4, groups, 33), -1, dtype=torch.int32, device="cuda")
    out = lora_kernels.apply(x, a, b, y, gate, skip=skip, trace=trace)
    assert torch.equal(out, native(x, a, b, y, gate))
    ranks = torch.tensor([8, 32, 8, 8] if skip else [32] * 4, device="cuda")
    active = torch.arange(32, device="cuda") < ranks[:, None, None]
    assert torch.equal(trace[..., :32], active.int().expand(-1, groups, -1))
    assert torch.equal(trace[..., 32], ranks[:, None].int().expand(-1, groups))


@cuda
def test_disabled_special_weights_are_never_used():
    x = torch.ones((2, 1, 31), device="cuda", dtype=torch.bfloat16)
    a = torch.ones((32, 31), device="cuda", dtype=x.dtype)
    b = torch.ones((1, 57, 32), device="cuda", dtype=x.dtype)
    y = torch.zeros((2, 1, 57), device="cuda", dtype=x.dtype)
    gate = torch.tensor([[False], [True]], device="cuda")
    a[8:, :] = float("nan")
    b[..., 8:] = float("nan")
    result = lora_kernels.apply(x, a, b, y, gate, skip=True)
    assert torch.all(result[0] == 31 * 8)
    assert torch.isnan(result[1]).all()


@cuda
@pytest.mark.parametrize("batch", [1, 4, 20, 32])
@pytest.mark.parametrize(
    ("k", "n", "groups"),
    [(3072, 3072, 3), (3072, 3072, 1), (3072, 8192, 2), (8192, 3072, 1)],
)
@torch.inference_mode()
def test_graph_replays_current_gate(batch, k, n, groups):
    torch.manual_seed(42)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):

        def rand(*shape):
            return torch.randn(*shape, device="cuda", dtype=torch.bfloat16)

        x = rand(batch, 1, k)
        a = rand(groups * 32, k) / k**0.5
        b = rand(groups, n, 32) / 32**0.5
        y = rand(batch, 1, n * groups)
        gate = torch.zeros((batch, 1), device="cuda", dtype=torch.bool)
        mixed = torch.arange(batch, device="cuda")[:, None] % 2 == 1
        for skip in (False, True):
            lora_kernels.apply(x, a, b, y, gate, skip=skip)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                out = lora_kernels.apply(x, a, b, y, gate, skip=skip)
            for mask in (torch.ones_like(gate), mixed, ~mixed, torch.zeros_like(gate)):
                gate.copy_(mask)
                x.neg_()
                graph.replay()
                expected = lora_kernels.apply(x, a, b, y, gate, skip=skip)
                assert torch.equal(out, expected)
                # GEMV summation order differs from cuBLAS. Numerical proximity
                # here is not a substitute for the separate full output audit.
                target = native(x, a, b, y, gate)
                torch.testing.assert_close(out, target, atol=0.03125, rtol=0.01)
    stream.synchronize()


@cuda
@pytest.mark.parametrize("batch", [1, 4, 20, 32])
@pytest.mark.parametrize(
    ("k", "n", "groups"),
    [(3072, 3072, 3), (3072, 3072, 1), (3072, 8192, 2), (8192, 3072, 1)],
)
@torch.inference_mode()
def test_ordered_skip_matches_full_projection_bits(batch, k, n, groups):
    torch.manual_seed(42)
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):

        def rand(*shape):
            return torch.randn(*shape, device="cuda", dtype=torch.bfloat16)

        x = rand(batch, 1, k)
        a = rand(groups * 32, k) / k**0.5
        b = rand(groups, n, 32) / 32**0.5
        y = rand(batch, 1, n * groups)
        gate = torch.zeros(batch, 1, device="cuda", dtype=torch.bool)
        mixed = torch.arange(batch, device="cuda")[:, None] % 4 == 0
        args = x, a, b, y, gate

        def ordered():
            return lora_kernels.apply(*args, skip=True, preserve_order=True)

        ordered()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            output = ordered()
        for mask in (mixed, ~mixed, torch.ones_like(gate), torch.zeros_like(gate)):
            gate.copy_(mask)
            for _ in range(8):
                x.normal_()
                graph.replay()
                expected = lora_kernels.apply(*args, skip=False)
                assert torch.equal(output.view(torch.int16), expected.view(torch.int16))
    stream.synchronize()


@cuda
def test_ordered_skip_cancellation_and_inactive_nan():
    # (1e8 + 1) + (-1e8 + 1) and ((1e8 + 1) - 1e8) + 1 differ in FP32.
    x = torch.ones(2, 1, 32, device="cuda", dtype=torch.bfloat16)
    a = torch.eye(32, device="cuda", dtype=x.dtype)
    b = torch.zeros(1, 128, 32, device="cuda", dtype=x.dtype)
    b[..., 0] = 2**28
    b[..., 1] = 1
    b[..., 4] = -(2**28)
    b[..., 5] = 1
    y = torch.zeros(2, 1, 128, device="cuda", dtype=x.dtype)
    gate = torch.tensor([[False], [True]], device="cuda")
    args = x, a, b, y, gate
    full = lora_kernels.apply(*args, skip=False)
    assert (full == 1).all()
    trace = torch.full((2, 1, 33), -1, device="cuda", dtype=torch.int32)
    result = lora_kernels.apply(*args, skip=True, preserve_order=True, trace=trace)
    assert torch.equal(trace[0, 0, :8], torch.ones_like(trace[0, 0, :8]))
    assert (trace[0, 0, 8:32] == 0).all() and trace[0, 0, 32] == 8
    assert trace[1, 0, 32] == 32
    assert torch.equal(full, result)
    a[8:] = float("nan")
    b[..., 8:] = float("nan")
    poison = lora_kernels.apply(*args, skip=True, preserve_order=True)
    assert torch.equal(poison[0], full[0]) and torch.isnan(poison[1]).all()
