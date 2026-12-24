"""Sweep E3 B-projection layouts and a masked zero-fill control on H100.

Time only the two grouped kernels with a precomputed frozen projection. Each
graph replay executes 12 copies of all four projection shapes. Compare output
bits to full-rank fusion outside timing, with 40 fresh inputs per routing mask.
"""

import argparse
import json
from pathlib import Path
from statistics import median

import torch
import triton
import triton.language as tl

from recovery.lora_kernels import _project_a, _project_b

# (tile width, warps). Zero selects full fusion. Negative selects masked loads
# into a logical width-32 dot. Positive uses actual rank-8/32 specialization.
MODES = ((0, 4), (64, 4), (128, 4), (64, 2), (32, 1), (-64, 4))


@triton.jit
def masked(Z, B, G, Y, O, N: tl.constexpr, GROUPS: tl.constexpr, BLOCK: tl.constexpr):
    tile = tl.program_id(0)
    row = tl.program_id(1)
    group = row % GROUPS
    out_idx = tile * BLOCK + tl.arange(0, BLOCK)
    ranks = tl.arange(0, 32)
    active = (ranks < 8) | (tl.load(G + row // GROUPS) != 0)
    z = tl.load(Z + row * 32 + ranks, mask=active, other=0.0)
    b_idx = (group * N + out_idx[:, None]) * 32 + ranks[None, :]
    b = tl.load(B + b_idx, mask=(out_idx[:, None] < N) & active[None, :], other=0.0)
    delta = tl.sum(b.to(tl.float32) * z[None, :].to(tl.float32), axis=1)
    idx = row * N + out_idx
    y = tl.load(Y + idx, mask=out_idx < N, other=0.0)
    tl.store(O + idx, y + delta.to(tl.bfloat16), mask=out_idx < N)


@torch.inference_mode()
def run(batch, m):
    args = []
    gate = torch.arange(batch, device="cuda").view(-1, 1) % 4 < m

    def rand(*shape):
        return torch.randn(*shape, dtype=torch.bfloat16, device="cuda")

    for k, n, g in [(3072, 3072, 3), (3072, 3072, 1), (3072, 8192, 2), (8192, 3072, 1)]:
        args.append(
            (
                k,
                n,
                g,
                rand(batch, 1, k),
                rand(g * 32, k) / k**0.5,
                rand(g, n, 32) / 32**0.5,
                rand(batch, 1, n * g),
            )
        )

    def forward(mode):
        bs, w = mode
        skip = bs != 0
        results = []
        for k, n, g, x, a, b, y in args:
            z = x.new_empty((batch, g, 32))
            out = torch.empty_like(y)
            _project_a[(z.numel(),)](
                x,
                a,
                gate,
                z,
                None,
                x.stride(0),
                k,
                g,
                skip,
                False,
                triton.next_power_of_2(k),
                num_warps=8 if k > 4096 else 4,
            )
            if bs < 0:
                masked[(triton.cdiv(n, -bs), batch * g)](
                    z, b, gate, y, out, n, g, -bs, num_warps=w
                )
            else:
                _project_b[(triton.cdiv(n, bs or 64), batch * g)](
                    z, b, gate, y, out, None, n, g, skip, False, bs or 64, num_warps=w
                )
            results.append(out)
        return results

    modes = MODES
    graphs = {}
    outputs = {}
    times = {str(k): [] for k in modes}
    errs = {str(k): 0 for k in modes}
    for key in modes:
        forward(key)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            for _ in range(12):
                out = forward(key)
        graphs[key] = graph
        outputs[key] = out
        graph.replay()
    for _ in range(40):
        for _, _, _, x, _, _, _ in args:
            x.normal_()
        for key in modes:
            graphs[key].replay()
            if key != modes[0]:
                errs[str(key)] += sum(
                    (a.view(torch.int16) != b.view(torch.int16)).sum()
                    for a, b in zip(outputs[modes[0]], outputs[key], strict=True)
                ).item()
    for rnd in range(12):
        for j in range(len(modes)):
            key = modes[(j + rnd) % len(modes)]
            graphs[key].replay()
            start, end = (torch.cuda.Event(enable_timing=True) for i in range(2))
            start.record()
            for _ in range(40):
                graphs[key].replay()
            end.record()
            end.synchronize()
            times[str(key)].append(start.elapsed_time(end) * 1000 / 40 / 12)
    print(
        batch, m, {k: round(median(v), 3) for k, v in times.items()}, errs, flush=True
    )
    return {"batch": batch, "mask": m, "times": times, "errors": errs}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    if torch.cuda.device_count() != 1 or "H100" not in torch.cuda.get_device_name():
        raise ValueError("Run on one monitored H100")
    with torch.cuda.stream(torch.cuda.Stream()):
        torch.manual_seed(42)
        data = [
            run(batch, m)
            for batch in (32, 1, 4, 20)
            for m in ((0, 1, 4) if batch > 1 else (0, 4))
        ]
    with args.out.open("x") as f:
        json.dump(data, f)
    if any(r["errors"]["(128, 4)"] or r["errors"]["(-64, 4)"] for r in data):
        raise ValueError("Ordered or masked B reduction differs from fused32")
