"""Dynamic head correctness and CUDA latency matrix."""

import json
from collections import Counter
from pathlib import Path

import torch

from quality import evaluation
from quality.packed import IMPLEMENTATIONS, dynamic_head
from recovery.packed_profile import setup


class Check:
    def __init__(self, impls):
        self.errors = {i: [] for i in impls if i != "dense"}
        self.failed = Counter()

    def mark(self, *args, **kwargs):
        pass

    begin = observe = mark

    def compare(self, h, table, spans, ends, expected):
        valid = spans[:, None] != 0
        for impl, errors in self.errors.items():
            actual = dynamic_head(h, table, spans, ends, impl)
            a, b = actual[valid].float(), expected[valid].float()
            errors.append((a - b).abs().cpu())
            if not (
                torch.isfinite(a).all()
                and torch.isfinite(b).all()
                and torch.isneginf(actual[~valid]).all()
                and torch.allclose(a, b, atol=0.125, rtol=0.01)
                and torch.equal(actual.argmax(-1), expected.argmax(-1))
            ):
                self.failed[impl] += 1

    def check(self, h, engine, joint):
        self.compare(h, engine.outputs, engine.spans, engine.ends, joint)

    def report(self):
        result = {}
        for impl, errors in self.errors.items():
            e = torch.cat(errors)
            result[impl] = {
                "count": e.numel(),
                "maximum": e.max().item(),
                "p99": e.kthvalue(max(1, (99 * len(e) + 99) // 100)).values.item(),
                "failed": self.failed[impl],
            }
        return result


def latency(fn):
    for _ in range(5):
        fn()
    start, end = (
        torch.cuda.Event(enable_timing=True),
        torch.cuda.Event(enable_timing=True),
    )
    start.record()
    for _ in range(50):
        fn()
    end.record()
    end.synchronize()
    return start.elapsed_time(end) * 20


@torch.inference_mode()
def run(out, profile, impls):
    out.mkdir(parents=True, exist_ok=False)
    args, cases, _ = setup(out, impls)
    dim = args[0].base_model.get_output_embeddings().weight.size(1)
    matrix = []
    result = {}
    for dtype in (torch.float32, torch.bfloat16):
        check = Check(impls)
        for batch in (1, 2, 4, 8, 16, 32):
            table = torch.randn(batch, 4096, dim, device="cuda", dtype=dtype)
            h = torch.randn(batch, 1, dim, device="cuda", dtype=dtype) / dim**0.5
            for n in (0, 1, 64, 128, 256, 512, 1024, 2048, 4096):
                for mixed in (False, True):
                    ends = [
                        n * (batch - i) // batch if mixed else n for i in range(batch)
                    ]
                    spans = (
                        torch.arange(4096, device="cuda")
                        < torch.tensor(ends, device="cuda")[:, None]
                    ).long()

                    def head(impl, h=h, table=table, spans=spans, ends=ends):
                        return dynamic_head(h, table, spans, ends, impl)

                    check.compare(h, table, spans, ends, head("dense"))
                    times = {i: latency(lambda i=i: head(i)) for i in impls}
                    matrix.append(
                        {
                            "dtype": str(dtype),
                            "batch": batch,
                            "n": n,
                            "mixed": mixed,
                            "us": times,
                        }
                    )
        result[str(dtype)] = check.report()
    evaluation.atomic(out / "matrix.json", matrix)
    # Replay the actual sequence of per-row lengths, including incremental installs.
    trace = [
        item["ends"]
        for path in sorted(profile.glob("*-[0-9]*.json"))
        for step in json.loads(path.read_text())["steps"]
        for item in step["intervals"]
        if "ends" in item
    ]
    assert trace
    timings = {}
    for impl in impls:
        spans = torch.ones(32, 4096, dtype=torch.long, device="cuda")
        start, end = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        start.record()
        for ends in trace:
            b = len(ends)
            dynamic_head(h[:b], table[:b], spans[:b], ends, impl)
        end.record()
        end.synchronize()
        timings[impl] = start.elapsed_time(end) * 1000 / len(trace)
    result["trace_us"] = timings
    check = Check(impls)
    for group in cases.values():
        warm = [
            {"id": r["id"], "task": r["task"], "prompt": r["prompt"], "template": False}
            for r in group[:32]
        ]
        evaluation.generate(*args, warm, "R2", 8, trace=check)
    result["real"] = check.report()
    evaluation.atomic(out / "summary.json", result)
    print(result)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("profile", type=Path)
    a = p.parse_args()
    run(a.output, a.profile, IMPLEMENTATIONS)
