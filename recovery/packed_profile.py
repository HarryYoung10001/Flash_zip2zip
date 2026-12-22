"""Event intervals on the generation stream, separate from paired timing."""

import os
import subprocess
import time
from collections import Counter
from pathlib import Path

import torch

from quality import evaluation
from recovery import eval_data, evaluate
from recovery.longrope.jobs import OUT
from recovery.longrope.matrix import resolve
from recovery.validation import bench


def setup(out, impls):
    spec = resolve(OUT / "42/C", "E3")
    inputs = evaluate.cases()
    cases = {t: [r for r in inputs if r["task"] == t][:64] for t in eval_data.P0}
    assert all(len(group) == 64 for group in cases.values())
    evaluation.atomic(
        out / "settings.json",
        dict(
            **bench.settings(spec, "main", cases, explicit=True),
            packed_impl=impls,
            dtype="bfloat16",
            attention="sdpa",
            greedy=True,
            capacity=4096,
            bucket=128,
            device=torch.cuda.get_device_name(),
            uuid=os.environ["CUDA_VISIBLE_DEVICES"],
            revision=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], text=True
            ).strip(),
            source={
                p: bench.sha256(Path(p))
                for p in (
                    "quality/packed.py",
                    "quality/evaluation.py",
                    "recovery/packed_profile.py",
                    "recovery/packed_bench.py",
                    "recovery/packed_micro.py",
                )
                if Path(p).exists()
            },
        ),
    )
    torch.manual_seed(42)
    args = bench.load(spec, spec.rope)
    if args[2]["max_codebook_size"] != 4096:
        raise ValueError("Unexpected dictionary capacity")
    warm = [
        {"id": r["id"], "task": r["task"], "prompt": r["prompt"], "template": False}
        for r in next(iter(cases.values()))[:2]
    ]
    for impl in impls:
        evaluation.generate(*args, warm, "R2", 8, packed_impl=impl)
    return args, cases, warm


class Trace:
    def __init__(self):
        self.steps = []

    def begin(self, first, batch):
        self.steps.append({"first": first, "batch": batch, "events": []})
        self.mark("start")

    def mark(self, label, **data):
        event = torch.cuda.Event(enable_timing=True)
        event.record()
        self.steps[-1]["events"].append((label, time.perf_counter(), event, data))

    def check(self, *args):
        pass

    def observe(self, *args):
        pass

    def finish(self):
        for step in self.steps:
            events = step.pop("events")
            _, last, prev, _ = events[0]
            for label, t, e, data in events[1:]:
                if label != "start":
                    step.setdefault("intervals", []).append(
                        dict(
                            name=label,
                            cpu_ms=1000 * (t - last),
                            stream_ms=prev.elapsed_time(e),
                            **data,
                        )
                    )
                last, prev = t, e
        return self.steps


def profile(out, impl):
    out.mkdir(parents=True, exist_ok=False)
    args, cases, warm = setup(out, [impl])
    with torch.profiler.profile(record_shapes=True, profile_memory=True) as prof:
        evaluation.generate(*args, warm, "R2", 4, packed_impl=impl)
    (out / "operators.txt").write_text(
        prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=100)
    )
    measure(out, impl, args, cases, False)
    measure(out / "refill", impl, args, cases, True)


def measure(out, impl, args, cases, refill):
    totals = Counter()
    cpu = Counter()
    records = []
    for task, group in cases.items():
        for i in range(0, 64, 64 if refill else 32):
            trace = Trace()
            rows = evaluate.timed_generate(
                *args,
                group if refill else group[i : i + 32],
                "R2",
                trace=trace,
                packed_impl=impl,
                max_live=32 if refill else None,
            )
            steps = trace.finish()
            records.append(
                {
                    "task": task,
                    "start": i,
                    "seconds": rows[0]["batch_seconds"],
                    "peak": rows[0]["peak_allocated_bytes"],
                    "steps": steps,
                }
            )
            evaluation.atomic(out / f"{task}-{i}.json", records[-1])
            print(task, i, records[-1]["seconds"], flush=True)
    wall = sum(r["seconds"] for r in records)
    ends = []
    for record in records:
        for step in record["steps"]:
            for item in step["intervals"]:
                prefix = "prefill/" if step["first"] else "decode/"
                cpu[prefix + item["name"]] += item["cpu_ms"]
                totals[prefix + item["name"]] += item["stream_ms"]
                totals["bytes"] += item.get("bytes", 0)
                totals["copies"] += item.get("copies", 0)
                totals["entries"] += item.get("added", 0)
                if "ends" in item:
                    ends.append(item["ends"])
    shares = {k: v / (1000 * wall) for k, v in totals.items() if "/" in k}
    result = {
        "seconds": wall,
        "peak": max(r["peak"] for r in records),
        "totals": totals,
        "host_ms": cpu,
        "shares": shares,
        "ideal_speedup": {k: 1 / (1 - v) for k, v in shares.items()},
        "steps": len(ends),
        "utilization": sum(map(sum, ends)) / sum(map(len, ends)) / 4096,
        "active_fraction": sum(len(x) * max(x) for x in ends)
        / sum(map(len, ends))
        / 4096,
    }
    evaluation.atomic(out / "summary.json", result)
    print(shares)


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    p.add_argument("--packed-impl", default="dense")
    a = p.parse_args()
    profile(a.output, a.packed_impl)
