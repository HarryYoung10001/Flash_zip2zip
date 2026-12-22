"""Paired E3 generation tests. Launch via recovery.idle_gpu."""

import argparse
from itertools import batched, zip_longest
from pathlib import Path
from statistics import median

from quality import evaluation
from quality.packed import IMPLEMENTATIONS
from recovery import evaluate
from recovery.packed_profile import setup

# requests per task, group size
LOADS = {
    "quick": (32, 32),
    "compact": (64, 32),
    "static": (32, 32),
    "refill": (64, 64),
    "single": (4, 1),
}
FIELDS = (
    "id",
    "prompt_hash",
    "emitted_ids",
    "expanded_ids",
    "text",
    "batch_slots",
    "stop_char",
    "truncated",
    "overshoot",
)


class Mismatch(ValueError):
    pass


def difference(reference, rows):
    diffs = []
    for index, (a, b) in enumerate(zip(reference, rows, strict=True)):
        changed = [key for key in FIELDS if a.get(key) != b.get(key)]
        if changed:
            step = next(
                (
                    i
                    for i, (x, y) in enumerate(
                        zip_longest(a["emitted_ids"], b["emitted_ids"]), 1
                    )
                    if x != y
                ),
                max(1, len(a["emitted_ids"])),
            )
            diffs.append((step, index, changed))
    return min(diffs, default=None)


class Diagnostic:
    def __init__(self, step, index):
        self.step, self.index = step, index
        self.result = None

    def mark(self, *args, **kwargs):
        pass

    begin = check = mark

    def observe(self, logits, active, engine, slots):
        if self.index in active and slots[self.index] == self.step:
            j = active.index(self.index)
            values, ids = logits[j].topk(5)
            self.result = {
                "shape": list(logits.shape),
                "length": engine.ends[j],
                "ids": ids.tolist(),
                "values": values.tolist(),
            }


def summarize(pairs):
    savings = [1 - b["seconds"] / a["seconds"] for a, b in pairs]

    def metrics(rows):
        return {key: median(r[key] for r in rows) for key in rows[0]}

    a, b = map(metrics, zip(*pairs))
    return {
        "savings": savings,
        "median": median(savings),
        "minimum": min(savings),
        "maximum": max(savings),
        "wins": sum(s > 0 for s in savings),
        "dense": a,
        "candidate": b,
        "regression": any(
            b[k] > 1.05 * a[k] for k in a if k.endswith(("seconds", "peak"))
        ),
    }


def trial(args, cases, load, impl, folder, refs):
    limit, size = LOADS[load]
    options = {
        "compact": load != "static",
        "max_live": 32 if load == "refill" else None,
    }
    metrics = {}
    units = tokens = seconds = 0
    for task, group in cases.items():
        elapsed = peak = 0
        for i, batch in enumerate(batched(group[:limit], size)):
            rows = evaluate.timed_generate(
                *args, batch, "R2", packed_impl=impl, **options
            )
            evaluation.atomic(folder / f"{task}-{i}.json", rows)
            original, ref = refs.setdefault((task, i), (impl, rows))
            diff = difference(ref, rows)
            if diff:
                step, index, fields = diff
                failure = {"step": step, "id": batch[index]["id"], "fields": fields}
                for label, variant in (("reference", original), ("observed", impl)):
                    trace = Diagnostic(step, index)
                    evaluate.generate(
                        *args, batch, "R2", packed_impl=variant, trace=trace, **options
                    )
                    failure[label] = {"impl": variant, "detail": trace.result}
                evaluation.atomic(folder / "failure.json", failure)
                raise Mismatch(failure)
            elapsed += rows[0]["batch_seconds"]
            peak = max(peak, rows[0]["peak_allocated_bytes"])
            units += sum(r["output_units"] for r in rows)
            tokens += sum(r["output_base"] for r in rows)
        metrics[task + "_seconds"] = elapsed
        metrics[task + "_peak"] = peak
        seconds += elapsed
    metrics.update(
        seconds=seconds,
        requests_s=limit * len(cases) / seconds,
        units_s=units / seconds,
        tokens_s=tokens / seconds,
        match_rate=1.0,
    )
    evaluation.atomic(folder / "metrics.json", metrics)
    print(folder, seconds, flush=True)
    return metrics


def paired(args, cases, out, load, impl, rounds):
    pairs = []
    refs = {}
    for index in range(rounds):
        order = ["dense", impl]
        if index % 2:
            order.reverse()
        results = {
            v: trial(args, cases, load, v, out / str(index) / v, refs) for v in order
        }
        pairs.append((results["dense"], results[impl]))
    result = summarize(pairs)
    evaluation.atomic(out / "summary.json", result)
    return result


def run(out, candidates):
    out.mkdir(parents=True, exist_ok=False)
    args, cases, _ = setup(out, ["dense", *candidates])
    result = {}
    eligible = list(candidates)
    for load in ("compact", "static", "refill", "single"):
        refs = {}
        for impl in ["dense", *eligible.copy()]:
            try:
                trial(args, cases, load, impl, out / "verify" / load / impl, refs)
            except Mismatch as error:
                print("Rejected", impl, error, flush=True)
                eligible.remove(impl)
        if not eligible:
            break
    for impl in eligible:
        screen = paired(args, cases, out / impl / "quick", "quick", impl, 2)
        result[impl] = screen
        evaluation.atomic(out / "screen.json", result)
    if not result:
        evaluation.atomic(out / "decision.json", {"passed_timing": False})
        return
    best = max(eligible, key=lambda i: result[i]["median"])
    accepted = False
    if result[best]["median"] >= 0.02:
        formal = paired(args, cases, out / best / "compact", "compact", best, 6)
        aux = [
            paired(args, cases, out / best / load, load, best, 2)
            for load in ("static", "refill", "single")
        ]
        accepted = (
            formal["median"] >= 0.05
            and formal["wins"] >= 5
            and not any(r["regression"] for r in [formal, *aux])
        )
    evaluation.atomic(out / "decision.json", {"best": best, "passed_timing": accepted})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--packed-impl",
        choices=IMPLEMENTATIONS[1:],
        nargs="+",
        default=IMPLEMENTATIONS[1:],
    )
    a = p.parse_args()
    run(a.output, a.packed_impl)
