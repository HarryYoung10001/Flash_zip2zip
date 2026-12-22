"""Single-GPU E3 benchmark with counterbalanced static, compact and refill timing."""

import argparse
import json
import os
from pathlib import Path
from statistics import median

import torch

from quality import evaluation
from recovery import eval_data, evaluate
from recovery.longrope.jobs import OUT
from recovery.longrope.matrix import resolve
from recovery.validation import bench

HISTORY = Path("outputs/recovery/bench-v3-e3")
MODES = ("static", "compact", "refill")
BATCH = 32


def orders(rounds):
    if rounds <= 0 or rounds % len(MODES):
        raise ValueError("Use a positive multiple of three rounds")
    return [MODES[i:] + MODES[:i] for i in range(3)] * (rounds // 3)


def identity(row):
    return row["task"], row["id"], row["prompt_hash"]


def reference(task, cases, spec):
    directory = HISTORY / task
    settings = bench.settings(spec, "main", cases, explicit=True)
    settings.pop("compact")
    settings.update(batch=BATCH, batches=2, task=task, modes=list(MODES))
    old = json.loads((directory / "settings.json").read_bytes())
    if not settings.items() <= old.items():
        raise ValueError(f"Reference protocol or checkpoint differs for {task}")
    pairs = [
        json.loads((directory / f"batch-{i:03d}.json").read_bytes()) for i in range(2)
    ]
    rows = {mode: [r for pair in pairs for r in pair[mode]] for mode in MODES[:2]}
    rows["refill"] = json.loads((directory / "refill.json").read_bytes())
    for group in rows.values():
        if [identity(r) for r in group] != [identity(r) for r in cases]:
            raise ValueError(f"Reference prompts differ for {task}")
    return settings, rows


def generate(model, tok, cfg, cases, mode):
    groups = [cases] if mode == "refill" else [cases[:BATCH], cases[BATCH:]]
    return [
        row
        for group in groups
        for row in evaluate.timed_generate(
            model,
            tok,
            cfg,
            group,
            "R2",
            compact=mode != "static",
            max_live=BATCH if mode == "refill" else None,
        )
    ]


def measure(rows, history, first):
    for row, old, original in zip(rows, history, first, strict=True):
        if not identity(row) == identity(old) == identity(original):
            raise ValueError("Different prompt or task")
        for label, other in (("historical", old), ("repeat", original)):
            row[label + "_expanded"] = row["expanded_ids"] == other["expanded_ids"]
            row[label + "_emitted"] = row["emitted_ids"] == other["emitted_ids"]
            row[label + "_match"] = row[label + "_expanded"] and row[label + "_emitted"]
            row[label + "_exact"] = row[label + "_match"] and all(
                row.get(key) == other.get(key)
                for key in (
                    "text",
                    "stop_char",
                    "truncated",
                    "batch_slots",
                    "overshoot",
                )
            )
        matched = row["historical_exact"]
        for key in ("correct", "math_checked", "delimited", "program_status"):
            if key in old:
                row[key] = old[key] if matched else None
    seconds = sum({r["batch_id"]: r["batch_seconds"] for r in rows}.values())
    units = sum(r["output_units"] for r in rows)
    base_tokens = sum(r["output_base"] for r in rows)
    slots = sum(r["batch_slots"] for r in rows)
    missing = sum(r["correct"] is None for r in rows)
    correct = None if missing else sum(r["correct"] for r in rows)
    result = {
        "n": len(rows),
        "seconds": seconds,
        "peak_mib": max(r["peak_allocated_bytes"] for r in rows) / 2**20,
        "requests_per_second": len(rows) / seconds,
        "base_tokens": base_tokens,
        "base_tokens_per_second": base_tokens / seconds,
        "units": units,
        "slots": slots,
        "utilization": units / slots,
        "missing_scores": missing,
        "correct": correct,
        "seconds_per_correct": seconds / correct if correct else None,
    }
    if "math_checked" in rows[0]:
        result["math_checked"] = (
            None if missing else sum(r["math_checked"] for r in rows)
        )
    for label in ("historical", "repeat"):
        result[label + "_exact"] = sum(r[label + "_exact"] for r in rows)
        for field in ("expanded", "emitted", "match"):
            key = label + "_" + field
            result[key + ("es" if field == "match" else "")] = sum(r[key] for r in rows)
    return result


def summary(records):
    result = {}
    for task in eval_data.P0:
        group = [r for r in records if r["task"] == task]
        if not group:
            continue
        result[task] = {}
        for mode in MODES:
            trials = [r for r in group if r["mode"] == mode]
            metrics = {}
            for key in trials[0]:
                if key in ("round", "mode", "position", "task"):
                    continue
                values = [r[key] for r in trials]
                metrics[key] = (
                    None
                    if None in values
                    else {
                        "median": median(values),
                        "min": min(values),
                        "max": max(values),
                    }
                )
            result[task][mode] = metrics
    return result


def overall(records, rounds):
    """Aggregate all three tasks within a round before computing medians."""
    result = {}
    for mode in MODES:
        totals = []
        for index in range(1, rounds + 1):
            group = [r for r in records if r["mode"] == mode and r["round"] == index]
            if sorted(r["task"] for r in group) != sorted(eval_data.P0):
                raise ValueError(f"Incomplete round {index} for {mode}")
            seconds = sum(r["seconds"] for r in group)
            totals.append(
                {
                    "seconds": seconds,
                    "requests_per_second": sum(r["n"] for r in group) / seconds,
                    "base_tokens_per_second": sum(r["base_tokens"] for r in group)
                    / seconds,
                    "units_per_second": sum(r["units"] for r in group) / seconds,
                    "peak_mib": max(r["peak_mib"] for r in group),
                    "repeat_exact": sum(r["repeat_exact"] for r in group),
                }
            )
        result[mode] = {
            "rounds": totals,
            "median": {k: median(r[k] for r in totals) for k in totals[0]},
        }
    return result


def run(output, rounds):
    order = orders(rounds)
    spec = resolve(OUT / "42/C", "E3")
    inputs = evaluate.cases()
    tasks = {
        task: [r for r in inputs if r["task"] == task][: 2 * BATCH]
        for task in eval_data.P0
    }
    settings, history = {}, {}
    for task, cases in tasks.items():
        if len(cases) != BATCH * 2:
            raise ValueError(f"Incomplete {task}")
        settings[task], history[task] = reference(task, cases, spec)
    output.mkdir(parents=True, exist_ok=False)
    evaluation.atomic(
        output / "settings.json",
        {
            "tasks": settings,
            "rounds": rounds,
            "order": order,
            "history": str(HISTORY),
            "packed_impl": "dense",
            "visible": os.getenv("CUDA_VISIBLE_DEVICES"),
            "device": torch.cuda.get_device_name(),
        },
    )
    torch.manual_seed(42)
    model, tok, cfg = bench.load(spec, spec.rope)
    records = []
    for task, cases in tasks.items():
        warm = [
            {"id": r["id"], "task": task, "prompt": r["prompt"], "template": False}
            for r in cases[:2]
        ]
        for compact in (False, True):
            evaluation.generate(model, tok, cfg, warm, "R2", 8, compact=compact)
        first = {}
        folder = output / task
        folder.mkdir()
        for index, modes in enumerate(order, 1):
            trial = {}
            for position, mode in enumerate(modes, 1):
                rows = generate(model, tok, cfg, cases, mode)
                metrics = measure(
                    rows, history[task][mode], first.setdefault(mode, rows)
                )
                metrics.update(task=task, round=index, position=position, mode=mode)
                trial[mode] = metrics
                evaluation.atomic(folder / f"round-{index:02d}-{mode}.json", rows)
                print(json.dumps(metrics), flush=True)
            for metrics in trial.values():
                metrics["speedup"] = trial["static"]["seconds"] / metrics["seconds"]
                records.append(metrics)
            evaluation.atomic(output / "records.json", records)
            evaluation.atomic(output / "summary.json", summary(records))
    evaluation.atomic(output / "overall.json", overall(records, rounds))
    return summary(records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    run(args.output, args.rounds)


if __name__ == "__main__":
    main()
