"""Audit counterbalanced H100 runs and summarize each round without pooling questions."""

import argparse
import json
import math
from pathlib import Path
from statistics import median

import numpy as np

from prefix_cache import eval_gsm64_three_way as gsm
from quality import evaluation, storage
from recovery import eval_report, idle_gpu
from recovery.bench_gsm64 import ARMS, ROOT
from recovery.eval_data import P0
from recovery.joint_tables import markdown
from recovery.longrope.matrix import resolve
from recovery.setup import sha256
from recovery.validation import bench, efficiency, stats
from recovery.validation.data import read

BATCH_OUTPUT = (
    "emitted_ids",
    "expanded_ids",
    "text",
    "truncated",
    "stop_char",
    "first_eos",
    "overshoot",
    "high_repeat",
    "batch_slots",
)
PREFIX_OUTPUT = ("generated_unit_ids", "generated_base_ids", "text", "stop")


def read_lines(path):
    with path.open() as stream:
        return [json.loads(line) for line in stream]


def monitor(path):
    saved = read(path / "monitor.json")
    samples = read_lines(path / "samples.jsonl")
    observed = idle_gpu.summarize(saved["before"], samples)
    if (
        saved["returncode"] != 0
        or not observed["single_process_observed"]
        or not observed.items() <= saved.items()
    ):
        raise ValueError(f"Invalid or contended timing in {path}")
    return {
        "uuid": samples[0]["uuid"],
        "driver": samples[0]["driver_version"],
        "samples": len(samples),
        "max_gap_s": observed["max_gap_seconds"],
        "start": saved["before"][0]["time"],
        "end": samples[-1]["time"],
    }


def changes(rows, first, fields):
    pairs = list(zip(rows, first, strict=True))
    return {
        "output": sum(any(a.get(k) != b.get(k) for k in fields) for a, b in pairs),
        "text": sum(a["text"] != b["text"] for a, b in pairs),
        "correct": sum(a["correct"] != b["correct"] for a, b in pairs),
        "math_checked": sum(
            a.get("math_checked") != b.get("math_checked") for a, b in pairs
        ),
    }


def batch_times(rows):
    # Journal order is the frozen execution order, including each task's first batch.
    times = {}
    for row in rows:
        key, duration = row["batch_id"], row["batch_seconds"]
        if not (
            duration > 0
            and math.isfinite(duration)
            and times.setdefault(key, duration) == duration
        ):
            raise ValueError(f"Conflicting batch time for {key}")
    return list(times.values())


def task_metrics(rows):
    times = batch_times(rows)
    seconds = math.fsum(times)
    complete = [r for r in rows if stats.completed(r)]
    correct = [r for r in complete if r["correct"]]
    total = stats.compression(rows)
    return {
        "n": len(rows),
        "batches": len(times),
        "seconds": seconds,
        "first_s": times[0],
        "excluding_first_s": math.fsum(times[1:]),
        "correct": sum(r["correct"] for r in rows),
        "truncated": sum(r["truncated"] for r in rows),
        "high_repeat": sum(r["high_repeat"] for r in rows),
        "overlap": sum(r["truncated"] and r["high_repeat"] for r in rows),
        "empty": sum(not r["text"].strip() for r in rows),
        "first_eos": sum(r["first_eos"] for r in rows),
        "output": total,
        "completed": stats.compression(complete),
        "completed_correct": stats.compression(correct),
        "cost_s": stats.ratio(seconds, len(correct)),
        "requests_s": len(rows) / seconds,
        "base_ids_s": total["base"] / seconds,
        "peak_mib": max(r["peak_allocated_bytes"] for r in rows) / 2**20,
    }


def main_metrics(rows):
    tasks = {task: task_metrics(group) for task, group in stats.grouped(rows).items()}
    seconds = math.fsum(t["seconds"] for t in tasks.values())
    good = sum(t["completed_correct"]["n"] for t in tasks.values())
    return {
        "tasks": tasks,
        "seconds": seconds,
        "excluding_first_s": math.fsum(t["excluding_first_s"] for t in tasks.values()),
        "correct": sum(t["correct"] for t in tasks.values()),
        "completed_correct": good,
        "math_checked": sum(r["math_checked"] for r in rows if r["task"] == "math500"),
        "score": eval_report.summary(rows)["score_pct"],
        "cost_s": stats.ratio(seconds, good),
        "requests_s": len(rows) / seconds,
        "base_ids_s": sum(r["output_base"] for r in rows) / seconds,
        "peak_mib": max(t["peak_mib"] for t in tasks.values()),
    }


def main_rows(path, name, uuid, cases):
    expected = bench.settings(
        resolve(ROOT, name), "main", cases, explicit=True, compact=False
    )
    settings = read(path / "settings.json")
    if settings != {**expected, "packed_impl": "dense"} or read(path / "done.json")[
        "n"
    ] != len(cases):
        raise ValueError(f"Wrong settings or incomplete run in {path}")
    rows = list(storage.entries(path / "rows"))
    batches = (
        (group[0]["id"], len(group), r)
        for group in bench.batches(cases, name)
        for r in group
    )
    for (key, size, case), r in zip(batches, rows, strict=True):
        if (
            any(case[k] != r[k] for k in ("id", "task", "prompt_hash", "input_base"))
            or r["gpu"] != uuid
            or r["batch_id"] != key
            or r["batch_size"] != size
            or r["max_live"] != size
            or r["seconds"] != r["batch_seconds"] / size
            or r["output_units"] != len(r["emitted_ids"])
            or r["output_base"] != len(r["expanded_ids"])
        ):
            raise ValueError(f"Prompt, token, device or batch mismatch at {case['id']}")
    return rows


def paired_report(run, results):
    pairs = {}
    for base in ARMS[:2]:
        root = run / "results/eval"
        saved = read(run / f"E3-vs-{base}.json")
        if saved != efficiency.collect(root / "E3/main", root / base / "main"):
            raise ValueError(f"Stale efficiency report for {base} in {run}")
        p = saved["paired"]
        pairs[base] = {k: p[k] for k in (*P0, "score", "math500/math_checked")}
        for label, name in (("候选", "E3"), ("对照", base)):
            for task, detail in results[name]["tasks"].items():
                other = saved["summary"][f"{label} {name}/main"]["tasks"][task]
                if (
                    not math.isclose(detail["seconds"], other["seconds"])
                    or detail["output"] != other["efficiency"]["output"]
                    or detail["completed"] != other["efficiency"]["completed"]
                    or detail["completed_correct"]["n"]
                    != other["efficiency"]["completed_correct"]
                ):
                    raise ValueError(f"Efficiency mismatch in {run} {name} {task}")
    r0, r2, e3 = (results[name]["score"] for name in ARMS)
    pairs["gap_recovered"] = (e3 - r2) / (r0 - r2) if r0 > r2 else None
    return pairs


def prefix_rows(path, name, uuid, workload, pilot=False):
    prefix, cases, tokenizers = workload
    settings = read(path / "settings.json")
    done = read(path / "done.json")
    spec = resolve(ROOT, name)
    expected = {
        "experiment": spec.config(),
        "checkpoint": sha256(spec.path / "verified.json") if spec.path else None,
        "device": uuid,
        "backend": "sdpa",
        "precision": "bf16",
        "rope": "C",
        "pilot": pilot,
        "shots": list(gsm.SHOTS),
        "dataset": gsm.GSM_SHA256,
        "prefix": gsm.json_digest(prefix),
        "prefix_length": len(prefix),
        "prompts": gsm.json_digest([c.prompt_sha256 for c in cases]),
        "stop_ids": sorted(evaluation.EOS),
        "budget": gsm.BUDGET,
    }
    count = 2 if pilot else gsm.CASE_COUNT
    if not expected.items() <= settings.items() or done["n"] != count:
        raise ValueError(f"Wrong GSM8K protocol in {path}")
    arm = gsm.BASE if name == "R0" else gsm.OPT
    rows = read_lines(path / "rows.jsonl")
    for index, row in zip(range(count), rows, strict=True):
        actual = gsm.validate_record(
            row, arm, cases, gsm.json_digest(settings), tokenizers[arm], evaluation.EOS
        )
        if actual != index:
            raise ValueError(f"GSM8K order mismatch in {path}")
    return rows


def prefix_metrics(rows, build):
    times = [row["e2e_s"] for row in rows]
    first = [row["ttft_ms"] for row in rows]
    total = math.fsum(times)
    correct = sum(r["correct"] for r in rows)
    return {
        "n": len(rows),
        "correct": correct,
        "seconds": total,
        "build_s": build,
        "with_build_s": total + build,
        "cost_s": stats.ratio(total, correct),
        "with_build_cost_s": stats.ratio(total + build, correct),
        "ttft_ms": median(first),
        "ttft_p95_ms": float(np.quantile(first, 0.95)),
        "e2e_s": median(times),
        "e2e_p95_s": float(np.quantile(times, 0.95)),
        "truncated": sum(r["stop"] == "base_token_budget" for r in rows),
        "base": sum(r["expanded_base_tokens"] for r in rows),
        "units": sum(r["decode_steps"] for r in rows),
    }


def metrics_range(values):
    if any(v is None for v in values):
        return None
    return {"median": median(values), "min": min(values), "max": max(values)}


def aggregate(rounds, prefix):
    """Take ratios within rounds. Do not treat timed repeats as new cases."""
    results = {}
    for name in ARMS:
        trials = [r[name] for r in rounds]
        metrics = {
            k: metrics_range([trial[k] for trial in trials])
            for k in trials[0]
            if k not in ("monitor", "changes", "tasks")
        }
        for base in ARMS[:2]:
            if name == base:
                continue
            for key in ("seconds", "with_build_s" if prefix else "excluding_first_s"):
                metrics[f"{base}_over_{key}"] = metrics_range(
                    [r[base][key] / r[name][key] for r in rounds]
                )
        if not prefix:
            metrics["tasks"] = {}
            for task in P0:
                parts = [t["tasks"][task] for t in trials]
                metrics["tasks"][task] = {
                    k: metrics_range([t[k] for t in parts])
                    for k in parts[0]
                    if not isinstance(parts[0][k], dict)
                }
        results[name] = metrics
    return results


def collect(root, prefix=False):
    first, rounds = {}, []
    device, end, version = None, 0, None
    if prefix:
        workload = gsm.load_workload(
            gsm.ModelDirs(evaluation.PHI, evaluation.DEFAULT_MODEL_DIR)
        )
        fields = PREFIX_OUTPUT
    else:
        workload = bench.cases("main")
        fields = BATCH_OUTPUT
    for i in range(0 if prefix else 1, 4):
        run = root / f"round-{i}"
        results = {}
        offset = max(0, i - 1)
        for name in ARMS[offset:] + ARMS[:offset]:
            watch = monitor(run / f"watch-{name}")
            current = watch["uuid"]
            if (device is not None and current != device) or watch["start"] <= end:
                raise ValueError(f"Unexpected GPU or order at {run} {name}")
            device, end = current, watch["end"]
            path = run / name if prefix else run / "results/eval" / name / "main"
            settings = read(path / "settings.json")
            observed = (settings["torch"], settings.get("code"), watch["driver"])
            if version is not None and version != observed:
                raise ValueError(f"Implementation drift in {path}")
            version = observed
            if prefix:
                rows = prefix_rows(path, name, device, workload, pilot=i == 0)
                if i == 0:
                    continue
                result = prefix_metrics(rows, read(path / "done.json")["build_s"])
            else:
                rows = main_rows(path, name, device, workload)
                result = main_metrics(rows)
            result["changes"] = changes(rows, first.setdefault(name, rows), fields)
            result["monitor"] = watch
            results[name] = result
        if i:
            if not prefix:
                results["pairs"] = paired_report(run, results)
            rounds.append(results)
    return {"device": device, "rounds": rounds, "summary": aggregate(rounds, prefix)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument(
        "--prefix",
        action="store_true",
        help="Audit a GSM8K directory including pilot round 0",
    )
    args = parser.parse_args()
    report = collect(args.root, args.prefix)
    evaluation.atomic(args.root / "summary.json", report)
    (args.root / "summary.md").write_text(
        "\n".join(markdown(report, args.prefix)) + "\n"
    )
