"""Validate the latency probes against the original pinned static journals."""

import argparse
from pathlib import Path
from statistics import mean

from quality import evaluation, storage
from recovery import joint_report as joint
from recovery.audit_batch import check_block, read
from recovery.audit_budget import load_static, original_metrics
from recovery.bench_gsm64 import ARMS, ROOT
from recovery.bench_math_cap import CAP, math_cases
from recovery.bench_shards import partition
from recovery.longrope.matrix import resolve
from recovery.shard_report import ordered
from recovery.validation import bench, stats


def compare(rows, reference):
    pairs = list(zip(rows, reference, strict=True))
    for a, b in pairs:
        if any(a[k] != b[k] for k in ("id", "prompt_hash", "input_units")):
            raise ValueError("Unmatched requests or input compression")
    return {
        **joint.changes(
            rows,
            reference,
            ("emitted_ids", "expanded_ids", "text", "truncated", "stop_char"),
        ),
        "unit_ids": sum(a["emitted_ids"] != b["emitted_ids"] for a, b in pairs),
        "expanded_ids": sum(a["expanded_ids"] != b["expanded_ids"] for a, b in pairs),
        "gains": sum(a["correct"] and not b["correct"] for a, b in pairs),
        "losses": sum(b["correct"] and not a["correct"] for a, b in pairs),
    }


def check_cap(rows, reference):
    for row, old in zip(rows, reference, strict=True):
        end = row["output_base"]
        emitted = row["emitted_ids"]
        if (
            row["id"] != old["id"]
            or row["expanded_ids"] != old["expanded_ids"][:end]
            or emitted != old["emitted_ids"][: len(emitted)]
            or min(end, CAP) != min(old["output_base"], CAP)
            or row["overshoot"] != max(0, end - CAP)
            or end > CAP + 3
            or (old["output_base"] <= CAP and row["text"] != old["text"])
        ):
            raise ValueError(f"Mismatch in capped trajectory at {row['id']}")


def check_group(block, group, uuid, refill):
    check_block(block, group)
    longest = max(row["output_units"] for row in block)
    for row in block:
        expected = row["output_units"] if refill else longest
        # A dynamic unit rejected by the 4,096-ID context limit consumed a
        # final forward without being committed. It cannot be wider than 4.
        remaining = 4096 - row["input_base"] - row["output_base"]
        rejected = (
            refill
            and row["task"] in ("math500", "humaneval")
            and row["truncated"]
            and 0 < remaining < 4
            and row["batch_slots"] == expected + 1
        )
        if (
            row["gpu"] != uuid
            or row["max_live"] != min(len(group), 32)
            or (row["batch_slots"] != expected and not rejected)
            or expected < 1
        ):
            raise ValueError(f"Wrong device, capacity or slots at {row['id']}")


def load_shards(path, cases, count, refill):
    windows = 2 if refill else 1
    records = {name: [] for name in ARMS}
    watches = []
    for i in range(count):
        shard = path / f"shard-{i}"
        groups = partition(cases, i, count, windows)
        chunk = [r for group in groups for r in group]
        monitors = (
            {name: joint.monitor(shard / f"watch-{name}") for name in ARMS}
            if refill
            else {"all": joint.monitor(path / f"watch-{i}")}
        )
        if len({m["uuid"] for m in monitors.values()}) != 1:
            raise ValueError("Models were not paired on the same device")
        watches.append(monitors)
        uuid = next(iter(monitors.values()))["uuid"]
        for name in ARMS:
            folder = shard / name
            settings = bench.settings(
                resolve(ROOT, name),
                "main",
                chunk,
                explicit=True,
                compact=refill,
                refill_batches=windows,
            )
            settings["packed_impl"] = "dense"
            if not refill:
                settings["expanded_cap"] = CAP
            if read(folder / "settings.json") != settings or read(
                folder / "done.json"
            ) != {"shard": i, "shards": count, "n": len(chunk)}:
                raise ValueError(f"Wrong settings or incomplete job at {folder}")
            rows = list(storage.entries(folder / "rows"))
            offset = 0
            for group in groups:
                check_group(rows[offset : offset + len(group)], group, uuid, refill)
                offset += len(group)
            if len(rows) != offset:
                raise ValueError("Excess records")
            records[name].extend(rows)
    if len({watch["uuid"] for group in watches for watch in group.values()}) != count:
        raise ValueError("Expected a separate GPU per shard")
    return {name: ordered(records[name], cases) for name in ARMS}, watches


def static_summary(rows, name, runs):
    result = {}
    for task, group in stats.grouped(rows).items():
        metrics = original_metrics(group)
        seconds = mean(r[name]["tasks"][task]["seconds"] for r in runs)
        caps = [r for r in group if r["output_units"] == 1024]
        result[task] = {
            **metrics,
            "seconds": seconds,
            "ms_per_step": 1000 * seconds / metrics["steps"],
            "slot_usage": metrics["output_units"] / metrics["slots"],
            "completed": stats.compression([r for r in group if stats.completed(r)]),
            "cap_batches": len({r["batch_id"] for r in caps}),
            "repeat_cap_batches": len(
                {r["batch_id"] for r in caps if r["high_repeat"]}
            ),
            "truncated_savings": sum(
                r["output_base"] - r["output_units"] for r in group if r["truncated"]
            ),
        }
    return result


def decompose(base, candidate):
    """Exact time accounting at each task's average reference cost per step."""
    result = {}
    for task, b in base.items():
        c = candidate[task]
        delta = c["seconds"] - b["seconds"]
        steps_effect = (c["steps"] - b["steps"]) * b["seconds"] / b["steps"]
        result[task] = {
            "delta_s": delta,
            "step_count_s": steps_effect,
            "remaining_s": delta - steps_effect,
        }
    return result


def compare_timing(rows, base):
    """Count paired windows once. Each row has the time of its whole batch."""

    def by_window(records):
        return {(r["gpu"], r["batch_id"]): r["batch_seconds"] for r in records}

    ref, test = by_window(base), by_window(rows)
    if ref.keys() != test.keys():
        raise ValueError("Expected the same timed batches on the same GPUs")
    per_gpu = {}
    for gpu in sorted({key[0] for key in ref}):
        keys = [k for k in ref if k[0] == gpu]
        per_gpu[gpu] = sum(ref[k] for k in keys) / sum(test[k] for k in keys)
    return {
        "batches": len(ref),
        "faster": sum(test[k] < ref[k] for k in ref),
        "r0_over_seconds": sum(ref.values()) / sum(test.values()),
        "r0_over_seconds_by_gpu": per_gpu,
    }


def audit(root, directory, mode):
    cases = bench.cases("main")
    groups = list(bench.batches(cases, "R0"))
    ref = {
        name: load_static(
            root / "round-1/results/eval" / name / "main", name, cases, groups
        )
        for name in ARMS
    }
    runs = read(root / "parallel/summary.json")["rounds"]
    for run in runs:
        for name in ARMS:
            if any(run[name]["changes"].values()):
                raise ValueError("Static trajectories changed across rounds")
    if len(runs) != 3:
        raise ValueError("Expected three static rounds")
    for name in ARMS:
        parts = [
            row
            for i in range(6)
            for row in storage.entries(
                root / f"parallel/shard-{i}/round-1" / name / "rows"
            )
        ]
        if any(
            joint.changes(ordered(parts, cases), ref[name], joint.BATCH_OUTPUT).values()
        ):
            raise ValueError("Static single-card and sharded traces differ")
    static = {name: static_summary(ref[name], name, runs) for name in ARMS}
    result = {
        "static": static,
        "decomposition": {
            name: decompose(static[name], static["E3"]) for name in ARMS[:2]
        },
    }
    if mode == "static":
        return result
    refill = mode == "refill"
    if not refill:
        cases = math_cases()
    records, watches = load_shards(directory / mode, cases, 4 if refill else 7, refill)
    result["monitors"] = watches
    for name, rows in records.items():
        old = ref[name] if refill else [r for r in ref[name] if r["task"] == "math500"]
        if not refill:
            check_cap(rows, old)
        metrics = joint.main_metrics(rows) if refill else joint.task_metrics(rows)
        if not refill:
            metrics.update(
                steps=original_metrics(rows)["steps"],
                math_checked=sum(r["math_checked"] for r in rows),
                visible_base=sum(min(r["output_base"], CAP) for r in rows),
                overshoot=sum(r["overshoot"] for r in rows),
            )
        changes = compare(rows, old)
        by_task = stats.grouped(old)
        detail = {
            t: compare(group, by_task[t]) for t, group in stats.grouped(rows).items()
        }
        result[name] = {
            "metrics": metrics,
            "timing_vs_r0": compare_timing(rows, records["R0"]),
            "changes": changes,
            "changes_by_task": detail,
        }
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("directory", type=Path)
    p.add_argument("mode", choices=["static", "refill", "cap"])
    args = p.parse_args()
    evaluation.atomic(
        args.directory / f"{args.mode}.json",
        audit(args.root, args.directory, args.mode),
    )
