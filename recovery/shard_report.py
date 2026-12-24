"""Validate and report sharded H100 measurements separately from the serial benchmark."""

import argparse
import json
import time
from pathlib import Path

from quality import evaluation
from recovery import joint_report as joint
from recovery import joint_tables as tables
from recovery.bench_gsm64 import ARMS
from recovery.bench_shards import partition
from recovery.validation import bench, stats
from recovery.validation.data import read


def ordered(parts, cases):
    by_id = {r["id"]: r for r in parts}
    if len(by_id) != len(parts) or set(by_id) != {case["id"] for case in cases}:
        raise ValueError("Missing, duplicate or unexpected prompts across devices")
    return [by_id[c["id"]] for c in cases]


def collect(root, count, rounds):
    cases = bench.cases("main")
    devices, previous, first = {}, {}, {}
    results = []
    for number in range(1, rounds + 1):
        records = {name: [] for name in ARMS}
        monitors = {}
        for index in range(count):
            path = root / f"shard-{index}" / f"round-{number}"
            group = [c for b in partition(cases, index, count) for c in b]
            order = ARMS[number - 1 :] + ARMS[: number - 1]
            for name in order:
                watch = joint.monitor(path / f"watch-{name}")
                uuid = devices.setdefault(index, watch["uuid"])
                if uuid != watch["uuid"] or watch["start"] <= previous.get(uuid, 0):
                    raise ValueError(f"GPU or execution order changed at {path}")
                previous[uuid] = watch["end"]
                done = read(path / name / "done.json")
                if (done["shard"], done["shards"]) != (index, count):
                    raise ValueError(f"Unexpected shard in {path}")
                rows = joint.main_rows(path / name, name, uuid, group)
                records[name].extend(rows)
                monitors.setdefault(uuid, {})[name] = {
                    **watch,
                    "n": len(rows),
                    "seconds": sum(joint.batch_times(rows)),
                }
        if len(monitors) != count:
            raise ValueError("Each shard requires a separate GPU")
        run = {"monitors": monitors}
        for name in ARMS:
            rows = records[name] = ordered(records[name], cases)
            run[name] = joint.main_metrics(rows)
            run[name]["changes"] = joint.changes(
                rows, first.setdefault(name, rows), joint.BATCH_OUTPUT
            )
        pairs = {base: stats.paired(records["E3"], records[base]) for base in ARMS[:2]}
        r0, r2, e3 = (run[n]["score"] for n in ARMS)
        pairs["gap_recovered"] = (e3 - r2) / (r0 - r2) if r0 > r2 else None
        run["pairs"] = pairs
        results.append(run)
    return {
        "devices": list(devices.values()),
        "rounds": results,
        "summary": joint.aggregate(results, False),
    }


def markdown(report):
    runs = report["rounds"]
    yield f"# H100 分批并行测量 · 已校验 {len(runs)}/3 轮"
    yield ""
    yield (
        "每轮 1,164 题，按原始 38 批分配到不同 H100。每批的模型顺序逐轮轮换，批次成员、顺序和设备保持固定。"
        "时间为各批同步生成秒数的总和。并行运行的实际等待时间和独立单卡实测时间另计。"
        "表中给出跨轮中位数和范围，同一题只计一次。"
    )
    yield ""
    yield from tables.table(
        "模型|累计生成秒数|相对 R0 耗时比（R0 / 候选）|数学 / HumanEval / MBPP|合计答对|综合分|数学复核|正常答对|累计秒/正常答对",
        tables.main_table(report["summary"]),
    )
    yield from tables.table(
        "轮次|模型|累计生成秒数|答对|综合分|相对首轮输出变化|判分变化",
        (
            (
                i,
                n,
                tables.fmt(t["seconds"]),
                t["correct"],
                tables.fmt(t["score"]),
                t["changes"]["output"],
                t["changes"]["correct"],
            )
            for i, run in enumerate(runs, 1)
            for n in ARMS
            for t in [run[n]]
        ),
    )
    yield from tables.table(
        "轮次|GPU UUID|题数|R0 秒|R2 秒|E3 秒|最大采样间隔 s",
        (
            (
                i,
                uuid,
                info["R0"]["n"],
                *(tables.fmt(info[n]["seconds"]) for n in ARMS),
                tables.fmt(max(m["max_gap_s"] for m in info.values())),
            )
            for i, run in enumerate(runs, 1)
            for uuid, info in run["monitors"].items()
        ),
    )
    changed = any(any(r[n]["changes"].values()) for r in runs for n in ARMS)
    for i, run in enumerate(runs if changed else runs[:1], 1):
        yield f"## 配对质量与压缩 · 第 {i} 轮" if changed else "## 配对质量与压缩"
        yield ""
        yield from tables.quality(run)


def ready(root, count, number):
    for index in range(count):
        shard = root / f"shard-{index}"
        if (shard / "status").exists() and (
            shard / "status"
        ).read_text().strip() not in ("", "0"):
            raise RuntimeError(f"Worker failed in {shard}")
        for name in ARMS:
            path = shard / f"round-{number}" / f"watch-{name}" / "monitor.json"
            try:
                m = read(path)
            except (FileNotFoundError, json.JSONDecodeError):
                return False
            if m["returncode"] != 0 or not m["single_process_observed"]:
                return False
    return True


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--count", type=int, default=6)
    p.add_argument(
        "--watch",
        action="store_true",
        help="Publish validated intermediate rounds as they finish",
    )
    args = p.parse_args()
    for number in range(1, 4) if args.watch else [3]:
        while args.watch and not ready(args.root, args.count, number):
            time.sleep(15)
        report = collect(args.root, args.count, number)
        evaluation.atomic(args.root / "summary.json", report)
        tmp = args.root / "summary.md.tmp"
        tmp.write_text("\n".join(markdown(report)) + "\n")
        tmp.replace(args.root / "summary.md")
        print("Verified", number, "rounds", flush=True)
