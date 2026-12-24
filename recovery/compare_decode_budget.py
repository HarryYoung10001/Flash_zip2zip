"""Compare validated static decode runs under the two MATH-500 budgets."""

import argparse
from pathlib import Path
from statistics import median

from quality import evaluation
from recovery.audit_batch import read
from recovery.bench_math_cap import CAP
from recovery.decode_options import MODES
from recovery.decode_report import load_round
from recovery.validation import bench


def compare_rows(previous, current):
    """A shortened answer must retain the original trajectory up to the cap."""
    changes = {
        "shortened": 0,
        "unexpected": [],
        "gains": 0,
        "losses": 0,
        "nonmath_text": 0,
    }
    for old, new in zip(previous, current, strict=True):
        if any(
            new[k] != old[k]
            for k in ("id", "prompt_hash", "input_units", "batch_id", "batch_size")
        ):
            raise ValueError("Requests or batch membership changed")
        if old["task"] != "math500":
            changes["nonmath_text"] += old["text"] != new["text"]
            continue
        n = new["output_base"]
        changes["shortened"] += n < old["output_base"]
        changes["gains"] += new["correct"] and not old["correct"]
        changes["losses"] += old["correct"] and not new["correct"]
        if (
            new["expanded_ids"] != old["expanded_ids"][:n]
            or new["emitted_ids"] != old["emitted_ids"][: new["output_units"]]
            or min(n, CAP) != min(old["output_base"], CAP)
            or (old["output_base"] <= CAP and new["text"] != old["text"])
        ):
            changes["unexpected"].append(new["id"])
    return changes


def collect(previous, current):
    before, after = [read(p / "main.json") for p in (previous, current)]
    if before.get("math_expanded_cap") or after.get("math_expanded_cap") != CAP:
        raise ValueError("Expected the original and expanded MATH budgets")
    workload = bench.cases("main")
    trials = []
    for number in (1, 2, 3):
        records = []
        for root, report, capped in ((previous, before, False), (current, after, True)):
            if (
                report["pilot"]
                or report["suite"] != "main"
                or len(report["rounds"]) != 3
            ):
                raise ValueError("Expected three validated static rounds")
            monitors, rows = load_round(
                root, number, len(report["devices"]), False, workload, capped
            )
            if monitors != report["rounds"][number - 1]["monitors"]:
                raise ValueError("Stale measurement report")
            records.append(rows)
        trials.append(
            {key: compare_rows(records[0][key], records[1][key]) for key in MODES}
        )
    return (
        {"original": str(previous), "expanded": str(current), "changes": trials},
        before,
        after,
    )


def metrics(report, key):
    tasks = [r[key]["tasks"]["math500"] for r in report["rounds"]]
    row = report["summary"][key]
    phi = "A" + key[1]
    return (
        row["seconds"]["median"],
        1.0 if key == phi else row["speedups"][phi]["median"],
        median(t["seconds"] for t in tasks),
        median(t["correct"] for t in tasks),
        row["score"]["median"],
    )


def markdown(diff, before, after):
    yield "# MATH-500 截断方式对照"
    yield ""
    yield "左侧为上限 1024 个模型单元，右侧为上限 1024 个展开 ID。静态批次、题集和评分相同。总秒数包含 HumanEval 和 MBPP。"
    yield "耗时和分数取三轮中位数。加速比各自在同轮、同图设置下对比 Phi。两次实验分别使用七卡和八卡，跨实验的秒数变化也受设备分配和运行波动影响。"
    yield ""
    yield "|配置|三任务总秒数|相对 Phi|数学秒数|数学答对|综合分|数学轨迹异常|其他任务文本变化|"
    yield "|---|---:|---:|---:|---:|---:|---:|---:|"
    for key in MODES:
        pairs = zip(
            metrics(before, key),
            metrics(after, key),
            (".2f", ".3f", ".2f", "g", ".3f"),
            strict=True,
        )
        cells = "|".join(f"{a:{fmt}} → {b:{fmt}}" for a, b, fmt in pairs)
        changes = [t[key] for t in diff["changes"]]
        yield f"|{key}|{cells}|{max(len(d['unexpected']) for d in changes)}|{max(d['nonmath_text'] for d in changes)}|"
    yield ""
    yield "末两列为相同配置跨预算的单轮最大题数。数学轨迹异常指新输出与旧轨迹在保留部分不一致，或未到上限的文本改变。各配置相对原生实现的变化见[本轮分项表](main.md)。"


def run(previous, current):
    diff, before, after = collect(previous, current)
    evaluation.atomic(current / "budget-comparison.json", diff)
    tmp = current / "budget-comparison.tmp"
    tmp.write_text("\n".join(markdown(diff, before, after)) + "\n")
    tmp.replace(current / "budget-comparison.md")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("previous", type=Path)
    p.add_argument("current", type=Path)
    args = p.parse_args()
    run(args.previous, args.current)
