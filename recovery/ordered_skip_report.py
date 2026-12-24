"""Paired full-rank fused32 vs ordered rank skipping, by graph setting."""

import argparse
from pathlib import Path

from prefix_cache import eval_gsm64_three_way as gsm
from quality import evaluation
from recovery import decode_report
from recovery import joint_report as joint
from recovery.validation import bench


def difference(candidate, reference, prefix):
    delta = decode_report.compare(candidate, reference, prefix)
    delta["score_only"] = [
        a["case_index" if prefix else "id"]
        for a, b in zip(candidate, reference, strict=True)
        if a["text"] == b["text"]
        and (
            a["correct"] != b["correct"]
            or a.get("math_checked") != b.get("math_checked")
        )
    ]
    if not prefix:
        delta["batch_steps"] = len(
            {
                a["batch_id"]
                for a, b in zip(candidate, reference, strict=True)
                if a["batch_slots"] != b["batch_slots"]
            }
        )
    return delta


def collect(root, count, rounds):
    prefix = count == 0
    workload = (
        gsm.load_workload(gsm.ModelDirs(evaluation.PHI, evaluation.DEFAULT_MODEL_DIR))
        if prefix
        else bench.cases("main")
    )
    trials, first = [], {}
    last = {}
    origin = devices = None
    for number in range(1, rounds + 1):
        monitors, rows = decode_report.load_round(
            root,
            number,
            count,
            False,
            workload,
            math_base_cap=not prefix,
            ordered_skip=True,
        )
        uuids = [m["uuid"] for m in monitors]
        if len(set(uuids)) != len(uuids) or (devices and uuids != devices):
            raise ValueError("GPU assignment changed")
        devices = uuids
        for m in monitors:
            signature = (m["torch"], m["driver"], m["code"])
            if origin is None:
                origin = signature
            if signature != origin or m["start"] <= last.get(m["uuid"], 0):
                raise ValueError("Changed implementation or overlapping runs")
            last[m["uuid"]] = m["end"]
        item = {"monitors": monitors}
        for key, data in rows.items():
            metrics = (
                joint.prefix_metrics(data, monitors[0]["runtime"][key]["build_s"])
                if prefix
                else joint.main_metrics(data)
            )
            item[key] = {
                **metrics,
                "vs_first": difference(data, first.setdefault(key, data), prefix),
                "vs_fused": difference(data, rows["E" + key[1]], prefix),
                "vs_eager": difference(data, rows[key[0] + "0"], prefix),
            }
        trials.append(item)
    return {
        "suite": "prefix" if prefix else "main",
        "rounds": trials,
        "summary": summarize(trials),
    }


def summarize(trials):
    result = {}
    for i in "01":
        full, skip = "E" + i, "G" + i
        diffs = [
            r[key][field]
            for r in trials
            for key in (full, skip)
            for field in ("vs_first", "vs_fused", "vs_eager")
        ]
        same = all(not d["output"] and not d.get("batch_steps", 0) for d in diffs)
        result[skip] = {
            "seconds": {
                key: joint.metrics_range([r[key]["seconds"] for r in trials])
                for key in (full, skip)
            },
            "speedup": joint.metrics_range(
                [r[full]["seconds"] / r[skip]["seconds"] for r in trials]
            ),
            "output_identical": same,
            "strict_match": same
            and all(not d["correct"] and not d["math_checked"] for d in diffs),
            "max_changes": {
                k: max(r[skip]["vs_fused"][k] for r in trials)
                for k in (
                    "unit_changes",
                    "expanded",
                    "text",
                    "stop",
                    "correct",
                    "math_checked",
                )
            },
        }
    return result


def markdown(report):
    suite = (
        "共享前缀 64 题"
        if report["suite"] == "prefix"
        else "静态批量 1,164 题，数学上限 1,024 个展开 ID"
    )
    yield f"# 保序跳算 · {suite} · {len(report['rounds'])}/3 轮"
    yield ""
    yield "对照为完整 32 维融合版 E，候选为保序跳算 G。加速比为同轮 E 总秒数除以 G 总秒数。批量计时为逐批同步时长之和。"
    yield "输出一致检查生成单元、展开 ID、文本、停止条件和批步数，也核对跨轮和开关图结果。严格一致还要求判分及数学复核一致。"
    yield ""
    yield "|图|E 秒|G 秒|中位加速比|范围|输出一致|严格一致|"
    yield "|---|---:|---:|---:|---:|---|---|"
    for code, v in report["summary"].items():
        a, b = (v["seconds"][k + code[1]]["median"] for k in "EG")
        s = v["speedup"]
        yield (
            f"|{'开' if code == 'G1' else '关'}|{a:.3f}|{b:.3f}|{s['median']:.4f}×|"
            f"{s['min']:.4f}–{s['max']:.4f}|{'是' if v['output_identical'] else '否'}|"
            f"{'是' if v['strict_match'] else '否'}|"
        )
    yield ""
    yield "|轮次|配置|生成单元变化|展开 ID 变化|文本变化|停止变化|判分翻转|数学复核翻转|E / G 答对|"
    yield "|---|---|---:|---:|---:|---:|---:|---:|---:|"
    for n, r in enumerate(report["rounds"], 1):
        for code in ("G0", "G1"):
            c = r[code]["vs_fused"]
            yield (
                f"|{n}|{code}|{c['unit_changes']}|{c['expanded']}|{c['text']}|{c['stop']}|"
                f"{c['correct']}|{c['math_checked']}|{r['E' + code[1]]['correct']} / {r[code]['correct']}|"
            )
    yield ""
    yield "以上结论仅覆盖所测硬件、软件版本和输入。原生 E3 与融合版之间的数值差异另计。"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--shards", type=int, default=7)
    parser.add_argument("--suite", choices=("prefix", "main"), required=True)
    parser.add_argument("--rounds", type=int, choices=(1, 2, 3), default=3)
    args = parser.parse_args()
    report = collect(
        args.root, 0 if args.suite == "prefix" else args.shards, args.rounds
    )
    dest = args.root / args.suite
    evaluation.atomic(dest.with_suffix(".json"), report)
    tmp = dest.with_suffix(".tmp")
    tmp.write_text("\n".join(markdown(report)) + "\n")
    tmp.replace(dest.with_suffix(".md"))
