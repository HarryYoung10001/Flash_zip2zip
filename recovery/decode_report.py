"""Validate and report independent, rotating, same-GPU decode comparisons."""

import argparse
from collections import Counter
from pathlib import Path
from statistics import median

from prefix_cache import eval_gsm64_three_way as gsm
from quality import evaluation, storage
from recovery import decode_options as opts
from recovery import joint_report as joint
from recovery.audit_batch import check_block, first_diff, read
from recovery.bench_gsm64 import ROOT
from recovery.bench_math_cap import CAP
from recovery.bench_shards import partition
from recovery.decode_matrix import skip_order
from recovery.longrope.matrix import resolve
from recovery.shard_report import ordered
from recovery.validation import bench

REFERENCE = {"R0": "A0", "R2": "B0", "E3": "C0"}
# Padding work depends on the longest neighbor, not on this sample's output.
STATIC_FIELDS = tuple(k for k in joint.BATCH_OUTPUT if k != "batch_slots")


def coverage(runtime, code, rows, prefix):
    """Cross-check every expected single-step forward against replay counters."""
    _, graph, impl = (opts.MODES | opts.ORDERED_MODES)[code]
    expected = Counter()
    if prefix:
        expected[1] = sum(r["decode_steps"] - 1 for r in rows)
    else:
        seen = {}
        for r in rows:
            key, n, width = r["batch_id"], r["batch_slots"], r["batch_size"]
            if key not in seen:
                expected[width] += n - 1
                seen[key] = n
            if n != seen[key] or not 0 < r["output_units"] <= n:
                raise ValueError("Invalid static batch shape or forward count")
    total = sum(expected.values())
    replays = total if graph == "segmented" else 0
    if (
        not total
        or (runtime["graph"], runtime["lora_impl"]) != (graph, impl)
        or runtime["decode_calls"] != total
        or runtime["decode_by_width"] != {str(k): v for k, v in expected.items() if v}
        or runtime["graph_widths"] != (sorted(expected) if replays else [])
        or runtime["graph_calls"] != replays
        or runtime["graph_replays"] != 64 * replays
        or runtime["lora_calls"] != (0 if impl == "native" else total)
    ):
        raise ValueError(f"Wrong path, width or incomplete decode coverage for {code}")


def check_math_cap(row):
    # Keep the final dynamic unit for round-trip checks, including up to
    # three IDs beyond the visible ceiling. No subsequent unit may be emitted.
    n = row["output_base"]
    if (
        row.get("visible_base") != min(n, CAP)
        or row["overshoot"] != max(n - CAP, 0)
        or n > CAP + 3
        or row["output_units"] > CAP
        or row["batch_slots"] > CAP
        or (row["truncated"] and n < CAP and row["input_base"] + n < 4093)
    ):
        raise ValueError(f"Invalid expanded MATH budget at {row['id']}")


def static_rows(path, name, groups, uuid, options, math_base_cap=False):
    cases = [case for group in groups for case in group]
    settings = bench.settings(
        resolve(ROOT, name), "main", cases, explicit=True, compact=False
    )
    if math_base_cap:
        settings["math_expanded_cap"] = CAP
    if read(path / "settings.json") != {
        **settings,
        "packed_impl": "dense",
        "decode": options,
    }:
        raise ValueError(f"Incompatible static protocol in {path}")
    rows = list(storage.entries(path / "rows"))
    if len(rows) != len(cases):
        raise ValueError(f"Incomplete static shard in {path}")
    start = 0
    for group in groups:
        block = rows[start : start + len(group)]
        check_block(block, group)
        if math_base_cap and group[0]["task"] == "math500":
            for row in block:
                check_math_cap(row)
        if any(row["gpu"] != uuid or row["max_live"] != len(group) for row in block):
            raise ValueError(f"Unexpected device or batch policy at {path}")
        start += len(group)
    return rows


def load_round(
    root, number, count, pilot, workload, math_base_cap=False, *, ordered_skip=False
):
    prefix = count == 0
    names = skip_order(number, 0) if ordered_skip else opts.MODES
    records = {code: [] for code in names}
    monitors = []
    batch_cases = []
    for i in range(1 if prefix or pilot else count):
        label = "prefix" if prefix else f"shard-{i}"
        shard = root / label
        path = shard / f"round-{number}"
        watch = joint.monitor(shard / f"watch-{number}")
        uuid = watch["uuid"]
        run = read(path / "run.json")
        finished = read(path / "finished.json")
        shards = 1 if prefix else 38 if pilot else count
        codes = skip_order(number, i) if ordered_skip else opts.order(number - 1)
        if (
            run["gpu"] != uuid
            or run["pilot"] != pilot
            or run.get("ordered_skip", False) != ordered_skip
            or run["prefix"] != prefix
            or run.get("math_base_cap", False) != math_base_cap
            or run["round"] != number
            or tuple(run["order"]) != codes
            or (run["shard"], run["shards"]) != (i, shards)
            or tuple(finished) != codes
        ):
            raise ValueError(f"Incompatible worker or execution order in {path}")
        if not prefix:
            groups = partition(workload, i, shards)
            batch_cases.extend(c for g in groups for c in g)
        watch.update(code=run["code"], torch=run["torch"], runtime={})
        monitors.append(watch)
        last = watch["start"]
        for code in codes:
            start, stop = finished[code]
            if not last <= start < stop <= watch["end"] + 3:
                raise ValueError("Missing or overlapping timing interval")
            last = stop
            name, graph, impl = (opts.MODES | opts.ORDERED_MODES)[code]
            arm = path / code
            options = opts.config(name, graph, impl, True)
            done = read(arm / "done.json")
            if prefix:
                if read(arm / "settings.json")["decode"] != options:
                    raise ValueError("Unexpected prefix execution mode")
                rows = joint.prefix_rows(arm, name, uuid, workload, pilot)
            else:
                rows = static_rows(arm, name, groups, uuid, options, math_base_cap)
                if (done["shard"], done["shards"]) != (i, shards):
                    raise ValueError("Wrong shard in completion record")
            if done["n"] != len(rows):
                raise ValueError("Wrong number of rows")
            coverage(done["decode"], code, rows, prefix)
            watch["runtime"][code] = done
            records[code].extend(rows)
    if not prefix:
        cases = batch_cases if pilot else workload
        records = {k: ordered(rows, cases) for k, rows in records.items()}
    return monitors, records


def compare(rows, baseline, prefix):
    fields = joint.PREFIX_OUTPUT if prefix else STATIC_FIELDS
    unit_key = fields[0]
    changes = joint.changes(rows, baseline, fields)
    stops = (
        ("stop",) if prefix else ("truncated", "stop_char", "first_eos", "overshoot")
    )
    pairs = list(zip(rows, baseline, strict=True))
    changes.update(
        expanded=sum(a[fields[1]] != b[fields[1]] for a, b in pairs),
        stop=sum(any(a.get(k) != b.get(k) for k in stops) for a, b in pairs),
        gains=sum(a["correct"] and not b["correct"] for a, b in pairs),
        losses=sum(b["correct"] and not a["correct"] for a, b in pairs),
    )
    divergences = []
    for actual, ref in zip(rows, baseline, strict=True):
        identity = (
            ("case_index", "prompt_sha256", "prefill_units")
            if prefix
            else ("id", "prompt_hash", "input_units", "batch_id", "batch_size")
        )
        if any(actual[k] != ref[k] for k in identity):
            raise ValueError("Prompt compression, order or batch membership changed")
        if actual[unit_key] != ref[unit_key]:
            div = first_diff(actual[unit_key], ref[unit_key])
            divergences.append(
                {
                    "id": actual["case_index"] if prefix else actual["id"],
                    "first_unit": div,
                    "batch_id": actual.get("batch_id"),
                }
            )
    return {**changes, "unit_changes": len(divergences), "divergences": divergences}


def collect(root, count, rounds, pilot=False, math_base_cap=False):
    if math_base_cap and (not count or pilot):
        raise ValueError("Expanded MATH budget requires full static batches")
    if rounds not in (1, 2, 3) or (pilot and rounds != 1):
        raise ValueError("Expected up to three rounds or one pilot")
    prefix = count == 0
    workload = (
        gsm.load_workload(gsm.ModelDirs(evaluation.PHI, evaluation.DEFAULT_MODEL_DIR))
        if prefix
        else bench.cases("main")
    )
    results = []
    origin = None
    gpus = None
    last_end = {}
    first = {}
    for number in range(1, rounds + 1):
        monitors, records = load_round(
            root, number, count, pilot, workload, math_base_cap
        )
        devices = [m["uuid"] for m in monitors]
        if len(set(devices)) != len(devices) or (gpus and gpus != devices):
            raise ValueError("Need one stable device per shard")
        gpus = devices
        for m in monitors:
            signature = (m["driver"], m["torch"], m["code"])
            if origin is None:
                origin = signature
            if signature != origin or m["start"] <= last_end.get(m["uuid"], 0):
                raise ValueError("Changed environment or overlapping rounds")
            last_end[m["uuid"]] = m["end"]
        result = {"monitors": monitors}
        for code, rows in records.items():
            meta = [m["runtime"][code] for m in monitors]
            if prefix:
                item = joint.prefix_metrics(rows, meta[0]["build_s"])
                after = sum(row["decode_after_first_s"] for row in rows)
                item.update(
                    peak_mib=meta[0]["peak_allocated_bytes"] / 2**20,
                    decode_ms=1000 * after / (item["units"] - len(rows)),
                    base_ids_s=item["base"] / item["seconds"],
                )
            elif pilot:
                group = joint.task_metrics(rows)
                item = {
                    "tasks": {rows[0]["task"]: group},
                    "completed_correct": group["completed_correct"]["n"],
                    **{
                        k: group[k]
                        for k in (
                            "cost_s",
                            "correct",
                            "base_ids_s",
                            "seconds",
                            "peak_mib",
                        )
                    },
                }
            else:
                item = joint.main_metrics(rows)
                if math_base_cap:
                    math_rows = [r for r in rows if r["task"] == "math500"]
                    item["math_budget"] = {
                        "visible_ids": sum(r["visible_base"] for r in math_rows),
                        "crossing_ids": sum(r["overshoot"] for r in math_rows),
                        "reached_cap": sum(r["visible_base"] == CAP for r in math_rows),
                        "batch_steps": sum(
                            {
                                r["batch_id"]: r["batch_slots"] for r in math_rows
                            }.values()
                        ),
                    }
            name = (opts.MODES | opts.ORDERED_MODES)[code][0]
            base = records[REFERENCE[name]]
            change = compare(rows, base, prefix)
            fields = joint.PREFIX_OUTPUT if prefix else STATIC_FIELDS
            digest = evaluation.fingerprint(
                [[r.get(k) for k in (*fields, "correct", "math_checked")] for r in rows]
            )
            paired_refs = {code[0] + "0"}
            if code[0] in "DEF":
                paired_refs.add({"D": "C", "E": "D", "F": "E"}[code[0]] + code[1])
            pair_changes = {
                k: joint.changes(rows, records[k], fields)["output"]
                for k in paired_refs
            }
            item.update(
                changes=change,
                pair_changes=pair_changes,
                graph_pair_changes=pair_changes[code[0] + "0"],
                stable=first.setdefault(code, digest) == digest,
                capture_s=median(d["decode"]["capture_s"] for d in meta),
                warmup_s=median(d["decode"]["warmup_s"] for d in meta),
            )
            result[code] = item
        results.append(result)
    return {
        "pilot": pilot,
        **({"math_expanded_cap": CAP} if math_base_cap else {}),
        "suite": "prefix" if prefix else "main",
        "devices": gpus,
        "rounds": results,
        "summary": summarize(results),
    }


def summarize(rounds):
    summary = {}
    for code, (name, graph, impl) in opts.MODES.items():
        trials = [r[code] for r in rounds]
        item = {
            k: joint.metrics_range([trial[k] for trial in trials])
            for k, v in trials[0].items()
            if isinstance(v, (int, float)) and k != "stable"
        }
        same = all(
            not any(r["changes"][k] for k in ("output", "correct", "math_checked"))
            and r["stable"]
            for r in trials
        )
        item.update(
            model=name,
            graph=graph,
            lora_impl=impl,
            equivalent=same,
            max_changed=max(r["changes"]["output"] for r in trials),
            max_correct_flips=max(r["changes"]["correct"] for r in trials),
            max_graph_pair_changes=max(r["graph_pair_changes"] for r in trials),
        )
        refs = [REFERENCE[name], "A" + code[1], "B" + code[1], code[0] + "0"]
        if name == "E3":
            refs.extend([l + code[1] for l in "CDE"])
        item["speedups"] = {
            ref: joint.metrics_range(
                [r[ref]["seconds"] / r[code]["seconds"] for r in rounds]
            )
            for ref in dict.fromkeys(refs)
            if ref != code
        }
        summary[code] = item
    return summary


def markdown(report):
    prefix = report["suite"] == "prefix"
    title = "GSM8K 共享前缀 B1" if prefix else "三任务静态批量 32"
    stage = "小样本冒烟" if report["pilot"] else f"已校验 {len(report['rounds'])}/3 轮"
    if report.get("math_expanded_cap"):
        title += f" · 数学限 {CAP} 个展开 ID"
    yield f"# {title} · {stage}"
    yield ""
    yield "各项为跨轮中位数。耗时比在同一轮内先配对再汇总。输出变化和判分翻转取相对本模型未优化版本的单轮最大题数。"
    if not prefix:
        yield "秒数为各卡逐批同步生成时间之和，包含预填、解码和反分词，排除预热、加载、打分及写盘。"
    else:
        yield "秒数为热前缀请求总时长，建快照和捕图成本单列。"
    yield ""
    yield "|配置|模型|图|LoRA|秒|展开 ID/s|答对|输出变化|判分翻转|相对自身原版|相对同图设置 Phi|逐题核对|"
    yield "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|"
    for code, s in report["summary"].items():

        def ratio(ref, code=code, s=s):
            return "1.000" if ref == code else f"{s['speedups'][ref]['median']:.3f}"

        grade = "一致" if s["equivalent"] else "实验"
        yield (
            f"|{code}|{s['model']}|{s['graph']}|{s['lora_impl']}|{s['seconds']['median']:.2f}|"
            f"{s['base_ids_s']['median']:.2f}|{s['correct']['median']}|{s['max_changed']}|"
            f"{s['max_correct_flips']}|{ratio(REFERENCE[s['model']])}|{ratio('A' + code[1])}|{grade}|"
        )
    yield ""
    if prefix:
        yield "|配置|TTFT P50 / P95 ms|整题 P50 / P95 秒|解码 ms/步|建前缀秒|捕图秒|峰值 MiB|"
        yield "|---|---:|---:|---:|---:|---:|---:|"
    else:
        column = "HumanEval 首批秒" if report["pilot"] else "数学 / HumanEval / MBPP 秒"
        yield f"|配置|{column}|综合分|正常答对|秒/正常答对|捕图秒|峰值 MiB|"
        yield "|---|---:|---:|---:|---:|---:|---:|"
    for code, s in report["summary"].items():
        vals = {
            k: v["median"]
            for k, v in s.items()
            if isinstance(v, dict) and "median" in v
        }
        if prefix:
            detail = (
                f"{vals['ttft_ms']:.2f} / {vals['ttft_p95_ms']:.2f}|{vals['e2e_s']:.3f} / "
                f"{vals['e2e_p95_s']:.3f}|{vals['decode_ms']:.3f}|{vals['build_s']:.3f}"
            )
        else:
            tasks = " / ".join(
                f"{median(r[code]['tasks'][t]['seconds'] for r in report['rounds']):.2f}"
                for t in ("math500", "humaneval", "mbpp")
                if t in report["rounds"][0][code]["tasks"]
            )
            cost = f"{vals['cost_s']:.3f}" if "cost_s" in vals else "—"
            score = f"{vals['score']:.3f}" if "score" in vals else "—"
            detail = f"{tasks}|{score}|{vals['completed_correct']}|{cost}"
        yield f"|{code}|{detail}|{vals['capture_s']:.3f}|{vals['peak_mib']:.0f}|"
    yield ""
    if report.get("math_expanded_cap"):
        yield "## MATH-500 等预算复测"
        yield ""
        yield "各行取跨轮中位数。最后一个动态单元完整计入计算和展开吞吐，评分最多使用前 1024 个基础 ID。HumanEval 和 MBPP 保持原预算。"
        yield ""
        yield "|配置|数学秒|批步数|触及上限|跨界多算 ID|截断|高度重复|答对|数学复核答对|"
        yield "|---|---:|---:|---:|---:|---:|---:|---:|---:|"
        for code in report["summary"]:
            trials = [r[code] for r in report["rounds"]]
            tasks = [t["tasks"]["math500"] for t in trials]
            secs = median(t["seconds"] for t in tasks)
            vals = [
                median(t["math_budget"][k] for t in trials)
                for k in ("batch_steps", "reached_cap", "crossing_ids")
            ]
            vals.extend(
                median(t[k] for t in tasks)
                for k in ("truncated", "high_repeat", "correct")
            )
            vals.append(median(t["math_checked"] for t in trials))
            yield f"|{code}|{secs:.2f}|" + "|".join(f"{v:g}" for v in vals) + "|"
        yield ""
    yield "## 逐题变化"
    yield ""
    yield "各列相对该模型原版，取单轮最大题数。相同总分也可能有逐题判分翻转。"
    yield ""
    yield "|配置|单元|展开 ID|文本|停止|变对|变错|数学复核翻转|"
    yield "|---|---:|---:|---:|---:|---:|---:|---:|"
    for code in report["summary"]:
        diffs = [r[code]["changes"] for r in report["rounds"]]
        fields = (
            "unit_changes",
            "expanded",
            "text",
            "stop",
            "gains",
            "losses",
            "math_checked",
        )
        counts = "|".join(str(max(d[k] for d in diffs)) for k in fields)
        yield f"|{code}|{counts}|"
    yield ""
    yield "## 各项优化的配对收益"
    yield ""
    yield "各行只改一个选项。表内为同轮对照耗时除以候选耗时，超过 1 表示更快。生成轨迹改变时需同时对照上表质量和展开吞吐。"
    yield ""
    yield "|变更|对照 → 候选|中位加速比|最小 – 最大|输出变化题数上限|"
    yield "|---|---|---:|---:|---:|"
    comparisons = [("分段图", l + "0", l + "1") for l in "ABCDEF"]
    for g in "01":
        comparisons += [
            ("跨层复用", "C" + g, "D" + g),
            ("融合", "D" + g, "E" + g),
            ("跳算", "E" + g, "F" + g),
        ]
    for label, ref, key in comparisons:
        s = report["summary"][key]
        ratio = s["speedups"][ref]
        changes = max(r[key]["pair_changes"][ref] for r in report["rounds"])
        yield (
            f"|{label}|{ref} → {key}|{ratio['median']:.3f}×|"
            f"{ratio['min']:.3f} – {ratio['max']:.3f}|{changes}|"
        )
    yield ""
    yield "一致仅指已测样本的逐单元、展开 ID、文本、停止和判分匹配。每轮图覆盖、冷启动、分任务指标、数值范围和首个分叉位置见同名 JSON。"


def save(root, count, rounds, pilot, math_base_cap=False):
    report = collect(root, count, rounds, pilot, math_base_cap)
    target = root / report["suite"]
    evaluation.atomic(target.with_suffix(".json"), report)
    tmp = target.with_suffix(".tmp")
    tmp.write_text("\n".join(markdown(report)) + "\n")
    tmp.replace(target.with_suffix(".md"))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--shards", type=int, default=7)
    p.add_argument("--math-base-cap", action="store_true")
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--suite", choices=["prefix", "main", "both"], default="both")
    args = p.parse_args()
    if args.math_base_cap and args.suite != "main":
        p.error("--math-base-cap requires --suite main")
    if args.suite != "main":
        save(args.root, 0, args.rounds, args.pilot)
    if args.suite != "prefix":
        save(args.root, args.shards, args.rounds, args.pilot, args.math_base_cap)
