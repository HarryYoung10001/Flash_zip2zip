"""Build a partial or complete report directly from paired, verified per-case journals."""

import json
from collections import Counter
from functools import lru_cache

from quality.training import save_json, write_atomic

from .efficiency import markdown as efficiency_table
from .efficiency import show
from .matrix import BASES, DATA, GROUPS, OUT, TRAIN, experiment
from .schedule import finished, read, status
from .stats import check_main_protocols, decision, long_name, paired, rows, summarize


def events(path):
    if path.exists():
        for line in path.read_bytes().splitlines(True):
            if line.endswith(b"\n"):
                yield json.loads(line)


def training_stats():
    result = {}
    for name in TRAIN:
        logs = list(events(OUT / "train" / name / "metrics.jsonl"))
        updates = [r for r in logs if r["event"] == "update"]
        if updates:
            count = Counter(r["step"] for r in updates)
            result[name] = {
                "last": updates[-1],
                "unique_steps": len(count),
                "replayed": len(updates) - len(count),
                "update_seconds": sum(r["seconds"] for r in updates),
                "peak_mib": max(r["peak_mib"] for r in updates),
                "dev": [r for r in logs if r["event"] == "dev"],
                "gpu_seconds": sum(
                    r["seconds"] * len(r["gpus"])
                    for r in events(OUT / "jobs.jsonl")
                    if r["key"] == "train-" + name
                ),
            }
    return result


def probes():
    result = {}
    for name in ("E3-B", *GROUPS["E5-ablation"][1], "E8-0", "E8-1", "E8-2"):
        if not finished(name, "probe"):
            continue
        baseline = "E8-0" if name.startswith("E8") else "E3-B"
        if not finished(baseline, "probe"):
            continue
        result[name] = {}
        for domain in ("math", "code"):
            totals = Counter()
            for i in range(128):
                filename = f"{domain}-{i}.json"
                r = read(OUT / "probe" / name / filename)
                ref = read(OUT / "probe" / baseline / filename)
                if r["path"] != ref["path"] or r["id"] != ref["id"]:
                    raise ValueError("Different teacher-forced path")
                totals["changed"] += sum(
                    a != b
                    for a, b in zip(r["prediction"], ref["prediction"], strict=True)
                )
                for key in ("nll", "top1", "dynamic", "kv", "hidden"):
                    if key in r:
                        totals[key] += r[key]
                totals["n"] += r["n"]
            result[name][domain] = {
                k: v / (totals["n"] if k == "changed" else 128)
                for k, v in totals.items()
                if k != "n"
            }
    return result


def examples(current, previous):
    old = {r["id"]: r for r in previous}
    result = {}
    for r in current:
        if r["task"] != "math500":
            continue
        ref = old[r["id"]]
        if r["correct"] != ref["correct"]:
            key = "gain" if r["correct"] else "loss"
            result.setdefault(
                key,
                {
                    "id": r["id"],
                    "before": ref["text"][-400:],
                    "after": r["text"][-400:],
                },
            )
    return result


def collect(final):
    progress = status()

    @lru_cache(maxsize=6)
    def load(name, suite):
        return rows(name, suite)

    summaries = {}
    for path, info in progress["evaluations"].items():
        if info["done"]:
            name, suite = path.split("/")
            summaries.setdefault(name, {})[suite] = summarize(load(name, suite))
    check_main_protocols(summaries)
    comparisons = {}

    def compare(name, base, suite, base_suite=None):
        base_suite = base_suite or suite
        if not finished(name, suite) or not finished(base, base_suite):
            return
        a, b = load(name, suite), load(base, base_suite)
        key = f"{name}/{suite} vs {base}/{base_suite}"
        comparisons[key] = paired(a, b)
        return comparisons[key]

    for base in BASES:
        for left, right in (("B", "A"), ("C", "B"), ("C", "A")):
            for suite in ("main", "dev", "long"):
                compare(base + "-" + left, base + "-" + right, suite)
        for suite in ("main", "long"):
            compare(base + ("-B" if suite == "main" else "-C"), "R0", suite)
    for k, suites in summaries.items():
        if "off" in suites:
            compare(k, k, "main", "off")
    screens = {}
    winners = {}
    for direction, (base, names) in GROUPS.items():
        file = OUT / f"frozen/{direction}.json"
        for k in names:
            compare(k, base, "dev")
            changes = compare(k, base, "main")
            if changes:
                screens[k] = {
                    "baseline": base,
                    "changes": changes,
                    "examples": examples(load(k, "main"), load(base, "main")),
                }
        if not file.exists():
            continue
        frozen = read(file)
        k = frozen["winner"]
        for name, screen in frozen["screen"].items():
            screens[name]["screen"] = screen
        regression = compare(k, base, "regression")
        long = compare(k, long_name(base), "long")
        off = compare(k, base, "off")
        held = compare(k, base, "heldout")
        if all((regression, long, off, held)):
            baseline = {
                "tasks": {
                    **summaries[base]["regression"]["tasks"],
                    **summaries[long_name(base)]["long"]["tasks"],
                }
            }
            verdict = decision(
                frozen["screen"][k],
                {**screens[k]["changes"], **long, **regression},
                baseline,
                direction.startswith("E7"),
            )
            winners[direction] = dict(
                name=k,
                baseline=base,
                checkpoint=str(experiment(k).path or "R2"),
                math=frozen["screen"][k]["math_gain"],
                held=held,
                **verdict,
            )
    if final and len(winners) != len(GROUPS):
        raise ValueError("Cannot finalize without all paired regressions and holdouts")
    return {
        "final": final,
        "progress": progress,
        "training": training_stats(),
        "summary": summaries,
        "comparisons": comparisons,
        "screens": screens,
        "winners": winners,
        "probes": probes(),
        "strengths": {
            b: read(OUT / f"strength-{b}.json")
            for b in ("E2", "R2")
            if (OUT / f"strength-{b}.json").exists()
        },
    }


def ci(change):
    lo, hi = change["ci95_pp"]
    return f"{change['delta_pp']:+.2f} [{lo:+.2f}, {hi:+.2f}]"


def markdown(result):
    yield "# Zip2Zip++ 第二阶段验证"
    yield (
        "本轮已完成。"
        if result["final"]
        else "**实验进行中。下表仅汇总已完成的评测，暂不推荐检查点。**"
    )
    yield "固定种子 42。主分按数学 50%、HumanEval 和 MBPP 各 25% 计算。配对差值以百分点表示，方括号为逐题配对重采样 10,000 次的 95% 区间。区间仅反映题目抽样波动。"
    yield "## 晋级与停止"
    ranking = sorted(result["winners"].items(), key=lambda x: -x[1]["math"])
    for direction, w in ranking:
        status = {
            "advance": "建议进入下一轮验证",
            "promising": "有潜力，区间包含零",
            "stop": "停止投入",
        }[w["status"]]
        failed = "、".join(k for k, v in w["checks"].items() if not v)
        yield (
            f"- {direction} 的 {w['name']} 相对 {w['baseline']} 数学变化 {w['math']:+.2f}。{status}。"
            + (
                f"未达标项为 {failed}。"
                if failed
                else f"对应权重为 `{w['checkpoint']}`。"
            )
        )
        yield f"  增强数学留出差值为 {ci(w['held']['heldout_math'])}，代码留出为 {ci(w['held']['heldout_code'])}。"
    yield "## 主任务与成本"
    yield "短任务默认使用无缩放 FP32 频率。A 保留旧配置，B 重建无缩放频率，C 使用官方 LongRoPE。R0 保持原生设置。时间为同步 CUDA 批量生成墙钟时间，不含评分。"
    yield "|组别|数学正确数|辅助评分正确数|高重复|截断|HumanEval|MBPP|综合分|数学生成单元|单元/答对|秒/答对|\n|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    for name, suites in sorted(result["summary"].items()):
        if "main" in suites:
            s = suites["main"]
            t = s["tasks"]
            m = t["math500"]
            yield f"|{name}|{m['correct']}|{m.get('delimited', '—')}|{m['high_repeat']}|{m['truncated']}|{t['humaneval']['correct']}|{t['mbpp']['correct']}|{s['score']:.2f}|{m['units']}|{show(m['units_per_correct'], '.1f')}|{show(m['seconds_per_correct'], '.2f')}|"
    yield from efficiency_table(
        {k: s["main"] for k, s in sorted(result["summary"].items()) if "main" in s},
        tasks=("math500",),
    )
    yield "## 逐题配对"
    yield "|方案|对照|数学|HumanEval|MBPP|综合|数学新增/丢失|六项最低保留率|\n|---|---|---|---|---|---|---|---|"
    for k, row in sorted(
        result["screens"].items(), key=lambda x: -x[1]["changes"]["math500"]["delta_pp"]
    ):
        changes = row["changes"]
        values = "|".join(
            ci(changes[t]) for t in ("math500", "humaneval", "mbpp", "score")
        )
        m = changes["math500"]
        retain = min(row.get("screen", {}).get("retention", {}).values(), default=None)
        label = f"{retain:.1%}" if retain is not None else "待汇总"
        yield f"|{k}|{row['baseline']}|{values}|{m['gains']}/{m['losses']}|{label}|"
    yield "## 长文检索"
    yield "每档含 100 道单针和 100 道四键干扰题。命中按原协议检查目标串，唯一数字要求回答中出现的数字集合恰好为正确答案。"
    yield "|组别|长度|键数|命中|唯一数字|首步结束|重复数字|截断|\n|---|---:|---:|---:|---:|---:|---:|---:|"
    for k, suites in sorted(result["summary"].items()):
        for name, t in suites.get("long", {}).get("tasks", {}).items():
            if name.startswith("ruler/"):
                _, length, keys = name.split("/")
                yield f"|{k}|{length}|{keys}|{t['correct']}|{t['unique_number']}|{t['first_eos']}|{t['repeated']}|{t['truncated']}|"
    yield "## 回归与压缩开关"
    yield "|模型|关压缩综合分|IFEval|GSM8K 两示例|零示例|WikiText 字节 PPL|Pile 字节 PPL|\n|---|---:|---:|---:|---:|---:|---:|"
    for k, s in sorted(result["summary"].items()):
        if "regression" in s:
            t = s["regression"]["tasks"]
            yield f"|{k}|{s.get('off', {}).get('score', '—')}|{t['ifeval']['rate']:.2f}|{t['gsm8k']['rate']:.2f}|{t['gsm8k_zero']['rate']:.2f}|{t['wikitext']['byte_ppl']:.3f}|{t['pile']['byte_ppl']:.3f}|"
    yield "## 监督、门控与蒸馏"
    if (DATA / "unit-summary.json").exists():
        u = read(DATA / "unit-summary.json")
        yield f"重放的 2,000 道数学题中，适配差最高一成的 {u['top_adaptation']} 个位置有 {u['interior']} 个处于动态词内部，占 {u['fraction']:.2%}。历史 63.69% 来自专门筛选的高适配差题，模型和题目范围均有变化。"
    if (DATA / "process-summary.json").exists():
        p = read(DATA / "process-summary.json")
        yield f"在 {p['steps']} 个公式片段中验证通过 {p['counts']['correct']} 个，错误 {p['counts']['incorrect']} 个，无法验证 {p['counts']['unknown']} 个。加权覆盖 {p['correct_units'] / p['counts']['units']:.2%} 的有效数学回答单元。纠错替换 {p['repairs']} 个窗口。抽查 100 个可判定标签，初审 96 个吻合。三个跨方程变量复用案例修订为无法验证。局部等式成立仍可能依赖错误前提。详见 data/audit.json。"
    for k, groups in result["probes"].items():
        for d, t in groups.items():
            yield (
                f"- {k} {d} 固定路径交叉熵 {t['nll']:.4f}，词表首选变化 {t['changed']:.2%}。"
                + (
                    f"隐藏状态距离 {t['hidden']:.4f}，K/V 距离 {t['kv']:.4f}。"
                    if "kv" in t
                    else ""
                )
            )
    for k, t in result["training"].items():
        yield f"- {k} 已完成 {t['unique_steps']} 步，更新耗时 {t['update_seconds'] / 3600:.2f} 小时，峰值显存 {t['peak_mib']} MiB。"
    yield "## 配对案例"
    for k, s in result["screens"].items():
        for key, item in s["examples"].items():
            yield f"### {k} {'新增正确' if key == 'gain' else '丢失正确'} · {item['id']}"
            for label, text in (("对照", item["before"]), ("候选", item["after"])):
                yield f"{label}回答末段\n\n    " + text.replace("\n", "\n    ")
    yield "## 复现"
    yield "使用 manifest.json 核对数据指纹及全部分组。report.json 包含分任务区间、错误类别、开发集、训练成本、压缩分项和判定细节。逐题输出保存在 eval 目录。"
    yield (
        "```bash\n"
        + "\n".join(
            ".train/bin/python -m recovery.validation " + s
            for s in (
                "prepare",
                "pilot",
                "run --gpus 0,1,2,3,4,5,6,7 --max-train-gpus 4 --max-eval-gpus 2 --seed 42",
                "status",
                "report",
            )
        )
        + "\n```"
    )


def report(final=False):
    result = collect(final)
    save_json(OUT / "report.json", **result)
    lines = []
    for line in markdown(result):
        if lines and not (line.startswith("|") and lines[-1].startswith("|")):
            lines.append("")
        lines.append(line)
    write_atomic(OUT / "report.md", lambda p: p.write_text("\n".join(lines) + "\n"))
    print(OUT / "report.md")
