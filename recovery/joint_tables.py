"""Render the offline joint report. Use only measurements from validated rounds."""

from recovery.bench_gsm64 import ARMS
from recovery.eval_data import P0


def fmt(x, spec=".3f"):
    return "—" if x is None else format(x, spec)


def span(x, digits=".2f"):
    if x is None:
        return "—"
    return f"{x['median']:{digits}} [{x['min']:{digits}}, {x['max']:{digits}}]"


def table(headers, rows):
    yield "|" + headers + "|"
    yield "|---|" + "---:|" * headers.count("|")
    for row in rows:
        yield "|" + "|".join(map(str, row)) + "|"
    yield ""


def main_table(summary):
    for name in ARMS:
        t = summary[name]
        speed = "1.000" if name == "R0" else span(t["R0_over_seconds"], ".3f")
        yield (
            name,
            span(t["seconds"]),
            speed,
            " / ".join(str(t["tasks"][k]["correct"]["median"]) for k in P0),
            t["correct"]["median"],
            fmt(t["score"]["median"]),
            t["math_checked"]["median"],
            t["completed_correct"]["median"],
            span(t["cost_s"], ".3f"),
        )


def comparisons(summary):
    for key in ("seconds", "excluding_first_s"):
        for base, name in (("R0", "R2"), ("R0", "E3"), ("R2", "E3")):
            ratio = summary[name][f"{base}_over_{key}"]
            direction = (
                "跨轮方向不稳定"
                if ratio["min"] <= 1 <= ratio["max"]
                else "候选更快"
                if ratio["min"] > 1
                else "候选更慢"
            )
            yield (
                "含首批" if key == "seconds" else "去掉各任务首批",
                f"{base} / {name}",
                span(ratio, ".3f"),
                direction,
            )


def task_rows(summary):
    for name in ARMS:
        for key in (*P0, "合计"):
            t = summary[name] if key == "合计" else summary[name]["tasks"][key]
            yield (
                name,
                key,
                span(t["seconds"]),
                span(t.get("first_s")),
                span(t["requests_s"], ".3f"),
                span(t["base_ids_s"]),
                span(t["peak_mib"], ".0f"),
                span(t["cost_s"], ".3f"),
            )


def pair_rows(run):
    for base in ARMS[:2]:
        p = run["pairs"][base]
        for key in (*P0, "score", "math500/math_checked"):
            t = p[key]
            entries = [p[k] for k in P0] if key == "score" else [t]
            yield (
                f"E3 − {base}",
                key,
                sum(x["gains"] for x in entries),
                sum(x["losses"] for x in entries),
                fmt(t["delta_pp"]),
                " 至 ".join(fmt(n) for n in t["ci95_pp"]),
            )


def compression_rows(run):
    for task in P0:
        common = run["pairs"]["R2"][task]["common_completed_output"]
        for name in ARMS:
            t = run[name]["tasks"][task]
            groups = {
                "全部": t["output"],
                "正常": t["completed"],
                "正常且正确": t["completed_correct"],
            }
            if name != "R0":
                groups["R2、E3 共同正常"] = common[
                    "candidate" if name == "E3" else "baseline"
                ]
            for label, values in groups.items():
                yield (
                    task,
                    name,
                    label,
                    values["n"],
                    values["units"],
                    values["base"],
                    fmt(values["saving_rate"], ".2%"),
                )


def quality(run):
    yield "新增、丢失按同题配对，综合行计未加权题数，分差按三项正确率的 50%、25%、25% 加权。95% 区间来自任务内逐题配对重采样 10,000 次，种子 42。数学复核单列。"
    yield ""
    yield from table("比较|任务|新增|丢失|分差（百分点）|95% 区间", pair_rows(run))
    yield f"E3 补回 R0 与 R2 综合分差的比例为 {fmt(run['pairs']['gap_recovered'], '.2%')}。"
    yield ""
    yield from table(
        "模型|任务|题数|答对|正常|正常且正确|截断|高重复|两者重叠|空答|首步 EOS",
        (
            (
                name,
                k,
                t["n"],
                t["correct"],
                t["completed"]["n"],
                t["completed_correct"]["n"],
                t["truncated"],
                t["high_repeat"],
                t["overlap"],
                t["empty"],
                t["first_eos"],
            )
            for name in ARMS
            for k in P0
            for t in [run[name]["tasks"][k]]
        ),
    )
    yield "位置节省率为 1 − 总生成单元数 / 总展开基础 ID 数。正常完成排除空答、首步 EOS、截断和高重复。"
    yield ""
    yield from table(
        "任务|模型|组别|题数|生成单元|展开基础 ID|节省率", compression_rows(run)
    )


def gsm_tables(summary):
    yield "4-shot GSM8K test 0–63，示例 64–67，最多 512 个展开基础 ID。R0 复用 KV，R2 和 E3 复用 KV、词典与组合器并裁空。计时从已分词输入到首个单元展开或整题反分词结束。每轮对 64 题求中位数和线性插值 P95，再跨轮汇总。"
    yield ""
    yield from table(
        "模型|首输出 ms|首输出 P95 ms|整题 s|整题 P95 s|答对 / 64|截断",
        (
            (
                name,
                span(t["ttft_ms"]),
                span(t["ttft_p95_ms"]),
                span(t["e2e_s"]),
                span(t["e2e_p95_s"]),
                t["correct"]["median"],
                t["truncated"]["median"],
            )
            for name, t in summary.items()
        ),
    )
    yield from table(
        "模型|热命中合计 s|建快照 s|含一次构建 s|热命中 s/答对|含构建 s/答对",
        (
            (
                name,
                *(
                    span(t[k], ".3f")
                    for k in (
                        "seconds",
                        "build_s",
                        "with_build_s",
                        "cost_s",
                        "with_build_cost_s",
                    )
                ),
            )
            for name, t in summary.items()
        ),
    )


def markdown(report, prefix):
    rounds, summary = report["rounds"], report["summary"]
    monitors = [run[name]["monitor"] for run in rounds for name in ARMS]
    title = "共享前缀单请求" if prefix else "静态批量 32 主评测"
    yield f"# H100 三模型对照 · {title}"
    yield ""
    yield "R0 为原始 Phi-3.5，R2 为发布版 Zip2Zip++，E3 为种子 42 的门控 LoRA 第 8,000 步。三组统一 LongRoPE C、BF16、SDPA、贪心解码。"
    yield ""
    yield (
        f"GPU `{report['device']}`，驱动 {monitors[0]['driver']}。九次正式运行均正常退出且各自仅观察到一个计算进程。"
        f"共采样 {sum(m['samples'] for m in monitors)} 次，最长采样间隔 {max(m['max_gap_s'] for m in monitors):.2f} 秒。采样无法排除间隙内的短时竞争。"
    )
    yield ""
    yield "表中汇总值取三轮中位数，方括号内为最小值和最大值。重复评测共用同一题集，得分和题数不累加。"
    yield ""
    if prefix:
        yield from gsm_tables(summary)
    else:
        yield "MATH-500、HumanEval、MBPP 各 500、164、500 题。前两项最多生成 1,024 个模型单元，MBPP 最多 512 个展开基础 ID。无共享前缀。请求耗时包含预填、解码和反分词，排除加载、评分和写盘。每正常答对一题的成本包含所有失败请求的时间。"
        yield ""
        yield from table(
            "模型|总秒数|相对 R0 加速比|三项答对数|合计答对|综合分|数学复核|正常答对|秒/正常答对",
            main_table(summary),
        )
        yield from table("范围|基线 / 候选|逐轮耗时比|方向", comparisons(summary))
        yield from table(
            "模型|任务|总秒数|首批秒数|请求/s|展开 ID/s|峰值分配 MiB|秒/正常答对",
            task_rows(summary),
        )
    yield "## 每轮结果"
    yield ""
    yield "输出、文本、判分及数学复核的变化题数均相对第一轮。输出检查包含两种 ID 序列和停止信息。"
    yield ""
    yield from table(
        "轮次|模型|总秒数|答对|综合分|输出变化|文本变化|判分变化|数学复核变化",
        (
            (
                i,
                name,
                fmt(t["seconds"]),
                t["correct"],
                fmt(t.get("score")),
                c["output"],
                c["text"],
                c["correct"],
                "—" if prefix else c["math_checked"],
            )
            for i, run in enumerate(rounds, 1)
            for name in ARMS
            for t in [run[name]]
            for c in [t["changes"]]
        ),
    )
    if not prefix:
        changed = any(any(run[n]["changes"].values()) for run in rounds for n in ARMS)
        for i, run in enumerate(rounds if changed else rounds[:1], 1):
            yield "## 配对质量与有效压缩" + (
                f" · 第 {i} 轮" if changed else " · 三轮一致"
            )
            yield ""
            yield from quality(run)
