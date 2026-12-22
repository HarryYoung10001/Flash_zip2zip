"""Paired scoring, capacity constraints and summary files. No model loading."""
import json
from collections import Counter
from html import escape

import numpy as np

from . import storage

DEV = {"gsm8k": .5, "mbpp": .5}
TEST = {"gsm8k": .5, "mbpp": .25, "humaneval": .25}


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n")
    tmp.replace(path)


def read_run(path, expected=None):
    records = storage.read_all(path / "rows")
    ids = {r["id"] for r in records}
    if not records or len(ids) != len(records):
        raise ValueError(f"Empty or duplicate results in {path}")
    if expected is not None and ids != set(expected):
        raise ValueError(f"Incomplete results in {path} ({len(ids)}/{len(expected)})")
    settings = path / "settings.json"
    if settings.is_file() and json.loads(settings.read_bytes()).get("compact"):
        for row in records:
            row["_compact"] = True
    return records


def indexed(rows):
    return {r["id"]: (r["task"], r["prompt_hash"]) for r in rows}


def check_pair(rows, ref):
    if len(rows) != len(ref) or indexed(rows) != indexed(ref):
        raise ValueError("Disjoint samples or mismatched prompts")
    if len({r.get("_compact", False) for run in (rows, ref) for r in run}) > 1:
        raise ValueError("Cannot mix static and compact quality evaluations")


def saving(rows, part):
    length = sum(r[part + "_base"] for r in rows)
    if length <= 0:
        raise ValueError("No tokens for savings calculation")
    return 1 - sum(r[part + "_units"] for r in rows) / length


def summarize(rows):
    groups = {name: [r for r in rows if r["task"] == name] for name in sorted({r["task"] for r in rows})}
    out = {}
    for task, group in groups.items():
        n = len(group)
        valid = [r for r in group if r.get("verifiable", True)]
        if not valid:
            raise ValueError("No verifiable samples")
        counts = Counter(r["program_status"] for r in group if "program_status" in r)
        record = dict(n=n, verified=len(valid), accuracy=sum(r["correct"] for r in valid) / len(valid),
                      truncation=sum(r["truncated"] for r in group) / n, program_status=dict(counts))
        for field in ("strict", "last_line", "parsed", "exact_copy"):
            if field in group[0]:
                record[field] = sum(r[field] for r in group) / n
        for part in ("input", "reference", "output"):
            if part + "_base" in group[0]:
                record[part + "_saving"] = saving(group, part)
        for part in ("output_units", "output_base", "overshoot"):
            record[part + "_mean"] = sum(r[part] for r in group) / n
        if task == "ruler":
            levels = {r["id"].rsplit("/", 1)[0] for r in group}
            record["lengths"] = {}
            for level in sorted(levels):
                subset = [r for r in group if r["id"].rsplit("/", 1)[0] == level]
                record["lengths"][level] = sum(r["correct"] for r in subset) / len(subset)
        out[task] = record
    stats = {"tasks": out, "n": len(rows)}
    if set(out) in (set(DEV), set(TEST)):
        weights = TEST if "humaneval" in out else DEV
        stats["score"] = sum(w * out[k]["accuracy"] for k, w in weights.items())
        stats["savings"] = {name: {part: saving(group, part) for part in ("input", "reference", "output")}
                            for name, group in (("math", groups["gsm8k"]),
                                                ("code", groups["mbpp"] + groups.get("humaneval", [])))}
        stats["output_saving"] = saving(rows, "output")
    split = sum(r.get("gate", {}).get("splits", 0) for r in rows)
    opp = sum(r.get("gate", {}).get("opportunities", 0) for r in rows)
    if opp:
        stats["gate"] = dict(splits=split, opportunities=opp, rate=split / opp)
    return stats


def admissible(metrics, baseline):
    return all(metrics["savings"][domain][key] + 1e-12 >= .9 * x
               for domain, ref in baseline["savings"].items() for key, x in ref.items())


def paired(rows, ref, *, seed=42, repeats=10000):
    """Stratified paired bootstrap of per-question changes, no independent-token resampling."""
    check_pair(rows, ref)
    other = {r["id"]: r for r in ref}
    rng = np.random.default_rng(seed)
    weights = TEST if "humaneval" in {r["task"] for r in rows} else DEV
    score = np.zeros(repeats)
    tasks = {}
    for task in sorted({r["task"] for r in rows}):
        diff = []
        for r in sorted(rows, key=lambda x: x["id"]):
            if r["task"] != task:
                continue
            b = other[r["id"]]
            if r.get("verifiable", True) != b.get("verifiable", True):
                raise ValueError("Mismatched verification status")
            if r.get("verifiable", True):
                diff.append(int(r["correct"]) - int(b["correct"]))
        # Exactly the empirical bootstrap for {-1,0,+1} differences.
        gains, losses = diff.count(1), diff.count(-1)
        n = len(diff)
        draw = rng.multinomial(n, [gains / n, losses / n, 1-(gains+losses)/n], size=repeats)
        delta = (draw[:, 0] - draw[:, 1]) / n
        tasks[task] = dict(n=n, gains=gains, losses=losses, delta_pp=100 * sum(diff) / n,
                           ci95_pp=np.quantile(100 * delta, [.025, .975]).tolist())
        score += weights.get(task, 0) * delta
    result = {"tasks": tasks}
    if set(tasks) == set(weights):
        result.update(delta_pp=sum(w * tasks[k]["delta_pp"] for k, w in weights.items()),
                      ci95_pp=np.quantile(100 * score, [.025, .975]).tolist())
    return result


def rank(stats, names, baseline):
    """Prefer feasible models. Infeasible candidates remain identifiable for negative controls."""
    return max(sorted(names), key=lambda k: (admissible(stats[k], baseline), round(stats[k]["score"], 12),
                                             round(stats[k]["output_saving"], 12)))


def verdict(winner, summary, vs_r2, regressions):
    change = vs_r2[winner]
    if not admissible(summary[winner], summary["R2"]):
        return "未通过压缩约束"
    if min(regressions[t]["delta_pp"] for t in ("ifeval", "ruler")) < -2 - 1e-8:
        return "存在泛化风险，暂不采用"
    if round(change["delta_pp"], 10) < 2 or summary[winner]["score"] <= summary["R3"]["score"] + 1e-12:
        return "未达到预设的质量提升门槛"
    d = change["tasks"]
    if round(change["delta_pp"], 10) >= 5 and d["gsm8k"]["delta_pp"] > 0 and (
            d["mbpp"]["delta_pp"] + d["humaneval"]["delta_pp"] > 0):
        return "数学与代码均改善，综合分提高至少 5 点"
    return "明确有效" if change["ci95_pp"][0] > 0 else "初步有效，区间仍包含零"


def chart(stats, dest):
    """Self-contained SVG, both metrics in percentage points."""
    points = [(name, 100*m["output_saving"], 100*m["score"]) for name, m in stats.items()]
    lo = min(y for _, x, y in points) - 1
    hi = max(y for _, x, y in points) + 1
    xmax = max(1, max(x for _, x, y in points)) * 1.12
    def xy(x, y):
        return 75 + x / xmax * 600, 410 - (y-lo)/(hi-lo)*330
    frontier = sorted((x, y) for _, x, y in points if not any(
        u >= x and v >= y and (u > x or v > y) for _, u, v in points))
    height = max(485, 110 + len(points)*23)
    content = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1030 {height}">',
               '<rect width="100%" height="100%" fill="white"/>',
               '<g font-family="sans-serif" fill="#17314b" font-size="14">',
               '<text x="50" y="35" font-size="21" font-weight="600">Zip2Zip++ · Quality and compression</text>',
               '<text x="16" y="62">Q (%)</text><text x="245" y="467">Generated token savings (%)</text>']
    for i in range(6):
        pos = i / 5
        x, y = xy(pos*xmax, lo + (hi-lo)*pos)
        content += [f'<path d="M75 {y}H675 M{x} 80V410" stroke="#dbe3ed"/>',
                    f'<text x="22" y="{y+4}">{lo + (hi-lo)*pos:.1f}</text>',
                    f'<text x="{x-9}" y="432">{xmax*pos:.1f}</text>']
    edge = " ".join(f"{x:.2f},{y:.2f}" for x, y in (xy(*pair) for pair in frontier))
    content.append(f'<polyline points="{edge}" stroke="#008677" stroke-width="2" fill="none"/>')
    for i, (name, x, y) in enumerate(points):
        a, b = xy(x, y)
        color = f"hsl({i * 137 % 360},58%,39%)"
        title = escape(f"{name}  S={x:.2f}%  Q={y:.2f}%")
        content += [f'<circle cx="{a}" cy="{b}" r="5" fill="{color}"><title>{title}</title></circle>',
                    f'<circle cx="705" cy="{87+i*23}" r="5" fill="{color}"/>',
                    f'<text x="720" y="{92+i*23}">{title}</text>']
    dest.write_text("\n".join(content+["</g></svg>"]))


def table(stats):
    lines = ["| 组别 | 数学 | 严格 | MBPP | HumanEval | 综合 Q | 输出节省 | 截断率 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for name, m in stats.items():
        t = m["tasks"]
        def fmt(x):
            return "—" if x is None else f"{100*x:.2f}"
        values = [t["gsm8k"]["accuracy"], t["gsm8k"]["strict"], t["mbpp"]["accuracy"],
                  t.get("humaneval", {}).get("accuracy"), m["score"], m["output_saving"],
                  sum(a["truncation"]*a["n"] for a in t.values())/m["n"]]
        lines.append("| " + " | ".join([name, *map(fmt, values)]) + " |")
    return "\n".join(lines)


def summarize_split(root, names, expected, baseline="R2"):
    data = {k: read_run(root / k, expected) for k in names}
    stats = {k: summarize(r) for k, r in data.items()}
    ref = stats[baseline]
    for k in stats:
        if "score" in ref:
            stats[k]["preserves_savings"] = admissible(stats[k], ref)
    delta = {k: paired(rows, data[baseline]) for k, rows in data.items()}
    save(root / "summary.json", dict(metrics=stats, versus_R2=delta))
    if "score" in ref:
        chart(stats, root / "pareto.svg")
        (root / "summary.md").write_text("# 质量与压缩量（%）\n\n" + table(stats) + "\n")
    return stats, delta


def marked_summary(rows, cases):
    """Post hoc truncation diagnostic only. Never consulted by checkpoint selection."""
    import re
    from decimal import Decimal
    sample = [r for r in rows if r["task"] == "gsm8k"]
    results = Counter()
    for r in sample:
        gold = Decimal(cases[r["id"]]["answer"].rsplit("####", 1)[-1].strip().replace(",", ""))
        marker = re.search(r"(?:####|\\(?:boxed|fbox)\{)\s*(?:\\?\$)?\s*"
                           r"([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)", r["text"])
        matches = bool(marker and Decimal(marker[1].replace(",", "")) == gold)
        next_problem = re.search(r"(?im)^\s*Given the function\b", r["text"])
        results.update(n=1, marked=int(bool(marker)), first_correct=int(matches),
                       given_the_function=int(bool(next_problem)),
                       first_only=int(matches and not r["correct"]), standard_only=int(r["correct"] and not matches),
                       truncated=int(r["truncated"]), first_only_truncated=int(matches and not r["correct"] and r["truncated"]))
    return dict(results)


def error_analysis(folder, names, cases, reference="R2"):
    base = {r["id"]: r for r in read_run(folder / reference, cases)}
    summaries = {}
    for name in names:
        rows = read_run(folder / name, cases)
        summaries[name] = marked_summary(rows, cases)
        failures = []
        for r in rows:
            prev = base[r["id"]]
            if prev["correct"] == r["correct"]:
                continue
            failures.append(dict(id=r["id"], task=r["task"], gained=bool(r["correct"]),
                                 baseline_truncated=prev["truncated"], truncated=r["truncated"],
                                 baseline_output=prev["text"], output=r["text"]))
        (folder / name / "changes.jsonl").write_text("".join(
            json.dumps(r, ensure_ascii=False) + "\n" for r in failures))
    save(folder / "math_markers.json", summaries)
    return summaries


def final_notes(root):
    summary = json.loads((root / "final.json").read_text())
    test = summary["test"]
    outcome = summary["selection"]
    delta = summary["paired"]["candidate"]
    reg = summary["regression"]
    marks = json.loads((root / "test/math_markers.json").read_text())
    ce = summary["versus_ce"]
    contents = [
        "# Zip2Zip++ 质量实验结果", "",
        f"开发集选定 `{outcome['selected']}`，普通微调对照为 `{outcome['R3']}`，"
        f"选择性拆分{'启用' if outcome['gate_adopted'] else '未启用'}。{summary['conclusion']}。", "",
        "## 独立评测", "", table(test), "",
        "表内为百分数。Q 为数学 50%、MBPP 25%、HumanEval 25%。HumanEval 主结果使用 16–163。", "",
        f"相对 R2 的综合分变化为 {delta['delta_pp']:+.2f} 个百分点，按题配对 95% 区间为 "
        f"[{delta['ci95_pp'][0]:+.2f}, {delta['ci95_pp'][1]:+.2f}]。单种子区间不含训练波动。", "",
        f"相对普通微调 R3 的综合分变化为 {ce['delta_pp']:+.2f} 个百分点，按题配对 95% 区间为 "
        f"[{ce['ci95_pp'][0]:+.2f}, {ce['ci95_pp'][1]:+.2f}]。", "",
        "[质量与压缩量](test/pareto.svg) · [开发集全部组别](dev/summary.md) · [误差分析](diagnostics/README.md) · [逐题得失](test/candidate/changes.jsonl)", "",
        "| 任务 | 新增正确 | 丢失正确 | 差值（百分点） | 配对 95% 区间 |",
        "|---|---:|---:|---:|---:|",
    ]
    for k, v in delta["tasks"].items():
        contents.append(f"| {k} | {v['gains']} | {v['losses']} | {v['delta_pp']:+.2f} | "
                        f"[{v['ci95_pp'][0]:+.2f}, {v['ci95_pp'][1]:+.2f}] |")
    contents.extend(["", "## 质量与压缩约束", "",
                     "| 领域 | 组别 | 输入节省 | 参考答案节省 | 生成节省 |",
                     "|---|---|---:|---:|---:|"])
    for domain in ("math", "code"):
        for name in ("R2", "candidate"):
            s = test[name]["savings"][domain]
            contents.append(f"| {domain} | {name} | {s['input']:.2%} | {s['reference']:.2%} | {s['output']:.2%} |")
    contents.extend(["", "## 回归检查和补充诊断", ""])
    for name in ("R2", "candidate"):
        t = reg[name]["tasks"]
        a = marks[name]
        by_length = t["ruler"]["lengths"]
        levels = "、".join(f"{key.split('/')[-1]} 为 {by_length[key]:.1%}"
                          for key in sorted(by_length, key=lambda x: int(x.split('/')[-1])))
        contents.extend([
            f"- {name} 的 IFEval strict 为 {t['ifeval']['accuracy']:.2%}，RULER 单针检索为 "
            f"{t['ruler']['accuracy']:.2%}，完整 HumanEval 为 "
            f"{summary['humaneval_164'][name]['accuracy']:.2%}，官方 GSM8K 历史对照为 "
            f"{summary['history'][name]['tasks']['gsm8k']['accuracy']:.2%}。",
            f"- {name} 的 RULER 分档结果中，{levels}。",
            f"- {name} 在数学留出集有 {a['truncated']}/{a['n']} 题触及生成上限。"
            f"仅取首个明确数字标记时有 {a['first_correct']} 题匹配，其中 {a['first_only']} 题按主协议不匹配。"
            f"{a['given_the_function']} 题另起一行生成了 Given the function。"
        ])
    if "regression_paired" in summary:
        for task, record in summary["regression_paired"]["tasks"].items():
            warning = "，超过 2 个百分点的回归警戒线" if record["delta_pp"] < -2 else ""
            contents.append(f"- {task} 相对 R2 变化 {record['delta_pp']:+.2f} 个百分点，"
                            f"95% 区间 [{record['ci95_pp'][0]:+.2f}, {record['ci95_pp'][1]:+.2f}]{warning}。")
    contents.extend(["", "首个明确标记包括 ####、boxed 和 fbox。该诊断只匹配标记后的首个数字前缀，不求表达式的值。另起一行的英文片段只能识别一种常见续写。"
                     "末数可能来自续写的新题，数学主分同时反映了格式、停止行为和推理能力。事后诊断不参与选型或主结论。"
                     "RULER 分档只报告点估计，跨长度题目有关联。汇总置信区间见 [JSON](regression/summary.json)。",
                     "各域输入、参考和实生成节省量均需达到原版的 90%。"
                     "R1 是适配权重绕过压缩，R3 是匹配更新预算的追加监督微调。",
                     "仅使用贪心单次生成。以开发集选择检查点和策略，正式评测只进行锁定后的比较。"])
    (root / "README.md").write_text("\n".join(contents)+"\n")


def diagnostic_notes(root, record):
    """Put mechanistic evidence next to dev outcomes, before opening the test split."""
    dev = json.loads((root / "dev/summary.json").read_text())
    marks = json.loads((root / "dev/math_markers.json").read_text())
    items = ["R2", record["R3"], *record["best_epochs"]]
    content = [
        "# 开发集结果与误差分析", "",
        f"主模型 {record['C0']}，门控候选 {record['C2']}，锁定方案 {record['selected']}。"
        "各组先按数学与代码分域压缩约束筛选，再按两项等权分数排名。",
        "", "[全部轮次](../dev/summary.md) · [质量与输出节省](../dev/pareto.svg) · [模型选择记录](../selection.json)",
        "", "## 给定相同文本前缀时的预测", "",
        "| 检查点 | KL，nat | 与 Phi 首选一致 | 首 ID 命中 | 数学首个显式标记命中 | 数学截断 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    values = {}
    for name in items:
        stats = json.loads((root / f"diagnostics/{name}.json").read_text())["overall"]
        values[name] = stats
        m = marks[name]
        content.append(f"| [{name}]({name}.json) | {stats['kl']:.4f} | {stats['top1_agreement']:.2%} | "
                       f"{stats['greedy_first_accuracy']:.2%} | {m['first_correct']}/{m['n']} | "
                       f"{m['truncated']}/{m['n']} |")
    content += ["", "KL 和首选一致使用按首 ID 汇总的概率。首 ID 命中使用原生单元贪心。"
                "首个显式标记命中来自自由生成，缺标记计未命中，仅供诊断。",
                "", "## 词内后续内容与高风险区域", "",
                "第 2–4 位仅统计首 ID 与参考相同的贪心输出。按区域则统计与区域重叠的全部已预测 ID。"
                "仅覆盖参考路径上的预测点，区域间可能有重叠。各格为不匹配率。",
                "", "| 检查点 | 第 2 位 | 第 3 位 | 第 4 位 | 运算符邻域 | 标识符 | 缩进 |",
                "|---|---:|---:|---:|---:|---:|---:|"]
    for name, stats in values.items():
        rates = [stats["offsets"].get(str(k), {}).get("error_rate_given_correct_first") for k in (2, 3, 4)]
        rates += [stats["regions"].get(k, {}).get("error_rate") for k in ("math_operator", "identifier", "indentation")]
        content.append(f"| {name} | " + " | ".join("—" if x is None else f"{x:.2%}" for x in rates) + " |")
    content += ["", "## 选择性拆分", "",
                "C0 沿用锁定前的主模型。C1 依照开发集观测到的 C2 拆分率作独立随机决策。",
                "", "| 策略 | 拆分数 | 机会数 | 综合分 | 压缩达标 |", "|---|---:|---:|---:|---|"]
    for name in [record["C0"], "C1", record["C2"]]:
        s = dev["metrics"][name]
        gate = s.get("gate", {})
        content.append(f"| {name} | {gate.get('splits', 0)} | {gate.get('opportunities', '—')} | "
                       f"{s['score']:.2%} | {'是' if s['preserves_savings'] else '否'} |")
    content += ["", "开发集用于模型选择，组间差异需要独立测试确认。"]
    (root / "diagnostics/README.md").write_text("\n".join(content)+"\n")
