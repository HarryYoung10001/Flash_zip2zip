"""Pair only identical prompts. Keep the local retrieval benchmark separate."""

from functools import lru_cache
from statistics import mean

import numpy as np

from quality.evaluation import atomic
from quality.report import check_pair
from recovery.eval_report import WEIGHTS, interval
from recovery.validation import stats
from recovery.validation.data import read
from recovery.validation.efficiency import markdown as efficiency_table
from recovery.validation.matrix import OUT as HISTORY

from .jobs import OUT
from .matrix import CONTROLS, label

LENGTHS = (4096, 8192, 16384, 32768)
ANCHOR = "42/B/E9-BC"


@lru_cache(maxsize=64)
def rows(root, name, suite):
    return stats.rows(name, suite, root)


def retrieval(items):
    def rates(group):
        return {
            field: 100 * mean(r[field] for r in group)
            for field in ("correct", "unique_number")
        }

    result = {}
    levels = {str(n): [r for r in items if r["length"] == n] for n in LENGTHS}
    levels["8K-32K"] = [r for r in items if r["length"] > 4096]
    for length, group in levels.items():
        for keys in (1, 4):
            part = [r for r in group if r["keys"] == keys]
            if len(part) != (300 if length == "8K-32K" else 100):
                raise ValueError(f"Incomplete retrieval stratum {length}/{keys}")
            result[f"{length}/{keys}"] = rates(part)
        result[length] = rates(group)
    return result


def long_rows(root, name):
    if (root / "eval" / name / "long" / "done.json").is_file():
        return rows(root, name, "long")
    return None


def check_retrieval_pair(current, reference):
    check_pair(current, reference)
    strata = {r["id"]: (r["length"], r["keys"]) for r in reference}
    if any(strata[r["id"]] != (r["length"], r["keys"]) for r in current):
        raise ValueError("Mismatched retrieval lengths or key counts")


def long_checks(current, control, anchor):
    """Keep the paired control and independently protect every length against BC."""
    checks, deltas = {}, {}
    rates = retrieval(current)
    for name, reference in (("control", control), (ANCHOR, anchor)):
        if reference is None:
            checks[name] = False
            deltas[name] = None
            continue
        check_retrieval_pair(current, reference)
        baseline = retrieval(reference)
        diff = deltas[name] = {}
        for length in LENGTHS:
            k = str(length)
            ref = baseline[k]["unique_number"]
            diff[k] = rates[k]["unique_number"] - ref
            # Preserve the original control keys. An empty anchor is not evidence.
            if name == "control":
                checks[k] = diff[k] >= -2 - 1e-10
            else:
                checks[f"{name}/{k}"] = ref > 0 and diff[k] >= -2 - 1e-10
    return {"checks": checks, "unique_delta_pp": deltas, "passed": all(checks.values())}


def apply_long_checks(item, decision):
    # This can also run on an old comparison saved before the BC guard existed.
    if item.get("retrieval"):
        for key in item["retrieval"]["checks"]:
            item["checks"].pop(key, None)
    item["retrieval"] = decision
    if decision is None:
        item["promising"] = False
        return
    item["checks"].update(decision["checks"])
    item["promising"] = all(item["checks"].values())


def comparison_pair(root, key):
    if key == "E9":
        return root.parent / "B", "E9-BB"
    return root, label(CONTROLS[key], "C")


def retrieval_audit():
    """Read only completed retrieval journals, including during an unfinished run."""
    controls = {
        ANCHOR: (OUT / "42/B", "E9-BC"),
        "42/B/E9-BB": (OUT / "42/B", "E9-BB"),
        "validation/E3-C": (HISTORY, "E3-C"),
        "42/C/R0": (OUT / "42/C", "R0"),
    }
    scores, decisions = {}, {}
    anchor = long_rows(*controls[ANCHOR])
    for key, (path, name) in controls.items():
        items = long_rows(path, name)
        if items is not None:
            if anchor is not None:
                check_retrieval_pair(items, anchor)
            scores[key] = retrieval(items)
    for root in sorted(OUT.glob("[0-9]*/C")):
        for key in ("E9", *CONTROLS):
            name = label(key, "C")
            items = long_rows(root, name)
            if items is None:
                continue
            tag = f"{root.parent.name}/C/{name}"
            scores[tag] = retrieval(items)
            path, ref = comparison_pair(root, key)
            decision = long_checks(items, long_rows(path, ref), anchor)
            decisions[tag] = dict(decision, control=ref)
    return {"scores": scores, "decisions": decisions}


def retrieval_markdown(audit):
    yield "## 本地长文检索复核"
    yield ""
    yield "各格为命中率 / 唯一正确数字率（%）。每个长度的单针和四键各 100 题。"
    yield "每档合并后的唯一正确数字率相对原配对对照和固定的 42/B/E9-BC 均最多下降 2 个百分点。历史 E3-C 与原始 Phi 仅作参照。"
    if ANCHOR not in audit["scores"]:
        yield "缺少完整的 E9-BC 长文基线，暂不能通过验收。"
    yield ""
    yield "|组别|键数|4K|8K|16K|32K|8K–32K|长文验收|"
    yield "|---|---|---:|---:|---:|---:|---:|---|"
    for name, results in audit["scores"].items():
        decision = audit["decisions"].get(name)
        verdict = "参照"
        if decision:
            failed = []
            for key, diff in decision["unique_delta_pp"].items():
                name_ref = decision["control"] if key == "control" else "E9-BC"
                if diff is None:
                    failed.append(f"缺少 {name_ref}")
                    continue
                dropped = [
                    f"{int(k) // 1024}K"
                    for k in diff
                    if not decision["checks"][k if key == "control" else f"{key}/{k}"]
                ]
                if dropped:
                    failed.append(f"{name_ref}（{'、'.join(dropped)}）")
            verdict = "通过" if not failed else "未通过 " + "、".join(failed)
        for suffix in ("/1", "/4", ""):
            keys = [f"{n}{suffix}" for n in (*LENGTHS, "8K-32K")]
            cells = [
                f"{results[k]['correct']:.2f} / {results[k]['unique_number']:.2f}"
                for k in keys
            ]
            yield f"|{name}|{suffix[1:] or '合计'}|{'|'.join(cells)}|{'' if suffix else verdict}|"


def gain(score, math):
    return (score >= 2 - 1e-10 and math >= -2) or (math >= 2 and score >= -1e-10)


def compare(root, name, other, ref, full=True):
    a, b = rows(root, name, "main"), rows(other, ref, "main")
    new, old = stats.summarize(a), stats.summarize(b)
    delta = stats.paired(a, b)
    repeat = name.startswith("E7-")
    result = stats.primary(
        new, old, stats.summarize(rows(root, "R2", "main")), delta, repeat
    )
    checks = result["checks"]
    math = delta["math500"]["delta_pp"]
    score = delta["score"]["delta_pp"]
    checks["math"] = math >= (-1 if repeat else -2)
    checks["score"] = gain(score, math)
    result.pop("target")
    result.update(
        screened=all(checks.values()),
        main=delta,
        score_gain=score,
        cost=sum(t["units"] for t in new["tasks"].values())
        / max(1, sum(t["correct"] for t in new["tasks"].values())),
    )
    if full:
        result["regression"] = stats.paired(
            rows(root, name, "regression"), rows(other, ref, "regression")
        )
        checks["ifeval"] = result["regression"]["ifeval"]["delta_pp"] >= -2
        x, y = rows(root, name, "long"), rows(other, ref, "long")
        result["long"] = stats.paired(x, y)
        apply_long_checks(result, long_checks(x, y, long_rows(OUT / "42/B", "E9-BC")))
    return result


def recovery(r0, bb, bc, cc):
    return {
        "training_effect": cc - bc,
        "net": cc - bb,
        "remaining": r0 - cc,
        "recovered_pct": 100 * (cc - bb) / (r0 - bb) if r0 > bb else None,
        "outcome": "net gain"
        if cc > bb
        else "switch recovery only"
        if cc > bc
        else "no recovery",
    }


def seed_intervals(key):
    """Average across seeds first, resample the same questions across seeds."""
    rng = np.random.default_rng(42)
    inputs = []
    for seed in ("42", "43", "44"):
        root = OUT / seed / "C"
        current = rows(root, label(key, "C"), "main")
        old = rows(*comparison_pair(root, key), "main")
        stats.check_pair(current, old)
        if inputs:
            stats.check_pair(current, inputs[0][0])
        inputs.append((current, old))
    draws = {}
    for task in WEIGHTS:
        changes = np.mean(
            [
                [
                    int(a["correct"]) - int(b["correct"])
                    for a, b in zip(x, y, strict=True)
                    if a["task"] == task
                ]
                for x, y in inputs
            ],
            axis=0,
        )
        values, counts = np.unique(changes, return_counts=True)
        draws[task] = (
            100
            * (
                rng.multinomial(len(changes), counts / len(changes), size=10000)
                @ values
            )
            / len(changes)
        )
    draws["score"] = sum(weight * draws[k] for k, weight in WEIGHTS.items())
    return {k: interval(v) for k, v in draws.items()}


def stable(runs, intervals=None):
    if len(runs) != 3 or not intervals:
        return False
    if not all(r.get("retrieval") and r["retrieval"]["passed"] for r in runs):
        return False
    scores = [r["score_gain"] for r in runs]
    maths = [r["math_gain"] for r in runs]
    return (
        all(all(v for k, v in r["checks"].items() if k != "score") for r in runs)
        and gain(mean(scores), mean(maths))
        and (
            (min(scores) > 0 and mean(scores) >= 2 and intervals["score"][0] > 0)
            or (
                min(maths) > 0
                and mean(maths) >= 2
                and mean(scores) >= 0
                and intervals["math500"][0] > 0
            )
        )
    )


def report():
    result = {"runs": {}, "comparisons": {}, "interactions": {}}
    for done in sorted(OUT.glob("[0-9]*/[BC]/eval/*/*/done.json")):
        root = done.parents[3]
        name, suite = done.parents[1].name, done.parent.name
        key = f"{root.parent.name}/{root.name}/{name}"
        items = rows(root, name, suite)
        summary = stats.summarize(items)
        if suite == "long":
            summary["retrieval"] = retrieval(items)
        result["runs"].setdefault(key, {})[suite] = summary
    runs = result["runs"]
    stats.check_main_protocols(runs)
    scores = {k: v["main"]["score"] for k, v in runs.items() if "main" in v}
    core = ["42/C/R0", "42/B/E9-BB", "42/B/E9-BC", "42/C/E9-CC"]
    if all(k in scores for k in core):
        result["E9"] = recovery(*(scores[k] for k in core))
        if "42/B/R2" in scores:
            result["E9"]["BB_minus_R2"] = scores[core[1]] - scores["42/B/R2"]
        result["CC_minus_BC"] = {
            suite: stats.paired(
                rows(OUT / "42/C", "E9-CC", suite), rows(OUT / "42/B", "E9-BC", suite)
            )
            for suite in ("main", "long")
            if suite in runs[core[2]] and suite in runs[core[3]]
        }
        eligible = {
            k: v
            for k, v in scores.items()
            if k.startswith("42/C/") and k.split("/")[-1] in CONTROLS
        }
        if eligible:
            best = max(eligible, key=eligible.get)
            result["best_E10_by_score"] = {
                "name": best,
                "remaining": scores[core[0]] - scores[best],
            }
    audit = result["retrieval_audit"] = retrieval_audit()
    for path in OUT.glob("[0-9]*/comparisons.json"):
        seed = path.parent.name
        comparisons = result["comparisons"][seed] = read(path)
        # Old comparison snapshots predate the BC check. Revalidate in memory only.
        for key, item in comparisons.items():
            if "promising" in item:
                tag = f"{seed}/C/{label(key, 'C')}"
                apply_long_checks(item, audit["decisions"].get(tag))
    history = read(OUT / "history.json") if (OUT / "history.json").exists() else {}
    for name, base in CONTROLS.items():
        diffs = {}
        for mode in "BC":
            prefix = f"42/{mode}/"
            k, ref = prefix + name, prefix + label(base, mode)
            if k in scores and ref in scores:
                diffs[mode] = scores[k] - scores[ref]
        if len(diffs) == 2:
            sources = (name, base)
            if name.startswith("E7"):
                sources = (base,)
            cross = any(
                "path"
                in history.get(k.split("-")[0] if k.endswith(("000",)) else k, {})
                for k in sources
            )
            result["interactions"][name] = dict(
                diffs, I=diffs["C"] - diffs["B"], cross_version=cross
            )
    result["stable"] = {}
    for name in result["comparisons"].get("42", {}):
        trials = [x[name] for x in result["comparisons"].values() if name in x]
        if len(trials) == 3:
            bounds = seed_intervals(name)
            result.setdefault("mean_ci95", {})[name] = bounds
            result["stable"][name] = stable(trials, bounds)
    result["heldout_pairs"] = {}
    for key, results in runs.items():
        if "heldout" not in results or key.split("/")[1] != "C":
            continue
        seed, _, name = key.split("/")
        root = OUT / seed / "C"
        if name == "E9-CC":
            old, ref = root.parent / "B", "E9-BB"
        elif name in CONTROLS:
            old, ref = root, label(CONTROLS[name], "C")
        else:
            continue
        if "heldout" in runs.get(f"{seed}/{old.name}/{ref}", {}):
            result["heldout_pairs"][key] = stats.paired(
                rows(root, name, "heldout"), rows(old, ref, "heldout")
            )
    atomic(OUT / "report.json", result)
    lines = [
        "# LongRoPE 实验",
        "",
        "本地单针与四键检索单独统计。跨版本交互仅作探索。",
        "",
        "E9 每步 16 个相同窗口。不同卡数的梯度归约顺序可能造成浮点差异，实际卡数见训练日志。",
        "",
        "|模型|综合分|",
        "|---|---:|",
        *[f"|{k}|{v:.3f}|" for k, v in scores.items()],
    ]
    if "E9" in result:
        e = result["E9"]
        lines += [
            "",
            f"CC 相对 BC 提升 {e['training_effect']:.3f} 分，相对 BB 提升 {e['net']:.3f} 分。距 Phi 还有 {e['remaining']:.3f} 分。",
        ]
        if e["recovered_pct"] is not None:
            lines.append(f"差距恢复比例为 {e['recovered_pct']:.2f}%。")
    if "best_E10_by_score" in result:
        best = result["best_E10_by_score"]
        lines.append(
            f"预设 E10 候选中综合分最高的方案为 {best['name']}，距 Phi {best['remaining']:.3f} 分。中间对照检查点单列，不参与该排名。"
        )
    for name, item in result["interactions"].items():
        tag = "跨版本" if item["cross_version"] else "同版本"
        lines += [
            "",
            f"{name}（{tag}）在 B 下收益 {item['B']:.3f}，在 C 下收益 {item['C']:.3f}，交互差 {item['I']:.3f}。",
        ]
    lines.extend(["", *retrieval_markdown(audit), ""])
    for name, item in result["comparisons"].get("42", {}).items():
        verdict = (
            "稳定有效"
            if result["stable"].get(name)
            else "有潜力，待复核"
            if item.get("promising")
            else "未晋级"
        )
        lines.append(f"- {name} {verdict}")
    for line in efficiency_table(
        {k: runs[k]["main"] for k in scores}, tasks=("math500",)
    ):
        if not (line.startswith("|") and lines[-1].startswith("|")):
            lines.append("")
        lines.append(line)
    lines += ["", "E11 仅保留设计，须根据完整回归与多种子结果决定是否投入。"]
    (OUT / "report.md").write_text("\n".join(lines) + "\n")
    return result


if __name__ == "__main__":
    print("\n".join(retrieval_markdown(retrieval_audit())))
