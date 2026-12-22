"""Paired uncertainty, threshold checks and selection before opening the holdout."""

import json
import math
from collections import Counter, defaultdict

import numpy as np

from quality import storage
from quality.report import check_pair as check_prompts
from recovery import eval_report as historical
from recovery.eval_data import P0, PPL

from .matrix import OUT


def long_name(name):
    return name[:2] + "-C" if name in ("R2-B", "E2-B", "E3-B", "E1-B") else name


def rows(name, suite, root=OUT):
    return read_rows(root / "eval" / name / suite, suite)


def read_rows(directory, suite):
    from quality.evaluation import EOS

    if not (directory / "done.json").is_file():
        raise ValueError(f"Incomplete {directory}")
    settings = directory / "settings.json"
    info = json.loads(settings.read_bytes()) if settings.is_file() else {}
    if info.get("suite", suite) != suite:
        raise ValueError(f"Unexpected suite in {directory}")
    protocol = {
        "protocol": info.get("protocol", 2),
        "rescore_protocol": info.get("rescore_protocol"),
        **historical.batch_settings(info),
    }
    if protocol["refill_batches"] > 1 and suite not in ("main", "off"):
        raise ValueError(f"Unexpected refill_batches in {directory}")
    items = []
    for r in storage.entries(directory / "rows"):
        # Share the journal settings in memory. Keep persisted rows untouched.
        r["_protocol"] = protocol
        if r["task"] not in PPL:
            # Early journals omitted this flag outside RULER. Derive it in memory
            # before removing token arrays so old and new runs can be paired.
            ids = r["emitted_ids"]
            r.setdefault("first_eos", bool(ids and ids[0] in EOS))
            for part in ("emitted", "expanded"):
                if (
                    len(r.pop(part + "_ids"))
                    != r["output_" + ("units" if part == "emitted" else "base")]
                ):
                    raise ValueError("Broken token counts")
        items.append(r)
    expected = {
        "dev": 256,
        "main": 1164,
        "long": 800,
        "regression": 4241,
        "off": 1164,
        "heldout": 1024,
    }
    if len(items) != expected[suite] or len({r["id"] for r in items}) != len(items):
        raise ValueError(f"Incomplete or duplicate {directory}")
    return sorted(items, key=lambda r: r["id"])


def check_protocols(*protocols):
    for p in protocols[1:]:
        if p != protocols[0]:
            raise ValueError(f"Different evaluation protocols {protocols[0]} vs {p}")


def journal_protocol(items):
    if items:
        first = items[0].get("_protocol")
        if any(r.get("_protocol") != first for r in items):
            raise ValueError("Mixed evaluation protocols within one journal")
        return first


def check_main_protocols(runs):
    # Ranking and comparisons of aggregate scores can bypass paired().
    check_protocols(
        *(
            summary.get("protocol")
            for suites in runs.values()
            for suite, summary in suites.items()
            if suite in ("main", "off")
        )
    )


def check_pair(current, previous, *, compare_batching=False):
    check_prompts(current, previous)
    a, b = journal_protocol(current), journal_protocol(previous)
    if compare_batching and a and b:
        for key in ("protocol", "rescore_protocol"):
            check_protocols(a[key], b[key])
    else:
        check_protocols(a, b)


def grouped(items):
    groups = defaultdict(list)
    for r in items:
        task = r["task"]
        groups[task].append(r)
        if task == "ruler":
            groups[f"ruler/{r['length']}/{r['keys']}"].append(r)
        if task.startswith(("heldout_", "dev_")):
            groups[task + "/" + r["source"].split("/")[-1]].append(r)
    return groups


FIELDS = (
    "correct",
    "delimited",
    "truncated",
    "high_repeat",
    "first_eos",
    "unique_number",
    "repeated",
    "exact_copy",
    "continued",
    "strict",
    "math_checked",
)


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def completed(row):
    """A nonempty answer that reached a stop without a high repetition flag."""
    return (
        not row["truncated"]
        and not row["high_repeat"]
        and not row.get("first_eos")
        and ("text" not in row or bool(row["text"].strip()))
    )


def compression(group, part="output"):
    """Fraction of expanded positions saved. Aggregate counts before dividing."""
    base = sum(r[part + "_base"] for r in group)
    units = sum(r[part + "_units"] for r in group)
    return {
        "n": len(group),
        "base": base,
        "units": units,
        "saved": base - units,
        "saving_rate": ratio(base - units, base),
    }


def efficiency(group, seconds, *, whole_batches, replay_static):
    output = compression(group)
    complete = [r for r in group if completed(r)]
    good = sum(r["correct"] for r in complete)
    metrics = {
        "input": compression(group, "input"),
        "output": output,
        "completed": compression(complete),
        "correct": compression([r for r in group if r["correct"]]),
        "completed_correct": good,
        # Charge failed, looping and truncated generations to the cost as well.
        "seconds_per_completed_correct": ratio(seconds, good),
        "units_per_completed_correct": ratio(output["units"], good),
        "requests_per_second": ratio(len(group), seconds),
        "base_tokens_per_second": ratio(output["base"], seconds),
        "units_per_second": ratio(output["units"], seconds),
    }
    if all("reference_base" in r and "reference_units" in r for r in group):
        metrics["reference"] = compression(group, "reference")
    for key in ("truncated", "high_repeat"):
        subset = compression([r for r in group if r[key]])
        subset["unit_share"] = ratio(subset["units"], output["units"])
        subset["saved_share"] = ratio(subset["saved"], output["saved"])
        metrics[key] = subset
    if replay_static:
        # Original main/off protocol groups prompts by task, length and ID.
        # This is a static counterfactual on a fixed trajectory, even for new runs.
        ordered = sorted(group, key=lambda r: (r["input_base"], r["id"]))
        batches = (ordered[i : i + 32] for i in range(0, len(group), 32))
        slots = sum(len(b) * max(r["output_units"] for r in b) for b in batches)
        metrics["static_b32_replay"] = {
            "slots": slots,
            "utilization": ratio(output["units"], slots),
        }
    if whole_batches:
        if all(r.get("batch_slots") is not None for r in group):
            slots = math.fsum(r["batch_slots"] for r in group)
            metrics["batch_slots"] = slots
            metrics["slot_utilization"] = ratio(output["units"], slots)
        if all(r.get("peak_allocated_bytes") is not None for r in group):
            metrics["peak_allocated_bytes"] = max(
                r["peak_allocated_bytes"] for r in group
            )
        if all(
            r.get("batch_id") is not None and r.get("batch_seconds") is not None
            for r in group
        ):
            durations = {r["batch_id"]: r["batch_seconds"] for r in group}
            # A partial-batch resume can leave multiple timings for one batch.
            if all(durations[r["batch_id"]] == r["batch_seconds"] for r in group):
                metrics["batches"] = len(durations)
                metrics["p95_batch_seconds"] = float(
                    np.quantile(list(durations.values()), 0.95)
                )
    return metrics


def common_output(group, old):
    pairs = [
        (r, old[r["id"]]) for r in group if completed(r) and completed(old[r["id"]])
    ]
    a = compression([r for r, _ in pairs])
    b = compression([r for _, r in pairs])
    return {
        "candidate": a,
        "baseline": b,
        "delta_pp": 100 * (a["saving_rate"] - b["saving_rate"])
        if a["base"] and b["base"]
        else None,
    }


def summarize(items):
    tasks = {}
    for task, group in grouped(items).items():
        n = len(group)
        t = tasks[task] = {"n": n, "seconds": sum(r["seconds"] for r in group)}
        if task in PPL:
            t["byte_ppl"] = math.exp(
                sum(r["nll"] for r in group) / sum(r["bytes"] for r in group)
            )
            continue
        for field in FIELDS:
            if all(r.get(field) is not None for r in group):
                t[field] = sum(bool(r[field]) for r in group)
        units = t["units"] = sum(r["output_units"] for r in group)
        t.update(
            rate=100 * t["correct"] / n,
            units_per_correct=units / t["correct"] if t["correct"] else None,
            seconds_per_correct=t["seconds"] / t["correct"] if t["correct"] else None,
            repetition=sum(r["repetition"] for r in group) / n,
            efficiency=efficiency(
                group,
                t["seconds"],
                whole_batches="/" not in task,
                replay_static=task in P0,
            ),
            saved={
                part: sum(r[part + "_base"] - r[part + "_units"] for r in group)
                for part in ("input", "output")
            },
        )
        if "program_status" in group[0]:
            t["programs"] = Counter(r["program_status"] for r in group)
        if "eligible" in group[0]:
            t["interventions"] = sum(r["interventions"] for r in group)
            t["eligible"] = sum(r["eligible"] for r in group)
    result = {"tasks": tasks}
    if protocol := journal_protocol(items):
        result["protocol"] = protocol
    if all(k in tasks for k in P0):
        s = historical.summary([r for r in items if r["task"] in P0])
        result.update(score=s["score_pct"], savings=s["savings"])
    return result


def paired(current, previous, repeats=10000, *, compare_batching=False):
    check_pair(current, previous, compare_batching=compare_batching)
    old = {r["id"]: r for r in previous}
    if len(old) != len(previous):
        raise ValueError("Duplicate paired IDs")
    rng = np.random.default_rng(42)
    checked_rng = np.random.default_rng(42)
    result = {}
    score = np.zeros(repeats)
    for task, group in sorted(grouped(current).items()):
        if task in PPL:
            nll, base, size = np.array(
                [(r["nll"], old[r["id"]]["nll"], r["bytes"]) for r in group]
            ).T

            def diff(idx, a=nll, b=base, c=size):
                denom = c[idx].sum(-1)
                return np.exp(a[idx].sum(-1) / denom) - np.exp(b[idx].sum(-1) / denom)

            samples = np.concatenate(
                [
                    diff(
                        rng.integers(
                            len(group), size=(min(128, repeats - i), len(group))
                        )
                    )
                    for i in range(0, repeats, 128)
                ]
            )
            result[task] = {
                "delta_ppl": float(diff(slice(None))),
                "ci95_ppl": historical.interval(samples),
            }
            continue
        for field in FIELDS:
            if field != "correct" and not all(
                r.get(field) is not None and old[r["id"]].get(field) is not None
                for r in group
            ):
                continue
            delta = [int(r[field]) - int(old[r["id"]][field]) for r in group]
            n, gain, loss = len(delta), delta.count(1), delta.count(-1)
            # Multinomial counts are exactly the bootstrap of paired {-1,0,1} differences.
            # Extra scoring diagnostics must not change the original score CI.
            generator = checked_rng if field == "math_checked" else rng
            draws = generator.multinomial(
                n, [gain / n, loss / n, 1 - (gain + loss) / n], size=repeats
            )
            draw = 100 * (draws[:, 0] - draws[:, 1]) / n
            key = task if field == "correct" else task + "/" + field
            result[key] = {
                "delta_pp": 100 * (gain - loss) / n,
                "gains": gain,
                "losses": loss,
                "ci95_pp": historical.interval(draw),
            }
            if key in historical.WEIGHTS:
                score += historical.WEIGHTS[key] * draw
        if task in P0 and "output_units" in group[0]:
            result[task]["common_completed_output"] = common_output(group, old)
    if all(k in result for k in P0):
        result["score"] = {
            "delta_pp": sum(
                w * result[k]["delta_pp"] for k, w in historical.WEIGHTS.items()
            ),
            "ci95_pp": historical.interval(score),
        }
    return result


def primary(current, baseline, r2, changes, repeat=False):
    check_protocols(*(s.get("protocol") for s in (current, baseline, r2)))
    savings = {}
    for domain in historical.DOMAINS:
        for part in historical.PARTS:
            gain = current["savings"][domain][part]["saved"]
            ref = r2["savings"][domain][part]["saved"]
            savings[domain + "/" + part] = gain / ref if ref else None
    math_gain = changes["math500"]["delta_pp"]
    high = baseline["tasks"]["math500"]["high_repeat"]
    drop = 1 - current["tasks"]["math500"]["high_repeat"] / high if high else None
    checks = {
        "math": math_gain >= 2,
        "humaneval": changes["humaneval"]["delta_pp"] >= -2,
        "mbpp": changes["mbpp"]["delta_pp"] >= -2,
        "score": changes["score"]["delta_pp"] >= -1e-10,
        "compression": all(v is not None and v >= 0.9 for v in savings.values()),
    }
    if repeat:
        checks["math"] = math_gain >= -1
        checks["repeat"] = drop is not None and drop >= 0.3 - 1e-10
    return {
        "checks": checks,
        "retention": savings,
        "math_gain": math_gain,
        "target": math_gain >= 4,
        "high_repeat_reduction": drop,
        "screened": all(checks.values()),
    }


def decision(screen, changes, baseline, repeat):
    checks = dict(screen["checks"])
    floor = []
    for key, t in baseline["tasks"].items():
        if key == "ifeval" or key.startswith("ruler/") or key == "ruler":
            if key.startswith("ruler") and t["correct"] == 0:
                floor.append(key)
            else:
                checks[key] = changes[key]["delta_pp"] >= -2
    if "ifeval" not in checks or "ruler" not in baseline["tasks"]:
        raise ValueError("Missing regression evidence")
    key = "math500/high_repeat" if repeat else "math500"
    lo, hi = changes[key]["ci95_pp"]
    status = (
        "stop"
        if not all(checks.values())
        else "promising"
        if lo <= 0 <= hi
        else "advance"
    )
    return {"checks": checks, "floor": floor, "status": status}


def choose_strength(base, root=OUT):
    stats = {i: summarize(rows(f"E7-{base}-{i}", "dev", root))["tasks"] for i in (2, 4)}

    def ranking(i):
        m, c = stats[i]["dev_math"], stats[i]["dev_code"]
        return m["correct"], -m["high_repeat"], c["correct"], -i

    return {"strength": max(stats, key=ranking), "dev": stats}


def freeze_winner(direction, baseline, names):
    ref = rows(baseline, "main")
    r2 = summarize(rows("R2-B", "main"))
    results = {}
    for name in names:
        current = rows(name, "main")
        changes = paired(current, ref)
        result = primary(
            summarize(current), summarize(ref), r2, changes, direction.startswith("E7")
        )
        result["score_gain"] = changes["score"]["delta_pp"]
        results[name] = result

    def rank(k):
        r = results[k]
        return (
            r["screened"],
            r["math_gain"],
            r["score_gain"],
            r["high_repeat_reduction"] or 0,
        )

    return {"winner": max(names, key=rank), "baseline": baseline, "screen": results}
