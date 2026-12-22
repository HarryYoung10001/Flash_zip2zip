"""Frozen per-question comparisons for recovery runs. Percentages are in percentage points."""
import json
import math
import re
from collections import Counter, defaultdict

import numpy as np

from quality import storage
from quality.report import check_pair, save

from .eval_data import COUNTS, P0, PPL
from .eval_math import sensitivity

WEIGHTS = {"math500": .5, "humaneval": .25, "mbpp": .25}
DOMAINS = {"math": ("math500",), "code": ("humaneval", "mbpp")}
PARTS = ("input", "reference", "output")
RULER = ("ruler/4096", "ruler/8192", "ruler/16384", "ruler/32768")
REGRESSION = ("ifeval", "ruler", *RULER)


def batch_settings(settings):
    """Old journals predate both compaction and cross-batch refill."""
    compact = settings.get("compact", False)
    refill = settings.get("refill_batches", 1)
    if (type(compact) is not bool or type(refill) is not int or refill < 1
            or (refill > 1 and not compact)):
        raise ValueError("Invalid compact or refill_batches settings")
    return {"compact": compact, "refill_batches": refill}


def read(path, cases):
    """Validate data and trace lengths before comparing, then discard large token arrays."""
    from .evaluate import EMITTED, LOCK

    settings = json.loads((path / "settings.json").read_text())
    compressed = path.name != "R0" and not path.name.endswith("-off")
    if settings["dataset"] != LOCK or settings["arm"] != path.name or settings["protocol"] != 1:
        raise ValueError(f"Unexpected settings in {path}")
    marker = settings.get("checkpoint")
    if path.name.startswith("E"):
        if not isinstance(marker, str) or not re.fullmatch("[0-9a-f]{64}", marker):
            raise ValueError(f"Missing or invalid candidate checkpoint digest in {path}")
    elif marker is not None:
        raise ValueError(f"Unexpected checkpoint for baseline {path}")
    by_id = {}
    for row in storage.entries(path / "rows"):
        key, task = row["id"], row["task"]
        case = cases[key]
        if key in by_id or task != case["task"] or row["prompt_hash"] != case["prompt_hash"]:
            raise ValueError(f"Duplicate or mismatched case {key}")
        if task in PPL:
            if (row["tokens"] != case["input_base"] or row["bytes"] != case["bytes"]
                    or row["bytes"] <= 0 or row["windows"] != math.ceil(row["tokens"]/1024)
                    or not 0 < row["units"] <= row["tokens"] <= 4 * row["units"]
                    or (not compressed and row["units"] != row["tokens"])
                    or not math.isfinite(row["nll"]) or row["nll"] < 0):
                raise ValueError(f"Invalid perplexity trace {key}")
        else:
            ids, units = row.pop("expanded_ids"), row.pop("emitted_ids")
            cap = EMITTED.get(task, 128 if task == "ruler" else 512)
            if not (0 < len(units) == row["output_units"] <= len(ids) == row["output_base"] <= 4*len(units)
                    and row["input_base"] == case["input_base"] and 0 < row["input_units"] <= row["input_base"]
                    and len(units) <= cap and isinstance(row["correct"], bool)):
                raise ValueError(f"Invalid generation trace {key}")
            if not compressed and (ids != units or row["input_units"] != row["input_base"]):
                raise ValueError(f"Unexpected compression disabled trace {key}")
            if task in EMITTED:
                if len(ids) + row["input_base"] > 4096 or row["overshoot"]:
                    raise ValueError(f"Model position cap exceeded at {key}")
            elif len(ids) > cap+3 or row["overshoot"] != max(0, len(ids)-cap):
                raise ValueError(f"Base-token cap exceeded at {key}")
            if task in P0:
                expected = case["reference_units" if compressed else "reference_base"]
                if row["reference_units"] != expected or row["reference_base"] != case["reference_base"]:
                    raise ValueError(f"Reference changed at {key}")
        by_id[key] = row
    if by_id.keys() != cases.keys():
        raise ValueError(f"Incomplete evaluation in {path} ({len(by_id)}/{len(cases)})")
    rows = [by_id[key] for key in sorted(cases)]
    alt = sensitivity(path / "delimited-gold.json", rows, cases)
    for row in rows:
        row.pop("text", None)
        if row["task"] == "math500":
            row["delimited"] = alt[row["id"]]
    return rows, settings


def groups(rows):
    out = defaultdict(list)
    for row in rows:
        task = row["task"]
        out[task].append(row)
        if task == "ruler":
            out[row["id"].rsplit("/", 1)[0]].append(row)
    return out


def summary(rows):
    tasks, savings = {}, {}
    for name, group in groups(rows).items():
        n = len(group)
        if name in PPL:
            nll = sum(r["nll"] for r in group)
            size = sum(r["bytes"] for r in group)
            tasks[name] = dict(n=n, bytes=size, byte_ppl=math.exp(nll / size), bits_per_byte=nll / size / math.log(2))
            continue
        fields = ("correct", "truncated", "strict", "flexible", "boxed", "continued", "given_the_function",
                  "answered_then_continued", "exact_copy", "delimited", "math_checked")
        stats = {k + "_pct": 100 * sum(r[k] for r in group) / n for k in fields
                 if all(r.get(k) is not None for r in group)}
        if "program_status" in group[0]:
            stats["programs"] = dict(Counter(r["program_status"] for r in group))
        tasks[name] = dict(n=n, correct=sum(r["correct"] for r in group), **stats)
    for domain, subjects in DOMAINS.items():
        sample = [r for r in rows if r["task"] in subjects]
        savings[domain] = {}
        for part in PARTS:
            base = sum(r[part + "_base"] for r in sample)
            units = sum(r[part + "_units"] for r in sample)
            savings[domain][part] = dict(base=base, units=units, saved=base-units)
    score = sum(weight * tasks[name]["correct_pct"] for name, weight in WEIGHTS.items())
    return dict(score_pct=score, tasks=tasks, savings=savings)


def interval(draw):
    return np.quantile(draw, [.025, .975]).tolist()


def paired(rows, ref, repeats=10_000):
    check_pair(rows, ref)
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate IDs in paired comparison")
    old = {r["id"]: r for r in ref}
    rng = np.random.default_rng(42)
    checked_rng = np.random.default_rng(42)
    tasks, combined = {}, np.zeros(repeats)
    for task, group in sorted(groups(rows).items()):
        if task in PPL:
            # Resample documents as pairs. Weight by bytes, as for the point estimate.
            nll, base, size = np.array([(r["nll"], old[r["id"]]["nll"], r["bytes"]) for r in group]).T
            def diff(index):
                denom = size[index].sum(-1)
                return np.exp(nll[index].sum(-1)/denom) - np.exp(base[index].sum(-1)/denom)
            samples = [diff(rng.integers(len(group), size=(min(128, repeats-i), len(group))))
                       for i in range(0, repeats, 128)]
            tasks[task] = dict(delta_ppl=float(diff(slice(None))), ci95_ppl=interval(np.concatenate(samples)))
            continue
        for field in ("correct", "continued", "delimited", "math_checked"):
            if field != "correct" and not all(
                r.get(field) is not None and old[r["id"]].get(field) is not None for r in group
            ):
                continue
            delta = [int(r[field]) - int(old[r["id"]][field]) for r in group]
            n, gains, losses = len(delta), delta.count(1), delta.count(-1)
            generator = checked_rng if field == "math_checked" else rng
            draws = generator.multinomial(n, [gains / n, losses / n, 1 - (gains+losses)/n], size=repeats)
            draw = 100 * (draws[:, 0]-draws[:, 1]) / n
            key = task if field == "correct" else f"{task}/{field}"
            tasks[key] = dict(n=n, gains=gains, losses=losses, delta_pp=100 * sum(delta) / n, ci95_pp=interval(draw))
            combined += WEIGHTS.get(key, 0) * draw
    return dict(tasks=tasks, delta_pp=sum(w * tasks[k]["delta_pp"] for k, w in WEIGHTS.items()),
                ci95_pp=interval(combined))


def verdict(summary, baseline, change):
    retention = {}
    for domain in DOMAINS:
        for part in PARTS:
            current = summary["savings"][domain][part]["saved"]
            previous = baseline["savings"][domain][part]["saved"]
            retention[f"{domain}/{part}"] = dict(retained=current / previous if previous else None,
                                                    passed=10 * current >= 9 * previous)
    floor = [k for k in REGRESSION if not baseline["tasks"][k]["correct"]]
    risks = [k for k in REGRESSION if k not in floor and change["tasks"][k]["delta_pp"] < -2]
    delta = round(change["delta_pp"], 10)
    saved = all(v["passed"] for v in retention.values())
    return dict(retention=retention, compression_pass=saved, improvement_pass=delta >= 2,
                primary_target=delta >= 5, floor=floor, regression_risks=risks,
                accepted=delta >= 2 and saved and not risks)


def report(root, arm, records):
    cases = {r["id"]: r for r in records}
    if Counter(r["task"] for r in records) != COUNTS or len(cases) != len(records):
        raise ValueError("Incomplete source data")
    names = [arm]
    contrasts = []
    if arm.startswith("E"):
        names += [arm + "-off", "R0", "R2", "R2-off"]
        contrasts = [(arm, "R2"), (arm, arm + "-off"), (arm + "-off", "R2-off"),
                     ("R2", "R2-off"), ("R2", "R0")]
        previous = {"E2": "E1", "E3": "E2"}.get(arm)
        if previous and storage.count(root / "full" / previous / "rows") == len(cases):
            names.append(previous)
            contrasts.append((arm, previous))
    rows, settings, stats = {}, {}, {}
    for name in names:
        rows[name], settings[name] = read(root / "full" / name, cases)
        stats[name] = summary(rows[name])
        # Legacy runs used static batches. Reject a changed option on either
        # side, including options added after the reference arm was evaluated.
        left = {**settings[arm], **batch_settings(settings[arm])}
        right = {**settings[name], **batch_settings(settings[name])}
        for key in (left.keys() | right.keys()) - {"arm", "checkpoint"}:
            if key not in left or key not in right or left[key] != right[key]:
                raise ValueError(f"Different settings for {key} in {arm} and {name}")
        if name.endswith("-off") and settings[name]["checkpoint"] != settings[name[:-4]]["checkpoint"]:
            raise ValueError("On/off runs require the same checkpoint")
    changes = {f"{a}_vs_{b}": paired(rows[a], rows[b]) for a, b in contrasts}
    result = dict(settings=settings, summary=stats, changes=changes)
    if contrasts:
        result["acceptance"] = verdict(stats[arm], stats["R2"], changes[f"{arm}_vs_R2"])
    save(root / (arm + ".json"), result)
    print(json.dumps(dict(scores={k: v["score_pct"] for k, v in stats.items()},
                          acceptance=result.get("acceptance")), indent=2))
