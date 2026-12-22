"""Audit legacy MATH-500 scoring and verify against the unmodified LaTeX answer."""

import hashlib
import json
from collections import Counter
from importlib.metadata import version

from quality import data
from quality.evaluation import atomic, fingerprint

from .eval_data import P0, asset


def delimited(gold, text):
    """Parse the same normalized Minerva reference as math, never as plain prose."""
    from math_verify import parse, verify

    return bool(verify(parse(f"${gold}$"), parse(text)))


def checked(minerva, solution, text):
    """Keep the final boxed reference intact. Never parse the reasoning as the gold."""
    from math_verify import LatexExtractionConfig, parse, verify

    # Minerva's normalizer can turn \infty into \iny and '3, 5, 7' into '357'.
    box = minerva["last_boxed_only_string"](solution)
    if not box:
        raise ValueError("Missing boxed MATH reference")
    raw = minerva["remove_boxed"](box)
    gold = parse(
        f"${raw}$",
        extraction_config=[LatexExtractionConfig()],
        fallback_mode="no_fallback",
    )
    if not gold:
        raise ValueError(f"Unparseable MATH reference {raw!r}")
    # A malformed final answer must not fall back to an earlier calculation.
    actual = parse(text, fallback_mode="no_fallback", extraction_mode="first_match")
    return bool(actual and verify(gold, actual))


def audit(output, cases):
    from .evaluate import Scorer

    scorer = Scorer()
    records = []
    for case in cases:
        if case["task"] not in P0:
            continue
        record = dict(
            id=case["id"], task=case["task"], **scorer.score(case, case["answer"])
        )
        if case["task"] == "math500":
            record["delimited"] = delimited(case["gold"], case["answer"])
        records.append(record)
    counts = {}
    for task in P0:
        group = [r for r in records if r["task"] == task]
        counts[task] = {"n": len(group), "correct": sum(r["correct"] for r in group)}
        if task == "math500":
            counts[task]["delimited"] = sum(r["delimited"] for r in group)
            counts[task]["math_checked"] = sum(r["math_checked"] for r in group)
        else:
            counts[task]["wasi"] = dict(Counter(r["program_status"] for r in group))
        print(task, counts[task], flush=True)
    atomic(
        output / "references.json",
        {
            "counts": counts,
            "rows": records,
            "version": version("math-verify"),
            "minerva": data.checksum(asset("tasks_minerva_math_utils.py")),
        },
    )


def sensitivity(path, rows, cases):
    """Cache per-answer results independently of the primary evaluation journal."""
    group = [r for r in rows if r["task"] == "math500"]
    key = fingerprint(
        [
            version("math-verify"),
            [
                (
                    r["id"],
                    cases[r["id"]]["gold"],
                    hashlib.sha256(r["text"].encode()).hexdigest(),
                )
                for r in group
            ],
        ]
    )
    saved = json.loads(path.read_text()) if path.exists() else {}
    if saved.get("key") != key:
        predictions = {
            r["id"]: delimited(cases[r["id"]]["gold"], r["text"]) for r in group
        }
        saved = {"key": key, "predictions": predictions}
        atomic(path, saved)
    return saved["predictions"]
