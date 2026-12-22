"""Paired, post hoc evaluation of a static Python correction, with an extra holdout."""
import argparse
import hashlib
import json
from pathlib import Path

from . import report, transfer
from .answer_stop import find_stop
from .audit import saved_positions
from .extra_reserve import RESERVE_SHA256
from .loop_case import repair
from .scoring import Scorer


def score_repair(rows, cases, scorer):
    """Reuse the score for unchanged replies. Never feed a test or reference to repair()."""
    patched, changes = [], []
    for row in rows:
        case = cases[row["id"]]
        if row["task"] not in ("mbpp", "humaneval") or row["task"] != case["task"]:
            raise ValueError("Expected matching Python tasks")
        text = repair(row["text"], case.get("prefix", ""))
        new = row
        if text != row["text"]:
            new = dict(row, text=text, **scorer.score(case, text))
            changes.append(dict(id=row["id"], before=row["program_status"], after=new["program_status"],
                                sha256=hashlib.sha256(text.encode()).hexdigest()))
        patched.append(new)
    return patched, changes


def replay(rows, cases, patched, scorer):
    """Format already completed R2 replies. Charge the whole original generation."""
    by_id = {r["id"]: r for r in patched}
    output = []
    for row in rows:
        if row["task"] != "gsm8k":
            output.append(by_id[row["id"]])
            continue
        text = row["text"]
        end = find_stop(text)
        if end is not None:
            text = text[:end]
            row = dict(row, text=text, **scorer.score(cases[row["id"]], text))
        output.append(row)
    before, after = report.summarize(rows), report.summarize(output)
    if (after["savings"] != before["savings"] or saved_positions(rows) != saved_positions(output)):
        raise ValueError("Replaying a cached answer must not change token counts")
    return dict(metrics=after, saved_positions=saved_positions(output), versus_base=report.paired(output, rows))


def study(root, gpus, score_only=False):
    files = transfer.datasets()
    reserve = transfer.INPUT / "reserve.jsonl"
    if transfer.digest(reserve) != RESERVE_SHA256:
        raise ValueError("Reserve split drift")
    if not score_only:
        jobs = list(transfer.jobs(root, "reserve", reserve, ["base", "fence"], 1, 16))
        if jobs:
            transfer.Pool(root, gpus).execute(jobs)
    scorer = Scorer()
    results = {"method_sha256": transfer.digest(Path(__file__).with_name("loop_case.py")),
               "reserve_sha256": RESERVE_SHA256, "splits": {}, "cached_replay": {}}
    files["reserve"] = reserve
    for split in ("dev", "fresh", "reuse", "external", "reserve"):
        path = files[split]
        originals = {r["id"]: r for r in map(json.loads, path.read_text().splitlines())}
        cases = {k: r for k, r in originals.items() if r["task"] in ("mbpp", "humaneval")}
        batch = 32 if split == "reuse" else 16
        arms = {}
        for name in ("base", "fence"):
            folder, source = split, path
            if name == "fence" and split in ("reuse", "fresh"):
                folder = f"{split}-code"
                source = transfer.source(root, split, path, "code")
            rows = transfer.checked(root, folder, name, source, batch)[1]
            if name == "base":
                baseline = rows
            rows = [r for r in rows if r["id"] in cases]
            arms[name] = transfer.combine({"code": rows}, cases)
        out = {}
        for name, rows in arms.items():
            patched, changes = score_repair(rows, cases, scorer)
            if name == "base" and split in ("fresh", "reuse"):
                results["cached_replay"][split] = replay(baseline, originals, patched, scorer)
            out[name] = dict(before=report.summarize(rows), after=report.summarize(patched),
                             changed=changes, versus_same=report.paired(patched, rows),
                             versus_base=transfer.pair(patched, arms["base"], transfer.ARMS[name], cases))
            print(split, name, len(changes), "edits", out[name]["versus_same"]["tasks"], flush=True)
        results["splits"][split] = out
    report.save(root / "repair.json", results)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=transfer.ROOT)
    parser.add_argument("--gpus", default="auto")
    parser.add_argument("--score-only", action="store_true")
    study(**vars(parser.parse_args()))
