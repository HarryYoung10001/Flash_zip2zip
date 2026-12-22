"""Validate completed runs and measure sensitivity without changing model selection."""
import argparse
import ast
import json
import warnings
from pathlib import Path

from quality import report
from quality.run import digest, verify_selection
from quality.scoring import _program


def validate_trace(row, *, stop_math=False):
    """Check accounting on actual emissions, before truncation for scoring."""
    early = "stop_char" in row
    if early:
        from .answer_stop import find_stop
        if (not stop_math or row["task"] != "gsm8k" or
                not (find_stop(row["text"]) == row["stop_char"] == len(row["text"]))):
            raise ValueError(f"Unexpected early stop for {row['id']}")
    units, expanded = len(row["emitted_ids"]), len(row["expanded_ids"])
    if not (
        0 < units == row["output_units"] <= expanded == row["output_base"] <= 515
        and expanded <= 4 * units
        and row["overshoot"] == max(expanded - 512, 0)
        and 0 < row["input_units"] <= row["input_base"]
        and row["truncated"] == (not early and row["emitted_ids"][-1] not in {32007, 32001, 32000})
        and (expanded >= 512 or not row["truncated"])
    ):
        raise ValueError(f"Invalid token accounting for {row['id']}")
    gate = row.get("gate")
    if gate and not (0 <= gate["splits"] <= gate["opportunities"] <= units
                     and gate["output_base_tokens"] == expanded and gate["output_units"] == units):
        raise ValueError(f"Inconsistent split accounting for {row['id']}")


def mbpp_conflicts(manifest):
    earlier = {f"mbpp/{i}" for i in range(601, 665)}
    ids = set(manifest["splits"]["test"]["ids"])
    pairs = manifest["conflicts"].items()
    return ({b for a, b in pairs if a in earlier and b in ids}
            | {a for a, b in pairs if b in earlier and a in ids})


def saved_positions(rows):
    """Report absolute savings alongside rates. Free-running outputs can differ in length."""
    result = {}
    for domain, tasks in (("math", {"gsm8k"}), ("code", {"mbpp", "humaneval"})):
        group = [row for row in rows if row["task"] in tasks]
        result[domain] = {
            part: sum(row[part + "_base"] - row[part + "_units"] for row in group)
            for part in ("input", "reference", "output")
        }
    return result


def code_diagnostics(rows, cases):
    """Check the same text passed to WASI without running any candidate code."""
    result = {}
    for task in ("mbpp", "humaneval"):
        sample = [r for r in rows if r["task"] == task]
        malformed = 0
        for row in sample:
            body, _ = _program(cases[row["id"]], row["text"])
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", SyntaxWarning)
                try:
                    ast.parse(body)
                except (SyntaxError, ValueError):
                    malformed += 1
        result[task] = dict(n=len(sample), syntax_errors=malformed, truncated=sum(r["truncated"] for r in sample))
    return result


def audit(root, data):
    result = json.loads((root / "final.json").read_text())
    selection = json.loads((root / "selection.json").read_text())
    if selection != result["selection"]:
        raise ValueError("Final report does not match the locked selection")
    verify_selection(root, selection)
    manifest = json.loads((data / "manifest.json").read_text())
    locked = json.loads(Path(__file__).with_name("splits.lock.json").read_text())
    for name, item in locked.items():
        if digest(data / (name + ".jsonl")) != item["sha256"]:
            raise ValueError(f"Split differs from the committed protocol: {name}")
    excluded = mbpp_conflicts(manifest)
    output = {"excluded_mbpp": sorted(excluded), "traces": {}, "sensitivity": {}}
    complete_humaneval = {"R2": [], "candidate": []}
    for split in ("test", "regression", "history"):
        cases = {r["id"]: r for r in map(json.loads, (data / (split + ".jsonl")).read_text().splitlines())}
        baseline = report.read_run(root / split / "R2", cases)
        reduced = {}
        for policy, saved in result[split].items():
            rows = report.read_run(root / split / policy, cases)
            report.check_pair(rows, baseline)
            for row in rows:
                validate_trace(row)
            output["traces"][f"{split}/{policy}"] = len(rows)
            now = report.summarize(rows)
            if policy in complete_humaneval:
                complete_humaneval[policy].extend(r for r in rows if r["task"] == "humaneval")
            if split == "regression" and policy == "candidate":
                if report.paired(rows, baseline) != result["regression_paired"]:
                    raise ValueError("Regression results differ")
            if split == "test":
                if report.paired(rows, baseline) != result["paired"][policy]:
                    raise ValueError(f"Paired test results differ for {policy}")
                if policy == "candidate":
                    ce = report.read_run(root / "test/R3", cases)
                    if report.paired(rows, ce) != result["versus_ce"]:
                        raise ValueError("CE comparison differs")
                now["preserves_savings"] = report.admissible(now, result["test"]["R2"])
                if policy in ("R2", "candidate"):
                    reduced[policy] = [r for r in rows if r["id"] not in excluded]
                    math = [r for r in rows if r["task"] == "gsm8k"]
                    output["sensitivity"][policy] = dict(
                        mbpp_without_matches=report.summarize(reduced[policy])["tasks"]["mbpp"],
                        math_markers=report.marked_summary(math, cases),
                        code=code_diagnostics(rows, cases),
                        saved_positions=saved_positions(rows),
                    )
            if now != saved:
                raise ValueError(f"Summary disagrees with per-question records: {split}/{policy}")
        if reduced:
            output["paired_without_matches"] = report.paired(reduced["candidate"], reduced["R2"])
    for name, rows in complete_humaneval.items():
        if len({r["id"] for r in rows}) != 164:
            raise ValueError("Incomplete HumanEval history")
        if report.summarize(rows)["tasks"]["humaneval"] != result["humaneval_164"][name]:
            raise ValueError(f"HumanEval results differ for {name}")
    verdict = report.verdict("candidate", result["test"], result["paired"], result["regression_paired"]["tasks"])
    if not selection["dev_improved"]:
        verdict = "开发集未通过，正式结果仅作负对照"
    if verdict != result["conclusion"]:
        raise ValueError("Conclusion differs")
    report.save(root / "audit.json", output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("outputs/quality"))
    parser.add_argument("--data", type=Path, default=Path("data/quality/splits"))
    args = parser.parse_args()
    checks = audit(args.output, args.data)
    print(f"Verified {sum(checks['traces'].values())} traces. See {args.output / 'audit.json'}")
