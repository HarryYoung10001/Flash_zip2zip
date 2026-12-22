"""Regrade a completed validation or LongRoPE suite in a new directory, on CPU."""

import argparse
import json
from collections import Counter
from contextlib import closing
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

from quality import evaluation, storage

from . import eval_data, evaluate
from .validation import bench
from .validation.data import read


def regrade(rows, records, tok, scorer):
    """Only rerun the two affected scorers. Keep the original IDs and generation costs."""
    expected = {case["id"]: case for case in records}
    if len(expected) != len(records):
        raise ValueError("Duplicate source cases")
    counts = Counter()
    stop = evaluate.StopStrings(tok, evaluate.STOPS["math500"])
    for row in rows:
        case = expected.pop(row["id"], None)
        if (
            not case
            or case["task"] != row["task"]
            or case["prompt_hash"] != row["prompt_hash"]
            or len(row["expanded_ids"]) != row["output_base"]
            or len(row["emitted_ids"]) != row["output_units"]
        ):
            raise ValueError(f"Duplicate or mismatched row {row['id']}")
        if case["task"] == "math500":
            # Verify that the saved text used for scoring includes exactly the
            # original stop policy, rather than scoring any post-stop tokens.
            saved = row["text"]
            evaluate.finish_reply(tok, row, stop)
            if saved != row["text"]:
                raise ValueError(f"Math text differs from IDs for {row['id']}")
            row["math_checked"] = scorer.math_checked(case, saved)
            counts["math_n"] += 1
            counts["math_legacy"] += row["correct"]
            counts["math_checked"] += row["math_checked"]
        elif case["task"].endswith("_code") and case["source"].endswith("/complete"):
            row["legacy_correct"] = row["correct"]
            row["legacy_program_status"] = row["program_status"]
            bench.score(scorer, case, row, tok=tok)
            counts["complete_n"] += 1
            counts["complete_legacy"] += row["legacy_correct"]
            counts["complete_correct"] += row["correct"]
            counts["syntax_legacy"] += row["legacy_program_status"] == "syntax"
            counts["syntax_corrected"] += row["program_status"] == "syntax"
    if expected:
        raise ValueError("Incomplete prediction journal")
    return dict(counts)


def rescore(source, output, data=None):
    if output.exists() or source.resolve() in output.resolve().parents:
        raise ValueError("Use a new output directory outside the source suite")
    if not (source / "done.json").is_file():
        raise ValueError("Only completed suites can be rescored")
    done, settings = read(source / "done.json"), read(source / "settings.json")
    suite = settings["suite"]
    if suite not in ("main", "off", "dev", "heldout") or "rescored_from" in settings:
        raise ValueError("Expected an original main, off, dev or heldout suite")
    if data is None and suite in ("dev", "heldout"):
        data = next(
            (
                p / "data"
                for p in source.parents
                if (p / "data" / f"{suite}.jsonl").is_file()
            ),
            None,
        )
        if data is None:
            raise ValueError("Provide the matching frozen --data directory")
    records = bench.cases(suite, data)
    if settings["cases"] != evaluation.fingerprint(records) or done["n"] != len(
        records
    ):
        raise ValueError("Case fingerprint or count mismatch")
    rows = list(storage.entries(source / "rows"))
    tok, _ = eval_data.tokenizer_config()
    counts = regrade(rows, records, tok, evaluate.Scorer())
    settings.update(
        rescored_from=str(source.resolve()),
        rescore_protocol=2,
        math_verify=version("math-verify"),
        wasmtime=version("wasmtime"),
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        stage = Path(tmp) / "suite"
        with closing(storage.Journal(stage / "rows", 0)) as journal:
            for row in rows:
                journal.append(row)
        evaluation.atomic(stage / "settings.json", settings)
        evaluation.atomic(stage / "done.json", dict(done, rescored=counts))
        stage.rename(output)
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "source", type=Path, help="Completed suite containing done.json"
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="New suite directory"
    )
    parser.add_argument("--data", type=Path, help="Original frozen dev or heldout data")
    print(json.dumps(rescore(**vars(parser.parse_args())), indent=2))
