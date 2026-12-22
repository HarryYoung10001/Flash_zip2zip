"""Check the boundary intervention on entirely free, compressed generations."""
import json

from . import data
from .answer_stop import find_stop
from .continuation_intervention import examples, train
from .continuation_probe import CASES, ROOT
from .evaluation import atomic, fingerprint, generate, load
from .scoring import math_score


def run(condition, cases):
    model, tok, cfg = load("R1", "cuda")
    lm = model.base_model
    lm.requires_grad_(False)
    rows = examples(tok, data._jsonl(ROOT / "boundaries/pairs.jsonl"), 256)
    result = dict(condition=condition, train_digest=fingerprint(rows), test_digest=fingerprint(cases))
    if condition != "original":
        target = tok.eos_token_id if condition == "eos" else 13
        result["loss"] = train(lm, cfg, rows, target, 8)
    responses = []
    for i in range(0, len(cases), 32):
        group = cases[i:i + 32]
        batch = [{k: r[k] for k in ["prompt", "task", "id"]} for r in group]
        output = generate(model, tok, cfg, batch, "R2", 512, compact=False)
        for r, c in zip(output, group, strict=True):
            assert r["id"] == c["id"]
            r.update(math_score(c["answer"], r["text"]))
            r["given"] = "\nGiven the function" in r["text"]
            r["boxed"] = "\\boxed{" in r["text"]
            responses.append(r)
        print(condition, len(responses), flush=True)
    result["summary"] = {key: sum(r[key] for r in responses)
                         for key in ["given", "truncated", "correct", "boxed", "strict"]}
    print(condition, result["summary"], flush=True)
    result["responses"] = responses
    atomic(ROOT / "free" / f"{condition}.json", result)


def summarize(cases):
    # These two openers were identified by inspecting this set. The count is
    # diagnostic only. Other tasks and prompts can have other continuations.
    result = {}
    for condition in ("original", "newline", "eos"):
        record = json.loads((ROOT / "free" / f"{condition}.json").read_text())
        assert record["test_digest"] == fingerprint(cases)
        fixed = json.loads((ROOT / "intervention" / f"R1-{condition}.json").read_text())
        assert record["train_digest"] == fixed["train_digest"]
        assert record.get("loss") == fixed.get("loss")
        counts = dict(record["summary"], new_question=0, early_answer_correct=0,
                      correct_then_continued=0, document_end=0, turn_end=0)
        for row, case in zip(record["responses"], cases, strict=True):
            assert row["id"] == case["id"]
            text = row["text"]
            new = row["given"] or "\nA certain number of bricks" in text
            end = find_stop(text)
            ok = end is not None and math_score(case["answer"], text[:end])["correct"]
            counts["new_question"] += int(new)
            counts["early_answer_correct"] += int(ok)
            counts["correct_then_continued"] += int(ok and new)
            counts["document_end"] += int(row["expanded_ids"][-1] == 32000)
            counts["turn_end"] += int(row["expanded_ids"][-1] == 32007)
        print(condition, counts)
        result[condition] = counts
    atomic(ROOT / "free-summary.json", result)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("condition", choices=["original", "eos", "newline", "summary"])
    args = parser.parse_args()
    cases = [r for r in data._jsonl(CASES) if r["task"] == "gsm8k"][:64]
    if args.condition == "summary":
        summarize(cases)
    else:
        run(args.condition, cases)
