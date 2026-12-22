"""Explore moving a public Python stub across the chat boundary, without duplicating it."""
import argparse
import json
from pathlib import Path

from . import report, transfer
from .alternatives import Options
from .audit import code_diagnostics, saved_positions
from .evaluation import DEFAULT_MODEL_DIR, AutoTokenizer, base_ids, fingerprint, render
from .scoring import Scorer

INSTRUCTION = "Complete the Python function. Return only the continuation with its original indentation.\n\n"
ARMS = {"base": Options(), "medium": Options(dynamic_bonus=1.), "bonus": Options(dynamic_bonus=1.5)}


def prefill(tok, stub):
    return render(tok, INSTRUCTION) + stub


def complete(tok, stub, row, budget=512):
    """Decode in context. A new SentencePiece string loses the first space of the body."""
    prompt = base_ids(tok, prefill(tok, stub))
    if fingerprint(prompt) != row["prompt_hash"]:
        raise ValueError("Continuation prefix does not match generation")
    def decode(ids):
        return tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    head = decode(prompt)
    full = decode(prompt + row["expanded_ids"][:budget])
    if not full.startswith(head):
        raise ValueError("Unexpected non-prefix decoding")
    return stub + full[len(head):]


def decode_and_score(tok, rows, cases, scorer):
    scored = []
    for row in rows:
        case = cases[row["id"]]
        text = complete(tok, case["prefix"], row)
        scored.append(dict(row, text=text, **scorer.score(case, text)))
    return scored


def prepare(tok, split, root):
    source = transfer.DEV.with_name(split + ".jsonl")
    lock = json.loads(Path(__file__).with_name("splits.lock.json").read_text())
    if transfer.digest(source) != lock[split]["sha256"]:
        raise ValueError(f"Unexpected {split} samples")
    cases = {r["id"]: r for r in map(json.loads, source.read_text().splitlines())}
    changed = {}
    for key, row in cases.items():
        if row["task"] != "humaneval":
            continue
        if row["prompt"] != INSTRUCTION + row["prefix"]:
            raise ValueError(f"Unrecognized public prefix for {key}")
        prompt = prefill(tok, row["prefix"])
        full = base_ids(tok, prompt + row["answer"] + "<|end|>")
        ids = base_ids(tok, prompt)
        if ids != full[:len(ids)]:
            raise ValueError(f"Unstable prefill boundary for {key}")
        changed[key] = dict(row, template=False, prompt=prompt)
    dest = root / "sources" / f"continuation-{split}.jsonl"
    dest.parent.mkdir(parents=True, exist_ok=True)
    content = "".join(json.dumps(c, ensure_ascii=False) + "\n" for c in changed.values())
    if dest.exists() and dest.read_text() != content:
        raise ValueError("Continuation input drift")
    if not dest.exists():
        dest.write_text(content)
    return dest, cases, changed


def compare(tok, cases, changed, before, after):
    # Check both actual prompts and normalize the pairing key only after a successful check.
    base = {r["id"]: r for r in before}
    adjusted = []
    for r in after:
        key = r["id"]
        if (base[key]["prompt_hash"] != fingerprint(base_ids(tok, render(tok, cases[key]["prompt"])))
                or r["prompt_hash"] != fingerprint(base_ids(tok, changed[key]["prompt"]))):
            raise ValueError("Mismatched prefill or user prompt")
        adjusted.append(dict(r, prompt_hash=base[key]["prompt_hash"]))
    def metrics(rows):
        stats = report.summarize(rows)["tasks"]["humaneval"]
        stats.update(code_diagnostics(rows, cases)["humaneval"])
        stats["saved_positions"] = saved_positions(rows)["code"]
        stats["units"] = {k: sum(r[k] for r in rows) for k in ("input_units", "output_units")}
        return stats
    return dict(base=metrics(before), prefill=metrics(after),
                versus_base=report.paired(adjusted, before)["tasks"]["humaneval"])


def run(root, gpus, score_only, arm="base"):
    tok = AutoTokenizer.from_pretrained(DEFAULT_MODEL_DIR, local_files_only=True)
    inputs = {s: prepare(tok, s, root) for s in ("test", "history")}
    jobs = [job for s, (path, _, subset) in inputs.items()
            for job in transfer.jobs(root, "continuation-" + s, path, [arm], (len(subset)+31)//32, 32, arms=ARMS)]
    if jobs and not score_only:
        transfer.Pool(root, gpus).execute(jobs)
    results = {"isolated_decode": {}, "dynamic_bonus": ARMS[arm].dynamic_bonus}
    scorer = Scorer()
    prior, proposed, isolated, original, prefilled = [], [], [], {}, {}
    for split, (path, cases, changed) in inputs.items():
        old = report.read_run(Path("outputs/quality") / split / "R2", cases)
        before = [r for r in old if r["id"] in changed]
        raw = transfer.checked(root, "continuation-" + split, arm, path, 32, arms=ARMS)[1]
        after = decode_and_score(tok, raw, changed, scorer)
        results["isolated_decode"][split] = compare(tok, cases, changed, before, raw)
        results[split] = compare(tok, cases, changed, before, after)
        prior.extend(before)
        proposed.extend(after)
        isolated.extend(raw)
        original.update(cases)
        prefilled.update(changed)
    if len(prefilled) != 164:
        raise ValueError("Expected the full public HumanEval set")
    results["all"] = compare(tok, original, prefilled, prior, proposed)
    results["isolated_decode"]["all"] = compare(tok, original, prefilled, prior, isolated)
    report.save(root / ("continuation.json" if arm == "base" else f"continuation-{arm}.json"), results)
    print(results["all"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=transfer.ROOT)
    parser.add_argument("--gpus", default="auto")
    parser.add_argument("--score-only", action="store_true")
    parser.add_argument("--arm", choices=ARMS, default="base", help="Dynamic logits: base +0, medium +1, bonus +1.5")
    run(**vars(parser.parse_args()))
