"""CPU replay of alternate MATH-500 stops on completed static validation journals.

The original calls include one prefill per batch. Counterfactuals keep batch
membership and token prefixes fixed. They predict forward counts, not wall time
or the greedy outputs of a fresh BF16 run. Other tasks remain unchanged.
"""

import argparse
import json
import math
from bisect import bisect_left
from itertools import accumulate
from os.path import commonprefix
from pathlib import Path

from zip2zip_compression import LZWCompressor

from quality import evaluation, storage
from recovery import eval_data, evaluate
from recovery.audit_batch import check_block, read
from recovery.validation import stats


def repeat_end(ids, run):
    """First prefix with run consecutive previously seen overlapping 16-grams."""
    seen = set()
    count = 0
    for end in range(16, len(ids) + 1):
        gram = tuple(ids[end - 16 : end])
        count = count + 1 if gram in seen else 0
        seen.add(gram)
        if count >= run:
            return end
    return len(ids)


def boundaries(row, prompt, codec):
    """Recover every indivisible emission boundary and verify the saved expansion."""
    units, ids = row["emitted_ids"], row["expanded_ids"]
    if codec is None:
        prefix, book = prompt, {}
    else:
        prefix = codec.encode(prompt)[0]
        full, dictionary = codec.decode(prefix + units)
        if full != prompt + ids:
            raise ValueError(f"Codec round trip failed at {row['id']}")
        book = dictionary.to_dict()
    spans = [book.get(u, [u]) for u in units]
    if len(prefix) != row["input_units"] or [v for span in spans for v in span] != ids:
        raise ValueError(f"Wrong emission boundaries at {row['id']}")
    return prefix, list(accumulate(map(len, spans)))


def limits(ids, ends, cap, run):
    """A cap clips visible IDs, a repetition trigger stops after the whole unit."""
    n = ends[bisect_left(ends, repeat_end(ids, run))]
    for name, limit in (
        ("original", len(ids)),
        ("base_cap", cap),
        ("repeat", n),
        ("both", min(n, cap)),
    ):
        visible = min(limit, len(ids))
        yield name, (visible, 1 + bisect_left(ends, visible))


def static_steps(rows, units):
    """Charge each static batch once, including its slowest request."""
    longest = {}
    for row, count in zip(rows, units, strict=True):
        key = row["batch_id"]
        longest[key] = max(longest.get(key, 0), count)
    return sum(longest.values())


def load_static(folder, arm, cases, groups):
    cfg = read(folder / "settings.json")
    if (
        cfg["experiment"]["name"] != arm
        or cfg["suite"] != "main"
        or cfg["compact"] is not False
        or cfg.get("refill_batches", 1) != 1
        or cfg["cases"] != evaluation.fingerprint(cases)
        or read(folder / "done.json")["n"] != len(cases)
    ):
        raise ValueError(f"Expected a complete static main evaluation in {folder}")
    rows = list(storage.entries(folder / "rows"))
    if len(rows) != len(cases):
        raise ValueError(f"Incomplete journal in {folder}")
    offset = 0
    for group in groups:
        block = rows[offset : offset + len(group)]
        check_block(block, group)
        longest = max(r["output_units"] for r in block)
        if any(not r["output_units"] or r["batch_slots"] != longest for r in block):
            raise ValueError(f"Cannot recover batch length for {block[0]['batch_id']}")
        offset += len(group)
    return rows


def original_metrics(rows):
    by_batch = {r["batch_id"]: r for r in rows}
    slots = sum(r["batch_slots"] * r["batch_size"] for r in by_batch.values())
    return {
        "n": len(rows),
        "batches": len(by_batch),
        "seconds": math.fsum(r["batch_seconds"] for r in by_batch.values()),
        "steps": sum(r["batch_slots"] for r in by_batch.values()),
        "slots": slots,
        "output_units": sum(r["output_units"] for r in rows),
        "expanded_ids": sum(r["output_base"] for r in rows),
        "correct": sum(r["correct"] for r in rows),
        "truncated": sum(r["truncated"] for r in rows),
        "high_repeat": sum(r["high_repeat"] for r in rows),
    }


def replay(rows, cases, prompts, codec, tok, scorer, cap, run):
    options = {}
    prefixes = []
    stop = evaluate.StopStrings(tok, evaluate.STOPS["math500"])
    for row in rows:
        key, ids = row["id"], row["expanded_ids"]
        prefix, ends = boundaries(row, prompts[key], codec)
        prefixes.append(prefix)
        cache = {len(ids): row}
        for mode, (visible, units) in limits(ids, ends, cap, run):
            if visible not in cache:
                text = evaluate.decode_after_newline(tok, ids[:visible])
                end = stop.index(text)
                cache[visible] = scorer.score(cases[key], text[:end])
            options.setdefault(mode, []).append((visible, units, cache[visible]))

    results = {}
    for mode, values in options.items():
        changed = [
            {
                "id": r["id"],
                "before": r["output_base"],
                "after": v,
                "truncated_before": r["truncated"],
                "high_repeat_before": r["high_repeat"],
                "correct": [r["correct"], score["correct"]],
                "math_checked": [r["math_checked"], score["math_checked"]],
            }
            for r, (v, _, score) in zip(rows, values, strict=True)
            if r["output_base"] != v
        ]
        results[mode] = {
            "steps": static_steps(rows, (u for _, u, _ in values)),
            "units": sum(u for _, u, _ in values),
            "visible_ids": sum(v for v, _, _ in values),
            "correct": sum(s["correct"] for _, _, s in values),
            "math_checked": sum(s["math_checked"] for _, _, s in values),
            "shortened": len(changed),
            "shortened_truncated": sum(c["truncated_before"] for c in changed),
            "flips": [
                c
                for c in changed
                if any(c[k][0] != c[k][1] for k in ("correct", "math_checked"))
            ],
        }
    return {
        "prompt_units": sum(map(len, prefixes)),
        "shared_prefix_units": len(commonprefix(prefixes)),
        "completed_correct": sum(stats.completed(r) and r["correct"] for r in rows),
        "variants": results,
    }


def audit(root, cap, run):
    from recovery.validation import bench

    if cap < 1 or run < 1:
        raise ValueError("Expected positive base cap and repeat run")
    if not (eval_data.ROOT / "tasks_minerva_math_utils.py").exists():
        raise FileNotFoundError(
            "Offline replay requires the pinned Minerva scoring asset"
        )
    cases = bench.cases("main")
    math_cases = {c["id"]: c for c in cases if c["task"] == "math500"}
    tok, cfg = eval_data.tokenizer_config()
    prompts = {k: evaluation.base_ids(tok, c["prompt"]) for k, c in math_cases.items()}
    if any(
        evaluation.fingerprint(p) != math_cases[k]["prompt_hash"]
        for k, p in prompts.items()
    ):
        raise ValueError("Unexpected MATH prompt tokens")
    scorer = evaluate.Scorer()
    arms = {}
    for arm in ("R0", "R2", "E3"):
        rows = load_static(root / arm / "main", arm, cases, bench.batches(cases, arm))
        tasks = {t: [r for r in rows if r["task"] == t] for t in eval_data.P0}
        original = {t: original_metrics(group) for t, group in tasks.items()}
        codec = None if arm == "R0" else LZWCompressor(**cfg)
        math_run = replay(
            tasks["math500"], math_cases, prompts, codec, tok, scorer, cap, run
        )
        fixed = sum(s["steps"] for t, s in original.items() if t != "math500")
        for result in math_run["variants"].values():
            result["all_steps"] = fixed + result["steps"]
        arms[arm] = {"original": original, "math500": math_run}
    return {"root": str(root), "base_cap": cap, "repeat_run": run, "arms": arms}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, required=True, help="Round results/eval folder"
    )
    parser.add_argument(
        "--output", type=Path, help="Save JSON outside the source journals"
    )
    parser.add_argument("--base-cap", type=int, default=1024)
    parser.add_argument("--repeat-run", type=int, default=192)
    args = parser.parse_args()
    if args.output and args.output.resolve().is_relative_to(args.root.resolve()):
        parser.error("--output must be outside --root")
    result = audit(args.root, args.base_cap, args.repeat_run)
    if args.output:
        evaluation.atomic(args.output, result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
