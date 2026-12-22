"""Paired, batch-one Phi controls on the frozen recovery prompts."""

import argparse
import fcntl
import json
import os
import statistics
from contextlib import closing
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

import torch

from quality import evaluation, storage
from speculative_decoding.eval_tiered_dict_spec_gsm import COUNT_FIELDS, metrics
from speculative_decoding.tiered_dict_spec import (
    Phi35SpeculativeEngine,
    TieredDraftIndex,
)

from . import eval_data, eval_report, evaluate, setup

TASKS = ("humaneval", "mbpp", "math500", "gsm8k")
GREEDY, SPEC = "R0-greedy", "R0-spec"
MODE, K = "tiered_lzw_ngram", 5
BUDGETS = {t: evaluate.EMITTED.get(t, 512) for t in TASKS}
ROOT = evaluate.OUTPUT / "speculative"


def workload(tok, limit):
    """Find shared IDs across the entire task before selecting any pilot subset."""
    records = evaluate.cases()
    groups = {}
    for task in TASKS:
        cases = [c for c in records if c["task"] == task]
        prompts = [evaluation.base_ids(tok, c["prompt"]) for c in cases]
        if len(cases) != eval_data.COUNTS[task]:
            raise ValueError(f"Missing cases for {task}")
        prefix = os.path.commonprefix(prompts)
        if not prefix:
            raise ValueError(f"No common prefix for {task}")
        for case, ids in zip(cases, prompts, strict=True):
            if (
                evaluation.fingerprint(ids) != case["prompt_hash"]
                or len(ids) != case["input_base"]
                or len(ids) + BUDGETS[task] > 4096
            ):
                raise ValueError(f"Unexpected input for {case['id']}")
        groups[task] = (prefix, list(zip(cases[:limit], prompts[:limit], strict=True)))
    return groups


def prior_rows(root, name, cases):
    """Read existing evaluations without updating their journals or scoring caches."""
    folder = root / name
    settings = json.loads((folder / "settings.json").read_text())
    if (
        settings["arm"] != name
        or settings["dataset"] != evaluate.LOCK
        or settings["protocol"] != 1
        or settings["phi"] != str(evaluation.PHI.resolve())
    ):
        raise ValueError(f"Incompatible recovery run {name}")
    rows = {}
    for row in storage.entries(folder / "rows"):
        key = row["id"]
        if key not in cases:
            continue
        case = cases[key]
        if (
            key in rows
            or row["task"] != case["task"]
            or row["prompt_hash"] != case["prompt_hash"]
            or row["input_base"] != case["input_base"]
            or not isinstance(row["correct"], bool)
        ):
            raise ValueError(f"Duplicate or mismatched {name} result for {key}")
        rows[key] = row
    if rows.keys() != cases.keys():
        raise ValueError(f"Incomplete {name} results")
    return rows, settings


def replay_request(index, suffix, ids, budget):
    """Replay an observed R0 trajectory. Only append tokens after proposing."""
    if not 0 < len(ids) <= budget or any(t in evaluation.EOS for t in ids[:-1]):
        raise ValueError("Invalid R0 trajectory")
    request = index.new_request(suffix)
    request.append(ids[:1])
    offset = 1
    forwards = hits = proposed = accepted = private = 0
    while offset < len(ids):
        proposal = request.propose()
        tokens = proposal.tokens[: budget - offset - 1]
        matched = 0
        for candidate, actual in zip(tokens, ids[offset : offset + len(tokens)], strict=False):
            if candidate != actual:
                break
            matched += 1
        # An observed EOS or text stop may fall inside the accepted block.
        block = ids[offset : offset + matched + 1]
        request.append(block)
        offset += len(block)
        forwards += 1
        if tokens:
            hits += 1
            proposed += len(tokens)
            accepted += matched
            private += proposal.source == "private"
    return metrics(len(ids), forwards, hits, proposed, accepted, private, hits - private)


def totals(rows):
    return metrics(*(sum(r[k] for r in rows) for k in COUNT_FIELDS), cases=len(rows))


def replay(root, groups, cfg):
    cases = {c["id"]: c for _, pairs in groups.values() for c, _ in pairs}
    rows, settings = prior_rows(evaluate.OUTPUT / "full", "R0", cases)
    report = {"source": settings, "mode": MODE, "draft_k": K, "budgets": BUDGETS, "tasks": {}}
    for task, (prefix, pairs) in groups.items():
        index = TieredDraftIndex(prefix, mode=MODE, draft_k=K, compression=cfg)
        counts = []
        for case, prompt in pairs:
            row = rows[case["id"]]
            ids = row["expanded_ids"]
            if ids != row["emitted_ids"] or len(ids) != row["output_base"]:
                raise ValueError(f"Invalid R0 trace for {row['id']}")
            counts.append(replay_request(index, prompt[len(prefix) :], ids, BUDGETS[task]))
        report["tasks"][task] = dict(n=len(pairs), prefix_tokens=len(prefix), **totals(counts))
    tasks = report["tasks"].values()
    greedy = sum(t["generated_tokens"] for t in tasks)
    speculative = sum(t["n"] + t["decode_forwards"] for t in tasks)
    report["estimated_forwards"] = {
        "greedy": greedy,
        "speculative": speculative,
        "reduction": 1 - speculative / greedy,
    }
    evaluation.atomic(root / "replay.json", report)
    print(json.dumps(report["tasks"], indent=2))


def decode(engine, tok, task, prompt, draft):
    stop = evaluate.StopStrings(tok, evaluate.STOPS[task]) if task in evaluate.STOPS else None
    result = engine.generate(prompt, max_new_tokens=BUDGETS[task], use_draft=draft, stop_check=stop)
    start = perf_counter()
    ids = list(result.generated_ids)
    row = {
        "task": task,
        "expanded_ids": ids,
        "output_base": len(ids),
        "output_units": len(ids),
        "truncated": result.stop_char is None and ids[-1] not in evaluation.EOS,
    }
    if result.stop_char is not None:
        row["stop_char"] = result.stop_char
    if task in evaluate.EMITTED:
        evaluate.finish_reply(tok, row, stop)
    else:
        row["text"] = tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
    row.update(
        e2e_s=result.total_s + (perf_counter() - start),
        ttft_ms=result.ttft_ms,
        generated_tokens=len(ids),
        **{k: getattr(result, k) for k in COUNT_FIELDS[1:]},
    )
    return row


def run_pairs(groups, tok, model, cfg, scorer, folder, done):
    with closing(storage.Journal(folder / "rows", 0)) as journal:
        for task, (prefix, pairs) in groups.items():
            if all(case["id"] in done for case, _ in pairs):
                continue
            engine = Phi35SpeculativeEngine(
                model, prefix, compression=cfg, mode=MODE, draft_k=K, stop_ids=evaluation.EOS
            )
            for draft in (False, True):
                engine.generate(pairs[0][1], max_new_tokens=8, use_draft=draft)
            for i, (case, prompt) in enumerate(pairs):
                if case["id"] in done:
                    continue
                pair = {"id": case["id"], "task": task, "prompt_hash": case["prompt_hash"]}
                # Alternate order. Finish both requests before running the scorer.
                for name in (SPEC, GREEDY) if i % 2 else (GREEDY, SPEC):
                    pair[name] = decode(engine, tok, task, prompt, name == SPEC)
                for name in (GREEDY, SPEC):
                    row = pair[name]
                    row.update(scorer.score(case, row["text"]))
                journal.append(pair)
                if i % 20 == 0 or i + 1 == len(pairs):
                    print(f"{task} paired {i + 1}/{len(pairs)}", flush=True)
            del engine


def read_pairs(folder, cases):
    pairs = {}
    for pair in storage.entries(folder / "rows"):
        key = pair["id"]
        if (
            key not in cases
            or key in pairs
            or pair["prompt_hash"] != cases[key]["prompt_hash"]
            or pair["task"] != cases[key]["task"]
        ):
            raise ValueError(f"Duplicate or unexpected pair {key}")
        for name in (GREEDY, SPEC):
            row = pair[name]
            ids = row["expanded_ids"]
            lengths = (row["generated_tokens"], row["output_base"], row["output_units"])
            if (
                row["task"] != pair["task"]
                or not isinstance(row["correct"], bool)
                or not 0 < len(ids) <= BUDGETS[row["task"]]
                or any(n != len(ids) for n in lengths)
                or not 0 < row["ttft_ms"] / 1000 <= row["e2e_s"] < float("inf")
                or any(t in evaluation.EOS for t in ids[:-1])
                or row["proposed_tokens"] > K * row["draft_steps"]
                or (name == GREEDY and (row["draft_steps"] or row["decode_forwards"] != len(ids) - 1))
            ):
                raise ValueError(f"Invalid {name} trace for {key}")
            totals([row])
        pairs[key] = pair
    return pairs


def comparison(pairs, cases):
    if cases.keys() != pairs.keys():
        raise ValueError("Incomplete speculative comparison")
    rows, summary = {}, {}
    for name in (GREEDY, SPEC):
        rows[name] = []
        for key, case in cases.items():
            base = case["input_base"]
            row = dict(
                pairs[key][name], id=key, prompt_hash=case["prompt_hash"], input_units=base, input_base=base
            )
            if case["task"] in eval_data.P0:
                row.update(reference_units=case["reference_base"], reference_base=case["reference_base"])
            rows[name].append(row)
        summary[name] = eval_report.summary(rows[name])
        for task, group in eval_report.groups(rows[name]).items():
            summary[name]["tasks"][task].update(
                e2e_s=sum(r["e2e_s"] for r in group),
                median_ttft_ms=statistics.median(r["ttft_ms"] for r in group),
                **totals(group),
            )
    change = eval_report.paired(rows[SPEC], rows[GREEDY])
    for task, group in eval_report.groups(rows[SPEC]).items():
        exact = sum(r["expanded_ids"] == pairs[r["id"]][GREEDY]["expanded_ids"] for r in group)
        speedup = summary[GREEDY]["tasks"][task]["e2e_s"] / summary[SPEC]["tasks"][task]["e2e_s"]
        change["tasks"][task].update(
            token_exact_cases=exact, token_exact_rate=exact / len(group), speedup=speedup
        )
    return {"summary": summary, "paired": change}, rows[SPEC]


def report(folder, settings, pairs, cases, baseline_root):
    result, speculative = comparison(pairs, cases)
    result.update(settings=settings, recovery_quality={})
    for name in ("R0", "R2", "E1", "E2", "E3"):
        if storage.count(baseline_root / name / "rows") != sum(eval_data.COUNTS.values()):
            continue
        prior, metadata = prior_rows(baseline_root, name, cases)
        result["recovery_quality"][f"{SPEC}_vs_{name}"] = dict(
            reference=metadata, **eval_report.paired(speculative, list(prior.values()))
        )
    evaluation.atomic(folder / "report.json", result)
    print(json.dumps(result["paired"], indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("replay", "run", "report"))
    parser.add_argument("--limit", type=int, help="Pilot cases per task, isolated from the full run")
    parser.add_argument("--output", type=Path, default=ROOT)
    args = parser.parse_args()
    if args.limit is not None and (args.limit < 1 or args.action == "replay"):
        parser.error("--limit must be positive and applies only to run and report")
    tok, cfg = eval_data.tokenizer_config()
    groups = workload(tok, args.limit)
    if args.action == "replay":
        replay(args.output, groups, cfg)
        return

    folder = args.output / (f"pilot-{args.limit}" if args.limit else "full")
    folder.mkdir(parents=True, exist_ok=True)
    cases = {c["id"]: c for _, samples in groups.values() for c, _ in samples}
    with (folder / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        file = folder / "settings.json"
        settings = {
            "dataset": evaluate.LOCK,
            "protocol": 1,
            "mode": MODE,
            "draft_k": K,
            "budgets": BUDGETS,
            "prefix_tokens": {t: len(p) for t, (p, _) in groups.items()},
            "phi": setup.LOCK["models"]["microsoft/Phi-3.5-mini-instruct"]["revision"],
            "zip": setup.LOCK["models"]["epfl-dlab/zip2zip-pp-Phi-3.5-mini-instruct"]["revision"],
            "batch": 1,
            "dtype": "bf16",
            "backend": "eager",
            "device": "cuda",
            "limit": args.limit,
        }
        saved = json.loads(file.read_text()) if file.exists() else {}
        if args.action == "run":
            settings.update(
                gpu=torch.cuda.get_device_name(),
                torch=str(torch.__version__),
                transformers=version("transformers"),
                compression=version("zip2zip-compression"),
            )
            if file.exists() and settings != saved:
                raise ValueError("Stale speculative settings")
        elif not settings.items() <= saved.items():
            raise ValueError("Missing or incompatible speculative settings")
        pairs = read_pairs(folder, cases)
        if pairs and not saved:
            raise ValueError("Missing settings for existing results")
        if args.action == "run" and len(pairs) < len(cases):
            setup.verify_models()
            evaluation.atomic(file, settings)
            model, tok, cfg = evaluation.load("R0", "cuda", backend="eager")
            run_pairs(groups, tok, model, cfg, evaluate.Scorer(), folder, set(pairs))
            pairs = read_pairs(folder, cases)
            saved = settings
        report(folder, saved, pairs, cases, evaluate.OUTPUT / "full")


if __name__ == "__main__":
    main()
