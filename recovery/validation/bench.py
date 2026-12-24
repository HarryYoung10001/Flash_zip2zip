"""Resumable CUDA evaluations, with identical prompts and batch membership on replay."""

import argparse
import os
import random
import re
import time
from collections import defaultdict
from itertools import batched
from pathlib import Path

import torch

from quality import data, evaluation, scoring, storage
from recovery import decode_options, eval_data, eval_math, eval_ppl, evaluate, model
from recovery.corpus_verify import final_box, symbolic_match
from recovery.setup import sha256

from .data import read
from .decode import Penalty, repetition
from .matrix import ABLATIONS, DATA, OUT, experiment
from .rope import configure

SUITES = {
    "main": eval_data.P0,
    "off": eval_data.P0,
    "regression": ("ifeval", "gsm8k", "gsm8k_zero", *eval_data.PPL),
}
LONG = "long"
# Only implementations passing the monitored E3 suite may enter evaluation.
VALIDATED_PACKED = ("dense",)


def cases(suite, directory=DATA):
    if suite in SUITES:
        return [r for r in evaluate.cases() if r["task"] in SUITES[suite]]
    if suite == LONG:
        return [
            r
            for n in data.RULER_HASHES
            for k in (1, 4)
            for r in data._jsonl(directory / f"ruler-{n}-{k}.jsonl")
        ]
    if suite not in ("dev", "heldout"):
        raise ValueError(suite)
    tok, _ = eval_data.tokenizer_config()
    result = data._jsonl(directory / (suite + ".jsonl"))
    for r in result:
        ids = evaluation.base_ids(tok, r["prompt"])
        task = "math" if r["id"].startswith("omi/") else "code"
        r.update(
            task=suite + "_" + task,
            input_base=len(ids),
            prompt_hash=evaluation.fingerprint(ids),
        )
    return sorted(result, key=lambda r: (r["task"], r["input_base"], r["id"]))


def batches(records, base, refill_batches=1):
    by_task = defaultdict(list)
    for r in records:
        key = r["task"]
        if key == "ruler":
            key = (r["length"], r["keys"])
        by_task[key].append(r)
    for task, group in by_task.items():
        if isinstance(task, tuple):
            length, _ = task
            size = (
                {4096: 8, 8192: 4, 16384: 2, 32768: 1}
                if base == "R0"
                else {4096: 16, 8192: 8, 16384: 4, 32768: 2}
            )[length]
            if length == 4096:
                # Never let a longer neighbor switch a shorter prompt to long factors.
                near = [r for r in group if r["input_base"] + 131 > 4096]
                yield from batched(near, 1)
                group = [r for r in group if r["input_base"] + 131 <= 4096]
        else:
            size = 1 if task in eval_data.PPL else 8 if task == "ifeval" else 32
            if task in eval_data.P0:
                size *= refill_batches
        yield from batched(group, size)


def score(scorer, case, r, *, legacy=False, tok=None):
    task = case["task"]
    text = r["text"]
    if task.endswith("_math"):
        r.update(
            correct=symbolic_match(case["expected"], final_box(text)),
            source=case["source"],
        )
    elif task.endswith("_code") or task in ("humaneval", "mbpp"):
        if task == "humaneval":
            program = case["prefix"] + text
            tests = f"{case['test']}\ncheck({case['entry_point']})\n"
        elif task == "mbpp":
            program, tests = scoring._program(case, text)
        else:
            r["source"] = case["source"]
            if not legacy and case["source"].endswith("/complete"):
                if not case["prompt"].endswith("\n"):
                    raise ValueError("Expected a newline before the code continuation")
                if tok is None:
                    tok, _ = eval_data.tokenizer_config()
                # A dynamic token may extend past the 512 expanded-ID budget.
                ids = r["expanded_ids"][:512]
                text = r["text"] = evaluate.decode_after_newline(tok, ids)
            content = case["prompt"].split("<|assistant|>\n", 1)[1] + text
            fenced = re.search(
                r"```(?:python|py)?[ \t]*\r?\n(.*?)(?:\n```|\Z)",
                content,
                re.DOTALL | re.IGNORECASE,
            )
            program = fenced[1] if fenced else content
            tests = case["tests"]
        status = scorer.sandbox.run(
            program,
            tests,
            limits=scoring.EXTENDED.get(case["id"], scoring.DEFAULT_LIMITS),
            detailed=True,
        )
        r.update(correct=status == "passed", program_status=status)
    else:
        r.update(scorer.score(case, text))
    if task == "math500":
        r["delimited"] = eval_math.delimited(case["gold"], text)
    if task == "ruler":
        numbers = re.findall(r"\d+", text)
        r.update(
            length=case["length"],
            keys=case["keys"],
            unique_number=set(numbers) == {case["answer"]},
            repeated=len(numbers) > len(set(numbers)),
            first_eos=r["emitted_ids"][0] in evaluation.EOS,
        )
    r["first_eos"] = bool(r["emitted_ids"] and r["emitted_ids"][0] in evaluation.EOS)
    ratio = repetition(r["expanded_ids"])
    r.update(repetition=ratio, high_repeat=ratio > 0.5)


def load(exp, mode):
    if exp.path:
        m = model.load_candidate(exp.path)
        tok, cfg = eval_data.tokenizer_config()
    else:
        m, tok, cfg = evaluation.load(exp.base, "cuda")
    lm = m if exp.base == "R0" else m.base_model
    configure(lm, mode)
    if exp.ablation:
        model.ablate(lm.model, **ABLATIONS[exp.ablation])
    return m, tok, cfg


def batch_protocol(root, requested=None, *, refill_batches=1, suite=None, packed_impl="dense"):
    """Keep existing sweeps on a single scoring and batch protocol across jobs."""
    # LongRoPE seeds and both training modes form a single comparison.
    if root.name in ("B", "C") and root.parent.name.isdigit():
        configs = root.parent.parent.glob("[0-9]*/[BC]/eval/*/*/settings.json")
    else:
        configs = root.glob("eval/*/*/settings.json")
    modes = set()
    for previous in configs:
        saved = read(previous)
        if saved.get("packed_impl", "dense") != packed_impl:
            raise ValueError(f"Different packed implementation in {previous}")
        if "rescored_from" in saved:
            raise ValueError("Use a separate output root for new inference")
        if saved["protocol"] == 2:
            modes.add(None)
        elif saved["protocol"] == 3:
            modes.add(saved["compact"])
        else:
            raise ValueError(f"Unknown evaluation protocol in {previous}")
        if (
            suite in ("main", "off")
            and saved["suite"] in ("main", "off")
            and saved.get("refill_batches", 1) != refill_batches
        ):
            raise ValueError(f"Different refill settings in {previous}")
    if len(modes) > 1 or (modes and requested is not None and requested not in modes):
        raise ValueError("Use an empty output root to change the evaluation protocol")
    mode = modes.pop() if modes else (True if requested is None else requested)
    if refill_batches < 1 or (
        refill_batches > 1 and (not mode or suite not in ("main", "off"))
    ):
        raise ValueError(
            "Refill needs a positive window and compact main/off evaluation"
        )
    return mode


def settings(exp, suite, records, explicit=False, *, compact=True, refill_batches=1):
    rope = (
        exp.rope
        if explicit
        or suite != LONG
        or exp.name
        in ("R0", "R2-A", "R2-B", "E1-A", "E1-B", "E2-A", "E2-B", "E3-A", "E3-B")
        else "C"
    )
    marker = sha256(exp.path / "verified.json") if exp.path else None
    return {
        "experiment": exp.config(),
        "rope": rope,
        "checkpoint": marker,
        "suite": suite,
        "cases": evaluation.fingerprint(records),
        "protocol": 2 if compact is None else 3,
        **({} if compact is None else {"compact": compact}),
        **({"refill_batches": refill_batches} if refill_batches > 1 else {}),
        "seed": 42,
        "torch": str(torch.__version__),
    }


def penalty(exp, group, tok, cfg, suite, root=OUT):
    if not exp.policy:
        return None
    key = exp.policy
    strength, rate = 0, 0.0
    if key in ("2", "4"):
        strength = int(key)
        key = "local"
    elif key in ("local", "random"):
        choice = read(root / f"strength-{exp.base}.json")
        strength = choice["strength"]
        if key == "random":
            path = root / "eval" / f"E7-{exp.base}-local" / suite
            rates = read(path / "done.json")["rates"]
            rate = rates[group[0]["task"]]
    return Penalty(key, strength, tok, cfg, group, rate)


def run(
    name, suite, *, spec=None, root=OUT, directory=DATA, compact=None, refill_batches=1,
    packed_impl="dense", decode_graph="off", lora_impl="native", measure_decode=False,
):
    if packed_impl not in VALIDATED_PACKED:
        raise ValueError("Unvalidated packed implementation")
    torch.manual_seed(42)
    random.seed(42)
    exp = spec or experiment(name)
    dest = root / "eval" / name / suite
    decode = decode_options.config(name, decode_graph, lora_impl, measure_decode)
    if decode:
        if (
            suite != "main" or exp.rope != "C" or exp.base != name
            or exp.ablation or exp.policy or compact is True or refill_batches != 1
        ):
            raise ValueError("Decode options require static main with --longrope-root and LongRoPE C")
        compact = False
    mode_flag = batch_protocol(
        root, compact, refill_batches=refill_batches, suite=suite, packed_impl=packed_impl
    )
    if refill_batches > 1 and exp.policy:
        raise ValueError("Refill is unavailable with per-request intervention policies")
    records = cases(suite, directory)
    options = settings(
        exp,
        suite,
        records,
        explicit=spec is not None,
        compact=mode_flag,
        refill_batches=refill_batches,
    )
    if decode:
        options["decode"] = decode
        if dest.exists():
            raise ValueError("Use a fresh directory for monitored decode timings")
    config = dest / "settings.json"
    if not config.exists() or "packed_impl" in read(config):
        options["packed_impl"] = packed_impl
    if config.exists() and read(config) != options:
        raise ValueError(f"Evaluation changed {dest}")
    evaluation.atomic(config, options)
    journal = storage.Journal(dest / "rows", 0)
    done = {r["id"] for r in storage.entries(dest / "rows")}
    todo = [
        g
        for g in batches(records, exp.base, refill_batches)
        if any(r["id"] not in done for r in g)
    ]
    if todo:
        m, tok, cfg = load(exp, options["rope"])
        mode = "R0" if name == "R0" else "R1" if suite == "off" else "R2"
        scorer = evaluate.Scorer()
    def warmup():
        decode_options.warm_batches(m, tok, cfg, todo, mode)

    if decode and mode_flag is not False:
        raise ValueError("Cannot use optimized decode with a legacy batch protocol")
    try:
        with decode_options.session(m if todo else None, name, decode, warmup) as runtime:
            for i, group in enumerate(todo):
                task = group[0]["task"]
                policy = penalty(exp, group, tok, cfg, suite, root)
                if task in eval_data.PPL:
                    torch.cuda.synchronize()
                    start = time.monotonic()
                    rows = [eval_ppl.score_document(m, tok, cfg, group[0], mode)]
                    torch.cuda.synchronize()
                    elapsed = time.monotonic() - start
                else:
                    rows = evaluate.timed_generate(
                        m,
                        tok,
                        cfg,
                        group,
                        mode,
                        compact=bool(mode_flag),
                        packed_impl=packed_impl,
                        max_live=32 if refill_batches > 1 else None,
                        policy=policy,
                        rebuild_rope=task == "ruler"
                        and (options["rope"] == "C" or name == "R0"),
                    )
                    elapsed = rows[0]["batch_seconds"]
                for j, (case, row) in enumerate(zip(group, rows, strict=True)):
                    if row["id"] in done:
                        continue
                    row["seconds"] = elapsed / len(rows)
                    row["gpu"] = os.environ.get("CUDA_VISIBLE_DEVICES")
                    if policy:
                        row.update(policy.stats[j])
                    if task not in eval_data.PPL:
                        score(scorer, case, row, legacy=mode_flag is None, tok=tok)
                        if mode_flag is None:
                            row.pop("math_checked", None)
                    journal.append(row)
                    done.add(row["id"])
                print(
                    name,
                    suite,
                    i + 1,
                    len(todo),
                    len(done),
                    round(elapsed, 2),
                    torch.cuda.max_memory_allocated() // 2**20,
                    flush=True,
                )
    finally:
        journal.close()
    rates = defaultdict(lambda: [0, 0])
    expected = {r["id"]: r["prompt_hash"] for r in records}
    for r in storage.entries(dest / "rows"):
        if expected.pop(r["id"]) != r["prompt_hash"]:
            raise ValueError("Prompt drift")
        pair = rates[r["task"]]
        pair[0] += r.get("interventions", 0)
        pair[1] += r.get("eligible", 0)
    if expected:
        raise ValueError("Missing evaluation rows")
    evaluation.atomic(
        dest / "done.json",
        {
            "n": len(done), "rates": {k: a / max(1, b) for k, (a, b) in rates.items()},
            **({"decode": runtime} if decode else {}),
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("suite", choices=(*SUITES, LONG, "dev", "heldout"))
    parser.add_argument("--root", type=Path, help="Evaluation output root")
    parser.add_argument(
        "--longrope-root",
        type=Path,
        help="LongRoPE checkpoint root, e.g. outputs/recovery/longrope/42/C",
    )
    parser.add_argument(
        "--compact", action=argparse.BooleanOptionalAction, default=None
    )
    parser.add_argument(
        "--refill-batches",
        type=int,
        default=1,
        help="Queue N main/off batches per window with at most 32 live",
    )
    parser.add_argument("--packed-impl", choices=VALIDATED_PACKED, default="dense")
    decode_options.add_arguments(parser)
    args = parser.parse_args()
    spec, data_dir = None, DATA
    if args.longrope_root:
        from recovery.longrope.matrix import resolve

        if not args.root or args.root.resolve() == args.longrope_root.resolve():
            parser.error("Specify a separate --root for LongRoPE evaluation outputs")
        spec = resolve(args.longrope_root, args.name)
        data_dir = args.longrope_root.parent.parent / "data"
    run(
        args.name,
        args.suite,
        spec=spec,
        root=args.root or OUT,
        directory=data_dir,
        compact=args.compact,
        packed_impl=args.packed_impl,
        refill_batches=args.refill_batches,
        decode_graph=args.decode_graph,
        lora_impl=args.lora_impl,
        measure_decode=args.measure_decode,
    )
