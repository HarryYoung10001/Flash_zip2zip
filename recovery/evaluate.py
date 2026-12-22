"""Run paired recovery benchmarks, keeping prompts and decoding policies fixed."""
import argparse
import json
import os
import random
import re
import runpy
import time
from functools import cached_property
from pathlib import Path

import torch

from quality import data, evaluation, paper_gsm, scoring, storage
from quality.answer_stop import find_stop

from . import eval_data as source
from . import eval_math

OUTPUT = Path("outputs/recovery/eval")
LOCK = "fdab81e48f8777951e05d75139f693bb08954a4ab25c5c5c6621dd6bcc947607"
ARMS = ("R0", "R2", "E1", "E2", "E3")
EMITTED = {"humaneval": 1024, "math500": 1024, "ifeval": 1280, "gsm8k": 256}
STOPS = {"humaneval": ("```", "\nclass", "\ndef", "\n#", "\nif", "\nprint"),
         "math500": ("Problem:",), "gsm8k": paper_gsm.UNTIL}


def cases():
    path = source.ROOT / "cases.jsonl"
    if data.checksum(path) != LOCK:
        raise ValueError("Evaluation cases differ from the frozen protocol")
    return data._jsonl(path)


class StopStrings:
    """Test only the newly emitted suffix, including matches spanning two emissions."""
    def __init__(self, tok, markers):
        self.tok = tok
        self.markers = markers
        self.width = max(map(len, markers)) + 8

    def decode(self, ids):
        return self.tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)

    def __call__(self, span, ids):
        suffix = self.decode(ids[-self.width:])
        if any(marker in suffix for marker in self.markers):
            return self.index(self.decode(ids))

    def index(self, text):
        return min((text.index(s) for s in self.markers if s in text), default=None)


class Scorer(scoring.Scorer):
    @cached_property
    def minerva(self):
        return runpy.run_path(str(source.asset("tasks_minerva_math_utils.py")))

    def math_checked(self, case, text):
        return eval_math.checked(self.minerva, case["answer"], text)

    def score(self, case, text):
        task = case["task"]
        if task in ("math500", "math500_local"):
            # Run on the main thread so Minerva's timeouts work.
            result = self.minerva["process_results"]({"answer": case["gold"]}, [text])
            return {
                "correct": bool(result["math_verify"]),
                "strict": bool(result["exact_match"]),
                "boxed": "\\boxed" in text,
                "math_checked": self.math_checked(case, text),
            }
        if task == "humaneval":
            # Same program as the fence filter, executed with separate WASI test compilation.
            program = case["prefix"] + text
            tests = f"{case['test']}\ncheck({case['entry_point']})\n"
            status = self.sandbox.run(program, tests, limits=scoring.EXTENDED.get(case["id"], scoring.DEFAULT_LIMITS))
            return dict(correct=status == "passed", program_status=status)
        if task == "humaneval_local":
            case = dict(case, id=case["id"].removeprefix("local/"), task="humaneval")
        if task == "gsm8k":
            return paper_gsm.score(text, case["answer"])
        if task == "gsm8k_zero":
            result = scoring.math_score(case["answer"], text)
            end = find_stop(text)
            continuation = re.search(r"(?im)^\s*(?:Given the function\b|Question:|Problem:|A certain number of bricks\b)",
                                     text[end:] if end else text)
            return dict(result, continued=bool(continuation), given_the_function="\nGiven the function" in text,
                        answered_then_continued=bool(end and continuation))
        if task == "ifeval":
            case = dict(case, prompt=case["original"])
        return super().score(case, text)


def decode_after_newline(tok, ids):
    """Preserve the first space lost when a Phi continuation is decoded in isolation."""
    text = tok.decode([13, *ids], skip_special_tokens=True, clean_up_tokenization_spaces=False)
    if not text.startswith("\n"):
        raise ValueError("Unexpected Phi newline token")
    return text[1:]


def finish_reply(tok, row, stop):
    """Apply the same indentation and stop rules to batched and speculative outputs."""
    if row["task"] not in EMITTED:
        return
    text = decode_after_newline(tok, row["expanded_ids"])
    if stop:
        end = stop.index(text)
        if (end is not None) != ("stop_char" in row):
            raise ValueError("Incremental stop differs from full decode")
        if end is not None:
            row["stop_char"] = end
            text = text[:end]
    row["text"] = text


def generate(model, tok, cfg, batch, arm, **options):
    task = batch[0]["task"]
    # Never send gold answers, tests, or reference lengths to generation.
    inputs = [dict(id=c["id"], task=task, template=False, prompt=c["prompt"]) for c in batch]
    stop = StopStrings(tok, STOPS[task]) if task in STOPS else None
    budget = EMITTED.get(task, 128 if task == "ruler" else 512)
    rows = evaluation.generate(model, tok, cfg, inputs, arm, budget, emitted_budget=task in EMITTED,
                               stop_check=stop, max_context=4096 if task in EMITTED else None, **options)
    for case, row in zip(batch, rows, strict=True):
        if row["prompt_hash"] != case["prompt_hash"] or row["id"] != case["id"]:
            raise ValueError("Generation does not match prompt")
        finish_reply(tok, row, stop)
        if task in source.P0:
            row["reference_base"] = case["reference_base"]
            row["reference_units"] = case["reference_base" if arm in ("R0", "R1") else "reference_units"]
    return rows


def timed_generate(model, tok, cfg, batch, arm, **options):
    """Measure one synchronized batch, excluding scoring, model load and I/O."""
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    rows = generate(model, tok, cfg, batch, arm, **options)
    torch.cuda.synchronize()
    elapsed = time.monotonic() - start
    peak = torch.cuda.max_memory_allocated()
    for row in rows:
        row.update(seconds=elapsed / len(rows), batch_seconds=elapsed,
                   peak_allocated_bytes=peak)
    return rows


def batches(records, tasks, batch, limit, refill_batches=1):
    for task in tasks:
        size = min(batch, 2 if task == "ruler" else 8 if task == "ifeval" else 1 if task in source.PPL else batch)
        if task in source.P0:
            size *= refill_batches
        group = [r for r in records if r["task"] == task][:limit]
        for i in range(0, len(group), size):
            yield group[i:i + size]


def run(args):
    torch.manual_seed(42)
    random.seed(42)
    tasks = args.tasks.split(",") if args.tasks else list(source.COUNTS)
    if not set(tasks) <= source.COUNTS.keys() or len(set(tasks)) != len(tasks):
        raise ValueError(f"Expected a comma-separated subset of {list(source.COUNTS)}")
    records = cases()
    name = args.arm + ("-off" if args.off else "")
    output = args.output / (f"pilot-{args.limit}" if args.limit else "full") / name
    mode = "R0" if args.arm == "R0" else "R1" if args.off else "R2"
    marker = None
    if args.checkpoint:
        from .setup import sha256
        meta = json.loads((args.checkpoint / "verified.json").read_text())
        if meta["arm"] != args.arm:
            raise ValueError("Wrong checkpoint arm")
        marker = sha256(args.checkpoint / "weights.pt")
        if marker != meta["files"]["weights.pt"]:
            raise ValueError("Checkpoint weights differ from the verified recovery point")
    settings = dict(arm=name, checkpoint=marker, dataset=LOCK, protocol=1, batch=args.batch,
                    backend="sdpa", dtype="bf16", torch=str(torch.__version__),
                    phi=str(evaluation.PHI.resolve()), zip=str(evaluation.DEFAULT_MODEL_DIR.resolve()))
    file = output / "settings.json"
    compact = evaluation.batch_mode(settings, file, getattr(args, "compact", None))
    refill = getattr(args, "refill_batches", 1)
    if refill != 1:
        if refill < 1 or not compact or not set(tasks).intersection(source.P0):
            raise ValueError("Refill needs a positive window and compact P0 generation")
        settings["refill_batches"] = refill
    if file.exists() and json.loads(file.read_text()) != settings:
        raise ValueError(f"Stale evaluation directory {output}")
    evaluation.atomic(file, settings)
    done = {r["id"] for r in storage.entries(output / "rows")}
    todo = [b for i, b in enumerate(batches(records, tasks, args.batch, args.limit, refill))
            if i % args.shards == args.shard and any(r["id"] not in done for r in b)]
    if not todo:
        print(f"{name} already complete for shard {args.shard}, tasks {tasks}", flush=True)
        return
    if args.checkpoint:
        from .model import load_candidate
        model = load_candidate(args.checkpoint, "cuda")
        tok, cfg = source.tokenizer_config()
    else:
        model, tok, cfg = evaluation.load(args.arm, "cuda")
    evaluation.atomic(output / f"gpu-{args.shard}.json", dict(visible=os.getenv("CUDA_VISIBLE_DEVICES"),
                      device=torch.cuda.get_device_name(), shards=args.shards))
    journal = storage.Journal(output / "rows", args.shard)
    scorer = Scorer()
    try:
        started = time.monotonic()
        for i, group in enumerate(todo):
            task = group[0]["task"]
            if task in source.PPL:
                from .eval_ppl import score_document
                rows = [score_document(model, tok, cfg, group[0], mode)]
            else:
                rows = timed_generate(model, tok, cfg, group, mode, compact=compact,
                                      max_live=args.batch if refill > 1 and task in source.P0 else None)
            for r, case in zip(rows, group, strict=True):
                if r["id"] in done:
                    continue
                if task not in source.PPL:
                    r.update(scorer.score(case, r["text"]))
                    if "compact" not in settings:
                        r.pop("math_checked", None)
                journal.append(r)
                done.add(r["id"])
            print(f"{name} {task} batch={i+1}/{len(todo)} rows={len(done)} "
                  f"elapsed_s={time.monotonic()-started:.1f} "
                  f"peak_MiB={torch.cuda.max_memory_allocated()//2**20}", flush=True)
    finally:
        journal.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "audit", "run", "report"))
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--off", action="store_true")
    parser.add_argument("--tasks", help="Comma-separated task names, all by default")
    parser.add_argument("--limit", type=int, help="Pilot cases per task, isolated from full outputs")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--compact", action=argparse.BooleanOptionalAction, default=None,
                        help="Drop finished rows during decode (default on for new runs)")
    parser.add_argument("--refill-batches", type=int, default=1,
                        help="Queue N same-task P0 batches per window, with at most --batch live")
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    args = parser.parse_args()
    if args.action == "prepare":
        source.prepare()
        cases()
        return
    if args.action == "audit":
        from .eval_math import audit
        audit(args.output, cases())
        return
    if not args.arm:
        parser.error("Specify --arm")
    if args.action == "report":
        from .eval_report import report
        report(args.output, args.arm, cases())
        return
    if args.arm == "R0" and args.off:
        parser.error("R0 is already uncompressed")
    if args.arm.startswith("E") != bool(args.checkpoint):
        parser.error("Provide --checkpoint only for E1, E2, and E3")
    if not 0 <= args.shard < args.shards or args.batch < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Invalid shard, batch size, or limit")
    run(args)


if __name__ == "__main__":
    main()
