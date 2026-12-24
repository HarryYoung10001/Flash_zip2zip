"""Run one static MATH shard with a 1,024 expanded-ID ceiling for every arm."""

import argparse
import os
import random
from pathlib import Path
from time import perf_counter

import torch

from quality import evaluation, storage
from recovery import evaluate
from recovery.bench_gsm64 import ARMS, ROOT
from recovery.bench_shards import partition
from recovery.longrope.matrix import resolve
from recovery.validation import bench

CAP = 1024


def timed_math(model, tok, cfg, group, arm, cap=CAP):
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    prompts = [
        {"id": c["id"], "task": c["task"], "template": False, "prompt": c["prompt"]}
        for c in group
    ]
    stop = evaluate.StopStrings(tok, evaluate.STOPS["math500"])
    rows = evaluation.generate(
        model,
        tok,
        cfg,
        prompts,
        arm,
        cap,
        compact=False,
        stop_check=stop,
        emitted_budget=False,
        max_context=4096,
        packed_impl="dense",
    )
    for case, row in zip(group, rows, strict=True):
        if row["prompt_hash"] != case["prompt_hash"] or row["id"] != case["id"]:
            raise ValueError("Generation does not match prompt")
        # Save the full unit for round-trip checks but expose at most cap IDs to scoring.
        visible = {**row, "expanded_ids": row["expanded_ids"][:cap]}
        evaluate.finish_reply(tok, visible, stop)
        row["text"] = visible["text"]
        if "stop_char" in visible:
            row["stop_char"] = visible["stop_char"]
    torch.cuda.synchronize()
    elapsed = perf_counter() - start
    peak = torch.cuda.max_memory_allocated()
    for row in rows:
        row.update(
            seconds=elapsed / len(rows),
            batch_seconds=elapsed,
            peak_allocated_bytes=peak,
        )
    return rows


def math_cases():
    return [c for c in bench.cases("main") if c["task"] == "math500"]


def run(directory, index, count):
    random.seed(42)
    torch.manual_seed(42)
    groups = partition(math_cases(), index, count)
    cases = [c for g in groups for c in g]
    directory.mkdir(parents=True, exist_ok=False)
    scorer = evaluate.Scorer()
    start = index % len(ARMS)
    for name in ARMS[start:] + ARMS[:start]:
        spec = resolve(ROOT, name)
        dest = directory / name
        dest.mkdir()
        settings = bench.settings(spec, "main", cases, explicit=True, compact=False)
        settings.update(packed_impl="dense", expanded_cap=CAP)
        evaluation.atomic(dest / "settings.json", settings)
        model, tok, cfg = bench.load(spec, "C")
        arm = "R0" if name == "R0" else "R2"
        timed_math(model, tok, cfg, groups[0], arm, cap=8)
        journal = storage.Journal(dest / "rows", index)
        try:
            for i, group in enumerate(groups):
                rows = timed_math(model, tok, cfg, group, arm)
                for case, row in zip(group, rows, strict=True):
                    row["gpu"] = os.environ["CUDA_VISIBLE_DEVICES"]
                    bench.score(scorer, case, row, tok=tok)
                    journal.append(row)
                print(name, i, group[0]["id"], rows[0]["batch_seconds"], flush=True)
        finally:
            journal.close()
        evaluation.atomic(
            dest / "done.json", {"n": len(cases), "shard": index, "shards": count}
        )
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("index", type=int)
    parser.add_argument("count", type=int)
    args = parser.parse_args()
    run(args.directory, args.index, args.count)
