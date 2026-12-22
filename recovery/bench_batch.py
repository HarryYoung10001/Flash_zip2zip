"""Matched static and compact generation on the same CUDA device and prompts."""

import argparse
import json
import os
from itertools import batched, islice
from pathlib import Path

import torch

from quality import evaluation
from recovery import eval_data, evaluate
from recovery.longrope.jobs import OUT
from recovery.longrope.matrix import resolve
from recovery.validation import bench


def summarize(pairs):
    totals = {}
    reference = [r for pair in pairs for r in pair["static"]]
    for mode in pairs[0]:
        rows = [r for pair in pairs for r in pair[mode]]
        seconds = sum({r["batch_id"]: r["batch_seconds"] for r in rows}.values())
        slots = sum(r["batch_slots"] for r in rows)
        units = sum(r["output_units"] for r in rows)
        correct = sum(r["correct"] for r in rows)
        matches = gains = losses = 0
        for a, b in zip(reference, rows, strict=True):
            if (a["id"], a["prompt_hash"]) != (b["id"], b["prompt_hash"]):
                raise ValueError("Unpaired prompts")
            matches += a["expanded_ids"] == b["expanded_ids"]
            gains += b["correct"] and not a["correct"]
            losses += a["correct"] and not b["correct"]
        totals[mode] = {
            "n": len(rows),
            "seconds": seconds,
            "correct": correct,
            "exact": matches,
            "gains": gains,
            "losses": losses,
            "speedup": totals["static"]["seconds"] / seconds
            if mode != "static"
            else 1.0,
            "seconds_per_correct": seconds / correct if correct else None,
            "requests_per_second": len(rows) / seconds,
            "units": units,
            "slots": slots,
            "utilization": units / slots,
            "peak_mib": max(r["peak_allocated_bytes"] for r in rows) / 2**20,
        }
        if all("math_checked" in r for r in rows):
            totals[mode]["math_checked"] = sum(r["math_checked"] for r in rows)
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=OUT / "42/C")
    parser.add_argument("--arm", choices=("E1", "E2", "E3", "R0", "R2"), default="E3")
    parser.add_argument("--task", choices=eval_data.P0, default="math500")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--batches", type=int, default=2)
    parser.add_argument(
        "--refill", action="store_true", help="Also refill slots across batches"
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.batch, args.batches) < 1:
        parser.error("Batch size and count must be positive")
    cases = [r for r in evaluate.cases() if r["task"] == args.task]
    groups = list(islice(batched(cases, args.batch), args.batches))
    args.output.mkdir(parents=True, exist_ok=False)
    spec = resolve(args.root, args.arm)
    config = bench.settings(spec, "main", [r for g in groups for r in g], explicit=True)
    config.pop("compact")
    config.update(
        batch=args.batch,
        task=args.task,
        batches=len(groups),
        modes=["static", "compact"] + (["refill"] if args.refill else []),
        device=torch.cuda.get_device_name(),
        visible=os.getenv("CUDA_VISIBLE_DEVICES"),
    )
    evaluation.atomic(args.output / "settings.json", config)
    torch.manual_seed(42)
    model, tok, cfg = bench.load(spec, spec.rope)
    arm = "R0" if args.arm == "R0" else "R2"
    scorer = evaluate.Scorer()
    # Fixed short warmup excluded from both timing and scoring.
    warm = [
        {"id": r["id"], "task": r["task"], "prompt": r["prompt"], "template": False}
        for r in groups[0][:2]
    ]
    for compact in (False, True):
        evaluation.generate(model, tok, cfg, warm, arm, 8, compact=compact)
    pairs = []
    for index, group in enumerate(groups):
        pair = {}
        for mode in config["modes"][:2][:: (-1 if index % 2 else 1)]:
            rows = evaluate.timed_generate(
                model, tok, cfg, group, arm, compact=mode == "compact"
            )
            print(index, mode, round(rows[0]["batch_seconds"], 3), flush=True)
            pair[mode] = rows
        for rows in pair.values():
            for case, row in zip(group, rows, strict=True):
                bench.score(scorer, case, row, tok=tok)
        evaluation.atomic(args.output / f"batch-{index:03d}.json", pair)
        pairs.append(pair)
        result = summarize(pairs)
        evaluation.atomic(args.output / "summary.json", result)
        print(json.dumps(result), flush=True)
    if args.refill:
        queue = [r for g in groups for r in g]
        rows = evaluate.timed_generate(model, tok, cfg, queue, arm, max_live=args.batch)
        for case, row in zip(queue, rows, strict=True):
            bench.score(scorer, case, row, tok=tok)
        evaluation.atomic(args.output / "refill.json", rows)
        for i, pair in enumerate(pairs):
            pair["refill"] = rows[i * args.batch : (i + 1) * args.batch]
        result = summarize(pairs)
        evaluation.atomic(args.output / "summary.json", result)
        print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
