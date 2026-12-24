"""Run fixed batches or refill windows on a single reserved H100."""

import argparse
import os
import random
from pathlib import Path

import torch

from quality import evaluation, storage
from recovery import decode_options, evaluate
from recovery.bench_gsm64 import ARMS, ROOT
from recovery.longrope.matrix import resolve
from recovery.validation import bench


def partition(cases, index, count, refill_batches=1):
    if refill_batches < 1:
        raise ValueError("Expected at least one batch per window")
    groups = list(bench.batches(cases, "R0", refill_batches))
    if not 0 <= index < count <= len(groups):
        raise ValueError("Invalid batch shard")
    return groups[index::count]


def run(
    name,
    directory,
    index,
    count,
    refill_batches=1,
    *,
    decode_graph="off",
    lora_impl="native",
    measure_decode=False,
    loaded=None,
    math_base_cap=False,
):
    decode = decode_options.config(name, decode_graph, lora_impl, measure_decode)
    if (decode or math_base_cap) and refill_batches != 1:
        raise ValueError("Optimized decoding requires static batches")
    torch.manual_seed(42)
    random.seed(42)
    groups = partition(bench.cases("main"), index, count, refill_batches)
    refill = refill_batches > 1
    cases = [case for batch in groups for case in batch]
    spec = resolve(ROOT, name)
    settings = bench.settings(
        spec,
        "main",
        cases,
        explicit=True,
        compact=refill,
        refill_batches=refill_batches,
    )
    settings["packed_impl"] = "dense"
    if math_base_cap:
        from recovery.bench_math_cap import CAP, timed_math

        settings["math_expanded_cap"] = CAP
    if decode:
        settings["decode"] = decode
    directory.mkdir(parents=True, exist_ok=False)
    evaluation.atomic(directory / "settings.json", settings)
    model, tok, cfg = loaded or bench.load(spec, "C")
    scorer = evaluate.Scorer()

    def warmup():
        decode_options.warm_batches(
            model, tok, cfg, groups, "R0" if name == "R0" else "R2"
        )

    with decode_options.session(model, name, decode, warmup) as runtime:
        journal = storage.Journal(directory / "rows", index)
        try:
            for i, group in enumerate(groups, 1):
                arm = "R0" if name == "R0" else "R2"
                capped = math_base_cap and group[0]["task"] == "math500"
                if capped:
                    rows = timed_math(model, tok, cfg, group, arm)
                else:
                    rows = evaluate.timed_generate(
                        model,
                        tok,
                        cfg,
                        group,
                        arm,
                        compact=refill,
                        max_live=32 if refill else None,
                        packed_impl="dense",
                    )
                for case, row in zip(group, rows, strict=True):
                    if capped:
                        row["reference_base"] = case["reference_base"]
                        row["reference_units"] = case[
                            "reference_base" if arm == "R0" else "reference_units"
                        ]
                        row["visible_base"] = min(CAP, row["output_base"])
                    row["gpu"] = os.environ["CUDA_VISIBLE_DEVICES"]
                    bench.score(scorer, case, row, tok=tok)
                    journal.append(row)
                print(
                    name,
                    i,
                    len(groups),
                    group[0]["id"],
                    rows[0]["batch_seconds"],
                    flush=True,
                )
        finally:
            journal.close()
    evaluation.atomic(
        directory / "done.json",
        {
            "n": len(cases),
            "shard": index,
            "shards": count,
            **({"decode": runtime} if decode else {}),
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", choices=ARMS)
    p.add_argument("directory", type=Path)
    p.add_argument("index", type=int)
    p.add_argument("count", type=int)
    p.add_argument("--refill-batches", type=int, default=1)
    decode_options.add_arguments(p)
    args = p.parse_args()
    run(
        args.name,
        args.directory,
        args.index,
        args.count,
        args.refill_batches,
        decode_graph=args.decode_graph,
        lora_impl=args.lora_impl,
        measure_decode=args.measure_decode,
        math_base_cap=args.math_base_cap,
    )
