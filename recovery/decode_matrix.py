"""One round of matched decode runs inside a single recovery.idle_gpu process."""

import argparse
import gc
import os
from pathlib import Path
from time import time

import torch

from quality import evaluation
from recovery import bench_gsm64, bench_shards
from recovery.decode_options import MODES, ORDERED_MODES, order
from recovery.longrope.matrix import resolve
from recovery.setup import sha256
from recovery.validation import bench


def fingerprint():
    here = Path(__file__).parent
    paths = [
        here / name
        for name in (
            "decode_options.py",
            "decode_runtime.py",
            "lora_kernels.py",
            "decode_matrix.py",
            "bench_shards.py",
            "bench_math_cap.py",
            "bench_gsm64.py",
            "model.py",
            "evaluate.py",
            "validation/bench.py",
        )
    ] + [
        here.parent / name
        for name in (
            "quality/packed.py",
            "quality/evaluation.py",
            "prefix_cache/eval_gsm64_three_way.py",
        )
    ]
    return {str(p.relative_to(here.parent)): sha256(p) for p in paths}


def skip_order(number, index):
    """Match E/G by graph setting, swapping position across rounds."""
    if number == 1:
        return ("G1", "E1", "E0", "G0")
    if number == 2:
        return ("E1", "G1", "G0", "E0")
    return ("G0", "E0", "E1", "G1") if index % 2 else ("E0", "G0", "G1", "E1")


def run(
    directory,
    prefix,
    number,
    index,
    count,
    pilot,
    math_base_cap=False,
    ordered_skip=False,
):
    if (
        not __debug__
        or torch.cuda.device_count() != 1
        or "H100" not in torch.cuda.get_device_name()
    ):
        raise ValueError("Use a single monitored H100 with assertions enabled")
    if math_base_cap and (prefix or pilot):
        raise ValueError("Expanded MATH budget requires the main workload")
    if prefix and (index, count) != (0, 1):
        raise ValueError("GSM64 must stay together on one GPU")
    if not 0 <= index < count <= 38:
        raise ValueError("Invalid static shard")
    directory.mkdir(parents=True, exist_ok=False)
    modes = skip_order(number, index) if ordered_skip else order(number - 1)
    setting = {
        "round": number,
        "order": list(modes),
        "pilot": pilot,
        "ordered_skip": ordered_skip,
        "prefix": prefix,
        "math_base_cap": math_base_cap,
        "gpu": os.environ["CUDA_VISIBLE_DEVICES"],
        "code": fingerprint(),
        "torch": str(torch.__version__),
        "shard": index,
        "shards": count,
    }
    evaluation.atomic(directory / "run.json", setting)
    loaded = previous = None
    durations = {}
    for code in modes:
        name, graph, impl = (MODES | ORDERED_MODES)[code]
        print("Starting", code, name, graph, impl, flush=True)
        if name != previous:
            loaded = None
            gc.collect()
            torch.cuda.empty_cache()
            torch.manual_seed(42)
            loaded = bench.load(resolve(bench_gsm64.ROOT, name), "C")
            previous = name
        torch.cuda.synchronize()
        start = time()
        if prefix:
            bench_gsm64.run(
                name,
                directory / code,
                pilot,
                decode_graph=graph,
                lora_impl=impl,
                measure_decode=True,
                loaded=loaded,
            )
        else:
            bench_shards.run(
                name,
                directory / code,
                index,
                count,
                math_base_cap=math_base_cap,
                decode_graph=graph,
                lora_impl=impl,
                measure_decode=True,
                loaded=loaded,
            )
        torch.cuda.synchronize()
        durations[code] = [start, time()]
        gc.collect()
        torch.cuda.empty_cache()
        print("Finished", code, flush=True)
    if fingerprint() != setting["code"]:
        raise ValueError("Worker sources changed during the round")
    evaluation.atomic(directory / "finished.json", durations)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    p.add_argument("--ordered-skip", action="store_true")
    p.add_argument("--math-base-cap", action="store_true")
    p.add_argument("--prefix", action="store_true")
    p.add_argument(
        "--pilot", action="store_true", help="Two GSM8K cases or one fixed batch"
    )
    p.add_argument("--round", type=int, choices=(1, 2, 3), default=1)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    args = p.parse_args()
    if args.pilot and not args.prefix:
        args.shards = 38
    run(
        args.directory,
        args.prefix,
        args.round,
        args.shard,
        args.shards,
        args.pilot,
        args.math_base_cap,
        args.ordered_skip,
    )
