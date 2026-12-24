"""Shared opt-in decode settings for the pinned inference benchmarks."""

from contextlib import contextmanager
from pathlib import Path
from time import perf_counter

import torch

from quality import evaluation
from recovery.setup import sha256

GRAPHS = ("off", "segmented")
KERNEL_IMPLS = ("fused32", "skip24", "skip24_ordered")
LORA_IMPLS = ("native", "reuse", *KERNEL_IMPLS)
# Keep the historical twelve-arm matrix and rotation unchanged.
ORDERED_MODES = {
    f"G{i}": ("E3", graph, "skip24_ordered") for i, graph in enumerate(GRAPHS)
}
MODES = {
    f"{letter}{i}": (name, graph, impl)
    for letter, name, impl in (
        ("A", "R0", "native"),
        ("B", "R2", "native"),
        ("C", "E3", "native"),
        ("D", "E3", "reuse"),
        ("E", "E3", "fused32"),
        ("F", "E3", "skip24"),
    )
    for i, graph in enumerate(GRAPHS)
}


def order(round_index):
    """Rotate each configuration through the three thirds of the run."""
    modes = tuple(MODES)
    offset = 4 * (round_index % 3)
    return modes[offset:] + modes[:offset]


def add_arguments(parser):
    parser.add_argument("--decode-graph", choices=GRAPHS, default="off")
    parser.add_argument("--lora-impl", choices=LORA_IMPLS, default="native")
    parser.add_argument(
        "--measure-decode",
        action="store_true",
        help="Give the unoptimized control the same warmup and instrumentation",
    )


def config(name, graph, lora_impl, measure=False):
    if not measure and (graph, lora_impl) == ("off", "native"):
        return None
    if (name, graph, lora_impl) not in (MODES | ORDERED_MODES).values():
        raise ValueError("Only R0/R2/E3 are supported. Non-native LoRA requires E3.")
    sources = ["decode_options.py", "decode_runtime.py"]
    if lora_impl in KERNEL_IMPLS:
        sources.append("lora_kernels.py")
    return {
        "graph": graph,
        "lora_impl": lora_impl,
        "warmups": 2,
        "sources": {s: sha256(Path(__file__).with_name(s)) for s in sources},
    }


def warm_batches(model, tok, cfg, groups, arm):
    """Use fresh KV and dictionaries for each real batch width, including tails."""
    seen = set()
    for group in groups:
        if len(group) in seen:
            continue
        seen.add(len(group))
        prompts = [
            {"id": c["id"], "task": c["task"], "prompt": c["prompt"], "template": False}
            for c in group
        ]
        evaluation.generate(model, tok, cfg, prompts, arm, 8, compact=False)


@contextmanager
def session(model, name, options, warmup):
    """Keep unflagged legacy benchmarks outside the inference runtime."""
    if options is None:
        yield None
        return
    from recovery.decode_runtime import DecodeRuntime

    with DecodeRuntime(model, name, options["graph"], options["lora_impl"]) as runtime:
        torch.cuda.synchronize()
        baseline = torch.cuda.memory_allocated()
        start = perf_counter()
        for _ in range(options["warmups"]):
            warmup()
        torch.cuda.synchronize()
        results = {
            "warmup_s": perf_counter() - start,
            "persistent_bytes_delta": torch.cuda.memory_allocated() - baseline,
        }
        runtime.start_measurement()
        torch.cuda.reset_peak_memory_stats()
        yield results
        torch.cuda.synchronize()
        results.update(runtime.stats())
        if options["graph"] == "segmented" and (
            not results["decode_calls"]
            or results["graph_calls"] != results["decode_calls"]
        ):
            raise ValueError("Incomplete CUDA Graph coverage")
        if options["lora_impl"] != "native" and not results["lora_calls"]:
            raise ValueError("Requested LoRA path did not run")
