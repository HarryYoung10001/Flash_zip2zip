"""Replay saved E3 decode inputs on one H100 to isolate adapter overhead.

Run inside recovery.idle_gpu. Prefill is identical in all modes. Each step
forces the next input ID from the original trace, even in negative controls.
The diagnostic controls (no_adapter and ungated) change the model.
"""

import argparse
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from torch.nn import functional as F

from prefix_cache import eval_gsm64_three_way as gsm
from quality import evaluation, storage
from quality.packed import Packed
from recovery import model
from recovery.bench_gsm64 import ROOT
from recovery.longrope.matrix import resolve
from recovery.setup import sha256
from recovery.validation import bench

MODES = ("e3", "no_adapter", "ungated", "reuse_mask")


class SharedMask:
    """Query-local rank mask reused by all 128 projections in a single stream."""

    def __init__(self, example):
        self.common = (
            torch.arange(example.rank, device=example.a.device) < example.shared
        )
        self.dtype = example.a.dtype
        self.last = None

    def __call__(self, mask):
        if self.last is not mask:
            self.last = mask
            self.value = (mask[..., None, None] | self.common).to(self.dtype)
        return self.value


def reuse_mask(proj, shared):
    """Keep both matrix products and their strides. Only rewrite the hard gate."""
    a, b = proj.a, proj.b
    g, rank = proj.groups, proj.rank
    route = proj.route
    mat = b[0] if g == 1 else b.transpose(1, 2)
    linear = proj.frozen

    def apply(x):
        y = linear(x)
        z = F.linear(x, a).unflatten(-1, (g, rank))
        z.mul_(shared(route.get()))
        if g == 1:
            return y + F.linear(z.squeeze(-2), mat)
        flat = z.reshape(-1, g, rank).transpose(0, 1)
        return y + torch.bmm(flat, mat).transpose(0, 1).reshape_as(y)

    return apply


def interventions(decoder):
    if (
        hasattr(decoder, "context_gate")
        or decoder.route_scale != 1
        or decoder.route_phase != "both"
    ):
        raise ValueError("Expected the default E3 hard gate")
    wrapped = []
    for layer in decoder.layers:
        for path in model.PROJECTIONS:
            owner, attr = path.split(".")
            parent = getattr(layer, owner)
            proj = getattr(parent, attr)
            if (
                not isinstance(proj, model.Projection)
                or proj.special != "all"
                or proj.route is None
            ):
                raise ValueError("Unexpected projection")
            wrapped.append((parent, attr, proj, proj.route))
    shared = SharedMask(wrapped[0][2])

    def select(mode):
        for parent, attr, proj, route in wrapped:
            if "forward" in vars(proj):
                del proj.forward
            proj.route = None if mode == "ungated" else route
            if mode == "reuse_mask":
                proj.forward = reuse_mask(proj, shared)
            setattr(parent, attr, proj.frozen if mode == "no_adapter" else proj)

    return select, len(wrapped)


def batch_inputs(m, tok, cfg, root, task, steps):
    rows = [
        r
        for r in storage.entries(root / "round-1/results/eval/E3/main/rows")
        if r["task"] == task
    ][:32]
    group = next(
        g for g in bench.batches(bench.cases("main"), "E3") if g[0]["task"] == task
    )
    prompts = [evaluation.base_ids(tok, c["prompt"]) for c in group]
    codec = evaluation.set_arm(m, cfg, "trim")
    units = [codec.encode(p)[0] for p in prompts]
    for p, u, r, c in zip(prompts, units, rows, group, strict=True):
        if (
            r["id"] != c["id"]
            or r["prompt_hash"] != evaluation.fingerprint(p)
            or len(u) != r["input_units"]
            or r["batch_slots"] <= steps
        ):
            raise ValueError("Mismatched input trace")
    pad = cfg["pad_token_id"]
    emitted = [r["emitted_ids"] for r in rows]
    inputs = [[[s[i] if i < len(s) else pad] for s in emitted] for i in range(steps)]
    valid = [[i + 1 < len(s) for s in emitted] for i in range(steps)]

    def prepare():
        x, mask = evaluation.pad_left(units, pad, "cuda", as_lists=True)
        engine = Packed(m, cfg, units, steps + 1)
        _, kv = engine.step(x, mask, None, True)

        def step(index):
            nonlocal mask, kv
            pending = torch.tensor(valid[index], device="cuda", dtype=torch.long)[
                :, None
            ]
            mask = torch.cat((mask, pending), dim=-1)
            logits, kv = engine.step(inputs[index], mask, kv, False)
            return logits

        return step

    return prepare, emitted, [c["id"] for c in group], max(map(len, units))


def prefix_inputs(m, cfg, root, steps):
    prefix, cases, _ = gsm.load_workload(
        gsm.ModelDirs(evaluation.PHI, evaluation.DEFAULT_MODEL_DIR)
    )
    row = json.loads(
        (root / "prefix/round-1/E3/rows.jsonl").read_text().splitlines()[0]
    )
    if row["prompt_sha256"] != cases[0].prompt_sha256 or row["decode_steps"] <= steps:
        raise ValueError("Unexpected GSM8K trace")
    emitted = row["generated_unit_ids"]
    runner = gsm.ZipRunner(m, torch.device("cuda"), prefix, cfg, optimized=True)
    runner.build_snapshot()

    def prepare():
        result, length, _, _ = runner.prefill(cases[0].ids, cold=False)
        kv = result.past_key_values

        def step(index):
            nonlocal kv
            result = gsm.forward(
                m, (emitted[index],), length + index + 1, kv, runner.device
            )
            kv = result.past_key_values
            return result.logits[:, -1]

        return step

    return prepare, [emitted], ["gsm8k/test/0"], row["prefill_units"]


def run_case(data, select, steps):
    prepare, emitted, ids, width = data

    def replay(mode, count, save=False):
        select("e3")
        step = prepare()
        select(mode)
        picks, matrices = [], []
        torch.cuda.synchronize()
        start = perf_counter()
        for i in range(count):
            logits = step(i)
            picks.append(logits.argmax(-1).tolist())
            if save:
                matrices.append(logits)
        torch.cuda.synchronize()
        ms = 1000 * (perf_counter() - start) / count
        mismatches = sum(
            v != s[i + 1]
            for i, picked in enumerate(picks)
            for v, s in zip(picked, emitted, strict=True)
            if i + 1 < len(s)
        )
        return ms, mismatches, matrices

    _, mismatch, original = replay("e3", steps, True)
    if mismatch:
        raise ValueError(f"Original greedy output drift: {mismatch} positions")
    _, mismatch, proposed = replay("reuse_mask", steps, True)
    exact = sum(torch.equal(x, y) for x, y in zip(original, proposed, strict=True))
    if mismatch or exact != steps:
        raise ValueError(f"Mask rewrite not exact: {exact} of {steps} steps")
    del original, proposed
    for mode in MODES:
        replay(mode, 5)
    timings = {m: [] for m in MODES}
    errors = {m: [] for m in MODES}
    for i in range(len(MODES)):
        for mode in MODES[i:] + MODES[:i]:
            value, mismatch, _ = replay(mode, steps)
            if mode in ("e3", "reuse_mask") and mismatch:
                raise ValueError("Argmax drift during timed replay")
            timings[mode].append(value)
            errors[mode].append(mismatch)
            print(ids[0], i, mode, round(value, 3), mismatch, flush=True)
    select("e3")
    return {
        "ids": ids,
        "prefill_width": width,
        "steps": steps,
        "exact_logits_steps": exact,
        "valid_predictions": sum(min(steps, len(s) - 1) for s in emitted),
        "dynamic_inputs": sum(x >= model.BASE for s in emitted for x in s[:steps]),
        "ms_per_step": timings,
        "mismatched_predictions": errors,
        "median_ms": {k: median(v) for k, v in timings.items()},
        "paired_saving_fraction": {
            k: median(1 - x / y for x, y in zip(v, timings["e3"], strict=True))
            for k, v in timings.items()
        },
    }


@torch.inference_mode()
def run(args):
    torch.manual_seed(42)
    if torch.cuda.device_count() != 1 or "H100" not in torch.cuda.get_device_name():
        raise ValueError("Expected one H100")
    if args.out.exists():
        raise FileExistsError(args.out)
    spec = resolve(ROOT, "E3")
    m, tok, cfg = bench.load(spec, "C")
    select, count = interventions(m.base_model.model)
    results = {}
    report = {
        "source": str(args.source),
        "gpu": os.environ["CUDA_VISIBLE_DEVICES"],
        "torch": str(torch.__version__),
        "checkpoint": sha256(spec.path / "verified.json"),
        "implementation": sha256(Path(__file__)),
        "projections": count,
        "dtype": str(m.base_model.get_input_embeddings().weight.dtype),
        "attention": m.base_model.config._attn_implementation,
        "modes": MODES,
        "cases": results,
    }
    for case in ("gsm8k", "mbpp", "math500"):
        data = (
            prefix_inputs(m, cfg, args.source, args.steps)
            if case == "gsm8k"
            else batch_inputs(m, tok, cfg, args.source, case, args.steps)
        )
        results[case] = run_case(data, select, args.steps)
        print(case, results[case]["median_ms"], flush=True)
        evaluation.atomic(args.out, report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=48)
    run(p.parse_args())
