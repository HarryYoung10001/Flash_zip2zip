"""Reproduce the first changed unit in one static decode batch or GSM request.

Example: python -m recovery.trace_decode_drift RUN/shard-0/round-1 E0 --out drift.json
Omit selectors to find the first changed request/window in execution order.
The replay observes logits without changing choices and never contributes timing.
"""

import argparse
import json
import os
from itertools import groupby, zip_longest
from pathlib import Path

import torch

from prefix_cache import eval_gsm64_three_way as gsm
from quality import evaluation, storage
from recovery import decode_options, evaluate
from recovery.bench_gsm64 import ROOT
from recovery.check_decode import top_two
from recovery.decode_options import MODES
from recovery.longrope.matrix import resolve
from recovery.setup import sha256
from recovery.validation import bench


def first_change(pairs, prefix):
    """Return zero-based (prediction, row) for the earliest mismatch."""
    fields = (
        ("case_index", "prompt_sha256")
        if prefix
        else ("id", "prompt_hash", "batch_id", "batch_size", "max_live")
    )
    key = "generated_unit_ids" if prefix else "emitted_ids"
    changes = []
    for j, (base, other) in enumerate(pairs):
        if any(base[k] != other[k] for k in fields):
            raise ValueError("Unpaired requests")
        for i, (a, b) in enumerate(zip_longest(base[key], other[key])):
            if a != b:
                changes.append((i, j))
                break
    return min(changes, default=None)


def select(base, other, prefix, case=None, batch_id=None):
    if (prefix and batch_id is not None) or (not prefix and case is not None):
        raise ValueError("Use --case for GSM or --batch-id for static runs")
    key = "case_index" if prefix else "batch_id"
    wanted = case if prefix else batch_id
    matched = False
    for query, group in groupby(
        zip(base, other, strict=True), lambda pair: pair[0][key]
    ):
        if wanted is not None and wanted != query:
            continue
        matched = True
        rows = list(group)
        if len(rows) != (1 if prefix else rows[0][0]["batch_size"]):
            raise ValueError("Incomplete batch")
        change = first_change(rows, prefix)
        if change is not None:
            return rows, change
    if not matched:
        raise ValueError("Requested case/batch is not in this shard")
    return None


class Observer:
    """Copy a single row at one step, using the normal generation/stop loop."""

    def __init__(self, index, row):
        self.index = index
        self.row = row
        self.step = 0
        self.scores = None
        self.active = None

    def __call__(
        self, logits, prompts=None, emitted=None, expanded=None, pending=None, rust=None
    ):
        if self.step == self.index:
            if pending is None:
                self.active = [True]
                scores = logits
            else:
                self.active = list(pending)
                scores = logits[self.row]
            if not self.active[self.row]:
                raise ValueError("Requested prediction was already inactive")
            self.scores = scores.detach().cpu().clone()
        self.step += 1
        return logits


def diff(base, candidate):
    if base.shape != candidate.shape or base.ndim != 1 or base.dtype != candidate.dtype:
        raise ValueError("Different score layouts")
    finite = base.isfinite()
    if (
        not torch.equal(finite, candidate.isfinite())
        or ((~finite) & ((base != -torch.inf) | (candidate != -torch.inf))).any()
        or finite.sum() < 2
    ):
        raise ValueError("Invalid or mismatched vocabulary masks")
    left, right = top_two(base), top_two(candidate)
    if left["ids"][0] == right["ids"][0]:
        raise ValueError("Replay did not reproduce the first selection change")
    delta = candidate.float() - base.float()
    return {
        "native": left,
        "candidate": right,
        "max_abs_delta": float(delta[finite].abs().max()),
        "changed_logits": int((base != candidate).sum()),
        "delta_on_winners": {
            str(i): float(delta[i]) for i in (left["ids"][0], right["ids"][0])
        },
    }


def read(folder, code, prefix):
    path = folder / code
    cfg = json.loads((path / "settings.json").read_text())
    name, graph, impl = MODES[code]
    spec = resolve(ROOT, name)
    if (
        cfg.pop("decode") != decode_options.config(name, graph, impl, True)
        or cfg["experiment"]["name"] != name
        or cfg["rope"] != "C"
        or cfg["checkpoint"]
        != (sha256(spec.path / "verified.json") if spec.path else None)
        or cfg["torch"] != str(torch.__version__)
    ):
        raise ValueError(f"Unexpected weights, implementation or protocol for {code}")
    if prefix:
        rows = list(map(json.loads, (path / "rows.jsonl").read_text().splitlines()))
    else:
        if cfg["compact"] or cfg["packed_impl"] != "dense":
            raise ValueError("Expected the static dense benchmark")
        rows = list(storage.entries(path / "rows"))
    if len(rows) != json.loads((path / "done.json").read_text())["n"]:
        raise ValueError(f"Incomplete results for {code}")
    return cfg, rows


def verify(actual, expected, fields):
    for x, y in zip(actual, expected, strict=True):
        if any(x.get(k) != y.get(k) for k in fields):
            raise ValueError(
                f"Replay disagrees with the archived result for {y.get('id', y.get('case_index'))}"
            )


def replay_prefix(loaded, mode, expected, observer):
    model, _, cfg = loaded
    name, graph, impl = MODES[mode]
    prefix, cases, tokens = gsm.load_workload(
        gsm.ModelDirs(evaluation.PHI, evaluation.DEFAULT_MODEL_DIR)
    )
    case = cases[expected[0]["case_index"]]
    if case.prompt_sha256 != expected[0]["prompt_sha256"]:
        raise ValueError("GSM prompt mismatch")
    device = torch.device("cuda")
    arm = gsm.BASE if name == "R0" else gsm.OPT
    runner = (
        gsm.BaseRunner(model, device, prefix)
        if name == "R0"
        else gsm.ZipRunner(model, device, prefix, cfg, optimized=True)
    )
    runner.stop_ids = frozenset(evaluation.EOS)

    def warm():
        runner.build_snapshot()
        gsm.greedy(runner, cases[0].ids, budget=8, tokenizer=tokens[arm])

    with decode_options.session(
        model, name, decode_options.config(name, graph, impl, True), warm
    ):
        runner.build_snapshot()
        frozen = gsm.check_snapshot_aliasing(runner, arm)
        actual = gsm.greedy(
            runner, case.ids, tokenizer=tokens[arm], observe_logits=observer
        )
        gsm.check_snapshot_content(runner, arm, frozen)
    verify(
        [actual], expected, ("generated_unit_ids", "generated_base_ids", "text", "stop")
    )


def replay_static(loaded, mode, expected, observer):
    model, tok, cfg = loaded
    name, graph, impl = MODES[mode]
    arm = "R0" if name == "R0" else "R2"
    batch = next(
        g
        for g in bench.batches(bench.cases("main"), name)
        if g[0]["id"] == expected[0]["batch_id"]
    )
    verify(batch, expected, ("id", "prompt_hash"))

    def warm():
        decode_options.warm_batches(model, tok, cfg, [batch], arm)

    with decode_options.session(
        model, name, decode_options.config(name, graph, impl, True), warm
    ):
        actual = evaluate.generate(
            model,
            tok,
            cfg,
            batch,
            arm,
            compact=False,
            policy=observer,
            packed_impl="dense",
        )
    verify(
        actual,
        expected,
        (
            "id",
            "batch_slots",
            "emitted_ids",
            "expanded_ids",
            "text",
            "stop_char",
            "truncated",
        ),
    )


@torch.inference_mode()
def run(folder, mode, case=None, batch_id=None):
    settings = json.loads((folder / "run.json").read_text())
    prefix = settings["prefix"]
    name = MODES[mode][0]
    original = {"R0": "A0", "R2": "B0", "E3": "C0"}[name]
    if mode == original:
        raise ValueError("Select a candidate implementation")
    config, a = read(folder, original, prefix)
    other, b = read(folder, mode, prefix)
    if config != other:
        raise ValueError("Unmatched decode configurations")
    report = {
        "source": str(folder),
        "script": sha256(Path(__file__)),
        "native_mode": original,
        "candidate_mode": mode,
        "prefix": prefix,
        "case_selector": case,
        "batch_selector": batch_id,
        "source_gpu": settings["gpu"],
    }
    selected = select(a, b, prefix, case, batch_id)
    if selected is None:
        return {**report, "first_change": None}
    pairs, (i, j) = selected
    if (
        not __debug__
        or torch.cuda.device_count() != 1
        or "H100" not in torch.cuda.get_device_name()
    ):
        raise ValueError("Reserve one monitored H100 with assertions enabled")
    torch.manual_seed(42)
    loaded = bench.load(resolve(ROOT, name), "C")
    observed = []
    for idx, key in enumerate([original, mode]):
        observer = Observer(i, j)
        replay = replay_prefix if prefix else replay_static
        replay(loaded, key, [pair[idx] for pair in pairs], observer)
        if observer.scores is None:
            raise ValueError("Missing divergent prediction")
        observed.append(observer)
    if observed[0].active != observed[1].active:
        raise ValueError("Different pending rows at the first mismatch")
    left = pairs[j][0]
    key = "generated_unit_ids" if prefix else "emitted_ids"
    return {
        **report,
        "replay_gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "first_change": {
            "case": left.get("case_index"),
            "id": left.get("id"),
            "batch_id": left.get("batch_id"),
            "batch_width": len(pairs),
            "row_index": j,
            "active_rows": sum(observed[0].active),
            "predicted_unit_index": i,
            "phase": "decode" if i else "prefill",
            "input_unit": left[key][i - 1] if i else None,
            **diff(observed[0].scores, observed[1].scores),
        },
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("mode", choices=tuple(MODES))
    g = p.add_mutually_exclusive_group()
    g.add_argument("--case", type=int)
    g.add_argument("--batch-id")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    result = run(args.folder, args.mode, args.case, args.batch_id)
    evaluation.atomic(args.out, result)
    print(json.dumps(result, indent=2, allow_nan=False))
