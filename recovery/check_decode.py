"""Compare fixed E3 decode trajectories on a single monitored H100.

Every implementation consumes the archived units even after its argmax changes.
An independent, untimed replay copies complete logits before graph buffers can
be reused. Timed replays include argmax and device readback, excluding prefill.
"""

import argparse
import gc
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from quality import evaluation
from recovery import probe_lora_cost as probe
from recovery.bench_gsm64 import ROOT
from recovery.longrope.matrix import resolve
from recovery.setup import sha256
from recovery.validation import bench


def metadata(script, modes):
    if torch.cuda.device_count() != 1 or "H100" not in torch.cuda.get_device_name():
        raise ValueError("Reserve one H100 through recovery.idle_gpu")
    root = Path(__file__).parent
    return {
        "gpu": os.environ["CUDA_VISIBLE_DEVICES"],
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
        "precision": "bf16",
        "backend": "sdpa",
        "rope": "C",
        "checkpoint": sha256(resolve(ROOT, "E3").path / "verified.json"),
        "modes": modes,
        "code": {
            p.name: sha256(p)
            for p in (
                Path(script),
                root / "decode_options.py",
                root / "decode_runtime.py",
                root / "lora_kernels.py",
                root / "probe_lora_cost.py",
                root / "probe_fixed_text.py",
            )
        },
    }


def top_two(scores):
    """Use argmax's tie break for the first and second candidates."""
    values = scores.float().clone()
    winner = int(values.argmax())
    first = float(values[winner])
    values[winner] = -torch.inf
    runner_up = int(values.argmax())
    second = float(values[runner_up])
    return {
        "ids": [winner, runner_up],
        "scores": [first, second],
        "gap": first - second,
    }


def compare(reference, actual, emitted, ids):
    """Check full tensors including pads, but count only active predictions."""
    if reference.shape != actual.shape or reference.dtype != actual.dtype:
        raise ValueError("Mismatched logits shape or precision")
    steps, batch, _ = reference.shape
    if batch != len(ids) or batch != len(emitted):
        raise ValueError("Mismatched request count")
    finite = torch.isfinite(reference)
    if not torch.equal(finite, torch.isfinite(actual)) or (
        (~finite & ((reference != -torch.inf) | (actual != -torch.inf))).any()
    ):
        raise ValueError("Invalid scores or changed vocabulary mask")
    active = torch.tensor(
        [[i + 1 < len(s) for s in emitted] for i in range(steps)],
        device=reference.device,
    )
    drift = (reference != actual).any(dim=-1)
    mismatch = (reference.argmax(-1) != actual.argmax(-1)) & active
    delta = (actual.float() - reference.float()).abs_()
    delta.masked_fill_(~finite, 0)

    def first(where):
        positions = where.nonzero().tolist()
        if not positions:
            return None
        i, j = positions[0]
        return {
            "id": ids[j],
            "decode_step": i + 1,
            "predicted_unit_index": i + 1,  # zero-based; prefill predicted index 0
            "input_unit": emitted[j][i],
            "reference": top_two(reference[i, j]),
            "candidate": top_two(actual[i, j]),
        }

    return {
        "exact_logits_steps": int((~drift.any(dim=-1)).sum()),
        "max_abs_delta": float(delta.max()),
        "valid_predictions": int(active.sum()),
        "active_logits_changed": int((drift & active).sum()),
        "argmax_changed": int(mismatch.sum()),
        "first_logit_change": first(drift & active),
        "first_argmax_change": first(mismatch),
    }


def replay(runtime, data, steps, *, copy=False):
    prepare, emitted, _, _ = data
    with runtime.prefill():
        step = prepare()
    picks, matrices = [], []
    torch.cuda.synchronize()
    start = perf_counter()
    for i in range(steps):
        logits = step(i)
        picks.append(logits.argmax(-1).tolist())
        if copy:
            matrices.append(logits.clone())
    torch.cuda.synchronize()
    elapsed = perf_counter() - start
    if copy:
        return torch.stack(matrices)
    mismatches = sum(
        picked != path[i + 1]
        for i, row in enumerate(picks)
        for picked, path in zip(row, emitted, strict=True)
        if i + 1 < len(path)
    )
    return {"ms_per_step": elapsed * 1000 / steps, "argmax_changed": mismatches}


@torch.inference_mode()
def run(source, out, steps, rounds, *, ordered=False):
    from recovery.decode_options import MODES, ORDERED_MODES
    from recovery.decode_runtime import DecodeRuntime

    if out.exists():
        raise FileExistsError(out)
    if steps < 8 or rounds < 1:
        raise ValueError("Use at least eight steps and one round")
    torch.manual_seed(42)
    modes = {key: mode for key, mode in MODES.items() if mode[0] == "E3"}
    if ordered:
        modes = {
            key: modes[key] for key in ("C0", "E0", "E1", "F0", "F1")
        } | ORDERED_MODES
    report = metadata(__file__, modes)
    for subpath in ("round-1/results/eval/E3/main", "prefix/round-1/E3"):
        settings = json.loads((source / subpath / "settings.json").read_text())
        if settings["checkpoint"] != report["checkpoint"] or settings["rope"] != "C":
            raise ValueError(f"Unexpected reference at {subpath}")
    model, tok, cfg = bench.load(resolve(ROOT, "E3"), "C")
    groups = {
        task: probe.batch_inputs(model, tok, cfg, source, task, steps)
        for task in ("mbpp", "math500")
    }
    groups["gsm8k"] = probe.prefix_inputs(model, cfg, source, steps)
    report.update(
        source=str(source),
        steps=steps,
        rounds=rounds,
        cases={
            task: {
                "ids": ids,
                "prefill_width": width,
                "dynamic_inputs": sum(
                    v >= cfg["initial_vocab_size"]
                    for path in paths
                    for v in path[:steps]
                ),
                "comparisons": {},
                "paired_comparisons": {},
            }
            for task, (_, paths, ids, width) in groups.items()
        },
        runs=[],
    )
    references = {}
    keys = ["C0", *(m for m in modes if m != "C0")]
    for rnd in range(rounds):
        offset = rnd * 3 % len(keys)
        run_rows = {}
        report["runs"].append(run_rows)
        for key in keys[offset:] + keys[:offset]:
            with DecodeRuntime(model, *modes[key]) as rt:
                for task, data in groups.items():
                    replay(rt, data, 8)
                    if not rnd:
                        current = replay(rt, data, steps, copy=True)
                        # C0 is the strict reference. Pairing per implementation
                        # isolates graph effects and the additional skip24 drift.
                        measured = report["cases"][task]
                        references[key, task] = current
                        measured["comparisons"][key] = compare(
                            references["C0", task], current, data[1], data[2]
                        )
                        pairs = []
                        if key.endswith("1"):
                            pairs.append(key[0] + "0")
                        if key.startswith(("F", "G")):
                            pairs.append("E" + key[1])
                        for other in pairs:
                            measured["paired_comparisons"][f"{key}_vs_{other}"] = (
                                compare(
                                    references[other, task], current, data[1], data[2]
                                )
                            )
                            if key.startswith("G") and not torch.equal(
                                references[other, task].contiguous().view(torch.uint8),
                                current.contiguous().view(torch.uint8),
                            ):
                                raise ValueError(
                                    f"Logit bits differ at {task}: {key} vs {other}"
                                )
                        del current
                rt.start_measurement()
                row = {task: replay(rt, data, steps) for task, data in groups.items()}
                for task in groups:
                    delta = row[task]["argmax_changed"]
                    saved = report["cases"][task]["comparisons"][key]
                    if (key == "C0" and delta) or delta != saved["argmax_changed"]:
                        raise ValueError(f"Unexpected prediction drift in {task}/{key}")
                row["runtime"] = rt.stats()
            if row["runtime"]["decode_calls"] != steps * len(groups):
                raise ValueError(f"Unexpected number of decode steps in {key}")
            run_rows[key] = row
            print(
                rnd,
                key,
                {t: round(row[t]["ms_per_step"], 3) for t in groups},
                {t: row[t]["argmax_changed"] for t in groups},
                flush=True,
            )
            evaluation.atomic(out, report)
            gc.collect()
            torch.cuda.empty_cache()
        references.clear()
    for task in groups:
        report["cases"][task]["median_ms"] = {
            key: median(r[key][task]["ms_per_step"] for r in report["runs"])
            for key in keys
        }
    report["complete"] = True
    evaluation.atomic(out, report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--steps", type=int, default=48)
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument(
        "--ordered",
        action="store_true",
        help="Check the ordered skip path bitwise against fused32",
    )
    args = p.parse_args()
    run(args.source, args.out, args.steps, args.rounds, ordered=args.ordered)
