"""Pair the twelve inference variants on identical legal output texts.

Each mode retains its normal model, argmax, dynamic dictionary updates and
readback. A common forced-selection policy specifies each next unit. Reference
construction, graph capture and warmups are excluded from the synchronized
batch timer. This probe has no free-generation score.
"""

import argparse
import gc
from pathlib import Path
from statistics import median

import torch

from quality import evaluation
from recovery import decode_options, eval_data
from recovery.bench_gsm64 import ARMS, ROOT
from recovery.check_decode import metadata
from recovery.longrope.matrix import resolve
from recovery.probe_fixed_text import measure, traces
from recovery.validation import bench

TASKS = {"mbpp": 64, "humaneval": 64, "math500": 128}


def summary(runs):
    """Compare at paired round level before taking medians."""
    result = {}
    for task in TASKS:
        by_mode = {}
        for key, (name, graph, _) in decode_options.MODES.items():
            base = "A0" if graph == "off" else "A1"
            native = next(
                k
                for k, mode in decode_options.MODES.items()
                if mode == (name, "off", "native")
            )
            timings = [r[key][task] for r in runs]
            shape = ("steps", "input_width", "output_units", "output_base")
            reference = runs[0][native][task]
            if any(any(t[k] != reference[k] for k in shape) for t in timings):
                raise ValueError(f"Different work in {task}/{key}")
            seconds = [t["seconds"] for t in timings]
            by_mode[key] = {
                **{k: reference[k] for k in shape},
                "seconds_median": median(seconds),
                "seconds_range": [min(seconds), max(seconds)],
                "vs_native": median(
                    r[native][task]["seconds"] / r[key][task]["seconds"] for r in runs
                ),
                "vs_phi_same_graph": median(
                    r[base][task]["seconds"] / r[key][task]["seconds"] for r in runs
                ),
            }
        result[task] = by_mode
    return result


@torch.inference_mode()
def run(out, rounds):
    if rounds < 1:
        raise ValueError("At least one round required")
    if out.exists():
        raise FileExistsError(out)
    torch.manual_seed(42)
    report = metadata(__file__, decode_options.MODES)
    tok, cfg = eval_data.tokenizer_config()
    cases = bench.cases("main")
    plans = {
        task: traces(cases, tok, cfg, task, 32, length)
        for task, length in TASKS.items()
    }
    report.update(
        rounds=rounds,
        samples={
            task: {
                "ids": [s["id"] for s in plan[0]],
                "trace_sha256": evaluation.fingerprint(plan),
                "base_ids_per_request": TASKS[task],
            }
            for task, plan in plans.items()
        },
        runs=[],
    )
    models = {a: bench.load(resolve(ROOT, a), "C") for a in ARMS}
    inputs, answers, _ = plans["mbpp"]
    short = [r[:8] for r in answers]
    for rnd in range(rounds):
        rows = {}
        report["runs"].append(rows)
        for key in decode_options.order(rnd):
            name, graph, impl = decode_options.MODES[key]
            options = decode_options.config(name, graph, impl, measure=True)

            def warmup(name=name):
                measure(name, models, inputs, short, short)

            with decode_options.session(
                models[name][0], name, options, warmup
            ) as stats:
                row = {
                    task: measure(name, models, *plan) for task, plan in plans.items()
                }
            if stats["decode_calls"] != sum(t["steps"] - 1 for t in row.values()):
                raise ValueError(f"Unexpected number of decode steps in {key}")
            row["runtime"] = stats
            rows[key] = row
            print(rnd, key, {t: round(row[t]["seconds"], 3) for t in TASKS}, flush=True)
            evaluation.atomic(out, report)
            gc.collect()
            torch.cuda.empty_cache()
    report["summary"] = summary(report["runs"])
    report["complete"] = True
    evaluation.atomic(out, report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--rounds", type=int, default=3)
    args = p.parse_args()
    run(args.out, args.rounds)
