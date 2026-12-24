"""Time legal, teacher-forced traces. This is never a free-generation score."""

import argparse
from itertools import zip_longest
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from zip2zip_compression import LZWCompressor

from quality import evaluation as ev
from recovery import eval_data
from recovery.bench_gsm64 import ARMS, ROOT
from recovery.longrope.matrix import resolve
from recovery.validation import bench
from tokenization.holdout_probe import reachable_answer

MODES = (*ARMS, "E3-base")


def traces(cases, tok, cfg, task, width, limit):
    eligible = []
    for case in cases:
        if case["task"] != task or case["reference_base"] < limit:
            continue
        prompt = ev.base_ids(tok, case["prompt"])
        full = ev.base_ids(tok, case["prompt"] + case["answer"])
        ids = full[len(prompt) : len(prompt) + limit]
        if (
            full[: len(prompt)] == prompt
            and len(ids) == limit
            and ev.EOS.isdisjoint(ids)
        ):
            eligible.append((case, prompt, ids))
    if len(eligible) < width:
        raise ValueError(f"Not enough valid references for {task}")
    codec = LZWCompressor(**cfg)
    samples, answers, compressed = [], [], []
    for i in range(width):
        case, prompt, ids = eligible[(2 * i + 1) * len(eligible) // (2 * width)]
        _, units = reachable_answer(prompt, ids, cfg, codec, False)
        answers.append(ids)
        compressed.append(units)
        samples.append(
            {
                "id": case["id"],
                "task": task,
                "template": False,
                "prompt": case["prompt"],
            }
        )
    return samples, answers, compressed


class Force:
    """Retain normal argmax, readback, dictionary updates, padding and stop logic."""

    def __init__(self, paths, pad, *, device="cuda"):
        self.path = torch.tensor(
            list(zip_longest(*paths, fillvalue=pad)), device=device, dtype=torch.long
        ).unsqueeze(-1)
        self.i = 0

    def __call__(self, logits, *_):
        ids = self.path[self.i]
        self.i += 1
        return logits.scatter_(1, ids, float("inf"))


@torch.inference_mode()
def measure(mode, models, samples, answers, compressed):
    name = mode.split("-")[0]
    model, tok, cfg = models[name]
    paths = answers if mode in ("E3-base", "R0") else compressed
    policy = Force(paths, cfg["pad_token_id"])
    torch.cuda.synchronize()
    start = perf_counter()
    rows = ev.generate(
        model,
        tok,
        cfg,
        samples,
        "R0" if name == "R0" else "R2",
        len(answers[0]),
        policy=policy,
        compact=False,
    )
    torch.cuda.synchronize()
    elapsed = perf_counter() - start
    for row, target, units in zip(rows, answers, paths, strict=True):
        if row["expanded_ids"] != target or row["emitted_ids"] != units:
            raise ValueError(f"Invalid replay for {row['id']}")
    return {
        "seconds": elapsed,
        "steps": policy.i,
        "input_width": max(r["input_units"] for r in rows),
        "output_units": sum(r["output_units"] for r in rows),
        "output_base": sum(map(len, answers)),
    }


def run(dest):
    torch.manual_seed(42)
    if torch.cuda.device_count() != 1:
        raise ValueError("Reserve one GPU")
    dest.mkdir(parents=True, exist_ok=False)
    tok, cfg = eval_data.tokenizer_config()
    cases = bench.cases("main")
    plans = [
        traces(cases, tok, cfg, t, 32, n)
        for t, n in [("mbpp", 64), ("humaneval", 64), ("math500", 128)]
    ]
    models = {a: bench.load(resolve(ROOT, a), "C") for a in ARMS}
    for mode in MODES:
        samples, answers, _ = plans[0]
        short = [a[:8] for a in answers]
        measure(mode, models, samples, short, short)
    for plan in plans:
        samples, answers, _compressed = plan
        task = samples[0]["task"]
        runs = []
        for i in range(len(MODES)):
            run = {}
            for name in MODES[i:] + MODES[:i]:
                run[name] = measure(name, models, *plan)
            print(
                task, i, {k: round(v["seconds"], 3) for k, v in run.items()}, flush=True
            )
            runs.append(run)
        result = {
            "samples": [a["id"] for a in samples],
            "runs": runs,
            "median_seconds": {a: median(r[a]["seconds"] for r in runs) for a in MODES},
        }
        ev.atomic(dest / f"{task}.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    run(p.parse_args().dest)
