"""Run the packed-head experiments serially with clean-device checks."""

import argparse
import json
import sys
from pathlib import Path

from quality import evaluation
from quality.packed import IMPLEMENTATIONS
from recovery import idle_gpu
from recovery.packed_bench import LOADS, difference


def monitored(root, pool, wait, stage, module, *args):
    for attempt in range(1, 4):
        folder = root / f"{stage}-{attempt}"
        data = folder / "data"
        status = idle_gpu.run(
            folder / "watch",
            pool,
            wait,
            [sys.executable, "-u", "-m", f"recovery.packed_{module}", str(data), *args],
        )
        if status == 0:
            return data
        print(f"Discarding {folder} (status {status})", flush=True)
    raise RuntimeError(f"Three invalid runs of {stage}")


def read(data, name="summary"):
    return json.loads((data / f"{name}.json").read_bytes())


def verification(trials, candidates):
    """Audit the saved raw outputs independently of the in-process checks."""
    verified = {}
    for load, (limit, _) in LOADS.items():
        if load == "quick":
            continue
        folder = trials / "verify" / load
        for impl in candidates:
            count = 0
            for path in (folder / "dense").glob("*-[0-9]*.json"):
                baseline = json.loads(path.read_bytes())
                observed = json.loads((folder / impl / path.name).read_bytes())
                if difference(baseline, observed):
                    raise ValueError(f"Output drift in {load}/{impl}/{path.name}")
                count += len(baseline)
            if count != 3 * limit:
                raise ValueError(f"Incomplete {load}/{impl}")
            verified.setdefault(impl, {})[load] = count
    return verified


def run(root, pool, wait, candidates):
    root.mkdir(parents=True, exist_ok=False)
    profile = monitored(root, pool, wait, "baseline", "profile")
    micro = monitored(root, pool, wait, "micro", "micro", str(profile))
    checks = read(micro)
    eligible = [
        impl
        for impl in candidates
        if all(
            checks[k][impl]["failed"] == 0
            for k in ("torch.float32", "torch.bfloat16", "real")
        )
    ]
    report = {
        "profile": read(profile),
        "refill_profile": read(profile / "refill"),
        "operators": checks,
        "eligible": eligible,
        "passed_timing": False,
    }
    if eligible:
        trials = monitored(
            root, pool, wait, "trials", "bench", "--packed-impl", *eligible
        )
        report.update(read(trials, "decision"))
        if "best" in report:
            report["screen"] = read(trials, "screen")
            report["exact_matches"] = verification(trials, report["screen"])
            best = report["best"]
            post = monitored(root, pool, wait, "post", "profile", "--packed-impl", best)
            report["post"] = read(post)
            report["post_refill"] = read(post / "refill")
            for load in ("compact", "static", "refill", "single"):
                folder = trials / best / load
                if folder.exists():
                    report[load] = read(folder)
    evaluation.atomic(root / "report.json", report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--gpus", required=True)
    p.add_argument("--wait", type=float, default=120)
    p.add_argument(
        "--packed-impl",
        choices=IMPLEMENTATIONS[1:],
        nargs="+",
        default=IMPLEMENTATIONS[1:],
    )
    a = p.parse_args()
    run(a.output, [int(i) for i in a.gpus.split(",")], a.wait, a.packed_impl)
