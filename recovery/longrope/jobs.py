"""Phase three GPU jobs and isolated output paths."""

from functools import partial
from pathlib import Path

from recovery.validation.data import read
from recovery.validation.worker import job as worker

OUT = Path("outputs/recovery/longrope")
job = partial(worker, root=OUT)
BRANCHES = ("E4-3", "E4-1", "E5-4", "E5-5", "E6-1", "E6-2", "E8-2")
LINES = ("E1", "E2", "E3")


def train(pool, limit, seed, mode, name, pilot=False):
    root = OUT / str(seed) / mode
    folder = "pilot" if pilot else "train"
    dest = root / folder / name
    arm = name if name in LINES else "E3" if name.startswith("E8") else "E2"
    args = [
        "recovery.train",
        "--arm",
        arm,
        "--train-rope",
        mode,
        "--seed",
        str(seed),
        "--output",
        str(root),
    ]
    if name == "E9":
        args += ["--original"]
    elif name in BRANCHES:
        args += ["--validation", name]
    if pilot:
        args += ["--pilot"]
    key = f"{folder}-{seed}-{mode}-{name}"
    if not (dest / "done.json").exists():
        job(key, pool, args, limit, 46000 if name.startswith("E8") else 40000, True)
    done = read(dest / "done.json")
    step = done["steps"]
    point = dest / f"step-{step:05d}"
    meta = read(point / "verified.json")
    cfg = read(dest / "config.json")
    if not (
        meta["rope"]["mode"] == mode
        and meta["arm"] == arm
        and meta["step"] == cfg["steps"] == step
        and cfg["seed"] == seed
        and meta["fingerprint"] == done["fingerprint"] == cfg["fingerprint"]
    ):
        raise ValueError(point)
    if pilot and not (point / "smoke.json").exists():
        job("smoke-" + key, pool, ["recovery.smoke", str(point)])
    return point


def pilot(pool, limit):
    for mode in "BC":
        train(pool, limit, 42, mode, "E9", True)
    if not (OUT / "pilot/boundary.json").exists():
        job("boundary", pool, ["recovery.longrope.jobs", "boundary"])


if __name__ == "__main__":
    import sys

    if sys.argv[1] == "boundary":
        from types import SimpleNamespace

        from recovery.validation.boundary import check

        check(
            SimpleNamespace(
                path=OUT / "42/C/pilot/E9/step-00002", base="E2", ablation=""
            ),
            OUT,
        )
