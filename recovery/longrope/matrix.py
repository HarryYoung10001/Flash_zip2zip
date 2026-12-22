"""Checkpoint ownership is independent of the inference setting."""

import sys
from dataclasses import dataclass
from pathlib import Path

from recovery.validation.data import read
from recovery.validation.matrix import Experiment

from .jobs import BRANCHES, LINES, OUT

CONTROLS = {"E1": "E9", "E2": "E1", "E3": "E2"}
for branch in BRANCHES:
    CONTROLS[branch] = (
        "E2-2000"
        if branch.startswith("E5")
        else "E3-7000"
        if branch.startswith("E8")
        else "E2-7000"
    )
for base in ("E9", "E2"):
    for policy in ("local", "random"):
        CONTROLS[f"E7-{base}-{policy}"] = base


@dataclass(frozen=True)
class Spec(Experiment):
    checkpoint: Path | None = None

    @property
    def path(self):
        return self.checkpoint

    def config(self):
        result = super().config()
        del result["checkpoint"]
        return result


def label(name, mode):
    return f"E9-{mode}{mode}" if name == "E9" else name


def resolve(root, name):
    mode = root.name
    if name in ("R0", "R2"):
        return Spec(name, name, rope="C" if name == "R0" else mode)
    base = name
    policy = ""
    infer = mode
    step = 8000
    if name.startswith("E7-"):
        _, base, policy = name.split("-")
    elif name.startswith("E9-"):
        if name[-2] != mode or name[-1] not in "BC":
            raise ValueError(name)
        base, infer = "E9", name[-1]
    elif name in BRANCHES:
        step = 2000 if name.startswith("E5") else 7000
    elif name not in LINES and name != "E9":
        base, n = name.split("-")
        step = int(n)
    folder = root / "train" / base
    if root == OUT / "42/B" and base != "E9":
        old = read(OUT / "history.json")[base]
        if "path" in old:
            folder = Path(old["path"])
    return Spec(name, base, step, infer, policy, checkpoint=folder / f"step-{step:05d}")


if __name__ == "__main__":
    root = Path(sys.argv[1])
    name, suite = sys.argv[2:]
    if name == "units":
        from recovery.validation.units import score

        score(root / "train/E2/step-06000", root / "data", root.name)
    else:
        # Already-submitted workers can outlive a completed result import.
        if (root / "eval" / name / suite / "done.json").is_file():
            sys.exit(0)
        from .reuse import reuse

        if reuse(root, name, suite):
            sys.exit(0)
        from recovery.validation.bench import run

        run(name, suite, spec=resolve(root, name), root=root, directory=OUT / "data")
