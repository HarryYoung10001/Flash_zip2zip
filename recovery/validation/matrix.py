"""Predeclared comparisons. Names identify immutable checkpoints, routes and policies."""

from dataclasses import asdict, dataclass
from pathlib import Path

OUT = Path("outputs/recovery/validation")
DATA = OUT / "data"
LAYOUTS = {
    "E5-2": (8, 8, False),
    "E5-3": (32, 16, False),
    "E5-4": (32, 24, False),
    "E5-5": (32, 24, True),
}
TRAIN = (
    [f"E4-{i}" for i in range(4)]
    + [f"E6-{i}" for i in range(1, 4)]
    + list(LAYOUTS)
    + [f"E8-{i}" for i in range(3)]
)
ABLATIONS = {
    "zero": {"scale": 0},
    "half": {"scale": 0.5},
    "no-prefill": {"phase": "no-prefill"},
    "no-decode": {"phase": "no-decode"},
    "no-kv": {"special": "no-kv"},
    "only-kv": {"special": "only-kv"},
}
BASES = ("R2", "E1", "E2", "E3")
E0 = ["R0"] + [f"{base}-{mode}" for mode in "BCA" for base in BASES]
GROUPS = {
    "E4": ("E4-0", TRAIN[1:4]),
    "E6": ("E4-0", TRAIN[4:7]),
    "E5": ("E5-0", ["E5-1", *LAYOUTS]),
    "E5-ablation": ("E3-B", ["E5-" + k for k in ABLATIONS]),
    "E8": ("E8-0", TRAIN[-2:]),
}
for base in ("E2", "R2"):
    GROUPS["E7-" + base] = (
        base + "-B",
        [f"E7-{base}-{k}" for k in ("standard", "local", "random")],
    )


@dataclass(frozen=True)
class Experiment:
    name: str
    base: str
    step: int = 8000
    rope: str = "B"
    policy: str = ""
    ablation: str = ""

    @property
    def path(self):
        if self.base.startswith("R"):
            return None
        root = OUT if self.name in TRAIN else OUT.parent
        return (
            root
            / "train"
            / (self.name if self.name in TRAIN else self.base)
            / f"step-{self.step:05d}"
        )

    def config(self):
        return asdict(self) | {"path": str(self.path) if self.path else None}


def experiment(name):
    if name == "R0":
        return Experiment(name, name, rope="A")
    if name in E0:
        return Experiment(name, name[:2], rope=name[-1])
    if name in TRAIN:
        return Experiment(
            name,
            "E3" if name.startswith("E8") else "E2",
            2000 if name in LAYOUTS else 7000,
        )
    if name in ("E5-0", "E5-1"):
        return Experiment(name, "E2" if name == "E5-0" else "E3", 2000)
    if name.removeprefix("E5-") in ABLATIONS:
        return Experiment(name, "E3", ablation=name[3:])
    if name.startswith("E7-"):
        _, base, policy = name.split("-")
        if base in ("E2", "R2") and policy in ("standard", "local", "random", "2", "4"):
            return Experiment(name, base, policy=policy)
    raise ValueError(name)
