"""Freeze the phase-three inputs and check old controls before reuse."""

import shutil
from functools import cache
from pathlib import Path

from quality.evaluation import atomic
from quality.training import digest
from recovery.setup import ROOT, sha256, verify_models
from recovery.train import counts_report
from recovery.validation import data, learning
from recovery.verify import recount, replay_mix
from recovery.windows import Windows

from .jobs import BRANCHES, LINES, OUT
from .prepare import DEST, Original, prepare


def require(condition, label):
    if not condition:
        raise ValueError(str(label))


def files(directory):
    manifest = directory / "manifest.json"
    for name, expected in data.read(manifest)["files"].items():
        require(sha256(directory / name) == expected, directory / name)
    return sha256(manifest)


@cache
def totals(arm, steps):
    return counts_report(recount(Windows(ROOT, arm), steps))


def historical(name):
    root = (data.OUT.parent if name in LINES else data.OUT) / "train" / name
    cfg = data.read(root / "config.json")
    fp = cfg.pop("fingerprint")
    done = data.read(root / "done.json")
    arm = name if name in LINES else "E3" if name.startswith("E8") else "E2"
    steps = 8000 if name in LINES else 2000 if name.startswith("E5") else 7000
    windows = Windows(ROOT, arm) if name in LINES else learning.Replay(ROOT, arm, name)
    expected = {
        "arm": arm,
        "steps": steps,
        "seed": 42,
        "global_batch": 16,
        "counts": [12, 2, 2],
        "window": 2048,
        "optimizer": "AdamW",
        "lr": 3e-4,
        "min_lr": 1e-5,
        "warmup": 800,
        "type_loss": 0.05,
        "rank": 32,
        "shared": 8 if arm == "E3" else 32,
        "inputs": windows.digests,
    }
    if name in BRANCHES:
        rank, shared, soft = learning.layout(name)
        source = None
        if steps == 7000:
            parent, _ = learning.parent(arm, windows.digests)
            source = sha256(parent / "verified.json")
        expected.update(
            rank=rank,
            shared=shared,
            soft=soft,
            validation=name,
            parent=source,
            overlay=windows.dependencies,
        )
    require(
        expected.items() <= cfg.items() and fp == digest(cfg) == done["fingerprint"],
        root,
    )
    require(done["totals"] == totals(arm, steps), name + " replay")
    for step in {2000, 6000, 7000, 8000} if name in ("E2", "E3") else {steps}:
        point = root / f"step-{step:05d}"
        meta = data.read(point / "verified.json")
        require(
            meta["step"] == step
            and meta["fingerprint"] == fp
            and sha256(point / "weights.pt") == meta["files"]["weights.pt"],
            point,
        )
    return str(root)


def check_history():
    result = {}
    for name in (*LINES, *BRANCHES):
        try:
            result[name] = {"path": historical(name), "version": "historical"}
        except (OSError, ValueError, KeyError) as exc:
            result[name] = {"retrain": str(exc)}
        print(name, result[name], flush=True)
    for name in BRANCHES:
        if name.startswith("E5"):
            continue
        parent = "E3" if name.startswith("E8") else "E2"
        if "retrain" in result[parent]:
            result[name] = {"retrain": "parent failed verification"}
        elif "retrain" in result[name]:
            result[parent] = {"retrain": "same version fork required"}
    atomic(OUT / "history.json", result)


def freeze():
    dest = OUT / "data"
    dest.mkdir(exist_ok=True, parents=True)
    data.freeze(dest, data.DATA / "heldout.jsonl")
    hashes = data.read(data.OUT / "manifest.json")["files"]
    for name, expected in hashes.items():
        if name.startswith("ruler-") or name == "process.npz":
            if not (dest / name).exists():
                shutil.copyfile(data.DATA / name, dest / name)
            require(sha256(dest / name) == expected, name)
    return {p.name: sha256(p) for p in dest.iterdir() if p.is_file()}


def audit():
    if not (DEST / "manifest.json").exists():
        prepare()
    verify_models()
    inputs = {"original": files(DEST)}
    for line in Path("recovery/windows.sha256").read_text().splitlines():
        expected, path = line.split()
        folder = Path(path).parent
        inputs[folder.name] = files(folder)
        require(inputs[folder.name] == expected, path)
    replay = [replay_mix(w) for w in (Original(), Windows(ROOT, "E2"))]
    if not (OUT / "history.json").exists():
        check_history()
    record = {
        "inputs": inputs,
        "replayed": replay,
        "assets": freeze(),
        "history": sha256(OUT / "history.json"),
    }
    target = OUT / "inputs.json"
    if target.exists():
        require(data.read(target) == record, "Phase three inputs changed")
    atomic(target, record)


if __name__ == "__main__":
    audit()
