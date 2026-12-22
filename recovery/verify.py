"""Recount the window budgets and independently verify a running arm's first resume point."""

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
from zip2zip_compression import LZWCompressor

from quality.training import digest

from .setup import ROOT, core, sha256
from .train import OUT, counts_report
from .windows import BASE, DOMAINS, IGNORE, PAD, STEPS, WIDTH, Windows, config


def replay_mix(data):
    """Check the fast training counts against upstream's decoder on 64 windows per shard."""
    cfg = config()
    codec = LZWCompressor(**cfg)
    upstream = core("data")
    rng = random.Random(42)
    checked = 0
    for shard in data.arrays["mix"]:
        for idx in rng.sample(range(len(shard)), 64):
            row = shard[idx]
            units = row[0].tolist()
            decoded, book = codec.decode(units)
            counts = upstream.online_codebook_counts(units, book, cfg)
            table = row[2:6].T
            if (
                codec.encode(decoded)[0] != units
                or not np.array_equal(row[6], counts.numpy())
                or any(
                    list(table[i, : len(entry)]) != entry or np.any(table[i, len(entry) :] != PAD)
                    for i, entry in enumerate(book.to_list(False))
                )
            ):
                raise ValueError(f"Mixed window mismatch in {shard.filename} at index {idx}")
            checked += 1
    return checked


def recount(data, steps):
    """Count in disk order, independent of device assignment and training collation."""
    totals = np.zeros((3, 5), dtype=np.int64)
    for i, (domain, n) in enumerate(zip(DOMAINS, (12, 2, 2), strict=True)):
        files = data.arrays[domain]
        for offset, file in enumerate(files):
            length = len(range(offset, steps * n, len(files)))
            if length > len(file):
                raise ValueError(f"Missing {domain} windows")
            for start in range(0, length, 1024):
                rows = file[start : min(start + 1024, length)]
                sizes, base, missing, width = rows[:, 7, :4].T
                ids, labels, active = rows[:, 0], rows[:, 1], rows[:, 6]
                valid = np.arange(WIDTH) < sizes[:, None]
                supervised = labels != IGNORE
                if (
                    not supervised.any(-1).all()
                    or np.any(supervised & (~valid | (labels >= BASE + active)))
                    or np.any(ids >= BASE + width[:, None])
                    or np.any(active > width[:, None])
                    or np.any(sizes > WIDTH)
                ):
                    raise ValueError(f"Invalid {domain} window in shard {offset} at {start}")
                totals[i] += np.array(
                    [
                        base.sum(),
                        sizes.sum(),
                        supervised.sum(),
                        missing.sum(),
                        ((ids >= BASE) & valid).sum(),
                    ],
                    dtype=np.int64,
                )
    return totals


def uninterrupted(events):
    start = max(i for i, event in enumerate(events) if event["event"] == "start")
    run = events[start:]
    updates = [r for r in run if r["event"] == "update"]
    if len(updates) < 200:
        raise ValueError("Need 200 consecutive updates in one run")
    for step, record in enumerate(updates, run[0]["step"] + 1):
        if record["step"] != step or not (
            math.isfinite(record["loss"])
            and 0 < record["grad_norm"] < math.inf
            and all(math.isfinite(v) for v in record["domains"].values())
        ):
            raise ValueError(f"Invalid update {step}")
    return run[0], updates


def verify(path, arm, data):
    config = json.loads((path / "config.json").read_text())
    fingerprint = config.pop("fingerprint")
    if digest(config) != fingerprint or config["arm"] != arm or config["inputs"] != data.digests:
        raise ValueError("Different training configuration or window files")
    events = [
        json.loads(line)
        for line in (path / "metrics.jsonl").read_bytes().splitlines(True)
        if line.endswith(b"\n")
    ]
    start, updates = uninterrupted(events)
    last = updates[-1]
    point = path / "step-00200"
    meta = json.loads((point / "verified.json").read_text())
    if (
        meta["step"] != 200
        or meta["arm"] != arm
        or meta["fingerprint"] != fingerprint
        or meta["totals"] != recount(data, 200).tolist()
    ):
        raise ValueError("Incorrect first checkpoint")
    for filename in ("weights.pt", "optimizer.pt"):
        if sha256(point / filename) != meta["files"][filename]:
            raise ValueError(f"Checkpoint mismatch for {filename}")
    restores = [
        r
        for r in events
        if r["event"] in {"reloaded", "start"} and r["step"] >= 200 and meta["at"] <= r["at"] < last["at"]
    ]
    if not restores or last["step"] <= restores[-1]["step"]:
        raise ValueError("Awaiting progress after reload")
    if counts_report(recount(data, last["step"])) != last["totals"]:
        raise ValueError("Incorrect logged token totals")
    recent = updates[-50:]
    seconds = sum(r["seconds"] for r in recent) / len(recent)
    return dict(
        start=start,
        consecutive=len(updates),
        checkpoint=str(point),
        last=last,
        seconds_per_update=seconds,
        remaining_training_hours=(STEPS - last["step"]) * seconds / 3600,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=("E1", "E2", "E3"))
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--budget", action="store_true", help="Count the full budget without a checkpoint")
    group.add_argument(
        "--replay-mix", action="store_true", help="Check mixed windows with the official decoder"
    )
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    data = Windows(ROOT, args.arm)
    if args.budget:
        result = counts_report(recount(data, STEPS))
    elif args.replay_mix:
        result = {"checked": replay_mix(data)}
    else:
        result = verify(args.output / "train" / args.arm, args.arm, data)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
