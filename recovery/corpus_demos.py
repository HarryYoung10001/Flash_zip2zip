"""Withhold training-split in-context examples separately from benchmark test questions."""

import argparse
import hashlib
import json
import runpy
import time
from collections import Counter
from itertools import batched
from multiprocessing import get_context

from quality import data
from quality.paper_gsm import source

from .corpus import (
    EXCLUSIONS,
    ROOT,
    Seen,
    features,
    normalized,
    sha256,
    trigrams,
    verified,
)
from .eval_data import asset


def demonstrations():
    folder = EXCLUSIONS.parent
    manifest = json.loads((folder / "manifest.json").read_text())
    if sha256(folder / "cases.jsonl") != manifest["cases"] or sha256(EXCLUSIONS) != manifest["exclusions"]:
        raise ValueError("Evaluation inputs changed")
    train = source()[1]
    with (folder / "cases.jsonl").open() as cases:
        indices = {i for case in map(json.loads, cases) if case["task"] == "gsm8k" for i in case["examples"]}
    for i in sorted(indices):
        yield {"id": f"gsm8k/train/{i}", "prompt": train[i]["question"], "code": ""}
    samples = runpy.run_path(str(asset("tasks_minerva_math_utils.py")))["list_fewshot_samples"]()
    for i, sample in enumerate(samples):
        yield {"id": f"math500/demo/{i}", "prompt": sample["problem"], "code": ""}


def screening_index():
    demos = list(demonstrations()) + data._jsonl(EXCLUSIONS)
    counts = Counter(key for row in demos for key in trigrams(normalized(row["prompt"])))
    index = Seen({key for key, n in counts.items() if n > 1})
    index.exclude(demos)
    return index


def candidates():
    index = screening_index()
    removed = {}
    for domain in ("math", "code"):
        source_file = ROOT / f"{domain}.jsonl"
        audit = json.loads((ROOT / f"{domain}-audit.json").read_text())
        if sha256(source_file) != audit["sha256"] or sha256(EXCLUSIONS) != audit["exclusions_sha256"]:
            raise ValueError(f"Stale or corrupted {domain} corpus")
        ids = {r["id"] for r in data._jsonl(source_file)}
        if len(ids) != audit["counts"]["kept"]:
            raise ValueError(f"Non-unique {domain} IDs")
        excluded = {}
        for row in verified(domain):
            uid = row["id"]
            if uid not in ids:
                continue
            ids.remove(uid)
            # Exact, normalized templates, and >= 80% trigram overlap against
            # each in-context question. The scored tasks were already excluded.
            if next(index.heldout.iter(" " + normalized(row["prompt"] + row["answer"]) + " "), None):
                excluded[uid] = "contained_eval"
                continue
            key = features(row, index.heldout, index.frequent)
            match = index.add(key, check_only=True)
            if match:
                excluded[uid] = match
        if ids:
            raise ValueError("Missing verification records")
        removed[domain] = sorted(excluded)
        print(domain, Counter(excluded.values()), removed[domain], flush=True)
    data._write(ROOT / "demo-exclude.json", json.dumps(removed, indent=2) + "\n")


def source_lines(digest, follow):
    path = ROOT / "mix.jsonl"
    temp = path.with_suffix(".partial")
    if follow and not path.is_file():
        try:
            src = temp.open("rb")
        except FileNotFoundError:
            src = path.open("rb")
    else:
        src = path.open("rb")
    with src:
        progress = time.monotonic()
        while True:
            offset = src.tell()
            line = src.readline()
            if line.endswith(b"\n"):
                digest.update(line)
                yield line
                progress = time.monotonic()
            elif follow and not path.exists() and time.monotonic() - progress < 900:
                src.seek(offset)
                time.sleep(2)
            elif not path.exists() or line:
                raise ValueError("Incomplete mixed data")
            else:
                break


def init_worker(index):
    global subset
    subset = index


def check_line(line):
    row = json.loads(line)
    if row["prompt"]:
        row["text"] = row["prompt"].split("<|user|>\n", 1)[1].split("<|end|>", 1)[0]
        if next(subset.heldout.iter(" " + normalized(row["answer"]) + " "), None):
            return "answer"
    return subset.add(features(row, subset.heldout, subset.frequent), check_only=True)


def check_batch(lines):
    counts = Counter()
    keep = []
    for line in lines:
        reason = check_line(line)
        if reason:
            counts[reason] += 1
        else:
            keep.append(line)
    counts["kept"] += len(keep)
    return counts, b"".join(keep)


def mix(workers, follow):
    index = screening_index()
    digest = hashlib.sha256()
    stats = Counter()
    target = ROOT / "mix-final.jsonl"
    tmp = target.with_suffix(".partial")
    with get_context("fork").Pool(workers, init_worker, (index,)) as pool, tmp.open("wb") as out:
        batches = batched(source_lines(digest, follow), 128)
        for i, (counts, lines) in enumerate(pool.imap(check_batch, batches)):
            stats.update(counts)
            out.write(lines)
            if i % 256 == 0:
                print(i, stats, flush=True)
    for _ in range(60):
        if (ROOT / "mix-audit.json").exists():
            break
        time.sleep(1)
    audit = json.loads((ROOT / "mix-audit.json").read_text())
    if digest.hexdigest() != audit["sha256"] or sum(stats.values()) != audit["counts"]["kept"]:
        raise ValueError("Incomplete source stream")
    checksum = sha256(tmp)
    if target.exists() and sha256(target) != checksum:
        raise ValueError(f"Refusing to overwrite different dataset: {target}")
    tmp.replace(target)
    info = {"sha256": checksum, "input_sha256": digest.hexdigest(), "counts": stats}
    print(info, flush=True)
    data._write(ROOT / "mix-final-audit.json", json.dumps(info, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["candidates", "mix"])
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument(
        "--follow", action="store_true", help="Read an active corpus stream and verify its final digest"
    )
    args = parser.parse_args()
    if args.stage == "candidates":
        candidates()
    else:
        mix(args.workers, args.follow)
