"""Offline transfer holdout. No model outputs or scores are inputs to selection."""

import argparse
import ast
import hashlib
import json
import re
import warnings
from collections import Counter
from pathlib import Path

from . import data

OUTPUT = data.DATA / "transfer"
PREVIOUS = ("train", "dev", "test", "history")
GSM_COUNT, MBPP_CAP = 256, 128
FRESH_SHA256 = "e68eed9efdf8aedc316989c42563c6270ef92e6d50eb430ddd9308c8a6bf9111"
# Manual task-level matches missed by lexical overlap. These are alternative algorithms
# for checking triangle angles and counting rotations of a sorted array, respectively.
SAME_PROBLEM = {"mbpp/677": "mbpp/850", "mbpp/802": "mbpp/382"}
BOILERPLATE = set("write a an the python function to check find out if or not given whether is are".split())


def _previous(directory):
    locked = json.loads(Path(data.__file__).with_name("splits.lock.json").read_text())
    previous = []
    for name in PREVIOUS:
        path = directory / f"{name}.jsonl"
        if data.checksum(path) != locked[name]["sha256"]:
            raise ValueError(f"Unrecognized previous split {name}")
        previous.extend(data._jsonl(path))
    return previous, {k: locked[k]["sha256"] for k in PREVIOUS}


def _code_features(row):
    # Ignore wrappers, imports, type hints and docstrings when comparing solutions.
    text = row["prefix"] if row["task"] == "humaneval" else row["prompt"].split("\nReturn only complete Python")[0]
    terms = set(re.findall(r"\w+", text.casefold())) - BOILERPLATE
    tree = ast.parse(row.get("prefix", "") + row["answer"])
    tree.body = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))]
    for node in ast.walk(tree):
        if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and ast.get_docstring(node) is not None:
            node.body = node.body[1:]
        if isinstance(node, ast.arg):
            node.annotation = None
        if isinstance(node, ast.FunctionDef):
            node.returns = None
    normalized = data._code_key(ast.unparse(tree))
    tokens = re.findall(r"\w+|[^\w\s]+", normalized)
    return terms, set(zip(*(tokens[i:] for i in range(5)), strict=False))


def _near(a, b):
    return bool(a and b and 9 * len(a & b) >= 4 * (len(a) + len(b)))  # Jaccard >= 0.8


def _code_conflict(row, features, known):
    match = SAME_PROBLEM.get(row["id"])
    if match in known:
        return "same_problem", match
    words, grams = features
    for other_id, (other_words, other_grams) in known.items():
        if _near(words, other_words):
            return "content_words", other_id
        if _near(grams, other_grams):
            return "program_5grams", other_id
    return None


def select(directory):
    previous, hashes = _previous(directory)
    gs = [data._math(row, "train", i) for i, row in enumerate(
        data._jsonl(data.resource("gsm8k-train.jsonl", offline=True)))]
    mb = [data._mbpp(row) for row in data._jsonl(data.resource("mbpp.jsonl", offline=True))]
    reserved = gs[:64] + [r for r in mb if int(r["id"][5:]) <= 10 or 601 <= int(r["id"][5:]) <= 664]
    excluded = previous + reserved
    used = {r["id"] for r in excluded}
    guard = data._Seen()
    known = {}
    for row in excluded:
        guard.add(row, keep=True)
        if row["task"] in ("mbpp", "humaneval"):
            known[row["id"]] = _code_features(row)
    guard.conflicts.clear()

    pool = sorted((r for r in gs if r["id"] not in used), key=data._rank)
    math = data._take(iter(pool), GSM_COUNT, guard)
    candidates = sorted((r for r in mb if r["id"] not in used), key=data._rank)
    code, rejected = [], {}
    for row in candidates:
        features = _code_features(row)
        conflict = _code_conflict(row, features, known)
        if conflict:
            rejected[row["id"]] = dict(reason=conflict[0], match=conflict[1])
        elif guard.add(row):
            known[row["id"]] = features
            code.append(row)
    for key, match in guard.conflicts.items():
        rejected[key] = dict(reason="prior_guard", match=match)
    rows = data._mix(math, code[:MBPP_CAP])
    if used.intersection(r["id"] for r in rows) or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Transfer ID overlap")
    metadata = dict(seed=data.SEED, previous_sha256=hashes, reserved_ids=[r["id"] for r in reserved],
                    sources={k: data.CORE[k][0] for k in ("gsm8k-train.jsonl", "mbpp.jsonl")},
                    available_after_id_filter=dict(gsm8k=len(pool), mbpp=len(candidates)),
                    eligible_mbpp=len(code), rejected=rejected)
    return rows, metadata


def prepare(output=OUTPUT, directory=data.DATA / "splits"):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)  # Regex literals in MBPP references.
        rows, manifest = select(directory)
    content = "".join(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n" for row in rows)
    digest = hashlib.sha256(content.encode()).hexdigest()
    if digest != FRESH_SHA256:
        raise ValueError(f"Fresh set differs from the pinned version: {digest}")
    manifest.update(sha256=digest, counts=dict(Counter(r["task"] for r in rows)), ids=[r["id"] for r in rows])
    output.mkdir(parents=True, exist_ok=True)
    data._write(output / "fresh.jsonl", content)
    data._write(output / "manifest.json", json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    results = prepare(parser.parse_args().output)
    print(results["counts"], results["sha256"])
