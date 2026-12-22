"""Freeze held-out candidates and paired retrieval prompts without modifying historical splits."""

import ast
import hashlib
import json
import os
import random
from collections import Counter
from itertools import batched
from multiprocessing import get_context
from pathlib import Path

from quality import data
from recovery import corpus as c
from recovery import corpus_verify as verify
from recovery.corpus_demos import screening_index

OUT = Path("outputs/recovery/validation")
DATA = OUT / "data"
ROOT = c.ROOT


def read(path):
    return json.loads(path.read_bytes())


def write(path, rows):
    data._write(path, "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))


def mix_hits(lines):
    hits = set()
    for line in lines:
        row = json.loads(line)
        text = row["prompt"] + row["answer"]
        hits.update(
            key for _, key in subset.heldout.iter(" " + c.normalized(text) + " ")
        )
        if row["prompt"]:
            row["text"] = row["prompt"].split("<|end|>")[0].split("<|user|>")[-1]
        record = c.features(row, None, subset.frequent)
        if isinstance(record, str):
            continue
        _, codes, pending = record
        hits.update(ast_ids[k] for k in codes if k in ast_ids)
        for key, grams in pending:
            if key in templates:
                hits.add(templates[key])
            if subset.near(grams):
                values = set(grams)
                for idx in {
                    i
                    for g in grams[: len(grams) // 4 + 1]
                    for i in subset.postings.get(g, ())
                }:
                    old = subset.grams[idx]
                    if len(values.intersection(old)) * 9 >= (len(old) + len(grams)) * 4:
                        hits.add(uids[idx])
    return hits


def remove_mix(rows):
    global subset, ast_ids, templates, uids
    subset, ast_ids, templates, uids = c.Seen(), {}, {}, []
    for row in rows:
        key = row["id"]
        record = c.features(row, None, subset.frequent)
        _, codes, [(template, _grams)] = record
        subset.add(record, evaluation=True)
        uids.append(key)
        ast_ids.update(dict.fromkeys(codes, key))
        templates[template] = key
        subset.heldout.add_word(" " + c.normalized(row["text"]) + " ", key)
    subset.heldout.make_automaton()
    hits = set()
    path = ROOT / "mix-final.jsonl"
    if c.sha256(path) != read(ROOT / "mix-final-audit.json")["sha256"]:
        raise ValueError("Changed mixed corpus")
    with path.open("rb") as f, get_context("fork").Pool(12) as pool:
        for group in pool.imap_unordered(mix_hits, batched(f, 256)):
            hits.update(group)
    print("Removed mixed corpus matches", len(hits), flush=True)
    return [r for r in rows if r["id"] not in hits]


def restore_tests(rows):
    wanted = {r["id"]: r for r in rows if r["id"].startswith("kod/")}
    for original in verify.code_rows():
        key = f"kod/{original['question_id']}"
        if key not in wanted:
            continue
        row = wanted[key]
        if original["solution"].strip() != row["code"]:
            continue
        function = next(
            n for n in ast.parse(row["code"]).body if isinstance(n, ast.FunctionDef)
        )
        tests = verify.adapt_tests(original["test"], function.name)
        if (
            not tests
            or hashlib.sha256(tests.encode()).hexdigest() != row["test_sha256"]
        ):
            raise ValueError(f"Changed tests for {key}")
        if verify.sandbox().run(row["code"], tests) != "passed":
            raise ValueError(f"Reference failed {key}")
        row.update(tests=tests, original_tests=original["test"])
        del wanted[key]
        if not wanted:
            return
    if wanted:
        raise ValueError(f"Missing original tests for {len(wanted)} tasks")


def freeze(destination=DATA, exclude=None):
    if (destination / "heldout.jsonl").exists():
        return
    index = screening_index()
    excluded = {r["id"] for r in data._jsonl(exclude)} if exclude else set()
    pending = []
    for domain in ("math", "code"):
        path = ROOT / f"{domain}.jsonl"
        if c.sha256(path) != read(ROOT / f"{domain}-audit.json")["sha256"]:
            raise ValueError("Ranking pool changed")
        ranked = {r["id"] for r in data._jsonl(path)}
        for r in c.verified(domain):
            if r["id"] in ranked or r["id"] in excluded:
                ranked.discard(r["id"])
                index.add(c.features(r, None, index.frequent), evaluation=True)
            else:
                pending.append(r)
        if ranked:
            raise ValueError("Missing verified candidates")
    random.Random(42).shuffle(pending)
    quota = {"augmented_math": 512, "instruct": 256, "complete": 256}
    counts = Counter()
    rows = []
    for row in pending:
        key = row["source"].split("/")[-1]
        if key not in quota or counts[key] >= quota[key] + 200:
            continue
        if next(
            index.heldout.iter(" " + c.normalized(row["prompt"] + row["answer"]) + " "),
            None,
        ):
            continue
        if not index.add(c.features(row, index.heldout, index.frequent)):
            rows.append(row)
            counts[key] += 1
    print("Disjoint reserve", counts, flush=True)
    pool = remove_mix(rows)
    held = []
    for key, n in quota.items():
        selected = [r for r in pool if r["source"].endswith("/" + key)][:n]
        if len(selected) != n:
            raise ValueError(f"Only {len(selected)} {key} cases")
        held.extend(selected)
    dev = [
        r
        for domain in ("math", "code")
        for r in data._jsonl(ROOT / f"dev/{domain}.jsonl")
    ]
    if len(dev) != 256 or len({r["id"] for r in held + dev}) != 1280:
        raise ValueError("Invalid holdout")
    verified_code = {
        r["id"]: r for r in c.verified("code") if r["id"] in {x["id"] for x in dev}
    }
    for row in dev:
        if row["id"].startswith("kod/"):
            row["code"] = verified_code[row["id"]]["code"]
    restore_tests(held + dev)
    write(destination / "dev.jsonl", dev)
    write(destination / "heldout.jsonl", held)


def ruler():
    from quality.evaluation import base_ids, fingerprint
    from recovery.eval_data import tokenizer_config

    tok, _ = tokenizer_config()
    for length in data.RULER_HASHES:
        for keys in (1, 4):
            path = DATA / f"ruler-{length}-{keys}.jsonl"
            if path.exists():
                continue
            raw = path.with_suffix(".raw")
            data._generate_ruler(length, raw, count=100, keys=keys)
            group = data._jsonl(raw)
            if keys == 1:
                old = data.DATA / f"ruler/generated/{length}/validation.jsonl"
                if (
                    data.checksum(old) != data.RULER_HASHES[length]
                    or data._jsonl(old) != group[:25]
                ):
                    raise ValueError("Historical retrieval prompts changed")
            if len(group) != 100 or len({r["input"] for r in group}) != 100:
                raise ValueError("Duplicate retrieval prompts")
            for r in group:
                prompt = tok.apply_chat_template(
                    [{"role": "user", "content": r["input"]}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
                ids = base_ids(tok, prompt)
                [answer] = r["outputs"]
                r.update(
                    task="ruler",
                    id=f"ruler/{length}/{keys}/{r['index']}",
                    prompt=prompt,
                    answer=answer,
                    input_base=len(ids),
                    prompt_hash=fingerprint(ids),
                    length=length,
                    keys=keys,
                )
            write(
                path,
                [
                    {k: v for k, v in r.items() if k not in ("input", "outputs")}
                    for r in group
                ],
            )
            raw.unlink()


if __name__ == "__main__":
    import sys

    DATA.mkdir(exist_ok=True, parents=True)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    {"freeze": freeze, "ruler": ruler}[sys.argv[1]]()


def manifest():
    from quality.training import save_json
    from recovery.evaluate import cases
    from recovery.setup import verify_models
    from recovery.validation.learning import parent
    from recovery.windows import Windows

    from .matrix import E0, GROUPS, TRAIN, experiment

    path = OUT / "manifest.json"
    files = sorted(
        p for p in DATA.iterdir() if p.suffix in (".json", ".jsonl", ".npy", ".npz")
    )
    sums = {p.name: c.sha256(p) for p in files}
    if path.exists():
        if read(path)["files"] != sums:
            raise ValueError("Frozen validation data changed")
        return
    if (
        len(data._jsonl(DATA / "heldout.jsonl")) != 1024
        or len(data._jsonl(DATA / "dev.jsonl")) != 256
    ):
        raise ValueError("Incomplete validation data")
    if sum(len(data._jsonl(p)) for p in DATA.glob("ruler-*.jsonl")) != 800:
        raise ValueError("Incomplete retrieval battery")
    if (
        read(DATA / "unit-summary.json")["sha256"] != sums["unit-weights.npy"]
        or "process.npz" not in sums
    ):
        raise ValueError("Missing training overlays")
    verify_models()
    cases()
    for arm in ("E2", "E3"):
        parent(arm, Windows(ROOT, arm).digests)
    for part in ("dev", "mix", "E2"):
        folder = ROOT / "windows" / part
        for filename, expected in read(folder / "manifest.json")["files"].items():
            if c.sha256(folder / filename) != expected:
                raise ValueError(f"Changed training windows {part}/{filename}")
    names = set(TRAIN + E0)
    for base, arms in GROUPS.values():
        names.update([base, *arms])
    save_json(
        path,
        files=sums,
        seed=42,
        groups=GROUPS,
        training=TRAIN,
        experiments=[experiment(k).config() for k in sorted(names)],
        replay={"first": 6001, "last": 7000, "windows": 16000},
        updates=sum(2000 if k.startswith("E5") else 1000 for k in TRAIN),
        heldout=Counter(r["source"] for r in data._jsonl(DATA / "heldout.jsonl")),
        dev=Counter(r["source"] for r in data._jsonl(DATA / "dev.jsonl")),
    )
