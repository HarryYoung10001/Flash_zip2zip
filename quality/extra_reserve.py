"""Use the unselected, WASI-verified LeetCode cases for method validation."""

import hashlib
import json
from collections import Counter

from . import data, extra_code

EXTERNAL_MANIFEST_SHA256 = "0c3524a1d2b3e09df3d5d3bf8caf923af8a20245a0e534d69fe8201798a13fcd"
RESERVE_SHA256 = "2ae1843d4051cfc76181f497a4003743606e0c6cfafd0efd4ca6dd0bc99d7177"


def prepare(directory=extra_code.OUTPUT, output=None):
    output = directory if output is None else output
    inputs = {
        "lc.jsonl": extra_code.SOURCE_SHA256,
        "external.jsonl": extra_code.EXTERNAL_SHA256,
        "external-manifest.json": EXTERNAL_MANIFEST_SHA256,
    }
    for name, expected in inputs.items():
        if data.checksum(directory / name) != expected:
            raise ValueError(f"Unexpected SHA-256 for {name}")
    prior = json.loads((directory / "external-manifest.json").read_text())
    external = data._jsonl(directory / "external.jsonl")
    used = {row["id"] for row in external}
    eligible = {k for k, check in prior["checks"].items()
                if not check["excluded"] and check["status"] == "passed" and check["assertions"] > 0}
    if len(eligible) != 117 or len(used) != 96 or used != set(prior["ids"]) or not used <= eligible:
        raise ValueError("Inconsistent external selection")
    pending = eligible - used
    rows = sorted((extra_code._case(r) for r in data._jsonl(directory / "lc.jsonl")
                   if f"leetcode/{r['question_id']}" in pending), key=data._rank)
    ids = [r["id"] for r in rows]
    if len(ids) != len(pending) or set(ids) != pending or used.intersection(ids):
        raise ValueError("Missing, duplicate or reused reserve ID")
    if {r["prompt"] for r in external}.intersection(r["prompt"] for r in rows):
        raise ValueError("Reused external prompt")
    payload = "".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in rows)
    if hashlib.sha256(payload.encode()).hexdigest() != RESERVE_SHA256:
        raise ValueError("Reserve content differs from the locked selection")
    manifest = dict(seed=data.SEED, inputs=inputs, sha256=RESERVE_SHA256, ids=ids,
                    counts=dict(Counter(r["difficulty"] for r in rows)), external_id_overlap=0,
                    checks={k: prior["checks"][k] for k in ids})
    output.mkdir(parents=True, exist_ok=True)
    data._write(output / "reserve.jsonl", payload)
    data._write(output / "reserve-manifest.json", json.dumps(manifest, sort_keys=True, indent=2) + "\n")
    return manifest


if __name__ == "__main__":
    result = prepare()
    print(result["counts"], result["sha256"])
