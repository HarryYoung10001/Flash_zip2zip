"""Build a separate, pinned LeetCode transfer evaluation with WASI reference checks."""

import argparse
import ast
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from . import data
from .scoring import DEFAULT_LIMITS, Scorer

OUTPUT = data.DATA / "transfer"
SOURCE_URL = ("https://huggingface.co/datasets/newfacade/LeetCodeDataset/resolve/"
              "215604aeed660029df7de2fea5a4d7b6ed476a08/LeetCodeDataset-test.jsonl")
SOURCE_SHA256 = "aec951945feb555b4c72783519452a7a0437ca8c6e5624a83d0ae888718fa4ed"
# Inspected upstream boilerplate. Only imports, infinity, list/tree definitions and helpers.
# The second variant additionally imports heapq, itertools and sortedcontainers.
SETUP_HASHES = {
    "e0b2fe9f4d635e0abb69c06d56f00d0e18ba414d30c15df159393666dd9dd8c6",
    "c19ee31b3ece854c7aac7e366500c9cc62594f63ff4c6e56620f0ebd90ae62d4",
}
POOL = {"Easy": 48, "Medium": 101}
MAX_PROMPT, MAX_COMPLETION, CAP = 2000, 512, 96
EXTERNAL_SHA256 = "5071d280f441ac0f2c5821347705184c23ff5653f424d9e0ea198bda479ad389"


def _test_count(test):
    """Count only executable, direct assertions against the candidate's actual return."""
    try:
        nodes = ast.parse(test).body
    except SyntaxError:
        return 0
    if len(nodes) != 1 or not isinstance(nodes[0], ast.FunctionDef):
        return 0
    check = nodes[0]
    if check.name != "check" or check.decorator_list or [a.arg for a in check.args.args] != ["candidate"]:
        return 0
    for stmt in check.body:
        if not isinstance(stmt, ast.Assert) or not isinstance(stmt.test, ast.Compare):
            return 0
        expr = stmt.test
        if len(expr.ops) != 1 or not isinstance(expr.ops[0], ast.Eq):
            return 0
        if not isinstance(expr.left, ast.Call) or not isinstance(expr.left.func, ast.Name):
            return 0
        if expr.left.func.id != "candidate" or any(isinstance(n, ast.Name) and n.id == "candidate"
                                                   for n in ast.walk(expr.comparators[0])):
            return 0
    return len(check.body)


def _case(raw):
    setup = raw["prompt"].partition("class Solution")[0]
    if hashlib.sha256(setup.encode()).hexdigest() not in SETUP_HASHES:
        raise ValueError("Unexpected LeetCode boilerplate")
    method = re.fullmatch(r"Solution\(\)\.([A-Za-z_]\w*)", raw["entry_point"])
    if not method or not re.search(rf"\bdef\s+{method[1]}\s*\(", raw["starter_code"]):
        raise ValueError("Public entry point and starter signature differ")
    prompt = (raw["problem_description"].strip() +
              "\n\nReturn only complete Python code implementing the following class, with any required imports.\n\n" +
              raw["starter_code"].rstrip())
    return dict(id=f"leetcode/{raw['question_id']}", task="mbpp", difficulty=raw["difficulty"],
                prompt=prompt, answer=raw["completion"], test_setup_code=setup,
                test_list=[raw["test"], f"check({raw['entry_point']})"])


def _select(eligible):
    """Preserve the original difficulty mix as closely as available counts allow."""
    easy = sorted((r for r in eligible if r["difficulty"] == "Easy"), key=data._rank)
    medium = sorted((r for r in eligible if r["difficulty"] == "Medium"), key=data._rank)
    size = min(CAP, len(eligible))
    target = round(size * POOL["Easy"] / sum(POOL.values()))
    n_easy = max(size - len(medium), min(len(easy), target))
    return sorted(easy[:n_easy] + medium[:size - n_easy], key=data._rank)


def build(source):
    from tokenizers import Tokenizer

    if data.checksum(source) != SOURCE_SHA256:
        raise ValueError("Unrecognized LeetCode source")
    from runtime.request_state_setup import DEFAULT_MODEL_DIR
    tokenizer_file = DEFAULT_MODEL_DIR / "tokenizer.json"
    if data.checksum(tokenizer_file) != data.TOKENIZER_FILES["tokenizer.json"]:
        raise ValueError("Unexpected Phi tokenizer")
    tokenizer = Tokenizer.from_file(str(tokenizer_file))
    pool = [r for r in data._jsonl(source) if r["difficulty"] in POOL]
    if Counter(r["difficulty"] for r in pool) != POOL or len(set(r["question_id"] for r in pool)) != len(pool):
        raise ValueError("Unexpected LeetCode pool")
    scorer = Scorer()
    eligible, checks = [], {}
    for raw in pool:
        case = _case(raw)
        assertions = _test_count(raw["test"])
        tokens = len(tokenizer.encode(case["answer"] + "<|end|>", add_special_tokens=False).ids)
        # All 149 references run inside the same WASI setup as model completions.
        result = scorer.score(case, case["answer"])
        reasons = []
        if not result["correct"]:
            reasons.append("reference")
        if not assertions or not raw["input_output"]:
            reasons.append("invalid_tests")
        if len(case["prompt"]) > MAX_PROMPT:
            reasons.append("prompt_length")
        if tokens > MAX_COMPLETION or not case["answer"].strip():
            reasons.append("completion_length")
        checks[case["id"]] = dict(difficulty=case["difficulty"], assertions=assertions,
                                  status=result["program_status"], prompt_chars=len(case["prompt"]),
                                  completion_tokens_with_eos=tokens, excluded=reasons)
        if not reasons:
            eligible.append(case)
    selected = _select(eligible)
    if not selected:
        raise ValueError("No valid external cases")
    payload = "".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in selected)
    manifest = dict(source=SOURCE_URL, source_sha256=SOURCE_SHA256, seed=data.SEED, pool=POOL,
                    max_prompt_chars=MAX_PROMPT, max_completion_tokens_with_eos=MAX_COMPLETION, limit=CAP,
                    tokenizer_sha256=data.TOKENIZER_FILES["tokenizer.json"], wasi_limits=DEFAULT_LIMITS,
                    runtime_sha256=data.CORE["python-3.12.0.wasm"][0], checks=checks,
                    statuses=dict(Counter(c["status"] for c in checks.values())),
                    eligible=dict(Counter(c["difficulty"] for c in eligible)),
                    counts=dict(Counter(c["difficulty"] for c in selected)),
                    ids=[c["id"] for c in selected], sha256=hashlib.sha256(payload.encode()).hexdigest())
    return payload, manifest


def prepare(source=OUTPUT / "lc.jsonl", output=OUTPUT):
    payload, manifest = build(source)
    if manifest["sha256"] != EXTERNAL_SHA256:
        raise ValueError(f"External split differs from pinned version: {manifest['sha256']}")
    output.mkdir(parents=True, exist_ok=True)
    data._write(output / "external.jsonl", payload)
    data._write(output / "external-manifest.json", json.dumps(manifest, sort_keys=True, indent=2) + "\n")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, help="Use an offline copy instead of the pinned download")
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if args.source is None:
        args.source = data.resource("transfer/lc.jsonl", {"transfer/lc.jsonl": (SOURCE_SHA256, SOURCE_URL)})
    result = prepare(**vars(args))
    print(result["counts"], result["sha256"])
