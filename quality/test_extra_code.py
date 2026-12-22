"""Offline checks for the independently reported external code benchmark."""

import json
from collections import Counter

import pytest

from quality import data, extra_code
from quality.scoring import Scorer, _program


@pytest.mark.parametrize("body", [
    "pass", "return True", "assert True", "assert candidate(1)", "assert f(1) == 3",
    "assert candidate(1) == candidate(1)", "return\n    assert candidate(1) == 2",
])
def test_empty_or_ineffective_checks_are_rejected(body):
    assert extra_code._test_count("def check(candidate):\n    " + body) == 0


def test_seeded_selection_stratifies_and_backfills():
    pool = [dict(id=f"leetcode/{d}/{i}", difficulty=d) for d, n in extra_code.POOL.items() for i in range(n)]
    subset = extra_code._select(pool)
    assert subset == extra_code._select(pool[::-1])
    assert Counter(r["difficulty"] for r in subset) == {"Easy": 31, "Medium": 65}
    assert len(extra_code._select(pool[:99])) == 96
    assert len(extra_code._select(pool[:50])) == 50


def test_changed_dataset_rejected(tmp_path):
    wrong = tmp_path / "unexpected.jsonl"
    wrong.write_text("{}\n")
    with pytest.raises(ValueError, match="Unrecognized LeetCode"):
        extra_code.prepare(wrong, tmp_path)


def test_external_manifest_and_hidden_tests():
    path = extra_code.OUTPUT / "external.jsonl"
    if not path.is_file():
        pytest.skip("Run python -m quality.extra_code to generate the external set")
    raw = {f"leetcode/{r['question_id']}": r for r in data._jsonl(extra_code.OUTPUT / "lc.jsonl")
           if r["difficulty"] in extra_code.POOL}
    manifest = json.loads(path.with_name("external-manifest.json").read_text())
    rows = data._jsonl(path)
    assert data.checksum(path) == extra_code.EXTERNAL_SHA256 == manifest["sha256"]
    assert len(raw) == len(manifest["checks"]) == 149
    assert set(manifest["checks"]) == set(raw)
    assert manifest["ids"] == [r["id"] for r in rows]
    assert len(rows) == min(96, sum(manifest["eligible"].values()))
    assert Counter(r["difficulty"] for r in rows) == manifest["counts"]
    for row in rows:
        record = raw[row["id"]]
        audit = manifest["checks"][row["id"]]
        assert row == extra_code._case(record)
        assert audit["status"] == "passed" and not audit["excluded"]
        assert audit["assertions"] == extra_code._test_count(record["test"]) > 0
        assert record["input_output"] and 0 < audit["completion_tokens_with_eos"] <= 512
        assert record["problem_description"].strip() in row["prompt"]
        assert record["starter_code"].rstrip() in row["prompt"]
        assert len(row["prompt"]) <= 2000
        for field in ("test", "completion", "response"):
            if record[field]:
                assert record[field] not in row["prompt"]
        assert row["answer"] == record["completion"]
        assert row["test_list"] == [record["test"], f"check({record['entry_point']})"]
        assert "class Solution" not in row["test_setup_code"]
        candidate, tests = _program(row, row["answer"])
        assert candidate == row["test_setup_code"] + "\n" + row["answer"]
        assert tests.endswith(row["test_list"][-1])
    invalid = dict(raw[rows[0]["id"]], prompt="def reveal(): pass")
    with pytest.raises(ValueError, match="boilerplate"):
        extra_code._case(invalid)


def test_annotated_class_in_wasi():
    pytest.importorskip("wasmtime")
    try:
        data.resource("python-3.12.0.wasm", offline=True)
    except FileNotFoundError as error:
        pytest.skip(str(error))
    scorer = Scorer()
    case = dict(id="leetcode/example", task="mbpp", test_setup_code="from typing import List",
                test_list=["def check(candidate):\n    assert candidate([1, 2]) == 3", "check(Solution().total)"])
    prefix = "class Solution:\n    def total(self, xs: List[int]) -> int:\n        return "
    assert scorer.score(case, prefix + "sum(xs)")["correct"]
    assert not scorer.score(case, prefix + "0")["correct"]
