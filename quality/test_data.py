"""CPU-only checks for split integrity, scoring and guest isolation."""

from collections import Counter

import pytest

from quality import data
from quality.scoring import Scorer, math_score


def test_guard_rejects_templates_and_renames():
    seen = data._Seen()
    assert seen.add(dict(id="1", task="gsm8k", prompt="I have 1 bag of 5 apples. How many?"))
    assert not seen.add(dict(id="2", task="gsm8k", prompt="I have 1 bag of 4 apples. How many?"))
    assert seen.add(dict(id="3", task="mbpp", prompt="Sum two numbers", answer="def f(x, y): return x+y"))
    assert not seen.add(dict(id="4", task="mbpp", prompt="Compute total", answer="def g(a, b): return a+b"))
    assert seen.add(dict(id="5", task="mbpp", prompt="Reverse a pair", answer="def r(a,b): return b,a"))
    assert seen.conflicts == {"2": "1", "4": "3"}


def test_guard_rejects_near_duplicate_wording():
    seen = data._Seen()
    prompt = "A shop has two baskets of red apples. If it sells one how many are left"
    assert seen.add(dict(id="a", task="gsm8k", prompt=prompt))
    assert not seen.add(dict(id="b", task="gsm8k", prompt=prompt + " now?"))


def test_pinned_file_drift_rejected(monkeypatch, tmp_path):
    monkeypatch.setattr(data, "DATA", tmp_path)
    (tmp_path / "mbpp.jsonl").write_text("unexpected version")
    with pytest.raises(ValueError, match="SHA-256"):
        data.resource("mbpp.jsonl", offline=True)


def test_core_offline(tmp_path):
    try:
        manifest = data.prepare(tmp_path, core_only=True, offline=True)
    except FileNotFoundError as error:
        pytest.skip(str(error))
    assert manifest["seed"] == 42
    expected = {
        "train": {"gsm8k": 256, "mbpp": 256},
        "dev": {"gsm8k": 90, "mbpp": 90},
        "test": {"gsm8k": 512, "humaneval": 148, "mbpp": 500},
        "history": {"gsm8k": 1319, "humaneval": 16},
    }
    used = {f"gsm8k/train/{i}" for i in range(64)} | {f"mbpp/{i}" for i in range(601, 665)}
    for name, counts in expected.items():
        split = manifest["splits"][name]
        assert split["counts"] == counts
        assert len(set(split["ids"])) == sum(counts.values())
        assert used.isdisjoint(split["ids"])
        used.update(split["ids"])
        path = tmp_path / f"{name}.jsonl"
        assert split["sha256"] == data.checksum(path)
        rows = data._jsonl(path)
        if name in {"train", "dev"}:
            assert set(split["ids"]).isdisjoint(manifest["conflicts"])
        for row in rows:
            if row["task"] == "mbpp":
                assert all(test not in row["prompt"] for test in row["test_list"])
            if row["task"] == "humaneval":
                assert row["test"] not in row["prompt"]
                assert (int(row["id"].split("/")[-1]) < 16) == (name == "history")
    # The ranked ID order is frozen and independent of the process hash seed.
    assert manifest["splits"]["train"]["sha256"] == "d766350daae15bf3dd7095106aec9cad8be90427ca313a8fcc369cba9daa3811"


@pytest.mark.parametrize("text, correct, strict, last_line", [
    ("x\n#### 1,005", True, True, True),
    ("#### 1005.0", True, False, True),
    ("#### 1005 then 4", True, True, False),
    ("#### 4\n#### 1005", False, False, True),
    ("1005\nQuestion: 4", False, False, False),
    ("\\boxed{2}, final answer 1005", True, False, False),
    ("none", False, False, False),
])
def test_math_rules(text, correct, strict, last_line):
    result = math_score("work\n#### 1005", text)
    assert (result["correct"], result["strict"], result["last_line"]) == (correct, strict, last_line)


def test_wasi_only():
    pytest.importorskip("wasmtime")
    try:
        data.resource("python-3.12.0.wasm", offline=True)
    except FileNotFoundError as error:
        pytest.skip(str(error))
    scorer = Scorer()
    case = dict(id="mbpp/example", task="mbpp", test_setup_code="x = 1", test_list=["assert f(x) == 2"])
    assert scorer.score(case, "```python\ndef f(x): return x+1\n```")["correct"]
    for body in ("def f(x): return x", "raise SystemExit(0)", "x = 1", "def f(x): pass\n'''"):
        assert not scorer.score(case, body)["correct"]
    assert scorer.sandbox.run("print('a' * 70000)", "assert True") == "output_limit"
    assert scorer.sandbox.run("while True: pass", "assert True") == "timeout"
    assert scorer.sandbox.run("import time\ntime.sleep(1)", "assert True") == "trapped"
    assert scorer.sandbox.run("x = 3", "assert x == 3") == "passed"
    assert scorer.sandbox.run("pass", "assert x == 3") == "failed"
    human = dict(id="humaneval/example", task="humaneval", entry_point="f", prefix="def f(x):\n",
                 test="def check(candidate): assert candidate(1) == 2")
    assert scorer.score(human, "    return x+1")["correct"]
    assert scorer.score(human, "def f(x): return x+1")["correct"]
    assert not scorer.score(human, "    return x")["correct"]


def test_limits_follow_case_id():
    from quality.scoring import DEFAULT_LIMITS, EXTENDED

    calls = []

    class Record:
        def run(self, body, tests, *, limits):
            calls.append(limits)
            return "passed"

    scorer = Scorer()
    scorer.sandbox = Record()
    for identifier in ("mbpp/123", "mbpp/456"):
        row = dict(id=identifier, task="mbpp", test_setup_code="", test_list=["assert True"])
        for text in ("", "x = 1"):
            assert scorer.score(row, text)["verifiable"]
    assert calls == [EXTENDED["mbpp/123"]] * 2 + [DEFAULT_LIMITS] * 2


def test_pinned_regression():
    path = data.DATA / "splits/regression.jsonl"
    if not path.exists():
        pytest.skip("Run python -m quality.data for regression assets")
    rows = data._jsonl(path)
    assert Counter(r["task"] for r in rows) == {"ifeval": 100, "ruler": 100}
    assert Counter(r["length"] for r in rows if r["task"] == "ruler") == {n: 25 for n in data.RULER_HASHES}
    scorer = Scorer()
    for row in rows:
        if row["task"] == "ifeval":
            assert not scorer.score(row, "")["correct"]
            result = scorer.score(row, "An example. Another example.")
            assert len(result["instruction_results"]) == len(row["instruction_id_list"])
        else:
            assert scorer.score(row, "Answer " + row["answer"]) == {"correct": True, "exact_copy": False}
            assert scorer.score(row, row["answer"]) == {"correct": True, "exact_copy": True}
            assert not scorer.score(row, "unknown")["correct"]
