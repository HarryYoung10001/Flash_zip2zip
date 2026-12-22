"""Offline CPU checks of training-only data, including causal completion boundaries."""

import random
from collections import namedtuple

import pytest

from . import corpus, corpus_mix, corpus_verify


def test_dedup_matches_exhaustive_jaccard():
    rnd = random.Random(42)
    seen = corpus.Seen()
    retained = []
    for i in range(600):
        initial = rnd.randrange(2, 100)
        perturb = rnd.randrange(0, initial // 3 + 1)
        grams = sorted(
            set(range(initial)) - set(rnd.sample(range(initial), perturb))
            | set(rnd.sample(range(100, 200), perturb))
        )
        expected = any(len(set(grams) & old) * 5 >= 4 * len(set(grams) | old) for old in retained)
        assert seen.near(grams) == expected
        if not expected:
            assert seen.add((i, set(), [(i, grams)])) is None
            retained.append(set(grams))


def test_eval_has_priority_and_later_ultrachat_turns_block_document():
    seen = corpus.Seen()
    seen.exclude([{"id": "eval", "prompt": "How many apples remain after selling 10?", "code": ""}])
    row = {
        "source": corpus.ULTRA,
        "id": "chat",
        "answer": (
            "<|user|>Say hello<|end|><|assistant|>Hello<|end|>"
            "<|user|>how many apples remain after selling 21?<|end|><|assistant|>23<|end|>"
        ),
    }
    assert corpus.features(row, seen.heldout, seen.frequent) == "contained_eval"
    assert seen.add(corpus.prepare("other", ["Say hello"], [], ())) is None
    assert (
        seen.add(corpus.prepare("changed", ["How many apples remain after selling 20?"], [], ()))
        == "template"
    )


def test_renames_docstrings_types_and_codes_across_styles():
    first = 'def foo(x):\n    """Hello"""\n    return x + 1'
    second = "def bar(y: int) -> int:\n    return y + 1"
    assert list(corpus.code_keys(first)) == list(corpus.code_keys(second))
    seen = corpus.Seen()
    assert seen.add(corpus.prepare("kod/Apps_1_I", ["A new task"], [first], ())) is None
    assert seen.add(corpus.prepare("kod/Apps_1_C", ["Same task"], [second], ())) == "same_id"
    assert seen.add(corpus.prepare("other", ["Another task"], [second], ())) == "ast"


TESTS = """from solution import foo
import pytest
def test_a():
    assert foo(1) == 2

def test_b():
    assert foo(2) == 3
"""


def test_pytest_subset_executes_all_and_rejects_skipped_tests():
    converted = corpus_verify.adapt_tests(TESTS, "foo")
    assert converted.endswith("test_a()\ntest_b()")
    assert "solution" not in converted and "pytest" not in converted
    assert corpus_verify.adapt_tests(TESTS + "    yield 1\n", "foo") is None
    assert corpus_verify.adapt_tests(TESTS + "    def numbers():\n        yield 1\n", "foo")
    for change in ["@pytest.mark.skip\ndef test_b()", "def test_b(tmp_path)", "def test_a()"]:
        assert corpus_verify.adapt_tests(TESTS.replace("def test_b()", change), "foo") is None
    assert corpus_verify.adapt_tests(TESTS.replace("assert foo(2)", "assert 2"), "foo") is None


def test_both_code_styles_preserve_tested_source_without_leaking_tests(monkeypatch):
    solution = 'def foo(x):\n    """Add one to x."""\n    return x+1'
    runner = namedtuple("Runner", "run")
    monkeypatch.setattr(
        corpus_verify, "sandbox", lambda: runner(lambda s, _: "passed" if s == solution else "failed")
    )
    row = {
        "solution": solution,
        "test": TESTS,
        "question": "Add one.",
        "benchmark_similarity": 0.7,
        "filter_reason": "",
        "subset": "Taco",
        "question_id": "Taco_1_I",
    }
    instruct = corpus_verify.code_example({**row, "style": "instruct"})
    complete = corpus_verify.code_example({**row, "style": "complete", "question": TESTS})
    assert instruct["answer"] == f"```python\n{solution}\n```<|end|>"
    assert complete["prompt"].endswith('"""Add one to x."""\n')
    assert complete["answer"] == "    return x+1\n```<|end|>"
    assert "test_a" not in complete["prompt"] and "assert" not in complete["answer"]
    assert corpus_verify.code_example({**row, "benchmark_similarity": 0.8}) == "contamination"
    assert (
        corpus_verify.code_example({**row, "style": "instruct", "solution": "def foo(x): return x"})
        == "failed"
    )


def test_symbolic_verifier_requires_parse_and_final_box():
    assert corpus_verify.final_box(r"First \boxed{3}; thus \boxed{\frac{1}{2}}.") == r"\frac{1}{2}"
    assert corpus_verify.final_box(r"\boxed{3") is None
    assert corpus_verify.symbolic_match(r"\frac{1}{2}", "0.5")
    assert not corpus_verify.symbolic_match("3", "4")
    assert not corpus_verify.symbolic_match("", "")
    assert not corpus_verify.symbolic_match(r"\frac{", r"\frac{")


def test_only_exact_recoveries_one_task_per_pair(tmp_path, monkeypatch):
    docs = [("Q1", "A1"), ("Q2", "A2")]
    text = "Q1\n\nA1\nQ2\n\nA2"
    mixed = [(corpus_mix.NUMINA, text), (corpus_mix.NUMINA, text[:-1]), ("raw", "Article")]
    monkeypatch.setattr(corpus_mix, "records", lambda name, *_: docs if name == "numina" else mixed)
    monkeypatch.setattr(corpus_mix, "ROOT", tmp_path)
    monkeypatch.setattr(corpus, "ROOT", tmp_path)
    corpus_mix.prepare_mix()
    rows = list(corpus.repaired())
    assert len(rows) == 3
    assert rows[0]["answer"] == "A1<|end|>"
    assert rows[1]["prompt"] == "<|user|>\nQ2<|end|>\n<|assistant|>\n"
    assert rows[2]["prompt"] == "" and rows[2]["answer"] == "Article"
    (tmp_path / "mix-repaired.jsonl").write_text("corrupt")
    with pytest.raises(ValueError):
        list(corpus.repaired())


def test_supplemental_checks_do_not_change_the_eval_index(monkeypatch):
    import json

    from . import corpus_demos

    seen = corpus.Seen()
    seen.exclude([{"id": "math500/demo/0", "prompt": "How far can a cat run in 6 minutes?", "code": ""}])
    monkeypatch.setattr(corpus_demos, "subset", seen, raising=False)
    valid = corpus_verify.example("mix/1", corpus_mix.NUMINA, "What is 4+5?", "9")
    bad = corpus_verify.example("mix/2", corpus_mix.NUMINA, "Test", "How far can a cat run in 4 minutes?")
    batch = [json.dumps(row).encode() + b"\n" for row in (valid, bad)]
    for _ in range(2):
        stats, keep = corpus_demos.check_batch(batch)
        assert stats == {"kept": 1, "answer": 1}
        assert keep == batch[0]


def test_reject_truncated_stream(tmp_path, monkeypatch):
    import hashlib

    from . import corpus_demos

    monkeypatch.setattr(corpus_demos, "ROOT", tmp_path)
    path = tmp_path / "mix.jsonl"
    path.write_bytes(b"one\ntwo\n")
    digest = hashlib.sha256()
    assert list(corpus_demos.source_lines(digest, False)) == [b"one\n", b"two\n"]
    assert digest.hexdigest() == corpus.sha256(path)
    path.write_bytes(b"one\ntwo")
    with pytest.raises(ValueError):
        list(corpus_demos.source_lines(hashlib.sha256(), False))


def test_cached_verification_rejects_changed_shard(tmp_path, monkeypatch):
    monkeypatch.setattr(corpus, "ROOT", tmp_path)
    target = tmp_path / "code-verified" / "0000.json"
    target.parent.mkdir()
    target.write_text('{"rows": [{"id": "test"}]}')
    manifest = {"shards": {target.name: corpus.sha256(target)}}
    monkeypatch.setattr(corpus, "verification_manifest", lambda _: manifest)
    assert list(corpus.verified("code")) == [{"id": "test"}]
    target.write_text('{"rows": []}')
    with pytest.raises(ValueError):
        list(corpus.verified("code"))
