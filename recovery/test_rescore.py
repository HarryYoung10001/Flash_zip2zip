"""CPU regression tests for answer decoding and the independent math verifier."""

from types import SimpleNamespace

import pytest

from quality import evaluation, storage

from . import eval_data, eval_math, evaluate, rescore
from .validation import bench
from .validation.data import read


@pytest.mark.parametrize(
    "raw,wrong",
    [
        (r"11\sqrt{2}", "11"),
        (r"(5,\infty)", "5"),
        ("3, 5, 7", "357"),
        (r"\begin{pmatrix}1&2\\3&4\end{pmatrix}", "4"),
    ],
)
def test_math_reference_preserves_latex(raw, wrong):
    pytest.importorskip("math_verify")
    minerva = {
        "last_boxed_only_string": lambda solution: solution,
        "remove_boxed": lambda box: box[7:-1],
    }
    solution = r"\boxed{" + raw + "}"
    assert eval_math.checked(minerva, solution, solution)
    assert not eval_math.checked(minerva, solution, wrong)
    assert not eval_math.checked(minerva, solution, "")
    assert not eval_math.checked(minerva, r"\boxed{4}", r"$4$ then $\boxed{}$")
    with pytest.raises(ValueError, match="Missing"):
        eval_math.checked(minerva, "", "")


class Tokenizer:
    def decode(self, ids, **kwargs):
        assert ids[0] == 13 and len(ids) == 513
        return "\n    return 42\n```"


def completion(suite):
    case = {
        "id": "kod/0",
        "task": suite + "_code",
        "prompt_hash": "frozen",
        "prompt": "<|assistant|>\n```python\ndef f():\n",
        "source": "KodCode/complete",
        "tests": "assert f() == 42",
    }
    row = {
        "id": case["id"],
        "task": case["task"],
        "prompt_hash": case["prompt_hash"],
        "expanded_ids": [7] * 513,
        "output_base": 513,
        "emitted_ids": [8] * 512,
        "output_units": 512,
        "overshoot": 1,
        "text": "   return 42\n```",
        "correct": False,
        "program_status": "syntax",
    }
    return case, row


def scorer():
    def status(program, tests, **kwargs):
        assert tests == "assert f() == 42"
        return "passed" if program == "def f():\n    return 42" else "syntax"

    return SimpleNamespace(sandbox=SimpleNamespace(run=status))


@pytest.mark.parametrize("suite", ["dev", "heldout"])
def test_completion_keeps_budget_and_restores_first_space(suite):
    case, row = completion(suite)
    bench.score(scorer(), case, row, legacy=True)
    assert not row["correct"] and row["text"].startswith("   return")
    bench.score(scorer(), case, row, tok=Tokenizer())
    assert row["correct"] and row["text"].startswith("    return")
    assert len(row["expanded_ids"]) == 513
    bench.score(scorer(), case, row, tok=Tokenizer())
    assert row["correct"]


def test_instruction_does_not_get_completion_prefix():
    case, row = completion("dev")
    case["source"] = "KodCode/instruct"
    old = row["text"]
    bench.score(scorer(), case, row)
    assert old == row["text"]


def test_math_regrade_keeps_primary_score_and_stop():
    tok = SimpleNamespace(decode=lambda ids, **kwargs: "\n42Problem: next")
    grade = SimpleNamespace(math_checked=lambda case, text: text == "42")
    case = {"task": "math500", "id": "math500/1", "prompt_hash": "A"}
    row = dict(
        case,
        text="42",
        stop_char=2,
        expanded_ids=[4, 5],
        emitted_ids=[32064],
        output_base=2,
        output_units=1,
        correct=False,
    )
    counts = rescore.regrade([row], [case], tok, grade)
    assert counts == {"math_n": 1, "math_legacy": 0, "math_checked": 1}
    assert row["math_checked"] and not row["correct"] and row["text"] == "42"
    with pytest.raises(ValueError, match="Math text"):
        rescore.regrade([dict(row, text="43")], [case], tok, grade)


def test_regrade_isolated_and_checked(tmp_path, monkeypatch):
    source, output = tmp_path / "old", tmp_path / "new"
    case, row = completion("dev")
    monkeypatch.setattr(bench, "cases", lambda *args: [case])
    monkeypatch.setattr(eval_data, "tokenizer_config", lambda: (Tokenizer(), {}))
    monkeypatch.setattr(evaluate, "Scorer", scorer)
    evaluation.atomic(
        source / "settings.json",
        {"suite": "dev", "cases": evaluation.fingerprint([case])},
    )
    with pytest.raises(ValueError, match="completed"):
        rescore.rescore(source, output, tmp_path)
    evaluation.atomic(source / "done.json", {"n": 1})
    journal = storage.Journal(source / "rows", 0)
    journal.append(row)
    journal.close()
    counts = rescore.rescore(source, output, tmp_path)
    assert counts["complete_correct"] == 1 and counts["complete_legacy"] == 0
    assert read(output / "done.json")["rescored"] == counts
    assert list(storage.entries(source / "rows")) == [row]
    assert next(storage.entries(output / "rows"))["correct"]
    with pytest.raises(ValueError, match="new output"):
        rescore.rescore(source, output, tmp_path)
    with pytest.raises(ValueError, match="Duplicate"):
        rescore.regrade([row, row], [case], Tokenizer(), scorer())
    with pytest.raises(ValueError, match="mismatched"):
        rescore.regrade([dict(row, prompt_hash="drift")], [case], Tokenizer(), scorer())
    with pytest.raises(ValueError, match="Incomplete"):
        rescore.regrade([], [case], Tokenizer(), scorer())
