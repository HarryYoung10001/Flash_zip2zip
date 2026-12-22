"""CPU checks for the second study's generation, accounting and selection rules."""
import argparse
from unittest.mock import Mock

import pytest

from quality import report, transfer
from quality.alternatives import MathStop, Options, add_flags, assistant_prefix
from quality.audit import validate_trace
from quality.predict import transfer_policy
from quality.repair_study import replay, score_repair
from quality.scoring import Scorer


def test_options_and_policies():
    parser = argparse.ArgumentParser()
    add_flags(parser)
    for options in transfer.ARMS.values():
        assert Options.parse(parser.parse_args(options.flags())) == options
    for invalid in (-1, 1.1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            Options(phi_weight=invalid)
    for invalid in (-1, 11, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            Options(dynamic_bonus=invalid)
    for name in ("single", "routed"):
        assert transfer_policy(name, "general") == Options()
        assert transfer_policy(name, "code") == transfer.effective(transfer.ARMS["fence"], "code")
        arm = "w35" if name == "routed" else "fence"
        assert transfer_policy(name, "math") == transfer.effective(transfer.ARMS[arm], "math")
    for task in ("mbpp", "humaneval", "code"):
        assert assistant_prefix(dict(task=task), transfer.ARMS["fence"]) == "```python\n"
    assert assistant_prefix(dict(task="gsm8k"), transfer.ARMS["fence"]) == ""


def test_math_stop_is_causal_and_counts_whole_units():
    tok = Mock()
    tok.decode.side_effect = lambda ids, **kw: "".join(map(chr, ids))
    rule = MathStop(tok)
    raw = r"work \boxed{33}!!"
    ids = list(map(ord, raw))
    assert rule.check(ids[-4:], ids, len(ids)-3) is None
    end = rule.check(ids[-4:], ids, len(ids))
    assert raw[:end] == raw[:-2]
    row = dict(id="q", task="gsm8k", input_base=10, input_units=6, stop_char=end, text=raw[:end],
               emitted_ids=ids[:-4]+[32333], expanded_ids=ids, output_units=len(ids)-3,
               output_base=len(ids), truncated=False, overshoot=0)
    validate_trace(row, stop_math=True)
    with pytest.raises(ValueError):
        validate_trace(row)
    with pytest.raises(ValueError):
        validate_trace(dict(row, stop_char=end-1), stop_math=True)
    with pytest.raises(ValueError):
        validate_trace(dict(row, task="mbpp"), stop_math=True)


def fixture():
    return [dict(id=task, task=task, correct=False, prompt_hash=task, truncated=True,
                 input_base=100, input_units=80, reference_base=100, reference_units=80,
                 output_base=512, output_units=400, text=r"\boxed{3} next 5", overshoot=0)
            for task in ("gsm8k", "mbpp")]


def test_domain_guards_and_combination():
    base = fixture()
    selected = [dict(r, correct=True) for r in base]
    selected[1].update(output_units=440)
    stats = {"base": report.summarize(base), "mix": report.summarize(selected)}
    assert transfer.choose(stats) == "base"
    assert transfer.specialize(stats, "code") == "base"
    assert transfer.specialize(stats, "math") == "mix"
    cases = {r["id"]: r for r in base}
    assert transfer.combine(dict(math=selected, code=base), cases) == [selected[0], base[1]]
    with pytest.raises(ValueError):
        transfer.combine(dict(math=selected), cases)
    with pytest.raises(ValueError):
        transfer.combine(dict(math=selected, general=base), cases)


def test_replay_preserves_cost_and_only_scores_edits():
    math, code = fixture()
    code.update(text="def f(xs):\n    for I in range(3):\n        print(xs[i])", program_status="failed")
    cases = {"gsm8k": dict(task="gsm8k", answer="#### 3"), "mbpp": dict(task="mbpp")}
    scorer = Mock()
    scorer.score.return_value = dict(correct=True, program_status="passed")
    patched, changes = score_repair([code], cases, scorer)
    assert len(changes) == 1 and "xs[I]" in patched[0]["text"] and "xs[i]" in code["text"]
    score_repair(patched, cases, scorer)
    scorer.score.assert_called_once()
    result = replay([math, code], cases, patched, Scorer())
    assert result["metrics"]["score"] == 1
    assert result["metrics"]["tasks"]["gsm8k"]["truncation"] == 1
    assert result["saved_positions"]["math"]["output"] == 112
    assert not math["correct"] and not code["correct"]


def test_prefix_audit_measures_actual_ids():
    full = dict(id="q", task="gsm8k", text="ABC", emitted_ids=[1, 3], expanded_ids=[1, 2, 3])
    stopped = dict(full, text="AB", emitted_ids=[1], expanded_ids=[1, 9])
    assert transfer.prefix_audit([stopped], [full]) == dict(n=1, text=1, emitted_ids=1, expanded_ids=0)


def test_prefill_preserves_leading_space():
    from quality.continuation import complete, prefill
    from quality.evaluation import (
        DEFAULT_MODEL_DIR,
        AutoTokenizer,
        base_ids,
        fingerprint,
    )

    if not DEFAULT_MODEL_DIR.exists():
        pytest.skip("Requires local tokenizer")
    tok = AutoTokenizer.from_pretrained(DEFAULT_MODEL_DIR, local_files_only=True)
    stub = 'def f(x):\n    """Return twice x."""\n'
    body = "    return x + x"
    prompt = prefill(tok, stub)
    ids = base_ids(tok, prompt)
    full = base_ids(tok, prompt + body)
    assert ids == full[:len(ids)]
    row = dict(prompt_hash=fingerprint(ids), expanded_ids=full[len(ids):])
    assert tok.decode(row["expanded_ids"]) != body
    assert complete(tok, stub, row) == stub + body
    with pytest.raises(ValueError):
        complete(tok, stub.replace("twice", "three times"), row)
