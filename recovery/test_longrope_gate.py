"""Retrieval gates use only the paired public retrieval journals."""

import json

import pytest

from .longrope import report
from .longrope.schedule import revalidate_selection


def sample(score):
    return [
        {
            "id": f"ruler/{length}/{keys}/{i}",
            "task": "ruler",
            "prompt_hash": f"{length}-{keys}-{i}",
            "length": length,
            "keys": keys,
            "correct": True,
            "unique_number": i < score,
        }
        for length in report.LENGTHS
        for keys in (1, 4)
        for i in range(100)
    ]


def test_floor_control_no_longer_admits_weak_retrieval():
    result = report.long_checks(sample(30), sample(0), sample(90))
    assert result["checks"]["8192"]
    assert result["unique_delta_pp"][report.ANCHOR]["8192"] == -60
    assert not result["passed"]
    assert not report.long_checks(sample(100), sample(0), None)["passed"]
    assert not report.long_checks(sample(100), sample(0), sample(0))["passed"]
    assert not report.long_checks(sample(100), None, sample(90))["passed"]


def test_both_controls_protect_pooled_rate_at_each_length():
    control, anchor = sample(70), sample(90)
    current = sample(90)
    # A four-point loss for one key count is two points for the combined length.
    for row in current[200:204]:
        row["unique_number"] = False
    assert report.long_checks(current, control, anchor)["passed"]
    current[204]["unique_number"] = False
    result = report.long_checks(current, control, anchor)
    assert [k for k, ok in result["checks"].items() if not ok] == [
        f"{report.ANCHOR}/8192"
    ]
    assert not report.long_checks(current, anchor, control)["checks"]["8192"]
    assert report.retrieval(current)["8192/1"] == {"correct": 100, "unique_number": 85}


def test_mismatched_prompts_and_strata_rejected():
    current, baseline = sample(90), sample(90)
    current[0]["prompt_hash"] = "different"
    with pytest.raises(ValueError, match="prompts"):
        report.long_checks(current, current, baseline)
    current[0]["prompt_hash"] = baseline[0]["prompt_hash"]
    current[0]["keys"], current[100]["keys"] = 4, 1
    with pytest.raises(ValueError, match="key counts"):
        report.long_checks(current, baseline, baseline)
    with pytest.raises(ValueError, match="Incomplete"):
        report.retrieval(current[1:])


def test_old_decisions_rechecked_before_promotion():
    old = {
        "promising": True,
        "checks": {"score": True},
        "score_gain": 3,
        "math_gain": 1,
    }
    assert not revalidate_selection(["E9"], {"E9": old})
    intervals = {"score": [1, 5]}
    assert not report.stable([old] * 3, intervals)
    report.apply_long_checks(old, report.long_checks(sample(90), sample(0), sample(90)))
    assert revalidate_selection(["E9"], {"E9": old}) == ["E9"]
    assert report.stable([old] * 3, intervals)
    report.apply_long_checks(old, report.long_checks(sample(20), sample(0), sample(90)))
    assert not old["promising"]
    assert not report.stable([old] * 3, intervals)


def test_partial_report_rechecks_legacy_decision_without_editing_it(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(report, "OUT", tmp_path)
    (tmp_path / "42/C").mkdir(parents=True)
    legacy = tmp_path / "42/comparisons.json"
    snapshot = {"E9": {"checks": {"score": True}, "promising": True}}
    legacy.write_text(json.dumps(snapshot))
    values = {"E9-CC": 30, "E9-BC": 90, "E9-BB": 0}
    monkeypatch.setattr(
        report,
        "long_rows",
        lambda _, name: sample(values[name]) if name in values else None,
    )
    result = report.report()
    assert not result["comparisons"]["42"]["E9"]["promising"]
    assert "E9 未晋级" in (tmp_path / "report.md").read_text()
    assert json.loads(legacy.read_text()) == snapshot


def test_read_only_audit_uses_fixed_anchor_and_diagnostic_references(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(report, "OUT", tmp_path)
    monkeypatch.setattr(report, "HISTORY", tmp_path / "historical")
    (tmp_path / "43/C").mkdir(parents=True)
    scores = {
        ("42/B", "E9-BC"): 90,
        ("43/B", "E9-BB"): 0,
        ("43/C", "E9-CC"): 88,
        ("historical", "E3-C"): 97,
        ("42/C", "R0"): 100,
    }

    def load(root, name):
        score = scores.get((str(root.relative_to(tmp_path)), name))
        return None if score is None else sample(score)

    monkeypatch.setattr(report, "long_rows", load)
    result = report.retrieval_audit()
    assert result["decisions"]["43/C/E9-CC"]["passed"]
    output = "\n".join(report.retrieval_markdown(result))
    assert "validation/E3-C" in output and "42/C/R0" in output
    del scores["42/B", "E9-BC"]
    result = report.retrieval_audit()
    assert not result["decisions"]["43/C/E9-CC"]["passed"]
    assert "缺少 E9-BC" in "\n".join(report.retrieval_markdown(result))
