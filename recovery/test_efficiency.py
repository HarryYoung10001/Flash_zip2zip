"""Training-free checks on timing, paired cost diagnostics and old journals."""

import json

import pytest

from . import eval_report
from .validation import efficiency, stats


def row(i, **changes):
    return {
        "task": "math500",
        "id": str(i),
        "prompt_hash": str(i),
        "text": "42",
        "input_base": 20,
        "input_units": 18,
        "reference_base": 30,
        "reference_units": 20,
        "output_base": 10,
        "output_units": 8,
        "repetition": 0.0,
        "truncated": False,
        "high_repeat": False,
        "correct": True,
        "seconds": 1.0,
        **changes,
    }


def test_charge_all_costs_and_do_not_reward_loops():
    rows = [
        row(1),
        row(
            2,
            correct=False,
            high_repeat=True,
            truncated=True,
            output_base=90,
            output_units=30,
        ),
        row(3, text="  ", correct=False),
        row(4, first_eos=True, correct=False),
    ]
    result = stats.summarize(rows)
    task = result["tasks"]["math500"]
    e = task["efficiency"]
    assert e["output"]["saving_rate"] == 66 / 120
    assert e["reference"]["saving_rate"] == 1 / 3
    assert e["completed"]["n"] == e["correct"]["n"] == 1
    assert e["completed"]["saving_rate"] == 2 / 10
    assert e["truncated"]["saved_share"] == e["high_repeat"]["saved_share"] == 60 / 66
    assert e["units_per_completed_correct"] == 54
    assert e["seconds_per_completed_correct"] == task["seconds_per_correct"] == 4
    assert e["base_tokens_per_second"] == 30
    assert e["static_b32_replay"]["slots"] == 120
    assert "slot_utilization" not in e and "p95_batch_seconds" not in e
    assert "—" in "\n".join(efficiency.markdown({"old": result}, ("math500",)))


def test_pair_uses_intersection_and_preserves_legacy_scores():
    a = [row(1), row(2, truncated=True), row(3, correct=False)]
    b = [row(3, high_repeat=True), row(2), row(1, output_units=9)]
    paired = stats.paired(a, b)
    common = paired["math500"]["common_completed_output"]
    assert common["candidate"]["n"] == common["baseline"]["n"] == 1
    assert common["delta_pp"] == pytest.approx(10)
    assert paired["math500"]["losses"] == 1
    a[0]["math_checked"] = True
    assert "math_checked" not in stats.summarize(a)["tasks"]["math500"]
    assert stats.paired(a, b) == paired
    for r in a + b:
        r["math_checked"] = r["id"] != "1"
    assert stats.summarize(a)["tasks"]["math500"]["math_checked"] == 2
    assert stats.paired(a, b)["math500/math_checked"]["delta_pp"] == 0
    assert stats.paired(a, b)["math500"] == paired["math500"]
    b[-1]["first_eos"] = True
    assert stats.paired(a, b)["math500"]["common_completed_output"]["delta_pp"] is None


def test_no_division_by_zero_and_real_batch_telemetry():
    samples = [
        row(
            i,
            correct=False,
            output_units=10,
            batch_id=i // 2,
            batch_seconds=2.0 if i < 2 else 1.0,
            batch_slots=12,
            peak_allocated_bytes=1000 + i,
        )
        for i in range(3)
    ]
    t = stats.summarize(samples)["tasks"]["math500"]
    e = t["efficiency"]
    assert t["seconds_per_correct"] is e["units_per_completed_correct"] is None
    assert e["correct"]["saving_rate"] is e["high_repeat"]["saved_share"] is None
    assert e["slot_utilization"] == 30 / 36 and e["peak_allocated_bytes"] == 1002
    assert e["p95_batch_seconds"] == pytest.approx(1.95)
    assert e["batches"] == 2
    samples[0]["batch_seconds"] = 5
    assert (
        "p95_batch_seconds"
        not in stats.summarize(samples)["tasks"]["math500"]["efficiency"]
    )
    json.dumps(t, allow_nan=False)


def test_legacy_first_eos_reconstructed_without_journal_edits(tmp_path):
    (tmp_path / "rows").mkdir()
    (tmp_path / "done.json").write_text('{"n":256}')
    path = tmp_path / "rows" / "part-0.jsonl"
    content = "".join(
        json.dumps(
            row(
                i,
                emitted_ids=[32007 if i == 0 else 42],
                expanded_ids=[42],
                output_units=1,
                output_base=1,
            )
        )
        + "\n"
        for i in range(256)
    )
    path.write_text(content)
    rows = stats.read_rows(tmp_path, "dev")
    assert sum(r["first_eos"] for r in rows) == 1
    assert stats.paired(rows, rows)["math500/first_eos"]["delta_pp"] == 0
    assert path.read_text() == content


def test_original_report_optional_math_and_settings_in_both_directions(
    tmp_path, monkeypatch
):
    rows = [row(1), row(2), row(3, task="mbpp"), row(4, task="humaneval")]
    monkeypatch.setattr(
        eval_report, "COUNTS", {"math500": 2, "mbpp": 1, "humaneval": 1}
    )
    monkeypatch.setattr(eval_report, "REGRESSION", ())
    checked = [
        {**r, "math_checked": i == 0} if i < 2 else r for i, r in enumerate(rows)
    ]
    assert eval_report.summary(checked)["tasks"]["math500"]["math_checked_pct"] == 50
    assert "math500/math_checked" not in eval_report.paired(checked, rows)["tasks"]
    assert (
        eval_report.paired(checked, checked)["tasks"]["math500/math_checked"][
            "delta_pp"
        ]
        == 0
    )
    settings = {"R0": {"compact": False, "refill_batches": 1}}

    def read(path, _):
        return rows, {"checkpoint": None, **settings.get(path.name, {})}

    monkeypatch.setattr(eval_report, "read", read)
    eval_report.report(tmp_path, "E1", rows)
    for settings in (
        {"R0": {"compact": True}},
        {"E1": {"compact": True}},
        {"R0": {"compact": True, "refill_batches": 2}, "E1": {"compact": True}},
        {"R2-off": {"another": None}},
    ):
        with pytest.raises(ValueError, match="Different settings"):
            eval_report.report(tmp_path, "E1", rows)


def test_offline_comparison_isolates_batching_and_labels_refill(tmp_path):
    a, b = tmp_path / "a", tmp_path / "b"
    settings = {
        "suite": "main",
        "protocol": 3,
        "compact": True,
        "experiment": {"name": "E3"},
        "cases": "same",
        "checkpoint": "same",
    }
    for path in (a, b):
        (path / "rows").mkdir(parents=True)
        (path / "done.json").write_text('{"n":1164}')
        (path / "settings.json").write_text(json.dumps(settings))
        with (path / "rows/part-0.jsonl").open("w") as f:
            for i in range(1164):
                task = "math500" if i < 500 else "mbpp" if i < 1000 else "humaneval"
                sample = row(
                    i,
                    task=task,
                    expanded_ids=[42] * 10,
                    emitted_ids=[42] * 8,
                    batch_id=i // 64,
                    batch_seconds=64.0,
                )
                print(json.dumps(sample), file=f)
    config = a / "settings.json"
    config.write_text(json.dumps(dict(settings, refill_batches=1)))
    assert efficiency.collect(a, b)["paired"]["score"]["delta_pp"] == 0
    config.write_text(json.dumps(dict(settings, refill_batches=2)))
    with pytest.raises(ValueError, match="Different evaluation protocols"):
        efficiency.collect(a, b)
    result = efficiency.collect(a, b, compare_batching=True)
    text = "\n".join(efficiency.markdown(result["summary"]))
    assert "每组至多 2 批" in text and "整组 P95" in text
    left, right = result["summary"].values()
    with pytest.raises(ValueError, match="Different evaluation protocols"):
        stats.primary(left, left, right, result["paired"])
    with pytest.raises(ValueError, match="Different evaluation protocols"):
        stats.check_main_protocols({"a": {"main": left}, "b": {"off": right}})
    for change in ({"checkpoint": "other"}, {"rescore_protocol": 2}, {"suite": "off"}):
        config.write_text(json.dumps(dict(settings, refill_batches=2, **change)))
        with pytest.raises(ValueError, match="Only batching settings"):
            efficiency.collect(a, b, compare_batching=True)


@pytest.mark.parametrize(
    "settings",
    (
        {"refill_batches": 2},
        {"compact": True, "refill_batches": 0},
        {"refill_batches": True},
    ),
)
def test_invalid_batch_settings_rejected(settings):
    with pytest.raises(ValueError, match="refill_batches"):
        eval_report.batch_settings(settings)


def test_mixed_rows_cannot_hide_protocol_change_in_first_record():
    mixed = [row(1), row(2, _protocol={"compact": True})]
    with pytest.raises(ValueError, match="Mixed evaluation protocols"):
        stats.paired(mixed, [row(1), row(2)])
