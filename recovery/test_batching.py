"""Test evaluation windows and prevent mixing fresh and frozen protocols."""

import pytest

from quality import evaluation, report

from . import bench_batch, evaluate
from .validation import bench
from .validation.matrix import Experiment


def test_windows_preserve_task_and_request_order():
    items = [
        {"task": t, "id": i}
        for t in ["math500", "humaneval", "ifeval"]
        for i in range(67)
    ]
    expected = [64, 3] * 2 + [8] * 8 + [3]
    for groups in (
        bench.batches(items, "R2", 2),
        evaluate.batches(items, ["math500", "humaneval", "ifeval"], 32, None, 2),
    ):
        groups = list(groups)
        assert [len(g) for g in groups] == expected
        assert [r for g in groups for r in g] == items
    assert [len(g) for g in evaluate.batches(items, ["math500"], 32, 40)] == [32, 8]


def test_old_settings_are_static_and_unchanged(tmp_path):
    file = tmp_path / "settings.json"
    assert evaluation.batch_mode({}, file, None)
    settings = {"seed": 42}
    evaluation.atomic(file, settings)
    assert not evaluation.batch_mode(settings, file, None)
    assert "compact" not in settings
    with pytest.raises(ValueError, match="existing journal"):
        evaluation.batch_mode(settings, file, True)
    root = tmp_path / "42/C"
    assert bench.batch_protocol(root)
    spec = Experiment("R2", "R2")
    old = bench.settings(spec, "main", [], compact=None)
    assert "compact" not in old and old["protocol"] == 2
    evaluation.atomic(tmp_path / "42/B/eval/R2/main/settings.json", old)
    assert bench.batch_protocol(root) is None
    assert bench.batch_protocol(tmp_path / "43/C") is None
    with pytest.raises(ValueError, match="empty output"):
        bench.batch_protocol(root, True)


def test_paired_quality_report_separates_batch_modes(tmp_path):
    evaluation.atomic(
        tmp_path / "rows/a.json", {"id": "a", "task": "math", "prompt_hash": "p"}
    )
    original = report.read_run(tmp_path)
    evaluation.atomic(tmp_path / "settings.json", {"compact": True})
    with pytest.raises(ValueError, match="static and compact"):
        report.check_pair(original, report.read_run(tmp_path))


def test_refill_settings_isolated(tmp_path):
    spec = Experiment("R2", "R2")
    config = bench.settings(spec, "main", [], refill_batches=2)
    assert config["compact"] and config["refill_batches"] == 2
    path = tmp_path / "eval/R2/main/settings.json"
    evaluation.atomic(path, config)
    assert bench.batch_protocol(tmp_path, suite="off", refill_batches=2)
    assert bench.batch_protocol(tmp_path, suite="dev")
    with pytest.raises(ValueError, match="Different refill"):
        bench.batch_protocol(tmp_path, suite="main")
    with pytest.raises(ValueError, match="positive window"):
        bench.batch_protocol(tmp_path, suite="long", refill_batches=2)
    with pytest.raises(ValueError, match="positive window"):
        bench.batch_protocol(tmp_path / "empty", False, suite="main", refill_batches=2)
    evaluation.atomic(path, dict(config, rescored_from="frozen"))
    with pytest.raises(ValueError, match="separate output"):
        bench.batch_protocol(tmp_path)


def test_matched_timing_counts_a_refill_window_once():
    def row(i, batch_id, seconds, correct):
        return {
            "id": i,
            "prompt_hash": i,
            "batch_id": batch_id,
            "batch_seconds": seconds,
            "batch_slots": 2,
            "output_units": 1,
            "peak_allocated_bytes": 8 * 2**20,
            "correct": correct,
            "math_checked": True,
            "expanded_ids": [int(correct)],
        }

    pairs = [
        {"static": [row(i, i, 3, i == 0)], "refill": [row(i, 0, 4, i == 1)]}
        for i in range(2)
    ]
    result = bench_batch.summarize(pairs)
    assert result["static"]["seconds"] == 6
    assert result["refill"]["speedup"] == 1.5
    assert result["refill"]["gains"] == result["refill"]["losses"] == 1
    assert result["refill"]["exact"] == 0
    assert result["refill"]["math_checked"] == 2
    pairs[0]["refill"][0]["prompt_hash"] = 42
    with pytest.raises(ValueError, match="Unpaired"):
        bench_batch.summarize(pairs)


def test_resume_partial_window_keeps_original_membership(monkeypatch, tmp_path):
    from quality import storage

    records = [{"id": str(i), "task": "mbpp", "prompt_hash": str(i)} for i in range(66)]
    calls = []
    spec = Experiment("R2", "R2")
    dest = tmp_path / "eval/R2/main"

    def timed(model, tok, cfg, group, mode, **kwargs):
        assert mode == "R2" and kwargs["compact"] and kwargs["max_live"] == 32
        calls.append([r["id"] for r in group])
        return [dict(r, batch_seconds=1) for r in group]

    monkeypatch.setattr(bench, "cases", lambda *args: records)
    monkeypatch.setattr(bench, "load", lambda *args: (None, None, None))
    monkeypatch.setattr(evaluate, "timed_generate", timed)
    monkeypatch.setattr(bench, "score", lambda *a, **kw: None)
    evaluation.atomic(
        dest / "settings.json", bench.settings(spec, "main", records, refill_batches=2)
    )
    journal = storage.Journal(dest / "rows", 0)
    journal.append(records[0])
    journal.close()
    for _ in range(2):
        bench.run("R2", "main", spec=spec, root=tmp_path, refill_batches=2)
    assert calls == [list(map(str, range(64))), ["64", "65"]]
    assert len(list(storage.entries(dest / "rows"))) == 66
