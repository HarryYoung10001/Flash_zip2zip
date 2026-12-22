import json

from . import queue


def test_device_fallback():
    free = {0: 30000, 1: 56000, 4: 41000, 5: 42000}
    assert queue.choose(free, 4, 32000) == [1, 5]
    assert queue.choose(free, 1, 32000) == [1]
    assert queue.choose(free, 4, 60000) == []
    assert len(queue.choose(free, 4, 29000)) == 4


def test_disjoint_pilot_then_training_and_evaluation(monkeypatch):
    events = []
    monkeypatch.setattr(queue, "check_inputs", lambda: None)
    monkeypatch.setattr(queue, "memory", lambda pool: {i: 55000 for i in pool})
    monkeypatch.setattr(queue, "launch", lambda *a: None)
    monkeypatch.setattr(queue, "train", lambda arm, pool, pilot: events.append((arm, pool, pilot)))
    monkeypatch.setattr(queue, "evaluate_and_report", lambda arm, pool: events.append((arm, pool, "eval")))
    monkeypatch.setattr(queue, "speculative_control", lambda pool: events.append(("spec", pool, "paired")))
    queue.run([0, 1, 4, 5], [2, 6])
    assert sorted(events[:3]) == [("E1", [0], True), ("E2", [1], True), ("E3", [4], True)]
    assert [arm for arm, pool, p in events if p is False] == list(queue.ARMS)
    assert all(pool == [2, 6] for arm, pool, p in events if p == "eval")
    assert events[-1] == ("spec", [2, 6], "paired")


def test_speculative_waits_for_recovery_and_reuses_completed_run(monkeypatch, tmp_path):
    import pytest

    monkeypatch.setattr(queue, "OUT", tmp_path)
    calls = []
    monkeypatch.setattr(queue, "launch", lambda *args: calls.append(args))
    with pytest.raises(RuntimeError, match="reports missing"):
        queue.speculative_control([2, 6])
    root = tmp_path / "eval"
    root.mkdir()
    for arm in queue.ARMS:
        (root / f"{arm}.json").write_text("{}")
    free = iter([{2: 1, 6: 2}, {2: 2000, 6: 41000}])
    monkeypatch.setattr(queue, "memory", lambda pool: next(free))
    monkeypatch.setattr(queue.time, "sleep", lambda _: None)
    queue.speculative_control([2, 6])
    assert calls == [("eval-speculative", [queue.PYTHON, "-m", "recovery.speculative", "run"], [6])]
    path = root / "speculative/full/report.json"
    path.parent.mkdir(parents=True)
    path.write_text("{}")
    queue.speculative_control([2, 6])
    assert calls[-1] == ("report-speculative", [queue.PYTHON, "-m", "recovery.speculative", "report"])


def test_training_oom_retry(monkeypatch, tmp_path):
    monkeypatch.setattr(queue, "OUT", tmp_path)
    target = tmp_path / "train/E1"
    target.mkdir(parents=True)
    (target / "done.json").write_text(json.dumps({"steps": 8000}))
    commands = []

    def attempt(name, command, devices):
        commands.append((command, devices))
        if len(commands) == 1:
            raise RuntimeError("CUDA out of memory")

    monkeypatch.setattr(queue, "memory", lambda pool: {i: 55000 for i in pool})
    monkeypatch.setattr(queue.time, "sleep", lambda s: None)
    monkeypatch.setattr(queue, "launch", attempt)
    queue.train("E1", [1, 4, 6, 7], False)
    assert len(commands) == 2 and len(commands[0][1]) == 4 and len(commands[1][1]) == 2
    assert "--low-memory" in commands[1][0]
