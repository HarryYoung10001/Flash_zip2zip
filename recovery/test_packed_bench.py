import pytest

from quality import evaluation
from recovery import packed_bench, packed_suite
from recovery.validation import bench


def test_savings_and_regression():
    pairs = [
        ({"seconds": t, "peak": 100}, {"seconds": t * 0.94, "peak": 106})
        for t in range(1, 7)
    ]
    stats = packed_bench.summarize(pairs)
    assert stats["wins"] == 6 and stats["regression"]
    assert stats["median"] == pytest.approx(0.06)


def test_first_mismatch():
    a = [{"emitted_ids": [1, 2]}, {"emitted_ids": [2]}]
    b = [{"emitted_ids": [1, 3]}, {"emitted_ids": [1]}]
    assert packed_bench.difference(a, b) == (1, 1, ["emitted_ids"])
    b = [a[0], dict(a[1], stop_char=1)]
    assert packed_bench.difference(a, b) == (1, 1, ["stop_char"])


def test_mixed_implementation(tmp_path):
    path = tmp_path / "eval/E3/main/settings.json"
    evaluation.atomic(path, {"protocol": 3, "compact": True})
    assert bench.batch_protocol(tmp_path)
    with pytest.raises(ValueError, match="Different packed"):
        bench.batch_protocol(tmp_path, packed_impl="active")
    with pytest.raises(ValueError, match="Unvalidated"):
        bench.run("E3", "main", root=tmp_path, packed_impl="active")


def test_monitor_retries(monkeypatch, tmp_path):
    results = iter([2, 1, 0])
    monkeypatch.setattr(packed_suite.idle_gpu, "run", lambda *args: next(results))
    data = packed_suite.monitored(tmp_path, [1], 0, "micro", "micro")
    assert data == tmp_path / "micro-3/data"
