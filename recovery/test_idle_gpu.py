"""Monitor tests without a local CUDA runtime."""

from unittest.mock import patch

import pytest

from recovery import idle_gpu


def gpu(time, *pids):
    return {
        "name": "NVIDIA H100 80GB HBM3",
        "uuid": "GPU-test",
        "index": "2",
        "time": time,
        "memory.used": "4",
        "utilization.gpu": "0",
        "pids": list(pids),
    }


def test_reject_busy_and_incomplete_telemetry():
    before = [gpu(0), gpu(1)]
    assert not idle_gpu.idle(gpu(2, 42))
    assert not idle_gpu.idle({**gpu(2), "memory.used": "40000"})
    assert not idle_gpu.idle({**gpu(2), "utilization.gpu": "90"})
    clean = idle_gpu.summarize(before, [gpu(2), gpu(3, 1), gpu(4, 1)])
    assert clean["single_process_observed"]
    assert clean["compute_pids"] == [1]
    for samples in (
        [gpu(2), gpu(3)],
        [gpu(2, 1), gpu(3, 1, 2)],
        [gpu(2, 1), gpu(3, 2)],
        [gpu(2, 1), gpu(6, 1)],
        [{**gpu(2, 1), "uuid": "different"}],
    ):
        assert not idle_gpu.summarize(before, samples)["single_process_observed"]


def test_reserve_rechecks_available_card(tmp_path, monkeypatch):
    monkeypatch.setattr(idle_gpu, "LOCKS", tmp_path)
    monkeypatch.setattr(idle_gpu, "query", lambda *args: [gpu(0)])
    monkeypatch.setattr(idle_gpu.time, "sleep", lambda _: None)
    with (
        patch.object(idle_gpu, "snapshot", side_effect=[gpu(1), gpu(2, 3)]),
        pytest.raises(TimeoutError),
        idle_gpu.reserve([2], 0),
    ):
        pytest.fail("A competing job started while acquiring the lock")
    with (
        patch.object(idle_gpu, "snapshot", side_effect=[gpu(3), gpu(4)]),
        idle_gpu.reserve([2], 0),
        pytest.raises(TimeoutError),
        idle_gpu.reserve([2], 0),
    ):
        pytest.fail("GPU already locked")
