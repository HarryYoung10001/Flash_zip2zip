"""CPU checks for the three-model H100 comparison."""

import json

import pytest

from recovery import joint_report as joint


def row(batch, seconds, **updates):
    return {
        "batch_id": batch,
        "batch_seconds": seconds,
        "output_units": 2,
        "output_base": 3,
        "text": "answer",
        "correct": True,
        "first_eos": False,
        "high_repeat": False,
        "truncated": False,
        "peak_allocated_bytes": 2**20,
        **updates,
    }


def test_cost_counts_failed_requests_and_deduplicates_batches():
    records = [
        row("second-alphabetically", 6),
        row("second-alphabetically", 6, text="", first_eos=True),
        row("first-alphabetically", 4, truncated=True, high_repeat=True),
        row("first-alphabetically", 4, correct=False, output_base=6),
    ]
    t = joint.task_metrics(records)
    assert t["seconds"] == t["cost_s"] == 10
    assert t["first_s"] == 6 and t["excluding_first_s"] == 4
    assert t["completed"]["n"] == 2 and t["completed_correct"]["n"] == 1
    assert t["completed"]["saving_rate"] == 5 / 9
    assert t["overlap"] == 1 and t["output"]["base"] == 15
    assert joint.task_metrics(records[1:])["cost_s"] is None
    records[0]["batch_seconds"] = 5
    with pytest.raises(ValueError, match="Conflicting batch time"):
        joint.task_metrics(records)


def test_paired_speed_is_computed_before_median():
    rounds = []
    for a, b in ((3, 1), (4, 4), (20, 5)):
        rounds.append(
            {
                k: {"seconds": v, "with_build_s": v + 1}
                for k, v in zip(joint.ARMS, (a, b, b), strict=True)
            }
        )
    report = joint.aggregate(rounds, prefix=True)
    assert report["E3"]["R0_over_seconds"] == {"median": 3, "min": 1, "max": 4}
    assert report["E3"]["R0_over_with_build_s"]["median"] == 2


def test_prefix_build_cost_charged_once():
    req = {"ttft_ms": 25, "expanded_base_tokens": 9, "decode_steps": 6, "stop": "eos"}
    rows = [dict(req, e2e_s=1, correct=True), dict(req, e2e_s=3, correct=False)]
    metrics = joint.prefix_metrics(rows, 0.02)
    assert metrics["seconds"] == metrics["cost_s"] == 4
    assert metrics["with_build_cost_s"] == 4.02
    assert metrics["e2e_s"] == 2 and metrics["e2e_p95_s"] == pytest.approx(2.9)


def test_compare_stops_even_when_text_matches():
    a = row("0", 1, stop_char=3)
    b = row("0", 2, stop_char=4)
    changes = joint.changes([a], [b], joint.BATCH_OUTPUT)
    assert changes == {"output": 1, "text": 0, "correct": 0, "math_checked": 0}


def test_monitor_rechecks_raw_samples(tmp_path):
    idle = {
        "name": "H100",
        "memory.used": "0",
        "utilization.gpu": "0",
        "pids": [],
        "uuid": "test",
        "driver_version": "test-driver",
    }
    before = [dict(idle, time=t) for t in (1, 2)]
    sample = dict(idle, time=3, pids=[1])
    result = joint.idle_gpu.summarize(before, [sample])
    (tmp_path / "monitor.json").write_text(json.dumps(dict(result, returncode=0)))
    path = tmp_path / "samples.jsonl"
    path.write_text(json.dumps(sample))
    assert joint.monitor(tmp_path)["samples"] == 1
    path.write_text(json.dumps(dict(sample, pids=[1, 2])))
    with pytest.raises(ValueError, match="Invalid or contended"):
        joint.monitor(tmp_path)


def test_shards_keep_partial_batches_and_restore_the_execution_order():
    from recovery.bench_shards import partition
    from recovery.shard_report import ordered

    cases = [
        {"task": task, "id": f"{task}/{i}"}
        for task, n in [("humaneval", 164), ("mbpp", 500), ("math500", 500)]
        for i in range(n)
    ]
    parts = []
    for i in range(6):
        batches = partition(cases, i, 6)
        flat = [c for batch in batches for c in batch]
        assert list(joint.bench.batches(flat, "R0")) == batches
        parts.extend(flat)
    assert ordered(parts, cases) == cases
    for broken in (parts[1:], parts + parts[:1]):
        with pytest.raises(ValueError, match="duplicate"):
            ordered(broken, cases)


def test_nvml_snapshot_tracks_process_ids_and_excludes_reserved_memory(monkeypatch):
    from unittest.mock import Mock

    from recovery import idle_gpu

    nv = Mock()
    nv.nvmlDeviceGetName.return_value = "NVIDIA H100"
    nv.nvmlDeviceGetUUID.return_value = "GPU-x"
    nv.nvmlDeviceGetMemoryInfo.return_value = Mock(used=0, total=81920 * 2**20)
    nv.nvmlDeviceGetUtilizationRates.return_value = Mock(gpu=0)
    nv.nvmlDeviceGetPowerUsage.return_value = 75000
    nv.nvmlDeviceGetComputeRunningProcesses.return_value = []
    monkeypatch.setattr(idle_gpu, "nvml_device", lambda _: (nv, 42))
    monkeypatch.setenv("FLASHZIP_NVML", "1")
    snapshot = idle_gpu.snapshot("GPU-x")
    assert idle_gpu.idle(snapshot)
    nv.nvmlDeviceGetMemoryInfo.assert_called_once_with(42, version=nv.nvmlMemory_v2)
    nv.nvmlDeviceGetComputeRunningProcesses.return_value = [Mock(pid=14)]
    assert not idle_gpu.idle(idle_gpu.snapshot("GPU-x"))
