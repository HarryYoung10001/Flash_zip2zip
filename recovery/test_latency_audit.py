"""CPU checks for fixed-text, bounded-output and refill latency diagnostics."""

import pytest
import torch

from recovery import latency_audit as audit
from recovery.bench_shards import partition
from recovery.probe_fixed_text import Force


def test_refill_windows_keep_tasks_disjoint_and_order():
    cases = [{"task": task, "id": i} for task in ("math500", "mbpp") for i in range(99)]
    groups = [partition(cases, i, 2, 2) for i in range(2)]
    assert [len(batch) for batch in groups[0]] == [64, 64]
    assert [len(batch) for batch in groups[1]] == [35, 35]
    restored = [
        row for pair in zip(*groups, strict=True) for batch in pair for row in batch
    ]
    assert restored == cases
    with pytest.raises(ValueError):
        partition(cases, 0, 1, 0)


def test_cap_requires_both_unit_and_base_prefixes():
    old = {
        "id": "a",
        "output_base": 1029,
        "emitted_ids": [1] * 1023 + [40000, 2, 3],
        "expanded_ids": [1] * 1029,
    }
    new = {
        **old,
        "output_base": 1027,
        "overshoot": 3,
        "emitted_ids": old["emitted_ids"][:-2],
        "expanded_ids": [1] * 1027,
    }
    audit.check_cap([new], [old])
    for change in (
        {"emitted_ids": [9]},
        {"expanded_ids": [2] * 1027},
        {"overshoot": 0},
    ):
        with pytest.raises(ValueError, match="capped trajectory"):
            audit.check_cap([{**new, **change}], [old])


def test_rejected_context_overflow_can_consume_one_extra_slot():
    case = {"id": "a", "task": "math500", "prompt_hash": "x", "input_base": 779}
    row = {
        **case,
        "max_live": 1,
        "batch_size": 1,
        "batch_id": "a",
        "gpu": "g",
        "batch_seconds": 3.0,
        "seconds": 3.0,
        "batch_slots": 892,
        "output_units": 891,
        "output_base": 3315,
        "emitted_ids": [1] * 891,
        "expanded_ids": [2] * 3315,
        "text": "abc",
        "correct": False,
        "math_checked": False,
        "truncated": True,
    }
    audit.check_group([row], [case], "g", True)
    for change in (
        {"batch_slots": 893},
        {"truncated": False},
        {"gpu": "h"},
        {"output_base": 3300, "expanded_ids": [2] * 3300},
    ):
        with pytest.raises(ValueError):
            audit.check_group([{**row, **change}], [case], "g", True)


def test_decomposition_attributes_task_mix_at_reference_cost():
    ref = {"code": {"seconds": 20, "steps": 10}, "math": {"seconds": 60, "steps": 10}}
    alt = {"code": {"seconds": 15, "steps": 5}, "math": {"seconds": 66, "steps": 11}}
    result = audit.decompose(ref, alt)
    assert result["code"] == {"delta_s": -5, "step_count_s": -10, "remaining_s": 5}
    assert result["math"] == {"delta_s": 6, "step_count_s": 6, "remaining_s": 0}


def test_forced_selection_pads_completed_paths():
    force = Force([[1, 2], [3]], 0, device="cpu")
    assert force(torch.zeros(2, 4)).argmax(-1).tolist() == [1, 3]
    assert force(torch.zeros(2, 4)).argmax(-1).tolist() == [2, 0]


def test_timing_pairs_require_matching_devices_and_deduplicate():
    first = {"batch_id": "a", "gpu": "g1", "batch_seconds": 4.0}
    second = {"batch_id": "b", "gpu": "g2", "batch_seconds": 8.0}
    ref = [first, first, second]
    rows = [first, first, {**second, "batch_seconds": 2.0}]
    report = audit.compare_timing(rows, ref)
    assert report["faster"] == 1 and report["batches"] == 2
    assert report["r0_over_seconds"] == 2.0
    assert report["r0_over_seconds_by_gpu"] == {"g1": 1.0, "g2": 4.0}
    with pytest.raises(ValueError):
        audit.compare_timing([first, {**second, "gpu": "g1"}], ref)
