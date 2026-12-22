import hashlib
import json

import pytest

from . import audit_batch


@pytest.fixture
def records(tmp_path):
    cases = [
        {"id": str(i), "task": "math500", "prompt_hash": str(i), "input_base": 4}
        for i in range(3)
    ]

    def block(group, seconds):
        return [
            {
                **c,
                "input_units": 3,
                "batch_id": group[0]["id"],
                "batch_size": len(group),
                "batch_seconds": seconds,
                "seconds": seconds / len(group),
                "output_units": 1,
                "emitted_ids": [99],
                "output_base": 2,
                "expanded_ids": [1, 2],
                "text": "ab",
                "correct": c["id"] == "0",
                "math_checked": c["id"] == "0",
            }
            for c in group
        ]

    def save(name, data):
        (tmp_path / name).write_text(json.dumps(data))

    frozen = json.dumps(cases, sort_keys=True, ensure_ascii=False).encode()
    save(
        "settings.json",
        {
            "experiment": {"name": "toy"},
            "device": "CPU",
            "batch": 2,
            "batches": 2,
            "task": "math500",
            "cases": hashlib.sha256(frozen).hexdigest(),
            "modes": ["static", "compact", "refill"],
        },
    )
    save(
        "batch-000.json",
        {"static": block(cases[:2], 6), "compact": block(cases[:2], 4)},
    )
    save(
        "batch-001.json",
        {"compact": block(cases[2:], 2), "static": block(cases[2:], 3)},
    )
    refill = block(cases, 3)
    refill[0].update(
        emitted_ids=[99, 3],
        output_units=2,
        expanded_ids=[1, 2, 3],
        output_base=3,
        text="abc",
        correct=False,
        math_checked=False,
    )
    refill[1].update(emitted_ids=[98], expanded_ids=[1, 4], text="ad", correct=True)
    refill[2].update(emitted_ids=[1, 2], output_units=2)
    save("refill.json", refill)
    return cases


def test_report_counts_window_once_and_separates_metric_flips(tmp_path, records):
    result = audit_batch.report(tmp_path, records)
    assert "static|3 | 3 | 9.00 | 1.00×" in result
    assert "compact|3 | 3 | 6.00 | 1.50×" in result
    assert (
        "refill|3 | 5 | 3.00 | 3.00× | 0 | 1 | 1 | 1 / 1 / +1 −1 | 0 / 2 / +0 −1"
        in result
    )
    assert "refill|1 / 1 / 2 | 2 / 2.5 / 3" in result
    assert "仅单元不同 `2`" in result


@pytest.mark.parametrize(
    "issue", ["order", "duplicate", "hash", "task", "elapsed", "length", "missing"]
)
def test_reject_misalignment_or_invalid_trace(tmp_path, records, issue):
    path = tmp_path / "refill.json"
    rows = audit_batch.read(path)
    if issue == "order":
        rows[1], rows[2] = rows[2], rows[1]
    elif issue == "duplicate":
        rows[1] = rows[0]
    elif issue == "hash":
        rows[0]["prompt_hash"] = "wrong"
    elif issue == "task":
        rows[0]["task"] = "mbpp"
    elif issue == "elapsed":
        rows[1]["batch_seconds"] = 4
    elif issue == "length":
        rows[1]["output_base"] = 9
    else:
        rows[1].pop("math_checked")
    path.write_text(json.dumps(rows))
    with pytest.raises(ValueError):
        audit_batch.report(tmp_path, records)


def test_reject_wrong_frozen_cases(tmp_path, records):
    with pytest.raises(ValueError, match="fingerprint"):
        audit_batch.report(tmp_path, records[::-1])


def test_optional_refill_and_compressed_prompt_length(tmp_path, records):
    settings = tmp_path / "settings.json"
    cfg = audit_batch.read(settings)
    cfg["modes"].pop()
    settings.write_text(json.dumps(cfg))
    (tmp_path / "refill.json").unlink()
    assert "refill" not in audit_batch.report(tmp_path, records)
    path = tmp_path / "batch-001.json"
    pair = audit_batch.read(path)
    pair["compact"][0]["input_units"] = 4
    path.write_text(json.dumps(pair))
    with pytest.raises(ValueError, match="compression"):
        audit_batch.report(tmp_path, records)
