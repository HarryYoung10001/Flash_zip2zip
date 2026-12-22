import json

import pytest

from quality import data, extra_code, extra_reserve


def test_reserve_is_exact_complement(tmp_path):
    root = extra_code.OUTPUT
    if not (root / "external-manifest.json").exists():
        pytest.skip("Run python -m quality.extra_code to generate the external set")
    report = extra_reserve.prepare(output=tmp_path)
    assert report == json.loads((tmp_path / "reserve-manifest.json").read_text())
    assert data.checksum(tmp_path / "reserve.jsonl") == extra_reserve.RESERVE_SHA256
    assert report["counts"] == {"Easy": 16, "Medium": 5}
    prior = json.loads((root / "external-manifest.json").read_text())
    external = {r["id"] for r in data._jsonl(root / "external.jsonl")}
    reserve = data._jsonl(tmp_path / "reserve.jsonl")
    ids = {r["id"] for r in reserve}
    assert len(reserve) == len(ids) == 21
    assert ids.isdisjoint(external)
    assert external | ids == {i for i, check in prior["checks"].items() if not check["excluded"]}
    source = {f"leetcode/{r['question_id']}": r for r in data._jsonl(root / "lc.jsonl")}
    for row in reserve:
        assert row == extra_code._case(source[row["id"]])
        assert report["checks"][row["id"]]["status"] == "passed"


def test_changed_source_rejected(tmp_path):
    (tmp_path / "lc.jsonl").write_text("{}\n")
    with pytest.raises(ValueError, match="SHA-256"):
        extra_reserve.prepare(tmp_path)
    assert not (tmp_path / "reserve.jsonl").exists()
