"""Tests for the unexposed transfer split. No generation or model access."""

import json
import warnings

import pytest

from quality import data, fresh


def test_code_near_matches_survive_renaming():
    first = dict(id="old", task="mbpp", prompt="Count occurrences of a word.",
                 answer="def count(word, words):\n    return words.count(word)")
    other = dict(id="next", task="humaneval", prefix='def frequency(x: str, seq):\n    """Frequency."""\n',
                 answer="    return seq.count(x)")
    match = fresh._code_conflict(other, fresh._code_features(other), {"old": fresh._code_features(first)})
    assert match == ("program_5grams", "old")
    duplicate = dict(first, id="copy", answer="def n(x): return x")
    match = fresh._code_conflict(duplicate, fresh._code_features(duplicate), {"old": fresh._code_features(first)})
    assert match == ("content_words", "old")
    assert fresh._near(set(range(5)), set(range(4)))
    assert not fresh._near(set(range(5)), set(range(3)))


def test_previous_data_drift(tmp_path):
    (tmp_path / "train.jsonl").write_text("{}\n")
    with pytest.raises(ValueError, match="previous split train"):
        fresh._previous(tmp_path)


def test_unpinned_output_refused_before_overwrite(tmp_path, monkeypatch):
    existing = tmp_path / "fresh.jsonl"
    existing.write_text("untouched")
    monkeypatch.setattr(fresh, "select", lambda _: ([], {}))
    with pytest.raises(ValueError, match="pinned version"):
        fresh.prepare(tmp_path)
    assert existing.read_text() == "untouched"


def test_offline_holdout(tmp_path):
    directory = data.DATA / "splits"
    if not all((directory / f"{s}.jsonl").is_file() for s in fresh.PREVIOUS):
        pytest.skip("Run python -m quality.data --core-only first")
    unrelated = tmp_path / "other.jsonl"
    unrelated.write_text("independent")
    manifest = fresh.prepare(tmp_path)
    assert unrelated.read_text() == "independent"
    assert json.loads((tmp_path / "manifest.json").read_text()) == manifest
    assert manifest["seed"] == 42
    assert manifest["counts"] == {"gsm8k": 256, "mbpp": 13}
    assert manifest["eligible_mbpp"] == manifest["counts"]["mbpp"]
    assert data.checksum(tmp_path / "fresh.jsonl") == fresh.FRESH_SHA256 == manifest["sha256"]
    rows = data._jsonl(tmp_path / "fresh.jsonl")
    assert len(set(manifest["ids"])) == len(rows) == 269
    assert manifest["ids"] == [r["id"] for r in rows]

    previous, hashes = fresh._previous(directory)
    assert manifest["previous_sha256"] == hashes
    raw_math = data._jsonl(data.resource("gsm8k-train.jsonl", offline=True))
    raw_code = data._jsonl(data.resource("mbpp.jsonl", offline=True))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        all_code = {r["task_id"]: data._mbpp(r) for r in raw_code}
        pilots = [data._math(raw_math[i], "train", i) for i in range(64)]
        pilots += [all_code[i] for i in (*range(1, 11), *range(601, 665))]
        prior = {r["id"] for r in previous + pilots}
        assert set(manifest["ids"]).isdisjoint(prior)
        assert set(manifest["reserved_ids"]) == {r["id"] for r in pilots}
        unused = {r["id"] for r in all_code.values()} - prior
        accepted = {r["id"] for r in rows if r["task"] == "mbpp"}
        assert len(unused) == 54
        assert unused - accepted == {k for k in manifest["rejected"] if k.startswith("mbpp/")}
        assert all(v["match"] in prior | accepted for v in manifest["rejected"].values())
        guard = data._Seen()
        known = {}
        for row in previous + pilots:
            guard.add(row, keep=True)
            if row["task"] != "gsm8k":
                known[row["id"]] = fresh._code_features(row)
        for row in rows:
            assert guard.add(row)
            index = int(row["id"].rsplit("/", 1)[1])
            if row["task"] == "gsm8k":
                assert row == data._math(raw_math[index], "train", index)
            else:
                assert row == all_code[index]
                assert all(test not in row["prompt"] for test in row["test_list"])
                features = fresh._code_features(row)
                assert fresh._code_conflict(row, features, known) is None
                known[row["id"]] = features
