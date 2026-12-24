from types import SimpleNamespace

import pytest

from recovery import audit_budget as audit


def test_repeated_windows_reset_and_round_to_emission():
    ids = [1] * 17 + [2] * 21
    # The first run has just one repeated window. The second run starts at 34.
    assert audit.repeat_end(ids, 2) == 35
    ends = [*range(1, 34), 36, 38]
    assert dict(audit.limits(ids, ends, 34, 2)) == {
        "original": (38, 35),
        "base_cap": (34, 34),
        "repeat": (36, 34),
        "both": (34, 34),
    }
    assert audit.repeat_end(list(range(40)), 1) == 40


def test_boundaries_verify_dynamic_span():
    row = {
        "id": "a",
        "input_units": 1,
        "emitted_ids": [8, 99],
        "expanded_ids": [8, 1, 2],
    }
    book = SimpleNamespace(to_dict=lambda: {99: [1, 2]})
    codec = SimpleNamespace(
        encode=lambda prompt: ([7], None), decode=lambda units: ([7, 8, 1, 2], book)
    )
    assert audit.boundaries(row, [7], codec) == ([7], [1, 3])
    row["expanded_ids"] = [8, 2, 1]
    with pytest.raises(ValueError, match="round trip"):
        audit.boundaries(row, [7], codec)


def test_static_replay_preserves_scores_and_rescores_changed_prefix_once():
    class Tok:
        def decode(self, ids, **_):
            return "\n" + "a" * (len(ids) - 1)

    calls = []

    def score(case, text):
        calls.append((case, text))
        return {"correct": False, "math_checked": True}

    def row(key, size, batch):
        return {
            "id": key,
            "batch_id": batch,
            "output_base": size,
            "input_units": 1,
            "emitted_ids": [1] * size,
            "expanded_ids": [1] * size,
            "correct": True,
            "math_checked": True,
            "truncated": True,
            "high_repeat": False,
        }

    rows = [row("a", 4, "a"), row("b", 2, "a"), row("c", 1, "c")]
    cases = {r["id"]: r["id"] for r in rows}
    result = audit.replay(
        rows,
        cases,
        {key: [8] for key in cases},
        None,
        Tok(),
        SimpleNamespace(score=score),
        cap=3,
        run=2,
    )["variants"]
    assert calls == [("a", "aaa")]
    assert result["original"] == result["repeat"]
    assert result["original"]["steps"] == 5
    assert result["original"]["correct"] == 3
    assert result["base_cap"] == result["both"]
    assert result["base_cap"]["steps"] == 4
    assert result["base_cap"]["correct"] == 2
    assert result["base_cap"]["flips"][0]["id"] == "a"
    assert rows[0]["correct"]
