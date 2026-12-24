"""CPU tests for archived first-difference selection and passive logit capture."""

import pytest
import torch

from recovery.trace_decode_drift import Observer, diff, select, verify


def batch(batch_id, *paths):
    return [
        {
            "id": f"{batch_id}/{j}",
            "batch_id": batch_id,
            "batch_size": len(paths),
            "max_live": len(paths),
            "prompt_hash": f"h{j}",
            "emitted_ids": path,
        }
        for j, path in enumerate(paths)
    ]


def test_earliest_unit_across_static_rows_and_length_only_differences():
    base = batch("head", [1]) + batch("tail", [1, 2, 3], [1, 2], [2])
    changed = batch("head", [1]) + batch("tail", [1, 2, 4], [1, 3], [2])
    pairs, where = select(base, changed, False)
    assert len(pairs) == 3 and where == (1, 1)
    assert select(base, changed, False, batch_id="head") is None
    changed[2]["emitted_ids"] = [1]
    assert select(base, changed, False, batch_id="tail")[1] == (1, 1)
    with pytest.raises(ValueError, match="Incomplete batch"):
        select(base[:-1], changed[:-1], False)
    changed[1]["prompt_hash"] = "new"
    with pytest.raises(ValueError, match="Unpaired"):
        select(base, changed, False)


def test_single_request_prefix_selection():
    row = {"case_index": 0, "prompt_sha256": "p", "generated_unit_ids": [2]}
    other = {**row, "generated_unit_ids": [1]}
    assert select([row], [other], True, case=0)[1] == (0, 0)
    with pytest.raises(ValueError, match="case"):
        select([row], [other], True, case=1)
    with pytest.raises(ValueError, match="disagrees"):
        verify([row], [other], ["generated_unit_ids"])


def test_observer_preserves_choices_and_copies_before_next_step():
    obs = Observer(1, 1)
    logits = torch.tensor([[7.0, 10.0], [9.0, 9.0]])
    assert obs(logits, pending=[True, True]) is logits
    active = [False, True]
    assert obs(logits, pending=active) is logits
    active[1] = False
    logits.zero_()
    assert obs.scores.tolist() == [9.0, 9.0] and obs.active == [False, True]
    with pytest.raises(ValueError, match="already inactive"):
        Observer(0, 0)(logits, pending=[False, True])


def test_diff_handles_ties_and_excludes_masked_columns():
    x = torch.tensor([1.0, 4.0, 4.0, -torch.inf])
    y = torch.tensor([2.0, 4.0, 5.0, -torch.inf])
    result = diff(x, y)
    assert result["native"]["ids"] == [1, 2]
    assert result["native"]["gap"] == 0 and result["candidate"]["gap"] == 1
    assert result["max_abs_delta"] == 1 and result["changed_logits"] == 2
    assert result["delta_on_winners"] == {"1": 0, "2": 1}
    with pytest.raises(ValueError, match="vocabulary masks"):
        diff(x, y.nan_to_num())
    with pytest.raises(ValueError, match="reproduce"):
        diff(x, x)
