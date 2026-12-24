"""CPU fixtures for the decode replay and matched-output timers."""

import pytest
import torch

from recovery import bench_fixed_decode, check_decode, decode_options


def test_first_argmax_change_is_active_and_ties_follow_argmax():
    ref = torch.tensor([[[4, 4, 1, -torch.inf], [9, 8, 0, -torch.inf]]] * 3)
    alt = ref.clone()
    alt[0, 0, 2] -= 1
    alt[0, 1, 2] = 10  # inactive row
    alt[1, 0, 2] = 5
    result = check_decode.compare(ref, alt, [[11, 12, 13, 14], [15]], ["a", "b"])
    assert result["exact_logits_steps"] == 1
    assert result["valid_predictions"] == 3
    assert result["active_logits_changed"] == 2
    assert result["argmax_changed"] == 1
    assert result["first_logit_change"]["decode_step"] == 1
    first = result["first_argmax_change"]
    assert first["input_unit"] == 12 and first["id"] == "a"
    assert first["reference"]["ids"] == [0, 1]
    assert first["reference"]["gap"] == 0
    assert first["candidate"]["ids"] == [2, 0]
    assert first["candidate"]["gap"] == 1


@pytest.mark.parametrize("bad", [torch.nan, torch.inf, 0.0])
def test_replay_rejects_corrupt_vocab_mask(bad):
    ref = torch.tensor([[[4, 3, -torch.inf]]])
    alt = ref.clone()
    alt[..., -1] = bad
    with pytest.raises(ValueError, match="vocabulary mask"):
        check_decode.compare(ref, alt, [[1, 2]], ["a"])


def test_fixed_output_speedups_pair_rounds_and_match_graph():
    runs = []
    for i, (ref, target) in enumerate(((3, 1), (4, 4), (20, 5))):
        rows = {}
        for key in decode_options.order(i):
            seconds = {"A1": ref, "C0": 1, "F1": target}.get(key, 5)
            rows[key] = {
                t: {
                    "seconds": seconds,
                    "steps": 3,
                    "input_width": 4,
                    "output_units": 5,
                    "output_base": 7,
                }
                for t in bench_fixed_decode.TASKS
            }
        runs.append(rows)
    f = bench_fixed_decode.summary(runs)["mbpp"]["F1"]
    assert f["seconds_median"] == 4
    assert f["vs_phi_same_graph"] == 3
    assert f["vs_native"] == 0.25
    runs[1]["F1"]["mbpp"]["steps"] = 4
    with pytest.raises(ValueError, match="Different work"):
        bench_fixed_decode.summary(runs)
