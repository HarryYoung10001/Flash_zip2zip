"""Regression tests for opt-in ordered skipping and paired report semantics."""

from argparse import ArgumentParser

import pytest

from recovery import decode_options as opts
from recovery import ordered_skip_report as report
from recovery.decode_matrix import skip_order


def test_skip_cli_is_separate_from_the_original_matrix():
    parser = ArgumentParser()
    opts.add_arguments(parser)
    args = parser.parse_args(["--lora-impl", "skip24_ordered"])
    cfg = opts.config("E3", args.decode_graph, args.lora_impl)
    assert "lora_kernels.py" in cfg["sources"]
    with pytest.raises(ValueError, match="require"):
        opts.config("R2", "off", args.lora_impl)
    assert not opts.MODES.keys() & opts.ORDERED_MODES.keys()
    for i in range(7):
        for n in (1, 2, 3):
            order = skip_order(n, i)
            assert set(order) == {"E0", "E1", "G0", "G1"}
            assert all(order[j][1] == order[j + 1][1] for j in (0, 2))
        for g in "01":
            assert {
                skip_order(n, i).index("G" + g) < skip_order(n, i).index("E" + g)
                for n in (1, 2)
            } == {False, True}


def test_skip_report_keeps_scoring_noise_separate_from_generation():
    row = {
        "id": "a",
        "prompt_hash": "p",
        "input_units": 1,
        "batch_id": "a",
        "batch_size": 1,
        "emitted_ids": [7],
        "expanded_ids": [7],
        "text": "word",
        "correct": True,
        "batch_slots": 1,
    }
    clean = report.difference([row], [row], False)
    score = report.difference([{**row, "correct": False}], [row], False)
    assert score["score_only"] == ["a"] and not score["output"]
    trials = [
        {
            key: {
                "seconds": x if key.startswith("E") else y,
                "vs_fused": clean,
                "vs_first": clean,
                "vs_eager": clean,
                "correct": 1,
            }
            for key in skip_order(1, 0)
        }
        for x, y in [(3, 1), (4, 4), (20, 5)]
    ]
    trials[1]["G1"]["vs_fused"] = score
    result = report.summarize(trials)
    assert result["G1"]["output_identical"] and not result["G1"]["strict_match"]
    assert result["G1"]["speedup"]["median"] == 3
    assert result["G0"]["strict_match"]
    assert "静态批量" in "\n".join(
        report.markdown({"suite": "main", "rounds": trials, "summary": result})
    )
    trials[2]["G1"]["vs_first"] = report.difference(
        [{**row, "batch_slots": 2}], [row], False
    )
    assert not report.summarize(trials)["G1"]["output_identical"]
