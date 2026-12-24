"""CPU tests for decode integration, completeness and paired arithmetic."""

from argparse import ArgumentParser
from contextlib import contextmanager

import pytest

from recovery import bench_shards
from recovery import decode_options as opts
from recovery import decode_report as report
from recovery.longrope.matrix import resolve
from recovery.validation import bench
from recovery.validation.data import read


def test_flags_preserve_existing_runs_and_reject_unsupported_combinations(tmp_path):
    p = ArgumentParser()
    opts.add_arguments(p)
    args = p.parse_args([])
    assert (
        opts.config("unrelated", args.decode_graph, args.lora_impl, args.measure_decode)
        is None
    )
    assert opts.config("R2", "off", "native", True)["warmups"] == 2
    with pytest.raises(ValueError, match="require"):
        opts.config("R0", "segmented", "skip24")
    with pytest.raises(ValueError, match="static"):
        bench_shards.run("R0", tmp_path, 0, 1, 2, decode_graph="segmented")
    for params in ({"compact": True}, {"refill_batches": 2}):
        with pytest.raises(ValueError, match="static"):
            bench.run(
                "R0",
                "main",
                root=tmp_path,
                spec=resolve(tmp_path / "C", "R0"),
                decode_graph="segmented",
                **params,
            )
    assert not list(tmp_path.iterdir())


def test_mode_matrix_and_counterbalancing():
    assert len(opts.MODES) == len(set(opts.MODES.values())) == 12
    for key in opts.MODES:
        assert {opts.order(i).index(key) // 4 for i in range(3)} == {0, 1, 2}
    for k in "ABCDEF":
        off, on = opts.MODES[k + "0"], opts.MODES[k + "1"]
        assert off[0] == on[0] and off[2] == on[2]
        assert (off[1], on[1]) == ("off", "segmented")


def test_budget_neutral_warmup_once_per_width(monkeypatch):
    calls = []

    def generate(_model, _tok, _cfg, prompts, arm, budget, compact):
        assert all("answer" not in p and not p["template"] for p in prompts)
        calls.append((len(prompts), arm, budget, compact))

    monkeypatch.setattr(opts.evaluation, "generate", generate)
    case = {"id": "q", "task": "mbpp", "prompt": "hello", "answer": "private"}
    groups = [[case] * n for n in (32, 32, 4, 20, 20)]
    opts.warm_batches(None, None, None, groups, "R2")
    assert calls == [(n, "R2", 8, False) for n in (32, 4, 20)]


def test_bench_integration_selects_runtime_and_refuses_resume(tmp_path, monkeypatch):
    # Exercise the same path as validation.bench, without requiring H100 hardware.
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "uuid")
    spec = resolve(tmp_path / "C", "R0")
    records = [
        {"task": "mbpp", "id": str(i), "prompt": "q", "prompt_hash": "hash"}
        for i in range(33)
    ]
    monkeypatch.setattr(bench, "cases", lambda *_: records)
    monkeypatch.setattr(bench, "load", lambda *_: ("model", "tokenizer", {}))
    monkeypatch.setattr(bench.evaluate, "Scorer", object)
    monkeypatch.setattr(bench, "score", lambda *args, **kwargs: None)
    calls = []

    @contextmanager
    def session(model, name, options, warm):
        assert (model, name) == ("model", "R0") and options["graph"] == "segmented"
        yield {"graph_calls": 2}

    monkeypatch.setattr(opts, "session", session)

    def run_one(_model, _tok, _cfg, group, mode, **kwargs):
        calls.append((len(group), mode, kwargs["compact"], kwargs["max_live"]))
        return [{**c, "batch_seconds": 1.0, "peak_allocated_bytes": 20} for c in group]

    monkeypatch.setattr(bench.evaluate, "timed_generate", run_one)
    dest = tmp_path / "eval/R0/main"
    bench.run("R0", "main", spec=spec, root=tmp_path, decode_graph="segmented")
    assert calls == [(32, "R0", False, None), (1, "R0", False, None)]
    assert read(dest / "done.json")["decode"]["graph_calls"] == 2
    assert read(dest / "settings.json")["decode"]["graph"] == "segmented"
    with pytest.raises(ValueError, match="fresh"):
        bench.run("R0", "main", spec=spec, root=tmp_path, decode_graph="segmented")
    with pytest.raises(ValueError, match="changed"):
        bench.run("R0", "main", spec=spec, root=tmp_path)


def test_graph_coverage_charges_each_batch_once_and_rejects_fallback():
    rows = [
        {"batch_id": i, "batch_slots": n, "batch_size": b, "output_units": 2}
        for i, n, b in [(0, 8, 32), (1, 4, 4)]
        for _ in range(b)
    ]
    stats = {
        "graph": "segmented",
        "lora_impl": "skip24",
        "decode_calls": 10,
        "decode_by_width": {"32": 7, "4": 3},
        "graph_widths": [4, 32],
        "graph_calls": 10,
        "graph_replays": 640,
        "lora_calls": 10,
    }
    report.coverage(stats, "F1", rows, False)
    for key in (
        "graph_calls",
        "lora_calls",
        "graph_replays",
        "decode_calls",
        "graph_widths",
    ):
        with pytest.raises(ValueError, match="coverage"):
            report.coverage({**stats, key: 0}, "F1", rows, False)


def test_one_divergence_does_not_count_every_padded_neighbor():
    x = {
        "id": "a",
        "batch_id": "a",
        "batch_size": 2,
        "prompt_hash": "q",
        "input_units": 3,
        "batch_slots": 2,
        "emitted_ids": [1, 2],
        "expanded_ids": [1, 2],
        "text": "same",
        "correct": False,
    }
    y = {**x, "id": "b"}
    moved = {**y, "batch_slots": 3, "emitted_ids": [1, 3, 4]}
    diff = report.compare([{**x, "batch_slots": 3}, moved], [x, y], False)
    assert diff["output"] == 1 and diff["text"] == 0
    assert diff["divergences"] == [{"id": "b", "first_unit": 2, "batch_id": "a"}]
    with pytest.raises(ValueError, match="Prompt"):
        report.compare([y, x], [x, y], False)


def test_ratios_are_paired_before_median_and_divergent_mode_is_experimental():
    rounds = []
    for original, test in ((3, 1), (4, 4), (20, 5)):
        rounds.append(
            {
                k: {
                    "seconds": original if k == "C0" else test,
                    "changes": {
                        "output": int(k == "E1"),
                        "correct": 0,
                        "math_checked": 0,
                    },
                    "stable": True,
                    "graph_pair_changes": 0,
                }
                for k in opts.MODES
            }
        )
    result = report.summarize(rounds)
    assert result["C1"]["speedups"]["C0"] == {"min": 1, "median": 3, "max": 4}
    assert result["D1"]["equivalent"] and not result["E1"]["equivalent"]


def test_summary_requires_both_suites_and_the_controlled_replay():
    from copy import deepcopy

    from recovery import decode_summary

    single = {
        "summary": {
            k: {
                "equivalent": k != "C1",
                "seconds": {"median": 2.0},
                "correct": {"median": 2},
                "speedups": {"A" + k[1]: {"median": 1.3}},
            }
            for k in opts.MODES
        }
    }
    batch = deepcopy(single)
    batch["summary"]["C1"]["equivalent"] = True
    batch["summary"]["D0"]["equivalent"] = False
    replay = {
        "cases": {
            "t": {
                "comparisons": {
                    k: {"argmax_changed": int(k.startswith("E"))} for k in opts.MODES
                }
            }
        }
    }
    fixed = {
        "runs": [
            {
                k: {
                    t: {"seconds": (a if k == "A1" else b)}
                    for t in decode_summary.TASKS
                }
                for k in opts.MODES
            }
            for a, b in [(3, 1), (4, 4), (20, 5)]
        ]
    }
    result = decode_summary.combine(single, batch, replay, fixed)
    assert not any(result[k]["matched"] for k in ("C1", "D0", "E1"))
    assert result["D1"]["matched"]
    assert result["D1"]["fixed_vs_phi"] == 3
    assert result["D1"]["fixed_seconds"] == 12
    assert result["A1"]["replay_argmax_changes"] is None
    assert "仅小样本" in next(decode_summary.markdown(result, True))
    assert len(list(decode_summary.markdown(result, False))) > 12


def test_expanded_budget_allows_only_final_unit_overhang():
    row = {
        "id": "math500/x",
        "output_base": 1027,
        "visible_base": 1024,
        "overshoot": 3,
        "output_units": 700,
        "batch_slots": 710,
        "truncated": True,
        "input_base": 712,
    }
    report.check_math_cap(row)
    report.check_math_cap(
        dict(row, output_base=95, visible_base=95, overshoot=0, truncated=False)
    )
    for change in (
        {"overshoot": 0},
        {"output_base": 1028, "overshoot": 4},
        {"visible_base": 1027},
        {"batch_slots": 1025},
        {"output_base": 90, "visible_base": 90, "overshoot": 0},
    ):
        with pytest.raises(ValueError, match="budget"):
            report.check_math_cap({**row, **change})


def test_math_cap_keeps_full_unit_but_scores_only_visible_ids(monkeypatch):
    from recovery import bench_math_cap as capped

    case = {
        "task": "math500",
        "id": "math500/x",
        "prompt_hash": "q",
        "prompt": "P",
        "answer": "private",
    }

    class Tok:
        def decode(self, ids, **kwargs):
            assert ids[0] == 13
            return "\n" + "".join(map(str, ids[1:]))

    def generate(model, tok, cfg, prompts, arm, limit, **kwargs):
        assert "answer" not in prompts[0]
        assert not kwargs["emitted_budget"] and not kwargs["compact"]
        assert limit == 1024 and kwargs["max_context"] == 4096
        return [{**prompts[0], "prompt_hash": "q", "expanded_ids": [1] * 1024 + [2, 3]}]

    monkeypatch.setattr(capped.evaluation, "generate", generate)
    for attr in ("synchronize", "reset_peak_memory_stats", "max_memory_allocated"):
        monkeypatch.setattr(capped.torch.cuda, attr, lambda: 0)
    [row] = capped.timed_math(None, Tok(), None, [case], "R2")
    assert row["text"] == "1" * 1024
    assert row["expanded_ids"][-2:] == [2, 3]


def test_cap_is_only_used_for_math_and_recorded_in_settings(tmp_path, monkeypatch):
    from quality.storage import entries
    from recovery import bench_math_cap

    records = [
        {"id": t, "task": t, "reference_base": 25, "reference_units": 19}
        for t in ("humaneval", "math500", "mbpp")
    ]
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "g")
    monkeypatch.setattr(bench, "cases", lambda *_: records)
    monkeypatch.setattr(bench.evaluate, "Scorer", object)
    monkeypatch.setattr(bench, "score", lambda *_args, **_kwargs: None)
    calls = []

    def gen(*args, **kw):
        case = args[3][0]
        calls.append((case["task"], args[4], "compact" not in kw))
        return [{"batch_seconds": 1, "output_base": 1026}]

    monkeypatch.setattr(bench.evaluate, "timed_generate", gen)
    monkeypatch.setattr(bench_math_cap, "timed_math", gen)
    root = tmp_path / "run"
    bench_shards.run("R2", root, 0, 1, loaded=(None, None, None), math_base_cap=True)
    assert calls == [
        ("humaneval", "R2", False),
        ("math500", "R2", True),
        ("mbpp", "R2", False),
    ]
    assert read(root / "settings.json")["math_expanded_cap"] == 1024
    rows = list(entries(root / "rows"))
    assert rows[1]["visible_base"] == 1024 and rows[1]["reference_units"] == 19
    assert "visible_base" not in rows[0] and "visible_base" not in rows[2]
    with pytest.raises(ValueError, match="static"):
        bench_shards.run("R2", tmp_path / "refill", 0, 1, 2, math_base_cap=True)


def test_budget_diff_distinguishes_shorter_output_from_new_trajectory():
    from recovery.compare_decode_budget import compare_rows

    old = {
        "id": "a",
        "task": "math500",
        "prompt_hash": "hash",
        "input_units": 10,
        "batch_size": 1,
        "batch_id": "a",
        "text": "old",
        "correct": True,
        "expanded_ids": [1] * 1028,
        "output_base": 1028,
        "emitted_ids": [1] * 1023 + [99999, 1],
        "output_units": 1025,
    }
    new = {
        **old,
        "text": "cut",
        "correct": False,
        "output_base": 1027,
        "output_units": 1024,
        "expanded_ids": old["expanded_ids"][:-1],
        "emitted_ids": old["emitted_ids"][:-1],
    }
    result = compare_rows([old], [new])
    assert not result["unexpected"] and result["shortened"] == result["losses"] == 1
    changed = {**new, "expanded_ids": [2] * 1027}
    assert compare_rows([old], [changed])["unexpected"] == ["a"]
    with pytest.raises(ValueError, match="membership"):
        compare_rows([old], [{**new, "batch_id": "b"}])
