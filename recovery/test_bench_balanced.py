"""Exercise the counterbalanced protocol without loading a model or a CUDA device."""

import json

import pytest
import torch

from . import bench_balanced as b


def row(case, mode, batch_id="one"):
    token = b.MODES.index(mode) + 1
    return {
        **case,
        "batch_id": batch_id,
        "batch_seconds": 4 / token,
        "peak_allocated_bytes": token * 2**20,
        "batch_slots": 2,
        "output_units": 1,
        "output_base": 2,
        "expanded_ids": [token, token],
        "emitted_ids": [token],
        "text": mode,
    }


def test_rotations():
    for rounds in (0, 1, 4):
        with pytest.raises(ValueError):
            b.orders(rounds)
    for column in zip(*b.orders(3), strict=True):
        assert set(column) == set(b.MODES)


def test_reference_score_requires_matching_trajectory_and_text():
    case = {"id": "0", "task": "math500", "prompt_hash": "fp"}
    original = row(case, "refill")
    old = dict(original, correct=True, math_checked=True)
    for changed in [
        {"expanded_ids": [2, 1]},
        {"emitted_ids": [2]},
        {"text": "different"},
        {"stop_char": 2},
    ]:
        value = dict(original, **changed)
        metrics = b.measure([value], [old], [original])
        assert metrics["missing_scores"] == 1
        assert metrics["correct"] is metrics["math_checked"] is None
        assert value["correct"] is None
        assert (
            metrics["repeat_matches"]
            == metrics["historical_matches"]
            == int("text" in changed or "stop_char" in changed)
        )
    with pytest.raises(ValueError, match="prompt"):
        b.measure([dict(original, prompt_hash="other")], [old], [original])


def test_complete_benchmark_using_mock_timers(tmp_path, monkeypatch):
    history = tmp_path / "reference"
    output = tmp_path / "out"
    tasks = b.eval_data.P0
    cases = [
        {
            "task": task,
            "id": f"{task}/{i}",
            "prompt_hash": str(i),
            "prompt": f"input{i}",
        }
        for task in tasks
        for i in range(65)
    ]
    for task in tasks:
        folder = history / task
        folder.mkdir(parents=True)
        group = [r for r in cases if r["task"] == task][:64]

        def historical(mode, part):
            return [dict(row(c, mode), correct=True) for c in part]

        for i in range(2):
            part = group[32 * i : 32 * (i + 1)]
            pair = {mode: historical(mode, part) for mode in b.MODES[:2]}
            (folder / f"batch-{i:03d}.json").write_text(json.dumps(pair))
        (folder / "refill.json").write_text(json.dumps(historical("refill", group)))
        (folder / "settings.json").write_text(
            json.dumps(
                {
                    "task": task,
                    "batch": 32,
                    "batches": 2,
                    "modes": b.MODES,
                    "checkpoint": "verified",
                }
            )
        )
    calls = []

    def timed(model, tok, cfg, group, arm, *, compact, max_live):
        assert arm == "R2"
        mode = "refill" if max_live else "compact" if compact else "static"
        assert len(group) == (64 if max_live else 32)
        if max_live:
            assert compact and max_live == 32
        calls.append(mode)
        return [row(c, mode, group[0]["id"]) for c in group]

    loads = []
    monkeypatch.setattr(b, "HISTORY", history)
    monkeypatch.setattr(b.torch.cuda, "get_device_name", lambda: "fake")
    monkeypatch.setattr(
        b.bench,
        "settings",
        lambda *a, **kw: {"compact": True, "checkpoint": "verified"},
    )

    def load(spec, rope):
        loads.append((spec.name, rope))
        return None, None, None

    monkeypatch.setattr(b.bench, "load", load)
    monkeypatch.setattr(b.evaluate, "cases", lambda: cases)
    monkeypatch.setattr(b.evaluate, "timed_generate", timed)
    monkeypatch.setattr(b.evaluation, "generate", lambda *a, **kw: None)
    summary = b.run(output, 3)
    assert loads == [("E3", "C")]
    assert len(calls) == 45
    assert len(list(output.glob("*/round-*.json"))) == 27
    records = json.loads((output / "records.json").read_bytes())
    assert len(records) == 27
    totals = json.loads((output / "overall.json").read_bytes())
    assert totals["static"]["median"]["seconds"] == 24
    assert totals["refill"]["median"]["seconds"] == 4
    assert totals["compact"]["median"]["repeat_exact"] == 192
    assert totals["compact"]["median"]["units_per_second"] == 16
    assert totals["static"]["median"]["base_tokens_per_second"] == 16
    assert json.loads((output / "summary.json").read_bytes()) == summary
    for task in tasks:
        for mode in b.MODES:
            group = [r for r in records if r["task"] == task and r["mode"] == mode]
            assert sorted(r["position"] for r in group) == [1, 2, 3]
            assert all(
                r["historical_matches"] == r["repeat_matches"] == r["correct"] == 64
                for r in group
            )
        assert summary[task]["static"]["seconds"]["median"] == 8
        assert summary[task]["compact"]["seconds"]["max"] == 4
        assert summary[task]["refill"]["speedup"]["min"] == 6
    with pytest.raises(FileExistsError):
        b.run(output, 3)
    path = history / tasks[0] / "settings.json"
    path.write_text("{}")
    with pytest.raises(ValueError, match="checkpoint"):
        b.run(tmp_path / "new", 3)


def test_prefill_control_keeps_target_and_vocabulary():
    from quality.test_compact import CFG, PROMPTS, tiny_model
    from recovery.bench_prefill import prefill

    model, _ = tiny_model("R2")
    full = prefill(model, CFG, PROMPTS, 14, 1)
    shorter = prefill(model, CFG, PROMPTS[:2], 12, 1)
    padded = prefill(model, CFG, PROMPTS[:2], 14, 1)
    assert full.isfinite().sum() > CFG["initial_vocab_size"]
    torch.testing.assert_close(full, shorter)
    torch.testing.assert_close(full, padded)
