"""CPU fixtures for the recovery benchmark protocol."""
from collections import Counter

import pytest
import torch
from zip2zip_compression import LZWCompressor

from quality.packed import Packed
from tokenization.holdout_probe import reachable_answer
from tokenization.run_model_eval import DEFAULT_MODEL_DIR, tiny_model

from . import eval_data, eval_ppl, eval_report, evaluate


def toy_rows(passed):
    tasks = [*eval_data.P0, "ifeval", *eval_report.RULER]
    return [dict(id=f"{k}/0", task=k.split("/")[0], prompt_hash=k, truncated=False,
                 correct=passed if k in eval_data.P0 else k != "ruler/32768",
                 input_base=100, input_units=80, reference_base=200, reference_units=150,
                 output_base=200, output_units=100) for k in tasks]


def test_weighted_paired_and_absolute_retention():
    old, new = toy_rows(False), toy_rows(True)
    new[1]["correct"] = False
    new[0].update(output_base=100, output_units=10)
    baseline, current = eval_report.summary(old), eval_report.summary(new)
    diff = eval_report.paired(new[::-1], old, repeats=20)
    assert diff["ci95_pp"] == [75, 75]
    assert current["score_pct"] == diff["delta_pp"] == 75
    decision = eval_report.verdict(current, baseline, diff)
    assert decision["accepted"] and len(decision["retention"]) == 6
    assert decision["floor"] == ["ruler/32768"]
    # A large saving rate on a short generation can still miss the absolute floor.
    new[0].update(output_base=100, output_units=11)
    decision = eval_report.verdict(eval_report.summary(new), baseline, diff)
    assert not decision["compression_pass"]
    assert not decision["retention"]["math/output"]["passed"]
    new[3]["correct"] = False
    diff = eval_report.paired(new, old, repeats=40)
    assert eval_report.verdict(current, baseline, diff)["regression_risks"] == ["ifeval"]
    new[3]["prompt_hash"] = "drift"
    with pytest.raises(ValueError, match="mismatched prompts"):
        eval_report.paired(new, old)


def test_paired_ppl_is_byte_weighted():
    rows = toy_rows(False)
    rows += [dict(id=str(i), task="pile", prompt_hash=str(i), nll=2., bytes=n) for i, n in enumerate((2, 10))]
    metrics = eval_report.summary(rows)
    assert metrics["tasks"]["pile"]["byte_ppl"] == pytest.approx(1.395612425)
    assert eval_report.paired(rows, rows, repeats=20)["tasks"]["pile"]["ci95_ppl"] == [0, 0]


def test_strict_rolling_coverage():
    ids = list(range(18))
    batches = list(eval_ppl.windows(ids, 32, 8))
    assert [x for _, target in batches for x in target] == ids
    assert batches[0][0] == [32]
    assert batches[-1][0] == list(range(9, 16))


def test_zero_shot_continuation():
    result = evaluate.Scorer().score(dict(task="gsm8k_zero", answer="#### 42"),
                                     "#### 42\nGiven the function f(x) = 77")
    assert result["correct"] and result["answered_then_continued"] and result["continued"]


@pytest.mark.skipif(not DEFAULT_MODEL_DIR.exists(), reason="Requires local tokenizer")
def test_multitoken_stop_and_live_targets():
    tok, cfg = eval_data.tokenizer_config()
    matcher = evaluate.StopStrings(tok, evaluate.STOPS["humaneval"])
    ids = tok.encode("    return a\n```", add_special_tokens=False)
    assert matcher(ids[-1:], ids) == tok.decode(ids).index("```")
    prompt = [11, 31, 51, 11, 31]
    answer = [11, 31, 51, 31, 31, 31, 31, 31, 31, 32007]
    _, _, _, counts, targets = eval_ppl.encode_window(prompt, answer, cfg)
    assert all(t < cfg["initial_vocab_size"]+c for t, c in zip(targets, counts, strict=True))
    assert reachable_answer(prompt, answer, cfg, LZWCompressor(**cfg), False)[1] == targets


@pytest.mark.skipif(not DEFAULT_MODEL_DIR.exists(), reason="Requires local tokenizer")
@torch.inference_mode()
def test_one_pass_nll_matches_cached_greedy_teacher():
    _, cfg = eval_data.tokenizer_config()
    model = tiny_model(DEFAULT_MODEL_DIR)
    prefix = [32000]
    answer = [21, 33, 21, 33, 21, 33, 33, 33, 33, 33, 32007]
    _, _, _, _, labels = eval_ppl.encode_window(prefix, answer, cfg)
    packed = Packed(model, cfg, [prefix], len(labels))
    loss, length = eval_ppl.window_nll(model, cfg, prefix, answer, "R2")
    assert length == len(labels) < len(answer)
    cache, expected, inputs = None, 0, [prefix]
    for i, label in enumerate(labels):
        logits, cache = packed.step(inputs, torch.ones(1, i+1, dtype=torch.long), cache, i == 0)
        expected -= logits.log_softmax(-1)[0, label]
        inputs = [[label]]
    torch.testing.assert_close(loss, expected)


@pytest.mark.skipif(not (eval_data.ROOT / "cases.jsonl").exists(), reason="Run evaluate prepare first")
def test_locked_cases():
    cases = evaluate.cases()
    assert Counter(c["task"] for c in cases) == eval_data.COUNTS
    assert next(r for r in cases if r["task"] == "math500")["prompt"].count("<|user|>") == 5
    row = next(r for r in cases if r["task"] == "humaneval")
    assert row["prompt"].endswith("```python\n" + row["prefix"] + "\n")
    assert len({c["id"] for c in cases}) == 6169


def test_supervisor_waits_for_existing_workers_and_retries_oom(monkeypatch, tmp_path):
    from types import SimpleNamespace

    from . import eval_queue as queue

    calls, finished = [], set()
    ticks = iter([set(queue.ORIGINAL), {"z2z-eval-base"}, set(), set(), set()])

    def launch(name, gpu, attempt, lock):
        calls.append((name, gpu, attempt))
        failed = name == "R2" and attempt == 1
        if failed:
            (tmp_path / "R2.log").write_text("torch.OutOfMemoryError: CUDA out of memory")
        else:
            finished.add(name)
        return SimpleNamespace(poll=lambda: 1 if failed else 0)

    monkeypatch.setattr(queue, "OUT", tmp_path)
    monkeypatch.setattr(queue, "sessions", lambda: next(ticks))
    monkeypatch.setattr(queue, "free_memory", lambda: {2: 50000, 6: 49000, 0: 80000})
    monkeypatch.setattr(queue, "check_output", lambda folder: folder.name in finished)
    monkeypatch.setattr(queue, "launch", launch)
    monkeypatch.setattr(queue.time, "sleep", lambda seconds: None)
    queue.supervise(None, {2, 6}, 1)
    assert calls == [("R2", 2, 1), ("R2", 2, 2), ("R0", 6, 1), ("R2-off", 2, 1)]
    assert not queue.retryable(1, "ValueError: Stale evaluation directory")


def test_report_binds_paired_checkpoints_and_baselines(tmp_path, monkeypatch):
    import json

    from quality import storage
    from quality.evaluation import atomic

    # Exercise journal reading, protocol matching and the complete E3 contrast set.
    records = toy_rows(True)
    records.append(dict(id="pile/0", task="pile", prompt_hash="pile", input_base=12, bytes=23))
    monkeypatch.setattr(eval_report, "COUNTS", Counter(r["task"] for r in records))
    monkeypatch.setattr(eval_report, "sensitivity", lambda *_: {"math500/0": False})
    for name in ("E3", "E3-off", "E2", "R0", "R2", "R2-off"):
        folder = tmp_path / "full" / name
        checkpoint = name[1]*64 if name.startswith("E") else None
        atomic(folder / "settings.json", dict(dataset=evaluate.LOCK, protocol=1, batch=32,
                                              arm=name, checkpoint=checkpoint))
        compressed = name != "R0" and not name.endswith("-off")
        journal = storage.Journal(folder / "rows", 0)
        for case in records:
            row = case.copy()
            if case["task"] == "pile":
                row.update(tokens=12, units=11 if compressed else 12, nll=4., windows=1)
            else:
                ids = [5, 6, 32007]
                units = [32064, 32007] if compressed else ids
                row.update(emitted_ids=units, expanded_ids=ids, output_units=len(units),
                           output_base=len(ids), overshoot=0, text="")
                if not compressed:
                    row.update(input_units=row["input_base"], reference_units=row["reference_base"])
            journal.append(row)
        journal.close()
    eval_report.report(tmp_path, "E3", records)
    result = json.loads((tmp_path / "E3.json").read_text())
    assert set(result["changes"]) == {"E3_vs_R2", "E3_vs_E3-off", "E3-off_vs_R2-off",
                                      "R2_vs_R2-off", "R2_vs_R0", "E3_vs_E2"}
    assert result["summary"]["E3"]["tasks"]["math500"]["correct"] == 1
    assert result["summary"]["E3"]["tasks"]["math500"]["delimited_pct"] == 0
    off = tmp_path / "full/E3-off/settings.json"
    settings = json.loads(off.read_text())
    for change in (dict(checkpoint=None), dict(checkpoint="b"*64), dict(batch=8)):
        atomic(off, dict(settings, **change))
        with pytest.raises(ValueError, match="checkpoint|batch"):
            eval_report.report(tmp_path, "E3", records)
