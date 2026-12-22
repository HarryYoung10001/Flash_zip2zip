"""CPU-only tests for metric definitions, decision rules and the shared experiment driver."""
import json

import pytest
import torch
from transformers import AutoTokenizer

from quality import report
from quality.evaluation import generate, pad_left
from quality.run import Policy, select_gate
from quality.schedule import allowed
from quality.training import DEFAULT_MODEL_DIR
from tokenization.run_model_eval import tiny_model


def fixture(ok=True):
    return [dict(id=task, task=task, correct=ok, prompt_hash=task, truncated=False, strict=ok,
                 input_base=100, input_units=80, reference_base=100, reference_units=80,
                 output_base=100, output_units=80, text="#### 7", overshoot=0)
            for task in ["gsm8k", "mbpp", "humaneval"]]


def test_paired_metric_and_budget():
    control = fixture(False)
    rows = fixture()
    rows[2]["correct"] = False
    assert report.summarize(rows)["score"] == .75
    assert report.summarize(rows[:2])["score"] == 1
    stats = report.paired(rows[::-1], control, repeats=20)
    assert stats["delta_pp"] == 75
    assert stats["ci95_pp"] == [75, 75]
    for part in ("input", "output", "reference"):
        first = fixture()
        first[0][part + "_units"] = 82
        assert report.admissible(report.summarize(first), report.summarize(control))
        first[0][part + "_units"] = 83
        assert not report.admissible(report.summarize(first), report.summarize(control))
    rows[0]["prompt_hash"] = "different"
    with pytest.raises(ValueError):
        report.paired(rows, control)


def test_controls_and_gate(tmp_path):
    stats = {k: report.summarize(fixture(v)) for k, v in [
        ("R2", False), ("B", False), ("C1", False), ("C2", True)]}
    assert select_gate(stats, ["C2"], "B") == ("C2", True)
    stats["C1"]["score"] = stats["C2"]["score"]
    assert not select_gate(stats, ["C2"], "B")[1]
    stats["C1"]["score"] = 0
    stats["C2"]["savings"]["math"]["output"] = .05
    assert not select_gate(stats, ["C2"], "B")[1]
    args = Policy("A1", 2, "C2", .123).arguments(tmp_path)
    assert str(tmp_path / "A1/epoch-2/zip2zip_encoders.safetensors") in map(str, args)
    assert str(tmp_path / "gate/model.json") in map(str, args)
    report.chart(stats, tmp_path / "plot.svg")
    assert (tmp_path / "plot.svg").read_text().endswith("</svg>")


def test_math_marker_is_diagnostic_only():
    row = fixture(False)[0]
    row.update(text=r"Result $\boxed{7}$. Different problem 2", truncated=True)
    s = report.marked_summary([row], {"gsm8k": {"answer": "#### 7"}})
    assert s["first_only_truncated"] == 1 and not row["correct"]
    row.update(text="Price is " + r"$\boxed{\$7}$." + "\nGiven the function f(x)=3")
    s = report.marked_summary([row], {"gsm8k": {"answer": "#### 7"}})
    assert s["first_correct"] == 1 and s["given_the_function"] == 1


def test_allowed_devices(monkeypatch):
    monkeypatch.setattr("quality.schedule.free_memory", lambda: {0: 20000, 1: 40000, 3: 1})
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "1,3")
    assert allowed("0,1") == {1}
    with pytest.raises(RuntimeError):
        allowed("0")


def test_decode_tiny():
    torch.set_num_threads(1)
    if not DEFAULT_MODEL_DIR.exists():
        pytest.skip("Requires local tokenizer")
    tok = AutoTokenizer.from_pretrained(DEFAULT_MODEL_DIR, local_files_only=True)
    model = tiny_model(DEFAULT_MODEL_DIR)
    cfg = json.loads((DEFAULT_MODEL_DIR/"zip2zip_config.json").read_text())["compression"]
    cfg["pad_token_id"] = tok.pad_token_id
    samples = [dict(task="toy", prompt="red red red red red", id="a"),
               dict(task="toy", prompt="3", id="b")]
    _, mask = pad_left([[1], [2,3]], 1, "cpu")
    assert mask.tolist() == [[0,1],[1,1]]
    for arm in ("R1", "R2", "C1"):
        rows = generate(model, tok, cfg, samples, arm, 8, threshold=1.)
        for row in rows:
            assert 1 <= row["output_units"] <= row["output_base"] <= 11
            assert row["overshoot"] == max(row["output_base"] - 8, 0)
            if arm == "C1":
                assert row["output_base"] == row["output_units"]
    with pytest.raises(ValueError):
        generate(model, tok, cfg, samples, "R2", 0)


def test_complete_report(tmp_path):
    runs = {k: report.summarize(fixture()) for k in ("R2", "R3", "candidate")}
    delta = report.paired(fixture(), fixture(), repeats=20)
    report.save(tmp_path / "test/math_markers.json", {
        k: dict(n=1, first_correct=1, first_only=0, truncated=0, given_the_function=0) for k in ("R2", "candidate")})
    report.save(tmp_path / "final.json", dict(selection={"selected":"A1-1", "gate_adopted":False, "R3":"R3-2"}, versus_ce=delta, test=runs, conclusion="结果",
        paired={"candidate":delta}, regression={k:{"tasks":{"ifeval":{"accuracy":1},"ruler":{"accuracy":0,"lengths":{"ruler/4096":0}}}}
                                              for k in ("R2","candidate")},
        history=runs, humaneval_164={k:{"accuracy":1} for k in ("R2","candidate")}))
    report.final_notes(tmp_path)
    assert "A1-1" in (tmp_path / "README.md").read_text()


def test_verify_artifacts_and_emissions(tmp_path):
    from quality.audit import mbpp_conflicts, validate_trace
    from quality.run import digest, verify_selection

    checkpoint = tmp_path / "model.json"
    checkpoint.write_text("version1")
    selection = {"artifacts": {"model.json": digest(checkpoint)}}
    verify_selection(tmp_path, selection)
    checkpoint.write_text("version2")
    with pytest.raises(ValueError):
        verify_selection(tmp_path, selection)
    row = dict(id="test", input_base=10, input_units=7, emitted_ids=[22, 32007], expanded_ids=[22, 32007],
               output_units=2, output_base=2, truncated=False, overshoot=0)
    validate_trace(row)
    row.update(truncated=True)
    with pytest.raises(ValueError):
        validate_trace(row)
    manifest = {"splits": {"test": {"ids": ["mbpp/12", "mbpp/67", "mbpp/23"]}},
                "conflicts": {"mbpp/608": "mbpp/67", "mbpp/12": "mbpp/611", "mbpp/22": "mbpp/23"}}
    assert mbpp_conflicts(manifest) == {"mbpp/12", "mbpp/67"}


@pytest.mark.parametrize("journal", [False, True])
def test_scoring_recovery_without_model(monkeypatch, tmp_path, journal):
    from argparse import Namespace

    from quality import evaluation
    from quality.scoring import Scorer

    cases = [dict(id=f"item{i}", prompt=str(i), task="toy") for i in range(6)]
    source = tmp_path / "cases.jsonl"
    source.write_text("".join(json.dumps(x) + "\n" for x in cases))
    args = Namespace(data=source, limit=None, output=tmp_path, arm="R2", checkpoint=None, budget=512,
                     backend="sdpa", gate=None, batch_size=2, threshold=0., shard=0, shards=2,
                     generate_only=False, score_only=False, journal=journal)
    from quality import storage
    log = storage.Journal(tmp_path / "generations", 0)
    for case in cases:
        row = dict(**case, text="ok", output_units=1, output_base=1)
        if journal:
            log.append(row)
        else:
            evaluation.atomic(tmp_path / "generations" / (evaluation.key(case) + ".json"), row)
    log.close()
    monkeypatch.setattr(evaluation, "load", lambda *a: pytest.fail("reload on cached run"))
    monkeypatch.setattr(Scorer, "score", lambda self, case, text: {"correct": text == "ok"})
    evaluation.run(args)
    assert len(report.read_run(tmp_path)) == 4
    args.shard = 1
    evaluation.run(args)
    rows = report.read_run(tmp_path, [c["id"] for c in cases])
    assert all(r["correct"] for r in rows)
    monkeypatch.setattr(Scorer, "score", lambda *a: pytest.fail("scored a completed case twice"))
    evaluation.run(args)
    args.batch_size = 1
    with pytest.raises(ValueError):
        evaluation.run(args)


def test_diagnostic_notes(tmp_path):
    record = dict(R3="R3-2", best_epochs=["A2-2"], C0="A2-2", C2="C2-1", selected="A2-2")
    names = ("R2", "R3-2", "A2-2")
    for name in names:
        report.save(tmp_path / f"diagnostics/{name}.json", dict(overall=dict(
            kl=0.1, top1_agreement=.9, greedy_first_accuracy=.8, offsets={}, regions={})))
    report.save(tmp_path / "dev/math_markers.json", {k: dict(n=1, first_correct=1, truncated=0) for k in names})
    report.save(tmp_path / "dev/summary.json", dict(metrics={
        k:dict(score=.3, preserves_savings=True) for k in ["A2-2", "C1", "C2-1"]}))
    report.diagnostic_notes(tmp_path, record)
    body = (tmp_path / "diagnostics/README.md").read_text()
    assert "C2-1" in body and "R3-2" in body and "30.00%" in body


def test_recover_journal_with_partial_write(tmp_path):
    from quality import storage

    target = tmp_path / "rows"
    first = storage.Journal(target, 0)
    first.append({"id": "a", "answer": "first\nline"})
    first.close()
    with first.path.open("ab") as f:
        f.write(b'{"id": "b"')
    second = storage.Journal(target, 0)
    second.append({"id": "b", "answer": "continued"})
    second.close()
    report.save(target / "old.json", {"id": "old"})
    assert storage.count(target) == 3
    rows = report.read_run(tmp_path, ["a", "b", "old"])
    assert len(rows) == 3 and first.path != second.path
    report.save(target / "duplicate.json", {"id": "b"})
    with pytest.raises(ValueError, match="duplicate"):
        report.read_run(tmp_path)


def test_audit_preserves_absolute_savings_and_checks_syntax():
    from quality.audit import code_diagnostics, saved_positions

    rows = fixture()
    rows[1].update(text="def broken(", output_base=250, output_units=200)
    rows[2].update(text="def f(): return 7")
    cases = {"mbpp": {"task": "mbpp", "test_setup_code": "", "test_list": []},
             "humaneval": {"task": "humaneval", "entry_point": "f", "test": ""}}
    counts = saved_positions(rows)
    assert counts["code"] == dict(input=40, reference=40, output=70)
    assert counts["math"]["output"] == 20
    checks = code_diagnostics(rows, cases)
    assert checks["mbpp"]["syntax_errors"] == 1 and checks["humaneval"]["syntax_errors"] == 0


def test_final_driver_from_scored_rows(tmp_path, monkeypatch):
    """Run the actual final aggregation and file-writing path with no GPU."""
    from types import SimpleNamespace

    from quality.run import Study

    study = Study.__new__(Study)
    study.root = tmp_path
    study.data = tmp_path / "splits"
    study.data.mkdir()
    study.args = SimpleNamespace(shards=1, final_batch_size=32)
    study.pool = SimpleNamespace(execute=lambda jobs: None)
    monkeypatch.setattr(study, "eval_jobs", lambda *args: [])
    study.manifest = {"splits": {}}
    test = fixture()
    test[2].update(id="humaneval/16")
    history = [dict(test[0], id="gsm8k/test/3"), dict(test[2], id="humaneval/0")]
    reg = [dict(test[0], task="ruler", id="ruler/4096/0"), dict(test[0], task="ifeval", id="ifeval/1")]
    for split, rows in (("test", test), ("history", history), ("regression", reg)):
        ids = [r["id"] for r in rows]
        study.manifest["splits"][split] = dict(ids=ids)
        (study.data / f"{split}.jsonl").write_text("".join(
            json.dumps(dict(id=i, answer="#### 7")) + "\n" for i in ids))
        policies = ["R0", "R1", "R2", "R3", "candidate"] if split == "test" else ["R2", "candidate"]
        for policy in policies:
            for i, row in enumerate(rows):
                report.save(tmp_path / split / policy / "rows" / f"{i}.json", row)
    study.final(dict(artifacts={}, candidate=dict(arm="A2", epoch=2), ce=dict(arm="R3", epoch=2),
                     dev_improved=True, selected="A2-2", R3="R3-2", gate_adopted=False))
    summary = json.loads((tmp_path / "final.json").read_text())
    assert summary["humaneval_164"]["candidate"]["n"] == 2
    assert summary["regression_paired"]["tasks"]["ifeval"]["delta_pp"] == 0
    assert "未达到" in (tmp_path / "README.md").read_text()
