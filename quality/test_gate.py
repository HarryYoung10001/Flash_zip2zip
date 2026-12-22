import json

import pytest
import torch

from quality import gate
from tokenization.holdout_probe import reachable_answer
from tokenization.run_model_eval import tiny_model

LEXICON = dict(line_break=[1], spaces=[2], punctuation=[2])
BOOK = {5: [1, 2], 6: [1, 3]}


def test_features_are_causal_and_normalize_same_first_candidates():
    history = gate._History([1, 2, 1])
    history.commit([2, 4])
    probs = torch.tensor([.05, .15, .1, .05, .1, .4, .15])
    # The future entry would be the argmax if included.
    x = gate._features(torch.cat((probs.log(), torch.tensor([100.]))), 5, BOOK, history, LEXICON, 5)
    assert x == pytest.approx([
        .4, .4/.7, .25, -(probs * probs.log()).sum().item(), 2,
        gate.math.log(3), gate.math.log(2), 1, 1, 1, gate.math.log(3),
    ])


def test_random_control_is_seeded_and_commits_only_real_output():
    def simulate():
        ctrl = gate.Gate(None, "C1", .5, 42)
        ctrl.reset([1, 2])
        assert not ctrl.split(None, 2, BOOK)
        draws = [ctrl.split(None, 5, BOOK) for _ in range(20)]
        for split in draws:
            ctrl.commit([1] if split else [1, 2])
        stats = ctrl.stats()
        assert stats["splits"] == sum(draws)
        assert stats["split_rate"] == sum(draws) / 20
        assert stats["compression_saving"] == 1 - 20 / (40 - sum(draws))
        ctrl.reset([1, 2])
        assert ctrl.stats()["opportunities"] == 0
        return draws
    assert simulate() == simulate()


def test_fit_and_reload(tmp_path):
    records = [dict(features=[i/100] + [0] * (len(gate.FEATURES) - 1), gain=int(i >= 80))
               for i in range(100)]
    model = gate.fit(records, 5, LEXICON)
    assert [r["split_rate"] for r in model["training"]] == [.05, .1]
    (tmp_path / "model.json").write_text(json.dumps(model, allow_nan=False))
    learned = gate.Gate(tmp_path, "C2", model["thresholds"][0], 42)
    assert not learned.split(torch.zeros(7), 5, BOOK)
    assert learned.split(torch.tensor([0., 0., 0., 0., 0., 20., 0.]), 5, BOOK)
    for row in records:
        row["gain"] = -1
    no_benefit = gate.fit(records, 5, LEXICON)
    assert all(t > 0 for t in no_benefit["thresholds"])
    assert not any(row["split_rate"] for row in no_benefit["training"])


def test_pair_target_and_causal_branches(monkeypatch):
    # A correct retry, a harmful retry, and an already incorrect first ID.
    monkeypatch.setattr(gate, "_encode", lambda *a: ([4], [4], [1, 3, 4, 0]))
    book = {5: [1, 2], 6: [3, 4]}
    monkeypatch.setattr(gate, "_path", lambda *a: ([1, 3, 4, 0], list(range(4)), [2]*4, book))
    logits = torch.nn.functional.one_hot(torch.tensor([5, 6, 5, 5]), 7).float()
    monkeypatch.setattr(gate, "_forward", lambda *a, **kw: (logits, None))

    def retry(*args):
        assert args[-1] == [(0, 1), (1, 3)]
        return [3, 2]

    monkeypatch.setattr(gate, "_retry", retry)
    rows = gate.collect(None, None, {"initial_vocab_size": 5}, {"id": "x", "task": "toy"}, LEXICON)
    assert [r["gain"] for r in rows] == [1, -1, 0]
    assert rows[-1]["retry"] is None


def test_diagnostic_marginalization_and_greedy_tails():
    from quality import diagnostics

    # Site 1 has a correct first ID but incorrect tail. At site 2, base ID 1
    # wins after marginalization, while native greedy predicts base ID 2.
    logits = torch.tensor([[.1, .1, .2, .6], [.05, .25, .4, .3], [.4, .2, .2, .2]]).log()
    teacher = torch.tensor([[.1, .7, .2], [.05, .55, .4], [.1, .1, .8]]).log()
    counts = diagnostics._measure(logits, teacher, 3, {3: [1, 2]}, [0, 2, 3],
                                  [1, 0, 1, 0], [set(), {"identifier"}, {"indentation"}])
    report = diagnostics._summary(counts)
    assert report["sites"] == 2
    assert report["kl"] == pytest.approx(0., abs=1e-6)
    assert report["top1_agreement"] == report["student_accuracy"] == 1.
    assert report["greedy_first_accuracy"] == .5
    assert report["by_span"]["2"]["greedy_span_error_rate"] == 1.
    assert report["offsets"]["2"]["error_rate_given_correct_first"] == 1.
    assert report["regions"]["identifier"]["errors"] == 1
    assert report["regions"]["indentation"]["error_rate_given_correct_first"] is None


@pytest.mark.skipif(not (gate.DEFAULT_MODEL_DIR / "tokenizer.json").is_file(),
                    reason="Requires Phi tokenizer and Zip2Zip++ config")
@torch.inference_mode()
def test_packed_retry_matches_independent_prefix_and_reference_counts(tmp_path):
    from transformers import AutoTokenizer

    path = gate.DEFAULT_MODEL_DIR
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    cfg = json.loads((path / "zip2zip_config.json").read_text())["compression"]
    cfg["pad_token_id"] = tok.pad_token_id
    base = cfg["initial_vocab_size"]
    model = tiny_model(path)
    row = dict(prompt="red cat red cat red cat", answer="red cat red cat red cat")
    ids, pre, answer = gate._encode(tok, cfg, row)
    gold, offsets, sizes, book = gate._path(cfg, pre, answer)
    assert gold == reachable_answer(ids, answer, cfg, gate.LZWCompressor(**cfg), False)[1]
    scores, cache = gate._forward(model, cfg, pre, gold, sizes, book, cache=True)
    assert torch.isfinite(scores).sum(1).tolist() == [base + n for n in sizes]
    branches = [(i, answer[j]) for i, j in enumerate(offsets[:-1])]
    predicted = gate._retry(model, cfg, pre, gold, book, cache, branches)
    for (i, x), chosen in zip(branches, predicted, strict=True):
        gate.set_arm(model, cfg, "trim")
        prefix = torch.tensor([pre + gold[:i] + [x]])
        raw = model(input_ids=prefix, attention_mask=torch.ones_like(prefix), use_cache=False)
        direct = int(raw.logits[0, -1].argmax())
        mgr = model.codebook_manager.internal_codebook_manager
        assert chosen == mgr.get_subtokens(direct, 0)[0]

    normal = gate.reference_stats(model, tok, cfg, row)
    assert normal["output_units"] == len(gold) - 1 < normal["output_base_tokens"]
    record = dict(features=[0] * len(gate.FEATURES), gain=1)
    data = gate.fit([record], base, LEXICON)
    (tmp_path / "model.json").write_text(json.dumps(data))
    for ctrl in (gate.Gate(None, "C1", 1., 1), gate.Gate(tmp_path, "C2", .5, 1)):
        stats = gate.reference_stats(model, tok, cfg, row, ctrl)
        assert stats["split_rate"] == 1.
        assert stats["output_units"] == stats["output_base_tokens"] == len(answer)-1
