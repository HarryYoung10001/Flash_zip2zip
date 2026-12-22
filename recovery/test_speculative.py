"""Small CPU checks for paired decoding and recovery integration."""

import json
from types import SimpleNamespace

import pytest
import torch
from transformers import Phi3Config, Phi3ForCausalLM

from quality import storage
from speculative_decoding.tiered_dict_spec import (
    Phi35SpeculativeEngine,
    snapshot_sha256,
)

from . import speculative as spec


@pytest.fixture()
def engine():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        model = Phi3ForCausalLM(
            Phi3Config(
                vocab_size=67,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                max_position_embeddings=256,
                original_max_position_embeddings=256,
                attention_dropout=0.0,
                bos_token_id=1,
                eos_token_id=2,
                pad_token_id=0,
                _attn_implementation="eager",
            )
        ).eval()
    cfg = {
        "initial_vocab_size": 67,
        "max_codebook_size": 256,
        "max_subtokens": 4,
        "pad_token_id": 32000,
        "disabled_ids": [],
    }
    return Phi35SpeculativeEngine(model, (1, 3, 4), compression=cfg, stop_ids=())


def test_text_stop_in_accepted_block_and_first_token(engine):
    digest = snapshot_sha256(engine.snapshot)
    prompt = [1, 3, 4, 5, 7]
    greedy = engine.generate(prompt, max_new_tokens=9, use_draft=False)
    assert (greedy.decode_forwards, greedy.proposed_tokens) == (8, 0)
    for length in (1, 3, 5):

        def stop(span, ids, length=length):
            assert span == (ids[-1],)
            return 0 if len(ids) == length else None

        result = engine.generate(
            prompt, max_new_tokens=9, stop_check=stop, draft_override=lambda *_: greedy.generated_ids[1:6]
        )
        control = engine.generate(prompt, max_new_tokens=9, stop_check=stop, use_draft=False)
        assert result.generated_ids == control.generated_ids == greedy.generated_ids[:length]
        assert result.accepted_tokens == length - 1
        assert result.stop_char == control.stop_char == 0
        assert result.cache.get_seq_length() == len(prompt) + length - 1
        for a, b in zip(result.cache.layers, control.cache.layers, strict=True):
            torch.testing.assert_close(a.keys, b.keys)
            torch.testing.assert_close(a.values, b.values)
    assert snapshot_sha256(engine.snapshot) == digest
    with pytest.raises(ValueError, match="requires drafting"):
        engine.generate(prompt, use_draft=False, draft_override=lambda *_: ())


def test_replay_matches_live_verifier_and_budget(engine):
    suffix = list(range(67)) * 2
    for budget in (1, 2, 8, 13):
        result = engine.generate([1, 3, 4, *suffix], max_new_tokens=budget)
        counts = spec.replay_request(engine.snapshot.draft_index, suffix, result.generated_ids, budget)
        for key in spec.COUNT_FIELDS[1:]:
            assert counts[key] == getattr(result, key)
    assert result.draft_steps > 0
    with pytest.raises(ValueError, match="trajectory"):
        spec.replay_request(engine.snapshot.draft_index, suffix, [32007, 6], 2)


def test_paired_journal_report_and_resume(tmp_path, engine, monkeypatch):
    class Tokenizer:
        def decode(self, ids, **kwargs):
            return ("\n" if ids[0] == 13 else "") + "example"

    cfg = {
        "initial_vocab_size": 67,
        "max_codebook_size": 256,
        "max_subtokens": 4,
        "pad_token_id": 32000,
        "disabled_ids": [],
    }
    tok = Tokenizer()
    scorer = SimpleNamespace(score=lambda case, text: {"correct": True})
    prompt = [1, 3, 4, 5, 7]
    cases = {}
    groups = {}
    for task in spec.TASKS:
        case = {"id": task + "/1", "task": task, "prompt_hash": "abc", "input_base": 5, "reference_base": 7}
        cases[case["id"]] = case
        groups[task] = (prompt[:3], [(case, prompt)])
        monkeypatch.setitem(spec.BUDGETS, task, 8)
    spec.run_pairs(groups, tok, engine.model, cfg, scorer, tmp_path, set())
    pairs = spec.read_pairs(tmp_path, cases)
    assert len(pairs) == len(cases)
    spec.run_pairs(groups, tok, engine.model, cfg, scorer, tmp_path, set(pairs))
    assert storage.count(tmp_path / "rows") == len(cases)
    spec.report(tmp_path, {}, pairs, cases, tmp_path / "empty")
    report = json.loads((tmp_path / "report.json").read_text())
    assert report["paired"]["delta_pp"] == 0
    for task in spec.TASKS:
        assert report["paired"]["tasks"][task]["token_exact_rate"] == 1
        assert report["paired"]["tasks"][task]["speedup"] > 0
    for name in (spec.GREEDY, spec.SPEC):
        assert report["summary"][name]["savings"]["math"]["output"]["saved"] == 0
    with pytest.raises(ValueError, match="Incomplete"):
        spec.comparison({}, cases)
    with pytest.raises(ValueError, match="unexpected pair"):
        spec.read_pairs(tmp_path, {k: dict(v, prompt_hash="drift") for k, v in cases.items()})
    journal = storage.Journal(tmp_path / "rows", 0)
    journal.append(next(iter(pairs.values())))
    journal.close()
    with pytest.raises(ValueError, match="Duplicate"):
        spec.read_pairs(tmp_path, cases)
