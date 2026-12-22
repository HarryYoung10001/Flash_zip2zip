"""CPU parity for shrinking decode batches, including per-request state."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F
from transformers import Phi3Config, Phi3ForCausalLM

from quality import evaluation
from recovery.model import Projection, install_adapters
from recovery.validation.decode import Penalty

CFG = {
    "initial_vocab_size": 32,
    "max_codebook_size": 32,
    "max_subtokens": 4,
    "pad_token_id": 0,
    "disabled_ids": [0, 31],
}
PROMPTS = [[1, 2, 3] * 4, [4, 5] * 3, [6, 7, 8, 9] * 2, [10, 11] * 7]
SAMPLES = [
    {"id": str(i), "task": "toy", "template": False, "prompt": " ".join(map(str, ids))}
    for i, ids in enumerate(PROMPTS)
]


class Tokenizer:
    all_special_ids = (0, 31)

    def __call__(self, text, **kwargs):
        return {"input_ids": list(map(int, text.split()))}

    def decode(self, ids, **kwargs):
        return "".join(chr(65 + i) for i in ids if i not in self.all_special_ids)


def encode(definitions, weight, pad):
    return (
        F.embedding(definitions, weight)
        .masked_fill(definitions.eq(pad)[..., None], 0)
        .sum(-2)
    )


def tiny_model(arm):
    cfg = Phi3Config(
        vocab_size=32,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        bos_token_id=1,
        eos_token_id=31,
        pad_token_id=0,
        sliding_window=None,
        _attn_implementation="eager",
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        lm = Phi3ForCausalLM(cfg).float().eval()
        if arm == "R0":
            return lm, lm.model
        install_adapters(
            lm.model, True, base=32, rank=8, shared=4, soft=True, initialize=False
        )
        for layer in lm.model.modules():
            if isinstance(layer, Projection):
                nn.init.normal_(layer.a, std=0.03)
                nn.init.normal_(layer.b, std=0.1)
    model = SimpleNamespace(
        base_model=lm.eval(),
        input_encoder=encode,
        output_encoder=encode,
        codebook_manager=SimpleNamespace(pad_token_id=0, reset=lambda: None),
        zip2zip_config=SimpleNamespace(compression=SimpleNamespace()),
    )
    return model, lm.model


class ScheduledPenalty(Penalty):
    """Capture real pre-policy scores, then force staggered stops deterministically."""

    def __init__(self, tok):
        super().__init__("random", 1.0, tok, CFG, SAMPLES, probability=0.5)
        self.scores = []

    def __call__(self, logits, prompts, emitted, expanded, pending, rust):
        self.scores.append(logits.clone())
        books = rust.get_codebooks() if rust else None
        for j, live in enumerate(pending):
            if not live:
                continue
            first, step = prompts[j][0], len(emitted[j])
            if first == 4 or (first == 1 and step == 3):
                token = 31  # EOS
            elif first == 6 and step == 1:
                token = 24  # custom stop
            elif not rust or (first == 1 and step == 1):
                token = 17
            else:
                book = books[j].to_dict()
                token = 32 if step < 2 else max(book)
                assert rust.get_subtokens(token, j) == book[token]
            assert torch.isfinite(logits[j, token])
            logits[j, token] += 10
        return super().__call__(logits, prompts, emitted, expanded, pending, rust)


def run(model, decoder, arm, compact, *, emitted_budget=True):
    tok = Tokenizer()
    policy = ScheduledPenalty(tok)
    trace = []

    def record(module, args, kwargs, out):
        cache = out.past_key_values
        state = [
            kwargs["position_ids"],
            kwargs["attention_mask"],
            out.last_hidden_state,
        ]
        for layer in cache.layers:
            state.extend((layer.keys, layer.values))
        if arm == "R2":
            state.append(cache.gate_history)
        trace.append([x.clone() for x in state])

    with decoder.register_forward_hook(record, with_kwargs=True):
        rows = evaluation.generate(
            model,
            tok,
            CFG,
            SAMPLES,
            arm,
            budget=6 if emitted_budget else 5,
            emitted_budget=emitted_budget,
            compact=compact,
            policy=policy,
            stop_check=lambda span, ids: len(ids) - 1 if span == [24] else None,
        )
    for tensors, scores in zip(trace, policy.scores, strict=True):
        tensors.append(scores)
    return rows, trace, policy


@pytest.mark.parametrize("arm", ["R0", "R1", "R2"])
def test_compaction_preserves_forward_and_request_state(monkeypatch, arm):
    monkeypatch.setattr(evaluation, "EOS", {31})
    model, decoder = tiny_model(arm)
    fixed, full, reference = run(model, decoder, arm, False)
    rows, trace, policy = run(model, decoder, arm, True)
    assert [r.pop("batch_slots") for r in fixed] == [6] * 4
    assert [r.pop("batch_slots") for r in rows] == [4, 1, 2, 6]
    assert rows == fixed
    assert [r["truncated"] for r in rows] == [False, False, False, True]
    assert rows[2]["stop_char"] == len(rows[2]["text"])
    assert policy.stats == reference.stats
    assert [s["eligible"] for s in policy.stats] == [3, 0, 2, 6]
    assert [r.getstate() for r in policy.rng] == [r.getstate() for r in reference.rng]

    if arm == "R2":
        for i in (0, 2, 3):
            assert rows[i]["emitted_ids"][0] == 32
            assert rows[i]["expanded_ids"][:2] == PROMPTS[i][:2]
        assert rows[3]["output_base"] > rows[3]["output_units"]
    else:
        assert all(r["emitted_ids"] == r["expanded_ids"] for r in rows)

    active = [[0, 1, 2, 3], [0, 2, 3], [0, 3], [0, 3], [3], [3]]
    for keep, actual, expected in zip(active, trace, full, strict=True):
        for observed, baseline in zip(actual, expected, strict=True):
            torch.testing.assert_close(observed, baseline[keep])
    # The last position before each new emission counts expanded base tokens.
    assert [step[0][-1, -1].item() for step in trace[:3]] == [
        len(PROMPTS[-1]) - 1 + i * (2 if arm == "R2" else 1) for i in range(3)
    ]


def test_compaction_preserves_expanded_budget_and_overshoot(monkeypatch):
    monkeypatch.setattr(evaluation, "EOS", {31})
    model, decoder = tiny_model("R2")
    fixed, _, _ = run(model, decoder, "R2", False, emitted_budget=False)
    rows, _, _ = run(model, decoder, "R2", True, emitted_budget=False)
    assert [r.pop("batch_slots") for r in fixed] == [3] * 4
    assert [r.pop("batch_slots") for r in rows] == [3, 1, 2, 3]
    assert rows == fixed
    assert rows[-1]["overshoot"] == rows[-1]["output_base"] - 5 > 0
    assert len(rows[-1]["text"]) == 5
