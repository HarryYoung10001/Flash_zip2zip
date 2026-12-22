"""Fixed-history replay for experimental packed heads."""

import pytest
import torch

from quality import evaluation
from quality.packed import Packed, dynamic_head
from quality.test_compact import CFG, SAMPLES, Tokenizer, tiny_model


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("batch", [1, 2, 4, 8, 16, 32])
def test_heads(dtype, batch):
    gen = torch.Generator().manual_seed(42)
    table = torch.randn(batch, 514, 32, generator=gen, dtype=dtype)[:, ::2]
    h = torch.randn(batch, 2, 64, generator=gen, dtype=dtype)[:, 1:, ::2]
    for n in (0, 1, 64, 128, 129, 256, 257):
        ends = [max(0, n - i * 15) for i in range(batch)]
        spans = torch.arange(257) < torch.tensor(ends)[:, None]
        spans[:, 1::4] = False
        expected = (h @ table.transpose(1, 2)).masked_fill(~spans[:, None], -torch.inf)
        for impl in ("active", "bucket128"):
            actual = dynamic_head(h, table, spans, ends, impl)
            assert torch.isneginf(actual[:, 0][~spans]).all()
            assert torch.isfinite(actual[:, 0][spans]).all()
            torch.testing.assert_close(actual, expected, atol=0.125, rtol=0.01)
            assert actual.argmax(-1).equal(expected.argmax(-1))
            tied = dynamic_head(h * 0, table, spans, ends, impl)
            assert not tied.argmax(-1).any()


@pytest.mark.parametrize("limit", [None, 2, 1])
def test_replay(monkeypatch, limit):
    model, decoder = tiny_model("R2")
    decoder.config._attn_implementation = "sdpa"
    monkeypatch.setattr(evaluation, "EOS", {31})
    samples = [dict(SAMPLES[i], id=str(j)) for j, i in enumerate([1, 2, 3, 0, 1, 3, 2])]
    original = Packed.step

    def step(self, ids, mask, cache, first):
        logits, cache = original(self, ids, mask, cache, first)
        books = [book.to_dict() for book in self.rust.get_codebooks()]
        states.append(
            (
                ids,
                books,
                self.steps_remaining,
                cache.get_seq_length(),
                [
                    x.clone()
                    for x in (
                        mask,
                        self.spans,
                        self.inputs,
                        self.outputs,
                        self.position_ids,
                        self.offset,
                        cache.gate_history,
                        logits,
                    )
                ],
            )
        )
        if self.impl != "dense":
            assert self.ends == [max(book, default=31) - 31 for book in books]
        # Force EOS on short rows and a fixed installed token on survivors.
        logits.fill_(-torch.inf)
        for j, row in enumerate(ids):
            token = next(v for v in row if v)
            logits[j, 31 if first and token in (1, 4) else 32] = 0
        return logits, cache

    monkeypatch.setattr(Packed, "step", step)
    for impl in ("dense", "active", "bucket128"):
        states = []
        rows = evaluation.generate(
            model,
            Tokenizer(),
            CFG,
            samples,
            "R2",
            budget=5,
            emitted_budget=True,
            max_live=limit,
            packed_impl=impl,
        )
        if impl == "dense":
            reference, history = rows, states
        else:
            assert rows == reference
            for a, b in zip(states, history, strict=True):
                assert a[:-1] == b[:-1]
                for x, y in zip(a[-1], b[-1], strict=True):
                    torch.testing.assert_close(x, y)
