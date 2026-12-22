"""Regression tests for windowed admission with real per-request caches."""

import pytest
import torch

from quality import evaluation
from quality.test_compact import CFG, SAMPLES, Tokenizer, tiny_model


@pytest.mark.parametrize("arm", ["R0", "R1", "R2"])
def test_refill_preserves_predictions_and_budgets(monkeypatch, arm):
    model, decoder = tiny_model(arm)
    # Exercise Phi's cache that tracks cumulative_length separately from its KV.
    decoder.config.sliding_window = 262144
    monkeypatch.setattr(evaluation, "EOS", {0, 31})
    samples = [dict(SAMPLES[i], id=str(n)) for n, i in enumerate([1, 2, 3, 0, 1, 3, 2])]
    step, join = evaluation.forward_step, evaluation.join_cache
    joins = []
    traces = []

    def scheduled(lm, engine, base, inputs, mask, cache):
        scores, out = step(lm, engine, base, inputs, mask, cache)
        traces.append(scores.clone())
        assert out.get_seq_length() == mask.size(1)
        # The first row exits on EOS, leaving one live row. Admit the longest
        # prompt. Later refills introduce shorter prompts, including a stop.
        if cache is None:
            for j, prompt in enumerate(torch.as_tensor(inputs)):
                start = prompt[mask[j].bool()][0].item()
                if start == 4:
                    scores[j, 31] += 50
                elif start == 1:
                    scores[j, 24] += 50
                elif arm == "R2":
                    scores[j, 32] += 50
                else:
                    scores[j, 17] += 50
        else:
            scores[:, 32 if arm == "R2" else 17] += 50
        return scores, out

    def merge(cache, incoming, mask, incoming_mask, width):
        joins.append((mask.size(1), width))
        result = join(cache, incoming, mask, incoming_mask, width)
        assert cache.get_seq_length() == width
        assert result.size(0) <= 2
        return result

    monkeypatch.setattr(evaluation, "forward_step", scheduled)
    monkeypatch.setattr(evaluation, "join_cache", merge)
    args = (model, Tokenizer(), CFG, samples, arm)
    options = {
        "budget": 5,
        "emitted_budget": True,
        "stop_check": lambda span, ids: 0 if span == [24] else None,
    }
    reference = evaluation.generate(*args, **options, compact=False)
    fixed_scores, traces = traces, []
    result = evaluation.generate(*args, **options, max_live=2)
    assert len(joins) >= 2 and all(t.shape[0] <= 2 for t in traces)
    if arm == "R0":
        assert joins[0][0] < joins[0][1]
    assert [r["output_units"] for r in result] == [1, 5, 5, 1, 1, 5, 5]
    assert [r["batch_slots"] for r in result] == [r["output_units"] for r in result]
    for row, expected in zip(result, reference, strict=True):
        assert row["max_live"] == 2 and row["batch_size"] == len(result)
        expected.update(batch_slots=row["output_units"], max_live=2)
        assert row == expected
    # Compare actual logits of both original and admitted prompts before
    # forcing the tokens. After the join each row is at its own decode step.
    torch.testing.assert_close(traces[0], fixed_scores[0][:2])
    torch.testing.assert_close(traces[1][0], fixed_scores[1][1])
    torch.testing.assert_close(traces[2][0], fixed_scores[0][2])
    torch.testing.assert_close(traces[3][0], fixed_scores[2][1])
    torch.testing.assert_close(traces[3][1], fixed_scores[1][2])


def test_refill_limits_and_empty_batch_restart(monkeypatch):
    model, _ = tiny_model("R0")
    monkeypatch.setattr(evaluation, "EOS", {0, 31})
    args = (model, Tokenizer(), CFG, SAMPLES, "R0")
    results = evaluation.generate(*args, budget=1, max_live=1)
    assert [r["batch_slots"] for r in results] == [1] * 4
    for options in ({"compact": False}, {"policy": object()}, {"rebuild_rope": True}):
        with pytest.raises(ValueError, match="Refill"):
            evaluation.generate(*args, budget=3, max_live=2, **options)
    model.config.original_max_position_embeddings = 15
    with pytest.raises(ValueError, match="short RoPE"):
        evaluation.generate(*args, budget=3, max_live=2)


def test_stop_check_cannot_see_beyond_expanded_budget(monkeypatch):
    model, _ = tiny_model("R2")
    step = evaluation.forward_step

    def force_dynamic(*args):
        scores, cache = step(*args)
        scores[:, 32] += 50
        return scores, cache

    monkeypatch.setattr(evaluation, "forward_step", force_dynamic)
    seen = []
    [row] = evaluation.generate(
        model,
        Tokenizer(),
        CFG,
        SAMPLES[:1],
        "R2",
        1,
        stop_check=lambda span, ids: seen.append((span, ids)),
    )
    assert seen == [([1], [1])]
    assert row["overshoot"] == 1 and row["truncated"]
