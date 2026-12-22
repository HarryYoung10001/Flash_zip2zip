"""CPU checks for paper GSM8K prompting, scoring and the emitted-token budget."""
from unittest.mock import Mock

import torch

from quality import evaluation, paper_gsm


def test_combined_selector_and_text_stops():
    score = paper_gsm.score
    assert score("#### 1,200.\nSecond 7", "work\n#### 1200")["correct"]
    assert not score("#### 5\nIt was 6", "#### 6")["correct"]
    assert score("Result is $1,234.\nQuestion: 7", "#### 1234")["correct"]
    assert not score(r"\boxed{4}. Given the function 7", "#### 4")["correct"]
    assert not score("No numeric answer", "#### 0")["correct"]
    assert not score("#### 5.0", "#### 5")["correct"]


def test_official_prompt_rng(monkeypatch):
    test = [dict(question="q", answer="hidden") for _ in range(2)]
    train = [dict(question=str(i), answer=f"answer {i}") for i in range(7473)]
    monkeypatch.setattr(paper_gsm, "source", lambda: (test, train))
    tok = Mock()
    tok.apply_chat_template.side_effect = lambda chat, **kwargs: chat
    one, two = paper_gsm.prompts(tok)
    assert one["examples"] == [6374, 3610]
    assert two["examples"] == [957, 61]
    assert one["prompt"][1]["content"] == "answer 6374"
    assert one["prompt"][-1] == {"role": "user", "content": "Question: q\nAnswer:"}
    assert "hidden" not in str(one)


def test_emitted_budget_keeps_whole_hypertokens(monkeypatch):
    tok = Mock()
    tok.decode.side_effect = lambda ids, **kwargs: str(ids)
    model = Mock()
    model.base_model.get_input_embeddings.return_value.weight = torch.ones(1)
    monkeypatch.setattr(evaluation, "base_ids", lambda *a: [1])
    engine = Mock()
    engine.step.return_value = torch.tensor([[0., 0., 0., 1.]]), None
    engine.rust.get_subtokens.return_value = [1, 2, 1]
    monkeypatch.setattr(evaluation, "Packed", lambda *args: engine)
    codec = Mock()
    codec.encode.return_value = ([1],)
    codec.batch_decode.side_effect = lambda seq: [([1] + [1, 2, 1] * (len(seq[0]) - 1),)]
    monkeypatch.setattr(evaluation, "set_arm", lambda *args: codec)
    cfg = dict(initial_vocab_size=3, max_subtokens=4, pad_token_id=0)
    sample = dict(id="x", task="gsm8k", template=False, prompt="q")
    args = model, tok, cfg, [sample], "R2", 2
    usual, = evaluation.generate(*args)
    paper, = evaluation.generate(*args, emitted_budget=True)
    assert usual["text"] == "[1, 2]" and usual["overshoot"] == 1 and usual["output_units"] == 1
    assert paper["text"] == "[1, 2, 1, 1, 2, 1]" and paper["overshoot"] == 0 and paper["output_units"] == 2
