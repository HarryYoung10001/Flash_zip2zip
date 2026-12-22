import numpy as np
import pytest
import torch
from torch.nn import functional as F
from transformers import Phi3Config, Phi3ForCausalLM

from . import model
from . import windows as w
from .test_model import fill
from .validation import decode, matrix, process, units
from .validation import learning as learn


def test_budget_and_matches():
    assert len(matrix.TRAIN) == 14
    assert sum(2000 if k in matrix.LAYOUTS else 1000 for k in matrix.TRAIN) == 18000
    assert matrix.experiment("E5-1").path.name == "step-02000"
    for ref, arms in matrix.GROUPS.values():
        assert {matrix.experiment(x).step for x in [ref] + arms} == {
            matrix.experiment(ref).step
        }


def test_weighted_ce_keeps_auxiliary_and_end():
    logits = torch.randn(2, 4, 7, requires_grad=True)
    labels = torch.tensor([[1, 5, -100, 2], [2, 2, 1, -100]])
    kind = torch.randn(2, 4, requires_grad=True)
    weights = torch.tensor([[1, 2, 1, 1], [2, 1, 1, 1]])
    got = model.normalized_loss(logits, kind, labels, 4, weights)
    ce = F.cross_entropy(logits.transpose(1, 2), labels, reduction="none")
    aux = F.binary_cross_entropy_with_logits(
        kind, labels.ge(4).float(), reduction="none"
    )
    expected = (
        (ce * weights).sum(1) / 4 + 0.05 * (aux * (labels != -100)).sum(1) / 3
    ).mean()
    torch.testing.assert_close(got, expected)
    got.backward()
    assert not logits.grad[0, 2].any() and logits.grad[0, 3].any()
    assert torch.isfinite(kind.grad).all()


def test_projection_uses_target_span_and_skips_end():
    row = np.full((8, w.WIDTH), w.PAD, dtype=np.uint16)
    row[7, 0] = 4
    row[0, :4] = [4, 5, w.BASE, 9]
    row[1, :4] = [5, w.BASE, w.IGNORE, w.END]
    row[2:4, 0] = [6, 7]
    logp = np.array([[0, -2, -2], [0, 0, 0], [0, -7, -7], [0, -10, -10], [0, -20, -20]])
    weight, _, _ = units.choose(row, logp, 1, 42)
    assert weight[:, 2:].max() == 1
    assert weight[1, :2].tolist() == [2, 1] and weight[2, :2].tolist() == [1, 2]


def tiny(soft=True):
    cfg = Phi3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        pad_token_id=0,
        sliding_window=None,
    )
    lm = Phi3ForCausalLM(cfg).requires_grad_(False).eval()
    model.install_adapters(
        lm.model, True, base=48, rank=8, shared=4, soft=soft, initialize=False
    )
    fill(lm)
    return lm


def test_partial_phrase_and_padding_history():
    dyn = torch.tensor([[0, 1, 0, 1, 1, 0, 1, 0, 1, 1, 1]], dtype=torch.bool)
    valid = torch.ones_like(dyn)
    valid[:, 0] = False
    committed = valid.clone()
    committed[:, 2] = False
    feat, history = model.gate_features(dyn, valid, committed)
    assert feat[0, 2, 1] == 0.5 and feat[0, 3, 1] == 1
    assert feat[0, -1, 1] == 0.75
    assert history.shape == (1, 7)
    _, prev = model.gate_features(dyn[:, :6], valid[:, :6], committed[:, :6])
    tail, _ = model.gate_features(dyn[:, 6:], past=prev)
    torch.testing.assert_close(feat[:, 6:], tail)


@pytest.mark.parametrize("soft", [True, False])
def test_cached_gate_phase_mask_and_recompute(soft):
    lm = tiny(soft)
    decoder = lm.model
    ids = torch.tensor([[51, 1, 4, 50, 6, 2, 60, 3, 5, 4]])
    emb = decoder.embed_tokens(ids)
    expected = decoder(ids, use_cache=False).last_hidden_state
    out = decoder(ids[:, :4], use_cache=True)
    for i in range(4, len(ids[0])):
        out = decoder(
            ids[:, i : i + 1], past_key_values=out.past_key_values, use_cache=True
        )
        torch.testing.assert_close(expected[:, i : i + 1], out.last_hidden_state)
    off = decoder(inputs_embeds=emb, use_cache=False).last_hidden_state
    model.ablate(decoder, scale=0)
    torch.testing.assert_close(decoder(ids, use_cache=False).last_hidden_state, off)
    model.ablate(decoder, phase="no-prefill")
    torch.testing.assert_close(
        decoder(ids[:, :4], use_cache=True).last_hidden_state, off[:, :4]
    )
    model.ablate(decoder)
    model.checkpoint_layers(lm)
    lm.train()
    lm(ids, use_cache=False).logits.sum().backward()
    if soft:
        assert decoder.context_gate.weight.grad.count_nonzero() == 2


def test_fused_ablation():
    decoder = tiny(False).model
    x = torch.randn(1, 3, 32)
    p = decoder.layers[0].self_attn.qkv_proj
    p.route.set(torch.ones(1, 3, dtype=torch.bool))
    both = p(x)
    model.ablate(decoder, special="no-kv")
    q = p(x)
    model.ablate(decoder, special="only-kv")
    kv = p(x)
    p.route.set(None)
    shared = p(x)
    torch.testing.assert_close(q + kv, shared + both)
    torch.testing.assert_close(q[:, :, 32:], shared[:, :, 32:])
    torch.testing.assert_close(kv[:, :, :32], shared[:, :, :32])


def test_process_local_not_final():
    row = {
        "id": "test",
        "prompt": "Find $x$ given $2x+1=9$ and $x>0$.",
        "answer": r"$2(3)+1=7$ $x=4$ $x=-4$ $x=3$ $\boxed{4}$",
    }
    assert [r["label"] for r in process.steps(row)] == [
        "correct",
        "correct",
        "incorrect",
        "incorrect",
        "unknown",
    ]
    for text in (r"$2+3=5$", r"$\frac{2}{4}=0.5$", r"$1+1=2$"):
        bad = process.corrupt(text, 42)
        assert sum(a != b for a, b in zip(text, bad, strict=True)) == 1
        assert process.verify(process.parse(bad)) == "incorrect"
    assert process.parse("$__import__('os')=2$") is None


def test_distillation_positions_and_hooks():
    ids = torch.tensor([[3, model.BASE, model.BASE, 1, 2, model.BASE, 0]])
    assert learn.alignment(ids, ids.ne(0)).tolist() == [
        [False, True, True, True, False, True, False]
    ]
    lm = tiny(False)
    model.checkpoint_layers(lm)
    lm.train()
    with learn.capture(lm.model, "kv", torch.tensor([0, 2]), (1, 2)) as states:
        lm(torch.tensor([[50, 2, 3]]), use_cache=False)
    assert len(states) == 4 and states[0].shape == (2, 32)
    loss = learn.distance(states, [torch.randn_like(x) for x in states])
    loss.backward()
    assert lm.model.layers[0].self_attn.qkv_proj.b.grad.count_nonzero()


def test_full_dynamic_continuation():
    from types import SimpleNamespace

    ids = list(range(20))
    assert decode.cycle(ids * 2) is None and decode.cycle(ids * 3) == ids
    cfg = {"initial_vocab_size": 50}
    tok = SimpleNamespace(
        all_special_ids=[3], decode=lambda x, **kw: " " if x == [4] else "a"
    )
    penalty = decode.Penalty("local", 4, tok, cfg, [{"id": "x"}])
    book = {50: [0, 1, 2], 51: [0, 1, 7]}
    rust = SimpleNamespace(
        get_codebooks=lambda: [SimpleNamespace(to_dict=lambda: book)],
        get_subtokens=lambda u, i: book[u],
    )
    logits = torch.zeros(1, 52)
    logits[0, 50] = 1
    out = penalty(logits, [[]], [[]], [ids * 3], [True], rust)
    assert out[0, 0] == -4 and out[0, 50] == -3 and out[0, 51] == 0
    assert not penalty.safe([4]) and not penalty.safe([3])


@pytest.mark.parametrize("soft", [False, True])
def test_selection_gate_against_independent_rust_prefixes(soft):
    from types import SimpleNamespace

    from zip2zip_compression import LZWCompressor

    from .selection import prefixes, score_batch
    from .test_selection import CFG, _cold, _compose

    cfg = Phi3Config(
        vocab_size=16,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        bos_token_id=1,
        pad_token_id=0,
        eos_token_id=15,
    )
    lm = Phi3ForCausalLM(cfg).eval().requires_grad_(False)
    model.install_adapters(
        lm.model, True, base=16, rank=6, shared=2, soft=soft, initialize=False
    )
    fill(lm)
    original = lm.model.forward
    paths = [prefixes(CFG, [1, 2, 3] * 6 + [15], 2), prefixes(CFG, [7] * 8 + [15], 1)]
    wrapped = SimpleNamespace(
        base_model=lm, input_encoder=_compose, output_encoder=_compose
    )
    got = score_batch(Phi3ForCausalLM(cfg).eval(), wrapped, CFG, paths)
    for path, results in zip(paths, got, strict=True):
        dynamics = iter(
            [
                torch.tensor(LZWCompressor(**CFG).encode(path.ids[:i])[0])[None].ge(16)
                for i in range(path.prompt_size, len(path.ids))
            ]
        )

        def cold(*args, dynamics=dynamics, **kwargs):
            return original(*args, **kwargs, consumed_hyper=next(dynamics))

        lm.model.forward = cold
        np.testing.assert_allclose(_cold(lm, path), results[:, 2], atol=1e-6)


def test_pairing_and_screen():
    from .validation.stats import decision, paired, primary

    items = [
        {
            "task": task,
            "correct": i % 2 == 0,
            "id": f"{task}/{i}",
            "prompt_hash": str(i),
        }
        for task in ("math500", "humaneval", "mbpp")
        for i in range(100)
    ]
    better = [
        {**r, "correct": True} if r["id"] in ("math500/1", "math500/3") else r
        for r in items
    ]
    change = paired(better, list(reversed(items)))
    assert change["score"]["delta_pp"] == 1 and change["math500"]["gains"] == 2
    assert change["math500"]["ci95_pp"][0] == 0
    with pytest.raises(ValueError):
        paired([{**items[0], "prompt_hash": "wrong"}, *items[1:]], items)
    metrics = {
        "tasks": {
            "math500": {"high_repeat": 10},
            "ifeval": {"correct": 10},
            "ruler": {"correct": 1},
        },
        "savings": {
            k: {part: {"saved": 10} for part in ("input", "output", "reference")}
            for k in ("math", "code")
        },
    }
    screen = primary(metrics, metrics, metrics, change)
    change.update(ifeval={"delta_pp": -2}, ruler={"delta_pp": 0})
    assert decision(screen, change, metrics, False)["status"] == "promising"
    change["ruler"]["delta_pp"] = -3
    assert decision(screen, change, metrics, False)["status"] == "stop"
    assert not primary(metrics, metrics, metrics, change, True)["screened"]
