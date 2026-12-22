"""Prefix scoring and sampling oracles. No downloaded files or GPU required."""

import random
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch.nn import functional as F
from transformers import Phi3Config, Phi3ForCausalLM
from zip2zip_compression import LZWCompressor

from .select import choose, split
from .selection import (
    REGIONS,
    difficulty,
    next_logp,
    prefixes,
    regions,
    score_batch,
    visibility,
)

CFG = {
    "initial_vocab_size": 16,
    "max_codebook_size": 8,
    "disabled_ids": [0, 8, 15],
    "pad_token_id": 0,
    "max_subtokens": 4,
}


def test_every_prefix_matches_rust():
    codec = LZWCompressor(**CFG)
    rng = random.Random(42)
    for ids in [[4] * 25, [8, 15] * 5, [1, 2, 3] * 17] + [rng.choices([1, 2, 3, 8], k=32) for _ in range(12)]:
        p = prefixes(CFG, ids + [15], 1)
        allowed = visibility(torch.tensor([p.committed]), torch.float32)[0, 0].isfinite().tolist()
        for i in range(len(ids)):
            stream, _, book = codec.encode(ids[: i + 1])
            assert [u for u, visible in zip(p.last, allowed[i], strict=True) if visible] == stream
            assert book.to_list(False) == p.definitions[: p.active[i]]


def test_joint_mass_and_future_mask():
    logits = torch.zeros(1, 3, 4)
    dynamic = torch.tensor([[[10.0, 15.0, 1e5], [0.0, 0.0, 1e5], [0.0, 0.0, 0.0]]])
    result = next_logp(
        logits, torch.tensor([[0, 0, 1]]), dynamic, torch.tensor([[0, 0, 1]]), torch.tensor([[0, 2, 3]])
    )
    torch.testing.assert_close(result.exp(), torch.tensor([[1 / 4, 3 / 6, 2 / 7]]))


def _compose(definitions, weight, pad):
    return F.embedding(definitions, weight).masked_fill((definitions == pad)[..., None], 0.0).sum(-2)


@torch.no_grad()
def _cold(phi, path):
    decoder = phi.model
    weight = phi.get_input_embeddings().weight
    head = phi.get_output_embeddings().weight
    codec = LZWCompressor(**CFG)
    result = []
    for i in range(path.prompt_size, len(path.ids)):
        seq, _, book = codec.encode(path.ids[:i])
        spans = [book.to_dict().get(unit, [unit]) for unit in seq]
        embeds = torch.stack([weight[s].sum(0) for s in spans])
        positions = torch.tensor([len(s) for s in spans]).cumsum(0) - 1
        h = decoder(
            inputs_embeds=embeds[None],
            position_ids=positions[None],
            attention_mask=torch.ones(1, len(seq)),
            use_cache=False,
        ).last_hidden_state[0, -1]
        entries = book.to_list(False)
        outputs = [head] + [head[s].sum(0, keepdim=True) for s in entries]
        first = torch.tensor([*range(len(head)), *(s[0] for s in entries)])
        mass = (torch.cat(outputs) @ h).softmax(-1)
        result.append(mass[first == path.ids[i]].sum().log())
    return torch.stack(result).numpy()


def test_packed_phi_matches_independent_rust_prefix_replay():
    torch.manual_seed(42)
    config = Phi3Config(
        vocab_size=16,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        bos_token_id=1,
        pad_token_id=0,
        eos_token_id=15,
        attn_implementation="sdpa",
    )
    phi, adapted = Phi3ForCausalLM(config).eval(), Phi3ForCausalLM(config).eval()
    model = SimpleNamespace(base_model=adapted, input_encoder=_compose, output_encoder=_compose)
    paths = [
        prefixes(CFG, [1, 2, 3] * 5 + [15], 4),
        prefixes(CFG, [1] * 9 + [15], 1),
        prefixes(CFG, [8, 8, 15], 1),
    ]
    for path, values in zip(paths, score_batch(phi, model, CFG, paths), strict=True):
        np.testing.assert_allclose(values[:, 2], _cold(adapted, path), atol=1.0e-6)
        for j, decoder in enumerate([phi, adapted]):
            ids = torch.tensor(path.ids)
            ref = decoder(ids[:-1][None], use_cache=False).logits[0].log_softmax(-1)
            gold = ref.gather(1, ids[1:, None])[path.prompt_size - 1 :, 0]
            torch.testing.assert_close(torch.tensor(values[:, j]), gold, atol=1.0e-6, rtol=1.0e-6)


def test_independent_top_deciles_and_nonfinite():
    rows = np.array([[0, -4, -1], [-5, -1, -6], [-1, -3, -5]] + [[-1] * 3] * 8)
    gaps, high = difficulty(rows)
    np.testing.assert_array_equal(gaps[:3], [[4, 0], [0, 5], [2, 2]])
    np.testing.assert_allclose(high, [3, 3.5])
    with pytest.raises(ValueError):
        difficulty(np.array([[0, -np.inf, 2]]))


def test_strata_exclusion_and_overlap():
    rows = {str(i): {"source": str(i % 2), "length": 512 + 512 * (i % 3), "units": 300} for i in range(500)}
    held, pools = split(rows, size=200, dev=20)
    e1 = choose(pools)
    e2 = choose(pools, {k: (int(k), int(k)) for k in rows})
    assert len(e1) == len(e2) == 200
    assert set(held).isdisjoint(e1.keys() | e2.keys())
    assert Counter(e2.values()) == {"random": 100, "adapt": 50, "compress": 50}
    for pool, n in pools:
        assert len(set(pool) & set(e1)) == n * 4
        assert all(e2[k] == "random" for k in pool[: 2 * n])
        best = sorted(pool[2 * n :], key=int, reverse=True)[: 2 * n]
        assert set(best) == {k for k in pool if e2.get(k) in {"adapt", "compress"}}


@pytest.mark.parametrize(
    "domain,prompt,answer",
    [
        ("code", "USER\n```python\ndef f(a):\n", "    if a:\n        b = a\n    return b\n```"),
        ("math", "given x\n", r"x = (x^2 + 1); \boxed{2}"),
    ],
)
def test_labels(domain, prompt, answer):
    row = {"prompt": prompt, "answer": answer + "<|end|>"}
    offsets = [(i, i + 1) for i in range(len(prompt), len(prompt + answer))]
    offsets.append((offsets[-1][1], offsets[-1][1] + 7))
    labels = regions(domain, row, offsets)
    names = {name for i, name in enumerate(REGIONS) if (labels & (1 << i)).any()}
    expected = set(REGIONS[:5] if domain == "math" else REGIONS[5:-1])
    assert names == expected | {"end"}
    assert labels[-1] == 1 << REGIONS.index("end")


def test_shard_roundtrip_and_provenance(tmp_path):
    from .select import read_scores

    path = tmp_path / "shard.npz"
    mark = 1 << REGIONS.index("end")
    np.savez(
        path,
        ids=["a", "b"],
        sizes=[2, 1],
        labels=[0, mark, mark],
        logp=[[0.0, -4.0, -1.0], [-1.0, -2.0, -4.0], [0.0, -3.0, -9.0]],
    )
    scores, summary = read_scores([(["a", "b"], path)])
    assert scores == {"a": [4, 2], "b": [3, 6]}
    assert summary == {"end": {"count": 2, "adapt": 2, "compress": 4}}
    with pytest.raises(ValueError, match="Changed shards"):
        read_scores([(["b", "a"], path)])


def test_production_sizes_and_stable_sampling():
    rows = {str(i): {"source": str(i % 2), "length": 603, "units": (i % 5 + 1) * 100} for i in range(33000)}
    held, pools = split(rows)
    assert len(held) == 128
    assert (held, pools) == split(dict(reversed(list(rows.items()))))
    assert len(choose(pools)) == 16000
    assert Counter(choose(pools, dict.fromkeys(rows, (1, 1))).values()) == {
        "random": 8000,
        "adapt": 4000,
        "compress": 4000,
    }


def test_few_shot_exclusions_before_draws_and_aggregates(tmp_path):
    from .select import read_scores

    rows = {str(i): {"source": "a", "units": 10, "length": 12} for i in range(20)}
    held, pools = split(rows, size=4, dev=2)
    banned = {held[0], next(iter(choose(pools)))}
    dev, kept = split(rows, size=4, dev=2, blocked=banned)
    assert banned.isdisjoint(dev)
    assert banned.isdisjoint(choose(kept))
    path = tmp_path / "demo.npz"
    np.savez(
        path,
        ids=list(rows),
        sizes=np.ones(20, dtype=int),
        labels=np.ones(20, dtype=np.uint16),
        logp=[[0, -100, -1] if k in banned else [0, -1, -3] for k in rows],
    )
    scores, summary = read_scores([(list(rows), path)], banned)
    assert set(scores) == set(rows) - banned
    assert summary["operator_near"] == {"count": 18, "adapt": 1, "compress": 2}
    assert banned.isdisjoint(choose(kept, scores))
