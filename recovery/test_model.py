from contextvars import ContextVar

import numpy as np
import pytest
import torch
from torch import nn
from torch.nn import functional as F
from transformers import Phi3Config, Phi3ForCausalLM
from zip2zip import CompressionConfig
from zip2zip.nn.encoders.config import ResLatentAttnConfig
from zip2zip.nn.encoders.res_latent_attn import ResLatentAttnEncoder

from .model import Projection, initialize_encoder, install_adapters, normalized_loss
from .train import rate, reload, save


def fill(module):
    for layer in module.modules():
        if isinstance(layer, Projection):
            nn.init.normal_(layer.a, std=0.03)
            nn.init.normal_(layer.b, std=0.1)


def test_each_projection_has_independent_rank_and_gate():
    route = ContextVar("gate", default=None)
    model = Projection(nn.Linear(4, 9), 3, route, initialize=False)
    fill(model)
    x = torch.randn(2, 4, 4)
    mask = torch.tensor([[True, False, False, True], [False, True, True, False]])
    route.set(mask)
    result = model(x)
    expected = []
    for a, b in zip(model.a.chunk(3), model.b, strict=True):
        shared = F.linear(F.linear(x, a[:8]), b[:, :8])
        hyper = F.linear(F.linear(x, a[8:]), b[:, 8:])
        expected.append(shared + mask[..., None] * hyper)
    torch.testing.assert_close(result, model.frozen(x) + torch.cat(expected, -1))
    result[~mask].sum().backward()
    assert not model.b.grad[:, :, 8:].count_nonzero()
    assert model.b.grad[:, :, :8].count_nonzero()
    assert model.frozen.weight.grad is None
    route.set(None)
    torch.testing.assert_close(result[~mask], model(x)[~mask])
    route.set(mask[:, :1])
    with pytest.raises(ValueError):
        model(x)


def test_native_cache_packed_and_causal_routing():
    config = Phi3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        pad_token_id=0,
        max_position_embeddings=128,
        sliding_window=None,
    )
    decoder = Phi3ForCausalLM(config).model.eval().requires_grad_(False)
    install_adapters(decoder, True, base=48, initialize=False)
    fill(decoder)
    ids = torch.tensor([[1, 50, 2, 60], [4, 5, 52, 18]])
    expected = decoder(ids, use_cache=False).last_hidden_state
    embeddings = decoder.embed_tokens(ids)
    packed = decoder(inputs_embeds=embeddings, consumed_hyper=ids.ge(48), use_cache=False)
    torch.testing.assert_close(expected, packed.last_hidden_state)
    altered = decoder(inputs_embeds=embeddings, consumed_hyper=torch.zeros_like(ids, dtype=torch.bool))
    torch.testing.assert_close(expected[:, 0], altered.last_hidden_state[:, 0])
    assert not torch.equal(expected[:, 2], altered.last_hidden_state[:, 2])
    past = decoder(ids[:, :3], use_cache=True)
    torch.testing.assert_close(expected[:, :3], past.last_hidden_state)
    step = decoder(ids[:, 3:], past_key_values=past.past_key_values, use_cache=True)
    torch.testing.assert_close(expected[:, 3:], step.last_hidden_state)
    torch.testing.assert_close(decoder(inputs_embeds=embeddings).last_hidden_state, altered.last_hidden_state)


def test_encoder_identity_and_per_example_loss():
    encoder = ResLatentAttnEncoder(
        ResLatentAttnConfig(hidden_size=16, num_heads=4, num_hidden_layers=2),
        CompressionConfig(20, 8, 4, [0]),
    )
    initialize_encoder(encoder)
    table = torch.randn(20, 16)
    result = encoder(torch.tensor([[[3, 6, 0, 0], [7, 1, 2, 4]]]), table, 0)
    assert torch.equal(result[0], table[[3, 7]])
    logits = torch.randn(2, 4, 7)
    kind = torch.randn(2, 4)
    labels = torch.tensor([[1, 5, 4, 0], [2, -100, -100, -100]])
    expected = (
        normalized_loss(logits[:1], kind[:1], labels[:1], 4)
        + normalized_loss(logits[1:, :1], kind[1:, :1], labels[1:, :1], 4)
    ) / 2
    torch.testing.assert_close(normalized_loss(logits, kind, labels, 4), expected)


def test_checkpoint_optimizer_resume_and_corruption(tmp_path):
    model = nn.Linear(3, 2)
    optimizer = torch.optim.AdamW(model.parameters())
    x = torch.ones(4, 3)

    def step():
        optimizer.zero_grad()
        model(x).sum().backward()
        optimizer.step()

    step()
    counts = np.arange(15).reshape(3, 5)
    save(tmp_path, model, optimizer, 1, counts, "test", "E1")
    step()
    expected = model(x).detach()
    with pytest.raises(ValueError):
        reload(tmp_path, model, optimizer, "different")
    n, totals = reload(tmp_path, model, optimizer, "test")
    assert n == 1 and np.array_equal(totals, counts)
    step()
    assert torch.equal(model(x), expected)
    (tmp_path / "weights.pt").write_bytes(b"test")
    with pytest.raises(ValueError):
        reload(tmp_path, model, optimizer, "test")
    assert rate(800) == pytest.approx(3e-4) and rate(8000) == pytest.approx(1e-5)


@pytest.mark.parametrize("gated", [False, True])
def test_gradient_checkpoint_replays_consumed_mask(gated):
    from .model import checkpoint_layers

    config = Phi3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        pad_token_id=0,
        max_position_embeddings=128,
        sliding_window=None,
    )
    lm = Phi3ForCausalLM(config).requires_grad_(False).train()
    install_adapters(lm.model, gated, base=48, initialize=False)
    fill(lm.model)
    ids = torch.tensor([[1, 50, 2, 60], [4, 5, 52, 18]])

    def backward():
        lm.zero_grad()
        lm(ids, use_cache=False).logits.sum().backward()
        return [p.grad.clone() for p in lm.parameters() if p.requires_grad]

    reference = backward()
    checkpoint_layers(lm)
    for a, b in zip(reference, backward(), strict=True):
        torch.testing.assert_close(a, b)
