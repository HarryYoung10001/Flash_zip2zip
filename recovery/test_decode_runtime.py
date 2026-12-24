"""Scope, phase, live routing and replay checks for the Phi decode runtime."""

import json
from types import SimpleNamespace

import pytest
import torch
from transformers import Phi3Config, Phi3ForCausalLM

from recovery.decode_runtime import DecodeRuntime
from recovery.model import Projection, install_adapters


def tiny(device="cpu", *, soft=False):
    torch.manual_seed(42)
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
        attn_implementation="sdpa",
    )
    lm = Phi3ForCausalLM(config)
    install_adapters(lm.model, True, base=48, initialize=False, soft=soft)
    for proj in lm.model.modules():
        if isinstance(proj, Projection):
            torch.nn.init.normal_(proj.a, std=0.05)
            torch.nn.init.normal_(proj.b, std=0.05)
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    return SimpleNamespace(base_model=lm.eval().requires_grad_(False).to(device, dtype))


def decode(model, width):
    """Reuse one consumed-input tensor address across opposite gates and new KV."""
    decoder = model.base_model.model
    pos = decoder.embed_tokens.weight.device
    ids = torch.ones((width, 1), dtype=torch.long, device=pos)
    kv = decoder(ids, use_cache=True).past_key_values
    inputs = decoder.embed_tokens(ids)
    mask = torch.arange(width, device=pos).remainder(2).bool().view(width, 1)
    steps = []
    for _ in range(3):
        mask.logical_not_()
        out = decoder(
            inputs_embeds=inputs,
            consumed_hyper=mask,
            past_key_values=kv,
            use_cache=True,
        )
        steps.append(out.last_hidden_state.clone())
        kv = out.past_key_values
    assert kv.get_seq_length() == 4
    return torch.cat(steps, dim=1)


@pytest.mark.parametrize("mode", ["native", "reuse"])
def test_gate_refresh_and_warmup_accounting(mode):
    model = tiny()
    before = decode(model, 4)
    with DecodeRuntime(model, "E3", "off", mode) as rt:
        decode(model, 1)
        rt.start_measurement()
        result = decode(model, 4)
        with pytest.raises(RuntimeError, match="start once"):
            rt.start_measurement()
    assert torch.equal(result, before)
    stats = json.loads(json.dumps(rt.stats()))
    assert stats["decode_by_width"] == {"4": 3}
    assert stats["prefill_calls"] == 1 and stats["graph_calls"] == 0
    assert stats["lora_calls"] == (3 if mode == "reuse" else 0)
    assert torch.equal(decode(model, 4), before)


def test_singleton_suffix_does_not_use_optimized_path():
    model = tiny()
    m = model.base_model.model
    ids = torch.ones((1, 1), dtype=torch.long)
    with DecodeRuntime(model, "E3", "off", "reuse") as rt:
        kv = m(ids, use_cache=True).past_key_values
        kv.prefix_prefill = True
        m(ids, past_key_values=kv, use_cache=True)
        with rt.prefill():
            m(ids, past_key_values=kv, use_cache=True)
        m(ids, past_key_values=kv, use_cache=True)
        assert rt.stats()["prefill_calls"] == 3
        assert rt.stats()["lora_calls"] == 1


def test_restore_on_exception_and_partially_wrapped_model():
    model = tiny()
    m = model.base_model.model
    layer = m.layers[0]
    # Test both pre-existing instance overrides and normal class methods.
    saved = layer.forward
    layer.forward = saved
    with pytest.raises(LookupError), DecodeRuntime(model, "E3", "off", "reuse"):
        with (
            pytest.raises(RuntimeError, match="fresh runtime"),
            DecodeRuntime(model, "E3"),
        ):
            pass
        raise LookupError
    assert layer.forward is saved and not hasattr(m, "_decode_runtime")
    assert "forward" not in vars(layer.self_attn.qkv_proj)
    m.layers[-1].mlp.down_proj.special = "no-kv"
    with (
        pytest.raises(ValueError, match="rank-32"),
        DecodeRuntime(model, "E3", "off", "reuse"),
    ):
        pass
    assert "forward" not in vars(layer.self_attn.qkv_proj)
    assert not hasattr(m, "_decode_runtime")


def test_unsupported_modes_fail_loudly():
    model = tiny()
    with pytest.raises(ValueError, match="require E3"):
        DecodeRuntime(model, "R2", "off", "reuse")
    with (
        pytest.raises(ValueError, match="CUDA BF16"),
        DecodeRuntime(model, "E3", "segmented"),
    ):
        pass
    with (
        pytest.raises(ValueError, match="hard routing"),
        DecodeRuntime(tiny(soft=True), "E3", "off", "reuse"),
    ):
        pass
    model.base_model.train()
    with pytest.raises(ValueError, match="inference-only"), DecodeRuntime(model, "E3"):
        pass


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
@pytest.mark.parametrize(
    "impl", ["native", "reuse", "fused32", "skip24", "skip24_ordered"]
)
def test_multisize_capture_replays_current_mask(impl):
    model = tiny("cuda")
    stream = torch.cuda.current_stream()
    widths = (1, 4, 20, 32)
    with DecodeRuntime(model, "E3", "off", impl):
        expected = {n: decode(model, n) for n in widths}
    with DecodeRuntime(model, "E3", "segmented", impl) as rt:
        for n in widths:
            decode(model, n)
        rt.start_measurement()
        for n in reversed(widths):
            assert torch.equal(decode(model, n), expected[n])
        with pytest.raises(RuntimeError, match="not warmed up"):
            decode(model, 2)
        with torch.cuda.stream(stream), pytest.raises(RuntimeError, match="streams"):
            decode(model, 1)
    assert torch.cuda.current_stream() == stream
    stats = rt.stats()
    assert stats["graph_widths"] == list(widths)
    assert stats["graph_calls"] == stats["decode_calls"] == 12
    assert stats["graph_replays"] == 12 * 2 * 2
    assert stats["graph_coverage"] == 1.0 and stats["capture_s"] > 0
