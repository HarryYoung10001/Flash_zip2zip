"""CPU-only synthetic tests of the streaming Phi blend."""
import json
from unittest.mock import Mock

import pytest
import torch
from safetensors.torch import save_file
from torch import nn

from quality import blend


class ToyZip(nn.Module):
    def __init__(self):
        super().__init__()
        self.base_model = nn.Module()
        self.base_model.model = nn.Module()
        self.base_model.model.embed_tokens = nn.Embedding(9, 4)
        self.base_model.model.norm = nn.LayerNorm(4)
        self.base_model.lm_head = nn.Linear(4, 9, bias=False)
        self.base_model.register_buffer("inv_freq", torch.ones(2))
        self.base_model.config = {"rope_scaling": None}
        self.input_encoder = nn.Linear(4, 4)
        self.output_encoder = nn.Linear(4, 4)
        self.codebook_manager = Mock()


def toy():
    torch.manual_seed(52)
    model = ToyZip().bfloat16()
    phi = {k: torch.randn_like(p) for k, p in model.base_model.named_parameters()}
    return model, phi


def save_sharded(path, tensors):
    mapping = {}
    for i in range(2):
        name = f"part-{i}.safetensors"
        entries = {k: tensors[k] for k in list(tensors)[i::2]}
        save_file(entries, path / name)
        mapping.update(dict.fromkeys(entries, name))
    (path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": mapping}))


@pytest.mark.parametrize("alpha", [0.0, 0.125, 0.4, 1.0])
def test_sharded_interpolation(tmp_path, monkeypatch, alpha):
    monkeypatch.setattr(blend, "_BLOCK_ELEMENTS", 8)
    model, phi = toy()
    save_sharded(tmp_path, phi)
    original = {name: v.clone() for name, v in model.state_dict().items()}
    files = {p: p.read_bytes() for p in tmp_path.iterdir()}
    ids = {name: id(p) for name, p in model.named_parameters()}
    assert blend.blend_backbone(model, tmp_path, alpha) is model
    for key, value in model.state_dict().items():
        local = key.removeprefix("base_model.")
        expected = original[key]
        if local in phi:
            expected = torch.lerp(expected.float(), phi[local].float(), alpha).bfloat16()
        assert torch.equal(value, expected)
    assert ids == {name: id(p) for name, p in model.named_parameters()}
    assert model.base_model.config == {"rope_scaling": None}
    assert model.codebook_manager.reset.call_count == int(alpha > 0)
    assert files == {p: p.read_bytes() for p in tmp_path.iterdir()}


def test_single_file_and_fp32_rounding(tmp_path):
    model, phi = toy()
    # Half-step interpolation of nearby BF16 numbers is sensitive to rounding.
    key = "model.norm.weight"
    phi[key] = torch.tensor([0.125, 1.3125, 1.02734375, 3.14159], dtype=torch.float32)
    save_file(phi, tmp_path / "model.safetensors")
    before = model.base_model.model.norm.weight.detach().float()
    blend.blend_backbone(model, tmp_path, 0.6)
    expected = (0.4 * before + 0.6 * phi[key]).bfloat16()
    assert torch.equal(model.base_model.model.norm.weight, expected)


@pytest.mark.parametrize("alpha", [-0.1, 1.001, float("nan"), float("inf")])
def test_invalid_alpha(tmp_path, alpha):
    with pytest.raises(ValueError, match="alpha"):
        blend.blend_backbone(ToyZip(), tmp_path, alpha)


@pytest.mark.parametrize("fault", ["extra", "missing", "shape", "dtype", "tied", "index"])
def test_invalid_checkpoint_is_rejected_before_mutation(tmp_path, fault):
    model, phi = toy()
    key = list(phi)[-1]
    if fault == "extra":
        phi["input_encoder.weight"] = torch.ones(4, 4)
    elif fault == "missing":
        del phi[key]
    elif fault == "shape":
        phi[key] = phi[key][:-1]
    elif fault == "dtype":
        phi[key] = phi[key].long()
    elif fault == "tied":
        model.base_model.lm_head.weight = model.base_model.model.embed_tokens.weight
    save_sharded(tmp_path, phi)
    if fault == "index":
        index = tmp_path / "model.safetensors.index.json"
        mapping = json.loads(index.read_text())
        mapping["weight_map"][key] = "part-0.safetensors"
        index.write_text(json.dumps(mapping))
    before = {name: v.clone() for name, v in model.state_dict().items()}
    with pytest.raises(ValueError):
        blend.blend_backbone(model, tmp_path, 0.2)
    assert all(torch.equal(before[k], v) for k, v in model.state_dict().items())
    model.codebook_manager.reset.assert_not_called()
