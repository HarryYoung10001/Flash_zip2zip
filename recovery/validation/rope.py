"""Opt-in position controls. Always reconstruct frequencies from config."""

import torch
from transformers import AutoConfig
from transformers.models.phi3.modeling_phi3 import Phi3RotaryEmbedding

from quality.evaluation import PHI


def configure(lm, mode):
    if mode == "A":
        return
    if mode not in ("B", "C"):
        raise ValueError(mode)
    cfg = AutoConfig.from_pretrained(
        PHI, local_files_only=True, trust_remote_code=False
    )
    for key in (
        "hidden_size",
        "num_attention_heads",
        "rope_theta",
        "original_max_position_embeddings",
    ):
        if getattr(cfg, key) != getattr(lm.config, key):
            raise ValueError(key)
    if mode == "B":
        cfg.rope_scaling = None
    lm.config.rope_scaling = cfg.rope_scaling
    rotary = Phi3RotaryEmbedding(
        cfg, device=lm.get_input_embeddings().weight.device
    ).eval()
    if rotary.inv_freq.dtype != torch.float32 or rotary.rope_type != (
        "longrope" if mode == "C" else "default"
    ):
        raise ValueError("Unexpected RoPE")
    lm.model.rotary_emb = rotary


def summary(mode):
    """Record both branches using the same Phi constructor used on the device."""
    import hashlib

    cfg = AutoConfig.from_pretrained(
        PHI, local_files_only=True, trust_remote_code=False
    )
    if mode == "B":
        cfg.rope_scaling = None
    rotary = Phi3RotaryEmbedding(cfg, device="cpu")
    result = dict(
        mode=mode,
        theta=cfg.rope_theta,
        scaling=cfg.rope_scaling,
        attention=float(rotary.attention_scaling),
        boundary=cfg.original_max_position_embeddings,
    )
    for length in (4095, 4096, 4097):
        rotary(torch.zeros(1), torch.tensor([[length - 1]]))
        if rotary.inv_freq.dtype != torch.float32:
            raise ValueError("Expected FP32 frequencies")
        result[str(length)] = hashlib.sha256(
            rotary.inv_freq.numpy().tobytes()
        ).hexdigest()
    if result["4095"] != result["4096"] or (result["4096"] != result["4097"]) != (
        mode == "C"
    ):
        raise ValueError("Unexpected Phi position boundary")
    return result
