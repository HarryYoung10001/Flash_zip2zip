"""Trainable Phi projections and the shared checkpoint format for all three arms."""

import json
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from functools import wraps
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from transformers import AutoConfig, AutoModelForCausalLM
from zip2zip import Zip2ZipConfig, Zip2ZipModel

from quality.evaluation import PHI
from runtime.request_state_setup import DEFAULT_MODEL_DIR

from .setup import core, sha256

RANK = 32
SHARED = 8
BASE = 32064
PAD = 32000
ARMS = ("E1", "E2", "E3")
# Each Phi fused linear contains several *independent* rank-32 maps in the
# official decoder. Keep that parameter count, even for qkv and gate_up.
PROJECTIONS = {
    "self_attn.qkv_proj": 3,
    "self_attn.o_proj": 1,
    "mlp.gate_up_proj": 2,
    "mlp.down_proj": 1,
}


class Projection(nn.Module):
    def __init__(
        self, linear, groups, route, *, initialize=True, rank=RANK, shared=SHARED
    ):
        super().__init__()
        self.frozen = linear.requires_grad_(False)
        self.groups = groups
        self.route = route
        self.rank = rank
        self.shared = shared
        self.special = "all"
        width = linear.out_features // groups
        if groups * width != linear.out_features:
            raise ValueError("Invalid fused projection")
        shape = (groups, width, rank)
        if initialize:
            # Use the release's initializer per logical Q/K/V/O/gate/up/down.
            # A meta base avoids allocating a second copy of the frozen Phi.
            base = nn.Linear(linear.in_features, width, bias=False, device="meta")
            adapters = [
                core("lora").LoRALinear(base, rank, alpha=rank) for _ in range(groups)
            ]
            a = torch.cat([m.lora_A.weight.detach() for m in adapters])
            b = torch.stack([m.lora_B.weight.detach() for m in adapters])
        else:
            a = torch.empty(groups * rank, linear.in_features)
            b = torch.empty(shape)
        self.a = nn.Parameter(a.to(linear.weight.device))
        self.b = nn.Parameter(b.to(linear.weight.device))

    def forward(self, x):
        rank, shared = self.rank, self.shared
        y = self.frozen(x)
        z = F.linear(x, self.a).unflatten(-1, (self.groups, rank))
        if self.route is not None:
            mask = self.route.get()
            if mask is None:
                # Explicit base embeddings with compression disabled.
                z = F.pad(z[..., :shared], (0, rank - shared))
            else:
                if mask.shape != x.shape[:-1]:
                    raise ValueError(
                        "Input gate must describe only the current query positions"
                    )
                branch = z[..., shared:] * mask[..., None, None].to(z.dtype)
                if self.special != "all":
                    if self.groups == 3:
                        if self.special == "no-kv":
                            branch = F.pad(branch[..., :1, :], (0, 0, 0, 2))
                        else:
                            branch = F.pad(branch[..., 1:, :], (0, 0, 1, 0))
                    elif self.special == "only-kv":
                        branch = torch.zeros_like(branch)
                z = torch.cat((z[..., :shared], branch), dim=-1)
        if self.groups == 1:
            return y + F.linear(z.squeeze(-2), self.b[0])
        flat = z.reshape(-1, self.groups, rank).transpose(0, 1)
        delta = torch.bmm(flat, self.b.transpose(1, 2)).transpose(0, 1)
        return y + delta.reshape_as(y)


def gate_features(dynamic, valid=None, committed=None, past=None):
    """Current input and fraction dynamic among it and up to seven preceding valid units.

    Selection queries can be partial phrases. Only committed units enter later histories.
    """
    valid = torch.ones_like(dynamic) if valid is None else valid.bool()
    keep = valid if committed is None else valid & committed
    offset = 0
    if past is not None:
        offset = past.shape[1]
        keep = torch.cat([past.ge(0), keep], 1)
        dynamic = torch.cat([past.gt(0), dynamic], 1)
    count = keep.long().cumsum(1)
    packed = torch.zeros_like(count).scatter_add(
        1, (count - 1).clamp_min(0), (dynamic & keep).long()
    )
    sums = F.pad(packed.cumsum(1), (1, 0))
    before = (count - keep.long())[:, offset:]
    previous = sums.gather(1, before) - sums.gather(1, (before - 7).clamp_min(0))
    current = dynamic[:, offset:].float()
    ratio = (previous + current) / (before.clamp_max(7) + 1)
    tail = count[:, -1:] + torch.arange(-7, 0, device=count.device)
    history = packed.gather(1, tail.clamp_min(0)).masked_fill(tail < 0, -1)
    return torch.stack([current, ratio], -1), history


def ablate(decoder, *, scale=1.0, phase="both", special="all"):
    if phase not in ("both", "no-prefill", "no-decode") or special not in (
        "all",
        "no-kv",
        "only-kv",
    ):
        raise ValueError("Unknown routing policy")
    decoder.route_scale = scale
    decoder.route_phase = phase
    for layer in decoder.modules():
        if isinstance(layer, Projection):
            layer.special = special


def install_adapters(
    decoder, gated, base=BASE, *, initialize=True, rank=RANK, shared=SHARED, soft=False
):
    if rank < 1 or gated and not 0 < shared < rank or soft and not gated:
        raise ValueError("Invalid rank split")
    route = ContextVar("consumed_hyper", default=None) if gated else None
    for layer in decoder.layers:
        for name, groups in PROJECTIONS.items():
            owner, attr = name.split(".")
            parent = getattr(layer, owner)
            wrapped = Projection(
                getattr(parent, attr),
                groups,
                route,
                initialize=initialize,
                rank=rank,
                shared=shared,
            )
            setattr(parent, attr, wrapped)
    if not gated:
        return
    if soft:
        decoder.context_gate = nn.Linear(2, 1, device=next(decoder.parameters()).device)
    original = decoder.forward
    ablate(decoder)

    @wraps(original)
    def routed(*args, **kwargs):
        ids = args[0] if args else kwargs.get("input_ids")
        mask = kwargs.pop("consumed_hyper", None)
        committed = kwargs.pop("gate_committed", None)
        prefill = kwargs.pop("gate_prefill", None)
        if ids is not None:
            mask = ids.ge(base)
        past = kwargs.get("past_key_values")
        history = None
        if mask is not None:
            if soft:
                valid = kwargs.get("attention_mask")
                valid = (
                    valid[:, -mask.shape[1] :]
                    if valid is not None and valid.ndim == 2
                    else None
                )
                features, history = gate_features(
                    mask, valid, committed, getattr(past, "gate_history", None)
                )
                mask = (
                    decoder.context_gate(features.to(decoder.context_gate.weight.dtype))
                    .squeeze(-1)
                    .sigmoid()
                )
            if decoder.route_scale != 1:
                mask = mask.float() * decoder.route_scale
            if decoder.route_phase != "both":
                if prefill is None:
                    prefill = (
                        past is None
                        or past.get_seq_length() == 0
                        or getattr(past, "prefix_prefill", False)
                    )
                mask = mask * (
                    prefill
                    if decoder.route_phase == "no-decode"
                    else (~prefill if torch.is_tensor(prefill) else not prefill)
                )
        key = route.set(mask)
        try:
            result = original(*args, **kwargs)
            if result.past_key_values is not None:
                if history is not None:
                    result.past_key_values.gate_history = history
                result.past_key_values.prefix_prefill = False
            return result
        finally:
            route.reset(key)

    decoder.forward = routed
    decoder.uses_consumed_gate = True


def checkpoint_layers(lm):
    """Capture the input mask while still inside the original decoder call."""
    route = lm.model.layers[0].self_attn.qkv_proj.route

    @contextmanager
    def replay(mask):
        key = route.set(mask)
        try:
            yield
        finally:
            route.reset(key)

    def contexts():
        return nullcontext(), replay(
            route.get()
        ) if route is not None else nullcontext()

    lm.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False, "context_fn": contexts}
    )


def initialize_encoder(encoder):
    # v0.6.4 flat encoder (dim == model_dim) has no proj_out. Zero the
    # last LayerNorm so the first-token residual is exactly the initial map.
    for p in encoder.parameters():
        if p.ndim > 1:
            nn.init.xavier_uniform_(p)
    for module in encoder.modules():
        if isinstance(module, nn.LayerNorm):
            module.reset_parameters()
    nn.init.zeros_(encoder.norm.weight)
    nn.init.zeros_(encoder.norm.bias)


def build_model(arm, device, *, initialize=True, layout=None):
    if arm not in ARMS:
        raise ValueError(arm)
    cfg = Zip2ZipConfig.from_pretrained(str(DEFAULT_MODEL_DIR))
    cfg.base_model_name_or_path = str(DEFAULT_MODEL_DIR)
    if (
        cfg.position_mode != "base_token_end"
        or cfg.encoder.tie_encoders
        or not cfg.encoder.residual
        or cfg.compression.max_subtokens != 4
        or cfg.compression.max_codebook_size != 4096
        or cfg.compression.initial_vocab_size != BASE
    ):
        raise ValueError("Expected the released Phi-3.5 Zip2Zip++ configuration")
    # Original Phi weights, with the release's unscaled training RoPE.
    phi_cfg = AutoConfig.from_pretrained(
        PHI, local_files_only=True, trust_remote_code=False
    )
    phi_cfg.rope_scaling = None
    lm = AutoModelForCausalLM.from_pretrained(
        PHI,
        config=phi_cfg,
        device_map={"": device},
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        local_files_only=True,
        trust_remote_code=False,
    ).requires_grad_(False)
    model = Zip2ZipModel(cfg, base_model=lm)
    for encoder in (model.input_encoder, model.output_encoder):
        encoder.float()
        if initialize:
            initialize_encoder(encoder)
    model.type_head = nn.Linear(lm.config.hidden_size, 1, device=device)
    nn.init.xavier_uniform_(model.type_head.weight)
    nn.init.zeros_(model.type_head.bias)
    rank, shared, soft = layout or (RANK, SHARED if arm == "E3" else RANK, False)
    install_adapters(
        lm.model,
        shared < rank,
        initialize=initialize,
        rank=rank,
        shared=shared,
        soft=soft,
    )
    model.adapter_layout = (rank, shared, soft)
    return model


def parameters(model):
    return {k: p for k, p in model.named_parameters() if p.requires_grad}


@torch.no_grad()
def restore(model, state):
    expected = parameters(model)
    if expected.keys() != state.keys():
        raise ValueError("Adapter or encoder keys do not match")
    for name, p in expected.items():
        x = state[name]
        if x.shape != p.shape or x.dtype != p.dtype:
            raise ValueError(f"Invalid parameter {name}")
        p.copy_(x)


def load_candidate(checkpoint, device="cuda"):
    """Return a native Zip2ZipModel. No changes to the installed HF snapshots."""
    path = Path(checkpoint)
    meta = json.loads((path / "verified.json").read_text())
    if sha256(path / "weights.pt") != meta["files"]["weights.pt"]:
        raise ValueError("Damaged checkpoint")
    model = build_model(
        meta["arm"], device, initialize=False, layout=meta.get("layout")
    )
    restore(
        model,
        torch.load(
            path / "weights.pt", weights_only=True, mmap=True, map_location="cpu"
        ),
    )
    model.eval().requires_grad_(False).bfloat16()
    if "rope" in meta:
        from .validation.rope import configure
        configure(model.base_model, meta["rope"]["mode"])
    return model


def normalized_loss(logits, kind, labels, base=BASE, weights=None):
    valid = labels.ne(-100)
    counts = valid.sum(-1)
    ce = F.cross_entropy(
        logits.flatten(0, 1).float(), labels.flatten(), reduction="none"
    )
    binary = F.binary_cross_entropy_with_logits(
        kind.float(), labels.ge(base).float(), reduction="none"
    )
    if weights is not None:
        weighted = weights.float() * valid
        return (
            (ce.view_as(labels) * weighted).sum(-1) / weighted.sum(-1)
            + 0.05 * (binary * valid).sum(-1) / counts
        ).mean()
    return ((ce.view_as(labels) + 0.05 * binary * valid).sum(-1) / counts).mean()


class Trainable(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.zip = model

    def forward(self, ids, labels, positions, definitions, active, valid, weights=None):
        lm = self.zip.base_model
        emb = lm.get_input_embeddings().weight
        head = lm.get_output_embeddings().weight
        dynamic = ids.ge(BASE)
        direct = F.embedding(ids.masked_fill(dynamic, 0), emb)
        table = self.zip.input_encoder(definitions, emb, PAD)
        batch = torch.arange(len(ids), device=ids.device)[:, None]
        extra = table[batch, (ids - BASE).clamp_min(0)]
        embeds = torch.where(dynamic[..., None], extra, direct).to(emb.dtype)
        route = (
            {"consumed_hyper": dynamic}
            if getattr(lm.model, "uses_consumed_gate", False)
            else {}
        )
        h = lm.model(
            inputs_embeds=embeds,
            attention_mask=valid,
            position_ids=positions,
            use_cache=False,
            **route,
        ).last_hidden_state
        output = self.zip.output_encoder(definitions, head, PAD)
        logits = torch.bmm(h, output.transpose(1, 2))
        slots = torch.arange(logits.size(-1), device=ids.device)
        logits = logits.masked_fill(slots >= active[..., None], -torch.inf)
        joint = torch.cat((F.linear(h, head), logits), dim=-1)
        return normalized_loss(
            joint, self.zip.type_head(h).squeeze(-1), labels, weights=weights
        )
