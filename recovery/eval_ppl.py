"""Strict byte PPL over reachable tokenizations with a fresh codebook per rolling window."""
import math

import torch
from torch.nn import functional as F
from zip2zip_compression import LZWCompressor

from quality.evaluation import base_ids, fingerprint
from tokenization.admission_probe import AdmissionState


def windows(ids, start_id, size=1024):
    """lm-eval disjoint targets, with extra left context for the final short tail."""
    for begin in range(0, len(ids), size):
        end = min(begin + size, len(ids))
        prefix = [start_id] if not begin else ids[end-size-1:begin]
        yield prefix, ids[begin:end]


def encode_window(prefix, continuation, cfg):
    """Commit each target only after choosing it from slots live at the prediction site."""
    codec = LZWCompressor(**cfg)
    state = AdmissionState(cfg, threshold=1)
    width = cfg["max_subtokens"]
    pre = codec.encode(prefix)[0]
    positions, active, targets = [], [], []
    cursor = 0
    for unit in pre:
        cursor += len(state.receive(unit))
        positions.append(cursor - 1)
    if cursor != len(prefix):
        raise ValueError("Invalid prompt length")
    offset = 0
    while offset < len(continuation):
        target = continuation[offset]
        for k in range(min(width, len(continuation)-offset), 1, -1):
            match = state.id_for.get(tuple(continuation[offset:offset+k]))
            if match is not None:
                target = match
                break
        targets.append(target)
        active.append(len(state.id_for))
        offset += len(state.receive(target))
        positions.append(len(prefix) + offset - 1)
    decoded, book = codec.decode(pre + targets)
    entries = [list(row) for row in state.expansions.values()]
    if decoded != prefix + continuation or entries != book.to_list(False):
        raise ValueError("Teacher-forced document and Rust codec disagree")
    definitions = [row + [cfg["pad_token_id"]] * (width-len(row)) for row in entries]
    return pre + targets[:-1], positions[:-1], definitions, active, targets


def window_nll(model, cfg, prefix, continuation, arm):
    compressed = arm == "R2"
    lm = model if arm == "R0" else model.base_model
    base, pad = cfg["initial_vocab_size"], cfg["pad_token_id"]
    if compressed:
        units, pos, defs, active, targets = encode_window(prefix, continuation, cfg)
    else:
        units, targets = prefix + continuation[:-1], continuation
        pos, defs = list(range(len(units))), []
    weight = lm.get_input_embeddings().weight
    head = lm.get_output_embeddings()
    device = weight.device
    ids = torch.tensor([units], device=device)
    dynamic = ids.ge(base)
    emb = F.embedding(ids.masked_fill(dynamic, 0), weight)
    if defs:
        table = torch.tensor([defs], device=device)
        values = model.input_encoder(table, weight, pad)
        emb = torch.where(dynamic[..., None], F.embedding((ids - base).clamp_min(0), values[0]), emb)
    route = {"consumed_hyper": dynamic} if getattr(lm.model, "uses_consumed_gate", False) else {}
    out = lm.model(inputs_embeds=emb, attention_mask=torch.ones_like(ids), position_ids=torch.tensor([pos], device=device),
                   use_cache=False, **route)
    hidden = out.last_hidden_state[0, -len(targets):]
    logits = F.linear(hidden, head.weight[:base], head.bias)
    if defs:
        rows = model.output_encoder(table, head.weight, pad)
        live = torch.tensor(active, device=device)[:, None]
        future = torch.arange(len(defs), device=device) >= live
        extra = F.linear(hidden, rows[0]).masked_fill(future, -torch.inf)
        logits = torch.cat((logits, extra), dim=-1)
    nll = F.cross_entropy(logits.float(), torch.tensor(targets, device=device), reduction="sum")
    return nll, len(targets)


@torch.inference_mode()
def score_document(model, tok, cfg, case, arm):
    ids = base_ids(tok, case["prompt"])
    if fingerprint(ids) != case["prompt_hash"] or not ids:
        raise ValueError("Invalid document")
    scores, units = [], 0
    for prefix, continuation in windows(ids, tok.eos_token_id):
        loss, n = window_nll(model, cfg, prefix, continuation, arm)
        scores.append(loss)
        units += n
    nll = torch.stack(scores).double().sum().item()
    if not math.isfinite(nll):
        raise ValueError(f"Nonfinite loss on {case['id']}")
    return dict(id=case["id"], task=case["task"], prompt_hash=case["prompt_hash"], nll=nll,
                bytes=case["bytes"], tokens=len(ids), units=units, windows=len(scores))
