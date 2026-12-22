"""Causal scoring of every answer ID, including the interior of an LZW phrase."""

import bisect
import io
import keyword
import re
import tokenize
from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F
from zip2zip_compression import LZWCompressor

from tokenization.admission_probe import AdmissionState


@dataclass
class Prefixes:
    ids: list[int]
    prompt_size: int
    last: list[int]
    committed: list[bool]
    active: list[int]
    definitions: list[list[int]]


def prefixes(cfg, ids, prompt_size):
    """Pack all cold starts codec.encode(ids[:i]), in one pass over the text."""
    if not 0 < prompt_size < len(ids):
        raise ValueError("Empty prompt or response")
    stream, _, book = LZWCompressor(**cfg).encode(ids[:-1])
    state = AdmissionState(cfg, threshold=1)
    last, active = [], []
    for x in ids[:-1]:
        emitted = state.observe(x)
        last.append(state.code(state.buffer) if state.buffer else emitted[-1])
        active.append(len(state.id_for))

    # A partial phrase is visible only to its own query. Later queries can see
    # complete phrases and their own last (possibly still growing) phrase.
    committed = [False] * len(last)
    pos = 0
    for unit in stream:
        phrase = state.expansions.get(unit, (unit,))
        if ids[pos : pos + len(phrase)] != list(phrase):
            raise ValueError("Failed to expand reference")
        pos += len(phrase)
        committed[pos - 1] = True
        if last[pos - 1] != unit:
            raise ValueError("Compressed prefix does not match Rust codec")
    entries = [list(row) for row in state.expansions.values()]
    if pos != len(last) or entries != book.to_list(False):
        raise ValueError("Codebook differs from Rust codec")
    return Prefixes(ids, prompt_size, last, committed, active, entries)


def visibility(committed, dtype):
    length = committed.size(1)
    pos = torch.arange(length, device=committed.device)
    before = pos[None, :] < pos[:, None]
    allowed = (committed[:, None, :] & before) | (pos[None, :] == pos[:, None])
    return torch.zeros_like(allowed, dtype=dtype).masked_fill_(~allowed, -torch.inf)[
        :, None
    ]


def next_logp(base_logits, target, dynamic=None, first=None, active=None):
    """log mass of the correct ID in the marginal over first base IDs."""
    base_logits = base_logits.float()
    hit = base_logits.gather(-1, target[..., None]).squeeze(-1)
    if dynamic is None:
        return hit - base_logits.logsumexp(-1)
    slots = torch.arange(dynamic.size(-1), device=target.device)
    dynamic = dynamic.float().masked_fill(slots >= active[..., None], -torch.inf)
    matches = dynamic.masked_fill(first[:, None, :] != target[..., None], -torch.inf)
    numerator = torch.logaddexp(hit, matches.logsumexp(-1))
    denominator = torch.logaddexp(base_logits.logsumexp(-1), dynamic.logsumexp(-1))
    return numerator - denominator


@torch.inference_mode()
def score_batch(phi, zip_model, cfg, paths):
    """Return one [answer incl. end, 3] tensor per task. No logit cache."""
    device = phi.get_input_embeddings().weight.device
    base, pad = cfg["initial_vocab_size"], cfg["pad_token_id"]
    length = ((max(len(p.last) for p in paths) + 7) // 8) * 8

    def padded(rows, value=pad):
        return torch.tensor(
            [row + [value] * (length - len(row)) for row in rows], device=device
        )

    ids = padded([p.ids[:-1] for p in paths])
    target = padded([p.ids[1:] for p in paths])
    pos = torch.arange(length, device=device)[None, :]

    def evaluate(decoder, embeds, mask=None, weights=None, first=None, active=None):
        route = {}
        if mask is not None and getattr(decoder.model, "uses_consumed_gate", False):
            route = {
                "consumed_hyper": last.ge(base),
                "gate_committed": committed,
                "gate_prefill": pos
                < torch.tensor([p.prompt_size for p in paths], device=device)[:, None],
            }
        h = decoder.model(
            inputs_embeds=embeds,
            attention_mask=mask,
            position_ids=pos,
            use_cache=False,
            **route,
        ).last_hidden_state
        head = decoder.get_output_embeddings()
        logits = F.linear(h, head.weight[:base], head.bias)
        dynamic = torch.bmm(h, weights.transpose(1, 2)) if weights is not None else None
        return next_logp(logits, target, dynamic, first, active)

    adapted = zip_model.base_model
    direct = [
        evaluate(m, F.embedding(ids, m.get_input_embeddings().weight))
        for m in (phi, adapted)
    ]
    last = padded([p.last for p in paths])
    committed = padded([p.committed for p in paths], False)
    emb = adapted.get_input_embeddings().weight
    embeds = F.embedding(last.clamp_max(base - 1), emb)
    weights = first = active = None
    count = max(len(p.definitions) for p in paths)
    if count:
        width = cfg["max_subtokens"]
        rows = [
            [row + [pad] * (width - len(row)) for row in p.definitions]
            + [[pad] * width] * (count - len(p.definitions))
            for p in paths
        ]
        defs = torch.tensor(rows, device=device)
        composed = zip_model.input_encoder(defs, emb, pad)
        batch = torch.arange(len(paths), device=device)[:, None]
        embeds = torch.where(
            (last >= base)[..., None],
            composed[batch, (last - base).clamp_min(0)],
            embeds,
        )
        weights = zip_model.output_encoder(
            defs, adapted.get_output_embeddings().weight, pad
        )
        first = defs[:, :, 0]
        active = padded([p.active for p in paths], 0)
    zipped = evaluate(
        adapted, embeds, visibility(committed, embeds.dtype), weights, first, active
    )
    values = torch.stack((*direct, zipped), -1).cpu().numpy()
    return [
        row[p.prompt_size - 1 : len(p.last)]
        for row, p in zip(values, paths, strict=True)
    ]


REGIONS = (
    "operator_near",
    "variable_reuse",
    "equality",
    "group_fraction_power",
    "final",
    "indent_scope",
    "name_first",
    "name_reuse",
    "signature_return",
    "control",
    "function_end",
    "fence",
    "end",
)


def regions(domain, row, offsets):
    """Diagnostic labels, possibly overlapping. Offsets are absolute character ranges."""
    start, end = zip(*offsets)
    out = np.zeros(len(start), dtype=np.uint16)
    text = row["prompt"] + row["answer"]
    boundary = len(row["prompt"])

    def mark(a, b, name, radius=0):
        if b <= boundary:
            return
        i, j = bisect.bisect_right(end, a), bisect.bisect_left(start, b)
        out[max(0, i - radius) : min(len(out) - 1, j + radius)] |= 1 << REGIONS.index(
            name
        )

    out[-1] = 1 << REGIONS.index("end")
    seen = set()
    if domain == "math":
        for pattern, label, radius in [
            (r"[+*/^=%×÷−-]|\\(?:times|div|cdot)\b", "operator_near", 1),
            (r"[=≈]|\\(?:implies|iff|Rightarrow)\b", "equality", 0),
            (r"[(){}\[\]^]|\\(?:[dt]?frac|sqrt)\b", "group_fraction_power", 0),
        ]:
            for match in re.finditer(pattern, text):
                mark(*match.span(), label, radius)
        for m in re.finditer(r"\b[a-zA-Z]\b", text):
            if m[0] in seen:
                mark(*m.span(), "variable_reuse")
            seen.add(m[0])
        boxes = list(
            re.finditer(
                r"\\(?:boxed|fbox)\{|####|final answer\b",
                text[boundary:],
                re.IGNORECASE,
            )
        )
        if boxes:
            mark(boundary + boxes[-1].start(), len(text), "final")
    else:
        for m in re.finditer(r"\x60\x60\x60(?:python)?", text[boundary:]):
            mark(boundary + m.start(), boundary + m.end(), "fence")
        for m in re.finditer(r"(?m)^[ \t]+(?=\S)", text):
            mark(*m.span(), "indent_scope")
        # A completion may start inside a function. Include the prefilled
        # source in the lexer so that argument reuse is still recognized.
        opening = text.rfind("```python")
        begin = opening + len("```python") if opening >= 0 else boundary
        code = text[begin:].split("```", 1)[0].split("<|end|>", 1)[0].rstrip()
        lines = [begin] + [begin + m.end() for m in re.finditer("\n", code)]
        signature = False
        try:
            for tok in tokenize.generate_tokens(io.StringIO(code).readline):
                a = lines[min(tok.start[0] - 1, len(lines) - 1)] + tok.start[1]
                b = lines[min(tok.end[0] - 1, len(lines) - 1)] + tok.end[1]
                if tok.type == tokenize.DEDENT:
                    mark(a, a + 1, "indent_scope")
                if tok.type == tokenize.NAME and not keyword.iskeyword(tok.string):
                    mark(a, b, "name_reuse" if tok.string in seen else "name_first")
                    seen.add(tok.string)
                if tok.string in {"def", "return", "yield"}:
                    signature = True
                if signature:
                    mark(a, b, "signature_return")
                if tok.string == ":" or tok.type == tokenize.NEWLINE:
                    signature = False
                if tok.string in {
                    "if",
                    "elif",
                    "else",
                    "while",
                    "for",
                    "break",
                    "continue",
                }:
                    mark(a, b, "control")
        except (tokenize.TokenError, IndentationError):
            pass
        if code:
            mark(begin + code.rfind("\n") + 1, begin + len(code), "function_end")
    return out


def difficulty(logp):
    if not len(logp) or not np.isfinite(logp).all():
        raise ValueError("Missing or non-finite selection probabilities")
    deltas = np.maximum(0, logp[:, :-1] - logp[:, 1:])
    k = (len(logp) + 9) // 10
    return deltas, np.partition(deltas, -k, axis=0)[-k:].mean(axis=0)
