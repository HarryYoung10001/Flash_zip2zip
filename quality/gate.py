"""Learn whether splitting a greedy Zip2Zip++ unit improves the second base ID.

Training replays reference prefixes. The target is the *change* in matching the
first two base IDs. An incorrect first ID makes both actions equally wrong.
Neither the target nor the reference continuation is visible to the gate.
"""

import argparse
import hashlib
import json
import math
import random
import string
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from zip2zip_compression import CodebookManager, CompressionConfig, LZWCompressor

from runtime.request_state_setup import DEFAULT_MODEL_DIR, load_model
from tokenization.run_model_eval import render, set_arm

FEATURES = (
    "unit_probability", "first_id_share", "top_two_gap", "entropy",
    "span_length", "log_occurrences", "log_distance", "punctuation",
    "line_break", "indentation", "generated_offset_log",
)


def _lexicon(tokenizer, base):
    marks = set(string.punctuation + "，。；：！？（）【】《》、")
    result = {"punctuation": [], "line_break": [], "spaces": []}
    for token_id, text in enumerate(tokenizer.convert_ids_to_tokens(list(range(base)))):
        if not text:
            continue
        text = text.replace("▁", " ")
        if text in {"<0x0A>", "<0x0D>"} or "\n" in text or "\r" in text:
            result["line_break"].append(token_id)
        elif text == "<0x09>" or text.isspace():
            result["spaces"].append(token_id)
        elif not text.startswith("<0x") and marks.intersection(text):
            result["punctuation"].append(token_id)
    return result


class _History:
    """Counts of contiguous 2–4 ID spans in the visible, expanded prefix."""

    def __init__(self, prompt):
        self.tokens = []
        self.counts = Counter()
        self.last = {}
        self.commit(prompt)
        self.prompt_length = len(prompt)

    def commit(self, span):
        for token in span:
            self.tokens.append(token)
            end = len(self.tokens)
            for n in range(2, min(4, end) + 1):
                seq = tuple(self.tokens[-n:])
                self.counts[seq] += 1
                self.last[seq] = end


def _features(logits, unit, book, history, lexicon, base):
    # Active slots are consecutive and only grow in q1. Never count future
    # slots, even when a full teacher-forced forward has computed their logits.
    valid = base + len(book)
    if logits.ndim != 1 or len(logits) < valid or unit not in book:
        raise ValueError("Expected 1-D logits covering an installed dynamic unit")
    span = tuple(book[unit])
    scores = logits[:valid].detach().float().cpu().numpy()
    probabilities = np.exp(scores - scores.max())
    probabilities /= probabilities.sum()
    p = float(probabilities[unit])
    group = float(probabilities[span[0]]) + sum(
        float(probabilities[u]) for u, seq in book.items() if seq[0] == span[0]
    )
    top = np.partition(probabilities, -2)[-2:]
    entropy = -np.sum(probabilities * np.log(np.maximum(probabilities, 1e-38)))
    # Include the character before the phrase when detecting indentation.
    left = tuple(history.tokens[-1:]) + span
    indent = any(a in lexicon["line_break"] and b in lexicon["spaces"]
                 for a, b in zip(left, left[1:], strict=False))
    size = len(history.tokens)
    return [
        p, p / group if group else 0.0, float(top[1] - top[0]), float(entropy),
        len(span), math.log1p(history.counts[span]), math.log1p(size - history.last.get(span, 0)),
        int(any(x in lexicon["punctuation"] for x in span)),
        int(any(x in lexicon["line_break"] for x in span)), int(indent),
        math.log1p(size - history.prompt_length),
    ]


def fit(records, base, lexicon, alpha=10.0):
    """Standardized ridge with an unpenalized intercept. Use training rows only."""
    if not records or alpha <= 0 or not math.isfinite(alpha):
        raise ValueError("Ridge requires examples and a finite positive penalty")
    x = np.asarray([r["features"] for r in records], dtype=np.float64)
    y = np.asarray([r["gain"] for r in records], dtype=np.float64)
    if x.shape != (len(records), len(FEATURES)) or not np.isfinite(x).all():
        raise ValueError("Invalid gate features")
    if not np.isin(y, [-1, 0, 1]).all():
        raise ValueError("Invalid gain label")
    mean, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale < 1e-10] = 1.0
    z = (x - mean) / scale
    intercept = float(y.mean())
    coef = np.linalg.solve(z.T @ z + alpha * np.eye(z.shape[1]), z.T @ (y - intercept))
    scores = z @ coef + intercept
    ranked = np.sort(scores)[::-1]
    thresholds, training = [], []
    for rate in (0.05, 0.10):
        n = max(1, round(rate * len(scores)))
        hi = ranked[n - 1]
        lo = ranked[n] if n < len(scores) else 0
        threshold = max(1e-12, float(hi + max(0, lo)) / 2 if hi > 0 else 0)
        mask = scores > threshold
        thresholds.append(threshold)
        training.append(dict(target_rate=rate, threshold=threshold, split_rate=float(mask.mean()),
                             gained=int((y[mask] > 0).sum()), lost=int((y[mask] < 0).sum())))
    return dict(features=list(FEATURES), base=base, lexicon=lexicon, alpha=alpha,
                intercept=intercept, coef=coef.tolist(), mean=mean.tolist(), scale=scale.tolist(),
                samples=len(records), thresholds=thresholds, training=training)


class Gate:
    """C1 random control or C2 ridge decision. Reset once per request."""

    def __init__(self, model_path: Path | None, mode: str, threshold: float, seed: int):
        if mode not in ("C1", "C2") or not math.isfinite(threshold):
            raise ValueError("Expected C1 or C2 and a finite threshold")
        self.mode = mode
        self.threshold = threshold
        self.rng = random.Random(seed)
        if mode == "C1":
            if not 0 <= threshold <= 1:
                raise ValueError("C1 probability must be in [0, 1]")
        else:
            if model_path is None:
                raise ValueError("C2 requires a fitted model")
            path = Path(model_path)
            model = json.loads((path / "model.json" if path.is_dir() else path).read_text())
            if model["features"] != list(FEATURES):
                raise ValueError("Incompatible gate feature schema")
            self.base = model["base"]
            self.lexicon = {k: set(ids) for k, ids in model["lexicon"].items()}
            self.intercept = model["intercept"]
            self.mean, self.scale, self.coef = (np.asarray(model[k]) for k in ("mean", "scale", "coef"))
        self.reset([])

    def reset(self, prompt_ids: list[int]):
        self.history = _History(prompt_ids) if self.mode == "C2" else None
        self.opportunities = self.splits = self.base_count = self.units = 0

    def split(self, logits: torch.Tensor, unit: int, book: dict[int, list[int]]) -> bool:
        if unit not in book or len(book[unit]) < 2:
            return False
        if self.mode == "C1":
            decision = self.rng.random() < self.threshold
        else:
            x = _features(logits, unit, book, self.history, self.lexicon, self.base)
            score = self.intercept + ((x - self.mean) / self.scale) @ self.coef
            decision = bool(score > self.threshold)
        self.opportunities += 1
        self.splits += int(decision)
        return decision

    def commit(self, span: list[int]):
        if self.history is not None:
            self.history.commit(span)
        self.base_count += len(span)
        self.units += 1

    def stats(self):
        return dict(opportunities=self.opportunities, splits=self.splits,
                    output_base_tokens=self.base_count, output_units=self.units,
                    split_rate=self.splits / self.opportunities if self.opportunities else 0.0,
                    compression_saving=1 - self.units / self.base_count if self.base_count else 0.0)


def _encode(tokenizer, cfg, row):
    prompt = render(tokenizer, row["prompt"]) if row.get("template", True) else row["prompt"]
    ids = tokenizer.encode(prompt, add_special_tokens=False)
    full = tokenizer.encode(prompt + row["answer"] + "<|end|>", add_special_tokens=False)
    if not ids or full[:len(ids)] != ids or full[-1] != tokenizer.convert_tokens_to_ids("<|end|>"):
        raise ValueError("Unstable prompt/answer boundary")
    return ids, LZWCompressor(**cfg).encode(ids)[0], full[len(ids):]


def _path(cfg, pre, answer, fixed=(), random_gate=None):
    """Replay committed decisions, then take longest currently installed matches."""
    manager = CodebookManager(CompressionConfig(**cfg))
    base, width = cfg["initial_vocab_size"], cfg["max_subtokens"]
    book, lookup = {}, {}

    def receive(units):
        _, slots = manager.update_codebooks([units])
        for slot in slots[0]:
            unit = base + slot
            if slot != len(book):
                raise ValueError("Gate requires append-only q1 slots")
            book[unit] = manager.get_subtokens(unit, 0)
            lookup[tuple(book[unit])] = unit

    receive(pre)
    gold, offsets, sizes = [], [], []
    i = 0
    while i < len(answer):
        offsets.append(i)
        sizes.append(len(book))
        if len(gold) < len(fixed):
            unit = fixed[len(gold)]
        else:
            unit = answer[i]
            for n in range(min(width, len(answer) - i), 1, -1):
                candidate = lookup.get(tuple(answer[i:i+n]))
                if candidate is not None:
                    unit = candidate
                    break
        span = book[unit] if unit >= base else [unit]
        if span != answer[i:i+len(span)]:
            raise ValueError("Replay diverged from reference IDs")
        if random_gate is not None and i < len(answer) - 1:
            if unit >= base and random_gate.split(None, unit, book):
                unit, span = span[0], span[:1]
            random_gate.commit(span)
        gold.append(unit)
        receive([unit])
        i += len(span)
    return gold, offsets, sizes, book


def _forward(model, cfg, pre, gold, sizes, book, cache):
    set_arm(model, cfg, "trim")
    device = model.base_model.get_input_embeddings().weight.device
    ids = torch.tensor([pre + gold], device=device)
    out = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=cache)
    manager = model.codebook_manager
    if manager.internal_codebook_manager.get_codebooks()[0].to_dict() != book:
        raise ValueError("Model and independent codec disagree")
    base = cfg["initial_vocab_size"]
    logits = out.logits[0, len(pre)-1:-1, :base + len(book)]
    future = torch.arange(len(book), device=device)[None, :] >= torch.tensor(sizes, device=device)[:, None]
    logits[:, base:].masked_fill_(future, -torch.inf)
    return logits, out.past_key_values


def _active_book(book, base, size):
    return {u: book[u] for u in range(base, base + size)}


@torch.inference_mode()
def reference_stats(model, tokenizer, config, row, gate=None):
    """Score reference compression, excluding EOS. Replay only after a split.

    The candidate here is the longest legal matching reference unit, which may
    differ from the free-generation top choice. A split may change later matches.
    """
    gate = gate if gate is not None else Gate(None, "C1", 0.0, 0)
    ids, pre, answer = _encode(tokenizer, config, row)
    gate.reset(ids)
    if gate.mode == "C1":
        _path(config, pre, answer, random_gate=gate)
        return gate.stats()
    base = config["initial_vocab_size"]
    fixed = []
    while True:
        gold, _, sizes, book = _path(config, pre, answer, fixed)
        logits, _ = _forward(model, config, pre, gold, sizes, book, cache=False)
        for i in range(len(fixed), len(gold) - 1):
            unit = gold[i]
            span = book[unit] if unit >= base else [unit]
            split = unit >= base and gate.split(logits[i], unit, _active_book(book, base, sizes[i]))
            if split:
                unit, span = span[0], span[:1]
            fixed.append(unit)
            gate.commit(span)
            if split:
                break
        else:
            return gate.stats()


def _retry(model, cfg, pre, gold, book, past, branches):
    """Pack independent one-step continuations; each sees its own causal prefix."""
    if not branches:
        return []
    base = cfg["initial_vocab_size"]
    length = len(pre) + len(gold)
    count = len(branches)
    weight = model.base_model.get_input_embeddings().weight
    mask = weight.new_full((1, 1, count, length + count), -torch.inf)
    positions = []
    active = []
    for j, (step, x) in enumerate(branches):
        mgr = CodebookManager(CompressionConfig(**cfg))
        mgr.update_codebooks([pre + gold[:step]])
        mgr.update_codebooks([[x]])
        alternate = mgr.get_codebooks()[0].to_dict()
        if alternate != _active_book(book, base, len(alternate)):
            raise ValueError("Forced first ID created a different dictionary")
        active.append(len(alternate))
        end = len(pre) + step
        mask[0, 0, j, :end] = 0
        mask[0, 0, j, length+j] = 0
        positions.append(end-1)
    pos = model.codebook_manager.position_ids[:, positions] + 1
    xids = torch.tensor([[x for _, x in branches]], device=weight.device)
    hidden = model.base_model.model(
        inputs_embeds=F.embedding(xids, weight), attention_mask=mask,
        position_ids=pos, past_key_values=past, use_cache=True,
    ).last_hidden_state
    head = model.base_model.get_output_embeddings()
    bias = None if head.bias is None else head.bias[:base]
    regular = F.linear(hidden, head.weight[:base], bias)
    dyn = model.codebook_manager.hyper_linear_weight_cache[:, :max(active)]
    dynamic = torch.bmm(hidden, dyn.transpose(-2, -1))
    future = torch.arange(dyn.size(1), device=weight.device)[None, :] >= torch.tensor(
        active, device=weight.device
    )[:, None]
    dynamic[0].masked_fill_(future, -torch.inf)
    chosen = torch.cat((regular, dynamic), dim=-1)[0].argmax(-1).tolist()
    return [u if u < base else book[u][0] for u in chosen]


@torch.inference_mode()
def collect(model, tokenizer, cfg, row, lexicon):
    """Collect all dynamic top-1 decisions before the final reference EOS."""
    ids, pre, answer = _encode(tokenizer, cfg, row)
    history = _History(ids)
    gold, offsets, sizes, book = _path(cfg, pre, answer)
    logits, past = _forward(model, cfg, pre, gold, sizes, book, cache=True)
    base = cfg["initial_vocab_size"]
    records, branches = [], []
    for i, unit in enumerate(logits[:-1].argmax(-1).tolist()):
        step = offsets[i]
        if unit >= base:
            active = _active_book(book, base, sizes[i])
            x, y = active[unit][:2]
            first_hit = x == answer[step]
            features = _features(logits[i], unit, active, history, lexicon, base)
            if first_hit:
                branches.append((i, x))
            records.append(dict(id=row["id"], task=row["task"], step=i, offset=step, unit=unit,
                                span=active[unit], features=features, first_hit=first_hit,
                                target=answer[step+1], keep_hit=first_hit and y == answer[step+1]))
        history.commit(answer[step:offsets[i+1]])
    retries = iter(_retry(model, cfg, pre, gold, book, past, branches))
    for record in records:
        # With the first ID already wrong, splitting cannot rescue the pair.
        retry = next(retries) if record["first_hit"] else None
        hit = retry is not None and retry == record["target"]
        record.update(retry=retry, retry_hit=hit, gain=int(hit) - int(record["keep_hit"]))
    return records


def _load_checkpoint(model, path):
    from safetensors.torch import load_file

    weights = load_file(str(path))
    for name in ("input_encoder", "output_encoder"):
        state = {k.removeprefix(name + "."): v for k, v in weights.items() if k.startswith(name + ".")}
        getattr(model, name).load_state_dict(state, strict=True)


def main():
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--dtype", default="bfloat16", choices=("bfloat16", "float32", "float16"))
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--alpha", type=float, default=10.0)
    args = parser.parse_args()
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    source = args.data.read_bytes()
    cases = [json.loads(line) for line in source.splitlines()[:args.limit]]
    if not cases or len({row["id"] for row in cases}) != len(cases):
        parser.error("Expected nonempty training data with distinct IDs")
    cfg = json.loads((args.model_dir / "zip2zip_config.json").read_text())["compression"]
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True)
    cfg["pad_token_id"] = tokenizer.pad_token_id
    lexicon = _lexicon(tokenizer, cfg["initial_vocab_size"])
    model, environment = load_model(args.model_dir, device=args.device, dtype=args.dtype)
    if args.checkpoint:
        _load_checkpoint(model, args.checkpoint)
    args.output.mkdir(parents=True, exist_ok=True)
    records = []
    with (args.output / "samples.jsonl").open("w", encoding="utf-8") as out:
        for i, row in enumerate(cases, 1):
            for sample in collect(model, tokenizer, cfg, row, lexicon):
                records.append(sample)
                print(json.dumps(sample, allow_nan=False), file=out)
            if i % 16 == 0 or i == len(cases):
                out.flush()
                print(f"Gate training {i}/{len(cases)}, {len(records)} dynamic decisions", flush=True)
    result = fit(records, cfg["initial_vocab_size"], lexicon, args.alpha)
    result.update(environment=environment, data=str(args.data), sha256=hashlib.sha256(source).hexdigest(),
                  checkpoint=str(args.checkpoint) if args.checkpoint else None,
                  tasks=dict(Counter(r["task"] for r in cases)), ids=[r["id"] for r in cases],
                  gains=dict(Counter(r["gain"] for r in records)))
    path = args.output / "model.json"
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(path, result["training"], flush=True)


if __name__ == "__main__":
    main()
