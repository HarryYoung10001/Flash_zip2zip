"""Penalties applied before greedy choice. Generation budgets and stop rules stay fixed."""

import random
import re
from copy import copy

import torch

from quality.evaluation import fingerprint


def repetition(ids):
    grams = list(zip(*(ids[i:] for i in range(16))))
    return 1 - len(set(grams)) / len(grams) if grams else 0.0


def cycle(ids):
    for n in range(16, min(64, len(ids) // 3) + 1):
        if ids[-n:] == ids[-2 * n : -n] == ids[-3 * n : -2 * n]:
            return ids[-n:]


class Penalty:
    def __init__(self, policy, strength, tok, cfg, batch, probability=0.0):
        self.policy = policy
        self.strength = strength
        self.tok = tok
        self.base = cfg["initial_vocab_size"]
        self.protected = set(tok.all_special_ids)
        self.rng = [random.Random(fingerprint([42, r["id"]])) for r in batch]
        self.rate = probability
        self.stats = [{"interventions": 0, "eligible": 0} for _ in batch]
        self.pieces = {}

    def select_rows(self, keep):
        # Share the original per-request RNGs and counters. The caller reads
        # stats on the original object in input order after generation.
        view = copy(self)
        view.rng = [self.rng[i] for i in keep]
        view.stats = [self.stats[i] for i in keep]
        return view

    def safe(self, span):
        key = tuple(span)
        if key not in self.pieces:
            text = self.tok.decode(span, skip_special_tokens=False)
            self.pieces[key] = not (
                self.protected.intersection(span)
                or not text.strip()
                or re.fullmatch(
                    r"[\s{}()\[\]$^_&+*/=,.:;\\-]+|\s*\\(?:begin|end|left|right|frac|sqrt)\b.*",
                    text,
                )
            )
        return self.pieces[key]

    def __call__(self, logits, prompts, emitted, expanded, pending, rust):
        logits = logits.float()
        if self.policy == "standard":
            for i, active in enumerate(pending):
                if active:
                    ids = list(set(prompts[i] + emitted[i]))
                    values = logits[i, ids]
                    logits[i, ids] = torch.where(values < 0, values * 1.1, values / 1.1)
            return logits
        winners = logits.argmax(-1).tolist()
        books = None
        for i, u in enumerate(winners):
            if not pending[i]:
                continue
            span = rust.get_subtokens(u, i) if rust else [u]
            eligible = self.safe(span)
            self.stats[i]["eligible"] += int(eligible)
            if self.policy == "random":
                if eligible and self.rng[i].random() < self.rate:
                    logits[i, u] -= self.strength
                    self.stats[i]["interventions"] += 1
                continue
            loop = cycle(expanded[i])
            if not loop:
                continue
            if books is None and rust:
                books = rust.get_codebooks()
            block = [loop[0]] if self.safe([loop[0]]) else []
            if books:
                block.extend(
                    int(k)
                    for k, v in books[i].to_dict().items()
                    if list(v) == loop[: len(v)] and self.safe(list(v))
                )
            if block:
                logits[i, block] -= self.strength
                self.stats[i]["interventions"] += int(u in block)
        return logits
