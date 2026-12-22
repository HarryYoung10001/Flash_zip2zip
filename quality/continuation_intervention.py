"""Paired single-label training intervention on verified NuminaMath boundaries."""
import argparse
import json
import random

import torch
from torch.nn import functional as F

from . import data
from .continuation_probe import CASES, ROOT, inputs, probe
from .evaluation import EOS, atomic, base_ids, fingerprint, load, pad_left, render

WINDOW = 32
SEED = 42


def examples(tok, pairs, count):
    selected = []
    for pair in pairs:
        # One continuous plain-text prefix. Retain exactly the same model inputs
        # across conditions, including the original first token of question two.
        first = base_ids(tok, pair["first"])
        full = base_ids(tok, pair["first"] + "\n" + pair["second"])
        if not (WINDOW < len(first) <= 384 and len(full) > len(first) + WINDOW):
            continue
        if full[:len(first) + 1] != first + [13] or any(i in EOS for i in full):
            continue
        selected.append([tok.bos_token_id] + full[:len(first) + 1 + WINDOW])
        if len(selected) == count:
            break
    if len(selected) != count:
        raise ValueError(f"Insufficient verified pairs ({len(selected)}/{count})")
    random.Random(SEED).shuffle(selected)
    return selected


def forward(lm, cfg, batch, length):
    ids, mask = pad_left(batch, cfg["pad_token_id"], "cuda")
    emb = F.embedding(ids, lm.get_input_embeddings().weight[:cfg["initial_vocab_size"]])
    pos = mask.cumsum(-1).sub(1).clamp_min(0)
    hidden = lm.model(inputs_embeds=emb, position_ids=pos, attention_mask=mask,
                      use_cache=False).last_hidden_state[:, -length:]
    head = lm.get_output_embeddings()
    return F.linear(hidden, head.weight[:cfg["initial_vocab_size"]], head.bias).float()


def train(lm, cfg, rows, label, batch_size):
    from peft import LoraConfig, inject_adapter_in_model

    torch.manual_seed(SEED)
    params = LoraConfig(r=8, lora_alpha=16, lora_dropout=0., target_modules=["qkv_proj", "o_proj"])
    inject_adapter_in_model(params, lm.model)
    lm.model.train()
    weights = [p for p in lm.model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(weights, lr=1e-4, weight_decay=0.)
    steps = []
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        opt.zero_grad(set_to_none=True)
        width = WINDOW * 2 + 1
        logits = forward(lm, cfg, [row[:-1] for row in batch], width)
        targets = torch.tensor([row[-width:] for row in batch], device="cuda")
        assert (targets[:, WINDOW] == 13).all()
        targets[:, WINDOW] = label
        loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(weights, 1., error_if_nonfinite=True)
        opt.step()
        steps.append(loss.item())
    lm.eval()
    return steps


@torch.inference_mode()
def check(lm, tok, cfg, cases):
    # Check whether a shift to stopping applies even inside a derivation.
    batches = {"start": [], "mid": [], "after_newline": []}
    for case, row in zip(sorted(cases, key=lambda r: r["id"]),
                         sorted(inputs(tok, cases, "box"), key=lambda r: r["id"]), strict=True):
        q = render(tok, case["prompt"])
        middle = case["answer"].split("\n", 1)[0]
        batches["start"].append(base_ids(tok, q))
        batches["mid"].append(base_ids(tok, q + middle))
        batches["after_newline"].append(base_ids(tok, row["prompt"]) + [13])
    summary = {}
    for name, group in batches.items():
        choices = []
        group.sort(key=len)
        for start in range(0, len(group), 16):
            logits = forward(lm, cfg, group[start:start + 16], 1)
            choices.extend(logits[:, 0].argmax(-1).tolist())
        summary[name] = dict(n=len(choices), eos=sum(v in EOS for v in choices),
                             g=choices.count(29954), nl=choices.count(13))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=["R0", "R1"])
    parser.add_argument("condition", choices=["original", "newline", "eos"])
    parser.add_argument("--train", type=int, default=256)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--limit", type=int, default=128)
    args = parser.parse_args()
    cases = [r for r in data._jsonl(CASES) if r["task"] == "gsm8k"][:args.limit]
    model, tok, cfg = load(args.arm, "cuda")
    lm = model if args.arm == "R0" else model.base_model
    lm.requires_grad_(False)
    pairs = data._jsonl(ROOT / "boundaries/pairs.jsonl")
    rows = examples(tok, pairs, args.train)
    out = dict(settings=vars(args), train_digest=fingerprint(rows), test_digest=fingerprint(cases))
    if args.condition != "original":
        target = tok.eos_token_id if args.condition == "eos" else 13
        out["loss"] = train(lm, cfg, rows, target, args.batch)
        print(args.arm, args.condition, "loss", out["loss"][0], out["loss"][-1], flush=True)
    out["checks"] = check(lm, tok, cfg, cases)
    out["box"], out["rows"] = probe(model, tok, cfg, args.arm, inputs(tok, cases, "box"))
    print(args.arm, args.condition, out["checks"], out["box"], flush=True)
    atomic(ROOT / "intervention" / f"{args.arm}-{args.condition}.json", out)


if __name__ == "__main__":
    main()
