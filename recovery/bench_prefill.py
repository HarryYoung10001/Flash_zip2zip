"""Isolate the first observed E3 refill disagreement before any KV merge."""

import argparse
from pathlib import Path

import torch

from quality import evaluation
from quality.packed import Packed
from recovery import eval_data, evaluate
from recovery import model as recovery_model
from recovery.bench_balanced import reference
from recovery.longrope.jobs import OUT
from recovery.longrope.matrix import resolve
from recovery.validation.rope import configure


@torch.inference_mode()
def prefill(model, cfg, prompts, width, index):
    # All rows have independent tables. Use the same left padding and
    # forward as generate(), with neither decode steps nor cache reordering.
    pad = cfg["pad_token_id"]
    device = model.base_model.get_input_embeddings().weight.device
    inputs = [[pad] * (width - len(row)) + row for row in prompts]
    lengths = torch.tensor([len(p) for p in prompts], device=device)
    mask = (torch.arange(width, device=device) >= width - lengths[:, None]).long()
    packed = Packed(model, cfg, prompts, 1024)
    logits, _ = packed.step(inputs, mask, None, True)
    return logits[index].cpu().float()


def run(output, device):
    if output.exists():
        raise FileExistsError(output)
    spec = resolve(OUT / "42/C", "E3")
    cases = [r for r in evaluate.cases() if r["task"] == "math500"][:64]
    settings, old = reference("math500", cases, spec)
    lengths = [r["output_units"] for r in old["refill"][:32]]
    cutoff = sorted(lengths)[15]
    incoming = sum(n <= cutoff for n in lengths)
    index = next(
        i
        for i in range(incoming)
        if old["static"][32 + i]["emitted_ids"][0]
        != old["refill"][32 + i]["emitted_ids"][0]
    )
    target = cases[32 + index]
    model = recovery_model.load_candidate(spec.path, device)
    configure(model.base_model, spec.rope)
    tok, cfg = eval_data.tokenizer_config()
    codec = evaluation.set_arm(model, cfg, "trim")
    prompts = [evaluation.base_ids(tok, x["prompt"]) for x in cases[32:]]
    for prompt, case in zip(prompts, cases[32:], strict=True):
        if evaluation.fingerprint(prompt) != case["prompt_hash"]:
            raise ValueError("Prompt drift")
    units = [codec.encode(x)[0] for x in prompts]
    full = max(map(len, units))
    short = max(map(len, units[:incoming]))
    results = []
    first = None
    for n, width in [(32, full), (incoming, short), (incoming, full), (32, full)]:
        logits = prefill(model, cfg, units[:n], width, index)
        if first is None:
            first = logits
        valid = torch.isfinite(logits)
        if not valid.equal(torch.isfinite(first)):
            raise ValueError("Active vocabulary changed")
        top, ids = logits.topk(5)
        results.append(
            {
                "batch": n,
                "width": width,
                "winner": int(logits.argmax()),
                "top_ids": ids.tolist(),
                "top_logits": top.tolist(),
                "margin": float(top[0] - top[1]),
                "max_abs_delta": float((first[valid] - logits[valid]).abs().max()),
            }
        )
    expected = [old[m][32 + index]["emitted_ids"][0] for m in ("static", "refill")]
    result = {
        "device": torch.cuda.get_device_name() if device == "cuda" else device,
        "case": target["id"],
        "prompt_hash": target["prompt_hash"],
        "settings": settings,
        "expected": expected,
        "reproduced": [r["winner"] for r in results[:2]] == expected,
        "observations": results,
    }
    evaluation.atomic(output, result)
    print(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    run(**vars(parser.parse_args()))
