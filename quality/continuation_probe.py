"""Greedy counterfactuals at a fixed GSM8K answer boundary. No answer stops."""
import argparse
from collections import Counter
from pathlib import Path

from . import data
from .alternatives import Options
from .blend import blend_backbone
from .evaluation import EOS, PHI, atomic, generate, load, render

ROOT = Path("outputs/continuation_cause")
CASES = Path("data/quality/transfer/fresh.jsonl")


def ending(answer, style):
    body, num = answer.rsplit("####", 1)
    num = num.strip()
    box = "\\boxed{" + num + "}"
    text = {"hash": "#### " + num, "number": num, "math": "$" + num + "$.",
            "bare_box": box, "box": "$" + box + "$.", "final": "Final answer: " + num}
    return body + text[style]


def inputs(tok, cases, style, demonstration=None):
    turns = []
    if demonstration:
        train = data._jsonl(data.resource("gsm8k-train.jsonl", offline=True))
        for i, example in enumerate(train[:2]):
            demo = data._math(example, "train", i)
            if demo["id"] in {case["id"] for case in cases}:
                raise ValueError("Demonstration overlaps the probe")
            turns.extend([{"role": "user", "content": demo["prompt"]},
                          {"role": "assistant", "content": ending(demo["answer"], demonstration)}])
    rows = []
    for case in cases:
        query = render(tok, case["prompt"])
        if turns:
            query = tok.apply_chat_template(turns + [{"role": "user", "content": case["prompt"]}],
                                            tokenize=False, add_generation_prompt=True)
        rows.append(dict(id=case["id"], task="gsm8k", template=False,
                         prompt=query + ending(case["answer"], style)))
    return sorted(rows, key=lambda r: len(r["prompt"]))


def probe(model, tok, cfg, arm, examples, batch_size=16):
    rows = []
    for start in range(0, len(examples), batch_size):
        for r in generate(model, tok, cfg, examples[start:start + batch_size], arm, 12, compact=False):
            ids = r["expanded_ids"]
            rows.append(dict(id=r["id"], prompt_hash=r["prompt_hash"], ids=ids, text=r["text"],
                             stop=not r["truncated"], given="Given the function" in r["text"]))
    summary = dict(n=len(rows), first_eos=sum(r["ids"][0] in EOS for r in rows),
                   first_nl=sum(r["ids"][0] == 13 for r in rows),
                   stop=sum(r["stop"] for r in rows), given=sum(r["given"] for r in rows),
                   top=Counter(r["text"][:18] for r in rows).most_common(4))
    return summary, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "probe")
    parser.add_argument("--cases", type=Path, default=CASES)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    cases = [r for r in data._jsonl(args.cases) if r["task"] == "gsm8k"][:args.limit]
    model, tok, cfg = load("R1", "cuda")
    controls = [("box", None), ("hash", None)]
    format_tests = controls + [("math", None), ("bare_box", None), ("number", None),
                               ("final", None), ("box", "box"), ("box", "hash")]
    summary = {}
    def run(name, arm, styles):
        for style, demo in styles:
            key = f"{name}-{style}-demo_{demo or 'none'}"
            examples = inputs(tok, cases, style, demo)
            result, rows = probe(model, tok, cfg, arm, examples)
            print(key, result, flush=True)
            summary[key] = result
            atomic(args.output / f"{key}.json", rows)
            atomic(args.output / "summary.json", summary)

    run("zip", "R1", format_tests)
    run("compressed", "R2", [("box", None), ("math", None), ("box", "box"), ("box", "hash")])
    backbone = model.base_model
    original_rotary = backbone.model.rotary_emb
    original_scaling = backbone.config.rope_scaling
    Options(phi_rope=True).configure(model, PHI)
    run("zip_phi_rope", "R1", controls)
    blend_backbone(model, PHI, 1)
    run("phi_phi_rope", "R1", controls)
    backbone.config.rope_scaling = original_scaling
    backbone.model.rotary_emb = original_rotary
    run("phi_zip_rope", "R1", controls)


if __name__ == "__main__":
    main()
