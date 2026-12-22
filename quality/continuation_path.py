"""Score the five specific base tokens at answer ends without sampling."""
import torch

from . import data
from .continuation_intervention import forward
from .continuation_probe import CASES, ROOT, inputs
from .evaluation import EOS, atomic, base_ids, load, render
from .report import read_run

PATH = [13, 29954, 5428, 278, 740]


def prefixes(tok, cases):
    fixed = [base_ids(tok, row["prompt"]) for row in inputs(tok, cases, "box")]
    prompts = {r["id"]: base_ids(tok, render(tok, r["prompt"])) for r in cases}
    natural = []
    for r in read_run(ROOT.parent / "transfer/fresh/base"):
        ids = r["expanded_ids"]
        if "\nGiven the function" in r["text"]:
            at = next(i for i in range(len(ids)) if ids[i:i + len(PATH)] == PATH)
            natural.append(prompts[r["id"]] + ids[:at])
    return {"fixed": fixed, "observed": natural}


@torch.inference_mode()
def measure(lm, cfg, group):
    group = sorted(group, key=len)
    logits = []
    for start in range(0, len(group), 16):
        seqs = [prefix + PATH[:-1] for prefix in group[start:start + 16]]
        logits.append(forward(lm, cfg, seqs, len(PATH)).cpu())
    logits = torch.cat(logits)
    prob = logits.softmax(-1)
    path = torch.tensor(PATH)
    picks = prob[:, torch.arange(len(PATH)), path]
    top = logits.argmax(-1)
    return dict(n=len(group), most_likely=(top == path).sum(0).tolist(),
                all_greedy=(top == path).all(1).sum().item(),
                p_each=picks.mean(0).tolist(), p_path=picks.prod(1).mean().item(),
                p_stop=prob[:, 0, sorted(EOS)].sum(-1).mean().item(),
                p_phrase_given_nl=picks[:, 1:].prod(1).mean().item())


def main():
    cases = [r for r in data._jsonl(CASES) if r["task"] == "gsm8k"]
    results = {}
    for arm in ["R1", "R0"]:
        model, tok, cfg = load(arm, "cuda")
        lm = model if arm == "R0" else model.base_model
        assert tok.decode(PATH) == "\nGiven the function"
        for source, group in prefixes(tok, cases).items():
            key = f"{arm}-{source}"
            results[key] = measure(lm, cfg, group)
            print(key, results[key], flush=True)
        del lm, model
    atomic(ROOT / "path.json", results)


if __name__ == "__main__":
    main()
