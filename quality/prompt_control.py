"""Post hoc prompt sensitivity check. Only run on development, outside selection."""
import argparse
import json
from pathlib import Path

from transformers import AutoTokenizer

from quality import data, report
from quality.evaluation import run
from quality.run import Policy, digest, verify_selection
from runtime.request_state_setup import DEFAULT_MODEL_DIR


def add_examples(tok, rows):
    """Add the fixed two-example dialogue to already formatted math questions."""
    examples = data._jsonl(data.resource("gsm8k-train.jsonl", offline=True))[:2]
    messages = []
    for i, example in enumerate(examples):
        case = data._math(example, "train", i)
        if any(case["id"] == r["id"] for r in rows):
            raise ValueError("Example reused as an evaluation sample")
        messages += [{"role": "user", "content": case["prompt"]}, {"role": "assistant", "content": case["answer"]}]
    for r in rows:
        r["prompt"] = tok.apply_chat_template(messages + [{"role": "user", "content": r["prompt"]}],
                                              tokenize=False, add_generation_prompt=True)
        r["template"] = False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=data.DATA / "splits/dev.jsonl")
    parser.add_argument("--root", type=Path, default=Path("outputs/quality"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--policy", choices=("R2", "candidate"), default="R2")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("Batch size must be positive")
    if digest(args.data) != json.loads(Path(__file__).with_name("splits.lock.json").read_text())["dev"]["sha256"]:
        parser.error("Use the locked development set")
    suffix = "" if args.policy == "R2" else "-candidate"
    dest = args.output or args.root / "control" / f"two-shot-b{args.batch_size}{suffix}"
    policy = Policy("R2")
    if args.policy == "candidate":
        selection = json.loads((args.root / "selection.json").read_text())
        policy = Policy(**selection["candidate"])
        verify_selection(args.root, selection)
    tok = AutoTokenizer.from_pretrained(DEFAULT_MODEL_DIR, local_files_only=True)
    rows = [r for r in data._jsonl(args.data) if r["task"] == "gsm8k"]
    add_examples(tok, rows)
    dest.mkdir(exist_ok=True, parents=True)
    src = dest / "prompts.jsonl"
    prompts = "".join(json.dumps(r) + "\n" for r in rows)
    if src.exists() and src.read_text() != prompts:
        raise ValueError("Control prompts changed, use a new output directory")
    src.write_text(prompts)
    run(argparse.Namespace(data=src, output=dest, batch_size=args.batch_size, budget=512,
                           arm=policy.mode or policy.arm, device=args.device,
                           checkpoint=policy.weights(args.root)[1] if policy.epoch else None, backend="sdpa",
                           gate=args.root / "gate/model.json" if policy.mode == "C2" else None,
                           threshold=policy.threshold, shard=0, shards=1, journal=True,
                           limit=None, score_only=False, generate_only=False))
    by_id = {x["id"]: x for x in rows}
    results = report.read_run(dest, by_id)
    info = dict(examples=[0, 1], policy=args.policy, batch_size=args.batch_size, purpose="post hoc, no selection",
                metrics=report.summarize(results), markers=report.marked_summary(results, by_id))
    report.save(dest / "summary.json", info)
    print(info)


if __name__ == "__main__":
    main()
