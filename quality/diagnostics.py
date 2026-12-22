"""Compare Zip2Zip++ and the original Phi on aligned development prefixes.

KL and top-1 use the total probability of each possible first base ID.
Greedy metrics use the expansion of the single most likely output unit.
All groups reuse the same R0 teacher cache, with one site per reference
unit and no site for the terminal <|end|>.
"""

import argparse
import hashlib
import io
import json
import keyword
import os
import re
import tokenize
from collections import Counter, defaultdict
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import AutoTokenizer

from quality import gate, training
from runtime.request_state_setup import DEFAULT_MODEL_DIR, load_model
from tokenization.run_model_eval import render


def _regions(tokenizer, row, ids, prompt_size):
    """Map character ranges to answer-relative base token indices."""
    prompt = render(tokenizer, row["prompt"])
    answer = row["answer"]
    encoded = tokenizer(prompt + answer + "<|end|>", add_special_tokens=False,
                        return_offsets_mapping=True)
    if encoded.input_ids != ids:
        raise ValueError(f'{row["id"]}: token offsets are not aligned with the teacher')
    offsets = [(a-len(prompt), b-len(prompt))
               for a, b in encoded.offset_mapping[prompt_size:-1]]
    labels = [set() for _ in offsets]

    def mark(lo, hi, label, radius=0):
        for i, (a, b) in enumerate(offsets):
            if a < hi and b > lo:
                for j in range(max(0, i-radius), min(len(labels), i+radius+1)):
                    labels[j].add(label)

    if row["task"] == "gsm8k":
        for match in re.finditer(r"[+*/^=%×÷−-]", answer):
            mark(*match.span(), "math_operator", radius=1)
    elif row["task"] == "mbpp":
        for match in re.finditer(r"(?m)^[ \t]+(?=\S)", answer):
            mark(*match.span(), "indentation")
        lines = [0] + [m.end() for m in re.finditer("\n", answer)]
        for token in tokenize.generate_tokens(io.StringIO(answer).readline):
            if token.type == tokenize.NAME and not keyword.iskeyword(token.string):
                line, start = token.start
                mark(lines[line-1] + start, lines[line-1] + token.end[1], "identifier")
    return labels


def _measure(logits, teacher, base, book, offsets, answer, labels):
    """Count local greedy errors and compare distributions on the same sites."""
    # Exclude the last prediction site, whose target is the chat delimiter.
    if offsets[-1] != len(answer)-1 or len(teacher) != len(offsets) or len(logits) != len(offsets):
        raise ValueError("Teacher and student prediction sites differ")
    first = torch.tensor([book[base+i][0] for i in range(len(book))],
                         device=logits.device, dtype=torch.long)
    student = training.grouped_log_probs(logits[:-1].float(), first)
    target = teacher[:-1].to(device=student.device, dtype=torch.float32).log_softmax(-1)
    kl = (target.exp() * (target - student)).sum(-1)
    choices = torch.stack((target.argmax(-1), student.argmax(-1), logits[:-1].argmax(-1)), dim=1)
    counts = defaultdict(Counter)
    for pos, end, divergence, (t, s, unit) in zip(
            offsets[:-1], offsets[1:], kl.tolist(), choices.tolist(), strict=True):
        greedy = book[unit] if unit >= base else [unit]
        gold = answer[pos]
        match = greedy[0] == gold
        totals = dict(sites=1, kl=divergence, top1_agreement=int(t == s),
                      teacher_accuracy=int(t == gold), student_accuracy=int(s == gold),
                      greedy_first_accuracy=int(match),
                      greedy_span_errors=int(greedy != answer[pos:pos+len(greedy)]))
        buckets = [("overall", ""), ("by_span", end-pos), ("by_predicted_span", len(greedy))]
        buckets.extend(("regions", r) for r in labels[pos])
        for bucket in buckets:
            counts[bucket].update(totals)
        # Compare every emitted ID to the reference continuation, even when
        # the greedy unit and the aligned reference unit have different widths.
        for i, token in enumerate(greedy):
            j = pos + i
            wrong = j >= len(labels) or token != answer[j]
            failures = dict(emitted=1, errors=int(wrong), with_correct_first=int(match),
                            errors_given_correct_first=int(match and wrong))
            counts["offsets", i+1].update(failures)
            for r in labels[j] if j < len(labels) else ():
                counts["regions", r].update(failures)
    return counts


def _summary(counts):
    def normalize(bucket):
        values = dict(bucket)
        if n := bucket["sites"]:
            for key in ("kl", "top1_agreement", "teacher_accuracy",
                        "student_accuracy", "greedy_first_accuracy"):
                values[key] /= n
            values["greedy_span_error_rate"] = bucket["greedy_span_errors"] / n
        if n := bucket["emitted"]:
            values["error_rate"] = bucket["errors"] / n
            good = bucket["with_correct_first"]
            values["error_rate_given_correct_first"] = (
                bucket["errors_given_correct_first"] / good if good else None)
        return values

    result = normalize(counts["overall", ""])
    for kind in ("by_span", "by_predicted_span", "offsets", "regions"):
        result[kind] = {str(k): normalize(v) for (group, k), v in sorted(counts.items())
                        if group == kind}
    return result


@torch.inference_mode()
def evaluate(args, cfg, data):
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True, use_fast=True)
    model, env = load_model(args.model_dir, device=args.device, dtype="bfloat16")
    if args.checkpoint:
        gate._load_checkpoint(model, args.checkpoint)
    source = args.data.read_bytes()
    rows = [json.loads(line) for line in source.splitlines() if line.strip()][:args.limit]
    totals, tasks, results = defaultdict(Counter), defaultdict(lambda: defaultdict(Counter)), []
    for idx, (sample, row) in enumerate(zip(data, rows, strict=True), 1):
        prompt, pre, answer = gate._encode(tokenizer, cfg, row)
        gold, offsets, sizes, book = gate._path(cfg, pre, answer)
        sites = [len(prompt) + offset - 1 for offset in offsets]
        if (prompt + answer != sample.ids or sample.id != row["id"] or gold != sample.gold
                or sizes != sample.sizes or sites != sample.sites):
            raise ValueError(f"{sample.id}: teacher and student paths differ")
        labels = _regions(tokenizer, row, sample.ids, len(prompt))
        with safe_open(training.cache_path(args, sample), framework="pt", device="cpu") as f:
            teacher = f.get_tensor("logits")
        logits, _ = gate._forward(model, cfg, pre, gold, sizes, book, cache=False)
        counts = _measure(logits, teacher, cfg["initial_vocab_size"], book, offsets, answer, labels)
        for key, values in counts.items():
            totals[key].update(values)
            tasks[sample.task][key].update(values)
        results.append(dict(id=sample.id, task=sample.task, **_summary(counts)))
        if idx % 20 == 0 or idx == len(data):
            print(f"Diagnostics {args.name} {idx}/{len(data)}", flush=True)
    path = args.output / args.name
    training.write_atomic(path.with_suffix(".jsonl"), lambda tmp: tmp.write_text(
        "".join(json.dumps(item, allow_nan=False) + "\n" for item in results)))
    summary = _summary(totals)
    training.save_json(
        path.with_suffix(".json"), name=args.name, environment=env,
        data=str(args.data), sha256=hashlib.sha256(source).hexdigest(), samples=len(data),
        checkpoint=str(args.checkpoint) if args.checkpoint else None,
        teacher=str(args.phi_dir.resolve()), temperature=1.0,
        definitions=dict(
            sites="Reachable reference unit starts, terminal delimiter excluded",
            kl="Mean KL(Phi || student) in nats, student marginalized by first ID",
            top1_agreement="Teacher vs marginalized student next-base argmax",
            by_span="Reference unit width in base IDs",
            by_predicted_span="Greedy unit width in base IDs",
            offsets="One-based greedy expansion offsets compared with the reference continuation",
            regions="Sites count unit starts. Emitted counts all greedy expansion IDs, including tails",
            math_operator="Operator in +*/^=%×÷−- or one neighboring base ID",
            identifier="Python NAME token excluding keywords",
            indentation="Leading spaces or tabs on nonempty code lines"),
        overall=summary, tasks={task: _summary(counts) for task, counts in tasks.items()})
    print(args.name, {k: v for k, v in summary.items() if not isinstance(v, dict)}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/quality/splits/dev.jsonl"))
    parser.add_argument("--output", type=Path, default=Path("outputs/quality/diagnostics"))
    parser.add_argument("--name", default="R2")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--cache-only", action="store_true")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--phi-dir", type=Path, default=Path(os.environ.get("PHI_MODEL_DIR") or training.PHI))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-length", type=int, default=1024)
    args = parser.parse_args()
    if not re.fullmatch("[A-Za-z0-9_-]+", args.name):
        parser.error("Name must use letters, numbers, underscores or dashes")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    args.teacher = "R0"
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    cfg, data = training.samples(args)
    training.cache(args, cfg, data)
    if not args.cache_only:
        evaluate(args, cfg, data)


if __name__ == "__main__":
    main()
