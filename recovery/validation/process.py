"""Conservative local equation checks on the replayed OpenMathInstruct solutions."""

import ast
import random
import re
from collections import Counter
from functools import lru_cache
from operator import add, mul, pow, sub, truediv
from pathlib import Path

import numpy as np
import sympy as sp

from quality.training import digest, save_json, write_atomic
from recovery import windows as w

from .data import DATA, ROOT, read, write
from .units import COUNT, START, math_rows, spans

MATH = re.compile(r"\$\$.*?\$\$|\$[^$\n]+\$|\\\[.*?\\\]|\\\(.*?\\\)", re.DOTALL)
REL = re.compile(r"(<=|>=|=|<|>)")
OPS = {ast.Add: add, ast.Sub: sub, ast.Mult: mul, ast.Div: truediv, ast.Pow: pow}


@lru_cache(2048)
def expression(source):
    """Build exact SymPy terms from a bounded AST. Never execute dataset strings."""
    text = (
        source.strip()
        .replace(r"\cdot", "*")
        .replace(r"\times", "*")
        .replace(r"\div", "/")
        .replace("^", "**")
    )
    if len(text) > 96 or re.search(
        r"\d{10}|[a-zA-Z]{2}(?!rac)", text.replace(r"\frac", "")
    ):
        raise ValueError
    text = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"((\1)/(\2))", text)
    text = text.replace("{", "(").replace("}", ")")
    if not re.fullmatch(r"[\d. ()+*/a-zA-Z-]+", text) or re.search(
        r"\d[eE][+-]?\d", text
    ):
        raise ValueError
    text = re.sub(r"(?<=[0-9)])(?=[a-zA-Z(])", "*", text)
    tree = ast.parse(text, mode="eval")
    if len(list(ast.walk(tree))) > 42:
        raise ValueError

    def term(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return sp.Rational(ast.get_source_segment(text, node))
        if isinstance(node, ast.Name) and len(node.id) == 1:
            return sp.Symbol(node.id)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            return (
                -term(node.operand)
                if isinstance(node.op, ast.USub)
                else term(node.operand)
            )
        if isinstance(node, ast.BinOp) and type(node.op) in OPS:
            a, b = term(node.left), term(node.right)
            if isinstance(node.op, ast.Pow) and (
                not isinstance(node.right, ast.Constant)
                or not b.is_Integer
                or not 0 <= b <= 6
            ):
                raise ValueError
            if isinstance(node.op, ast.Div) and (not b.is_number or b == 0):
                raise ValueError
            return OPS[type(node.op)](a, b)
        raise ValueError

    value = term(tree.body)
    if len(value.free_symbols) > 2 or value.has(sp.zoo, sp.nan):
        raise ValueError
    return value


def parse(text):
    text = (
        text.strip()
        .strip("$")
        .removeprefix(r"\[")
        .removesuffix(r"\]")
        .removeprefix(r"\(")
        .removesuffix(r"\)")
    )
    text = text.strip().rstrip(",.").replace(r"\leq", "<=").replace(r"\geq", ">=")
    pieces = REL.split(text)
    if len(pieces) < 3 or len(pieces) > 11:
        return
    try:
        terms = [expression(s) for s in pieces[::2]]
    except (ValueError, TypeError, ArithmeticError, SyntaxError, RecursionError):
        return
    return terms, pieces[1::2]


def verify(parsed, values=None, previous=None):
    if not parsed:
        return "unknown"
    terms, ops = parsed
    for a, op, b in zip(terms, ops, terms[1:]):
        diff = a - b
        if diff.free_symbols and op == "=" and sp.expand(diff) == 0:
            continue
        if values:
            diff = diff.subs(values)
        if diff.free_symbols:
            if (
                op == "="
                and previous is not None
                and previous.free_symbols == diff.free_symbols
            ):
                ratio = sp.cancel(previous / diff)
                if ratio.is_number and ratio.is_finite and ratio != 0:
                    continue
            return "unknown"
        ok = {
            "=": diff == 0,
            ">": diff > 0,
            "<": diff < 0,
            ">=": diff >= 0,
            "<=": diff <= 0,
        }[op]
        if not ok:
            return "incorrect"
    return "correct"


def steps(row):
    facts = [p for m in MATH.finditer(row["prompt"]) if (p := parse(m[0]))]
    # Only explicit single variable assignments are used for substitution.
    values = {}
    for terms, ops in facts:
        if ops == ["="] and terms[0].is_Symbol and terms[1].is_number:
            values[terms[0]] = terms[1]
    ambiguous = {
        a
        for (terms, ops) in facts
        if ops == ["="]
        for a, b in [terms]
        if a in values and b.is_number and b != values[a]
    }
    facts = [
        p for p in facts if all(t.free_symbols.isdisjoint(ambiguous) for t in p[0])
    ]
    for a in ambiguous:
        del values[a]
    previous = None
    last = None
    for m in MATH.finditer(row["answer"]):
        parsed = parse(m[0])
        # Repeating an unsupported assertion does not establish it.
        label = verify(parsed, values, previous if parsed != last else None)
        previous = None
        last = parsed
        if parsed:
            terms, ops = parsed
            if ops == ["="]:
                a, b = terms
                if a.is_Symbol and b.is_number and label == "unknown":
                    # Back-substitute a claimed solution into stated constraints.
                    checks = [
                        verify(p, {**values, a: b})
                        for p in facts
                        if any(a in x.free_symbols for x in p[0])
                    ]
                    related = [
                        p
                        for p in facts
                        if p[1] == ["="] and any(a in t.free_symbols for t in p[0])
                    ]
                    if len(related) > 1:
                        label = "unknown"
                    elif "incorrect" in checks:
                        label = "incorrect"
                    elif (
                        checks
                        and all(x == "correct" for x in checks)
                        and any(
                            p[1] == ["="] and any(a in x.free_symbols for x in p[0])
                            for p in facts
                        )
                    ):
                        label = "correct"
                if label != "incorrect":
                    previous = a - b
        yield {
            "id": row["id"],
            "start": m.start(),
            "end": m.end(),
            "text": m[0],
            "label": label,
        }


def corrupt(text, seed):
    # Keep only unconditional true equations and unambiguous false variants.
    if verify(parse(text)) != "correct" or "=" not in text:
        return
    indices = [i for i, ch in enumerate(text) if ch in "0123456789+-*"]
    random.Random(seed).shuffle(indices)
    for i in indices:
        ch = text[i]
        wrong = (
            str((int(ch) + 1) % 10)
            if ch.isdigit()
            else {"+": "-", "-": "+", "*": "+"}[ch]
        )
        modified = text[:i] + wrong + text[i + 1 :]
        if verify(parse(modified)) == "incorrect":
            return modified


def repair(row, records, seed):
    for r in records:
        if r["label"] != "correct":
            continue
        error = corrupt(r["text"], seed)
        if error is None:
            continue
        prompt = (
            row["prompt"]
            + row["answer"][: r["start"]]
            + error
            + "\nThat step is incorrect. Correction:\n"
        )
        sample = dict(row, prompt=prompt, answer=row["answer"][r["start"] :])
        try:
            encoded = w.encode_task(sample)
        except ValueError:
            continue
        return encoded, {
            "id": row["id"],
            "error": error,
            "correct": r["text"],
            "prompt": prompt,
            "answer": sample["answer"],
        }


def prepare():
    rows = math_rows()
    windows = w.Windows(ROOT, "E2")
    weights = np.ones((COUNT, 2, w.WIDTH), dtype=np.uint8)
    corrections = {}
    labels = []
    stats = Counter()
    repairs = []
    for i, row in enumerate(rows):
        records = list(steps(row))
        labels.extend(records)
        stats.update(r["label"] for r in records)
        valid, lo, hi = spans(windows.read("math", START + i))
        offsets = (
            w.tokenizer()
            .encode(row["prompt"] + row["answer"], add_special_tokens=False)
            .offsets
        )
        start = np.array([offsets[j][0] for j in lo]) - len(row["prompt"])
        end = np.array([offsets[j - 1][1] for j in hi]) - len(row["prompt"])
        good = [r for r in records if r["label"] == "correct"]
        stats["units"] += len(valid)
        for j, selected in enumerate(
            (good, random.Random(42 + i).sample(records, len(good)))
        ):
            for r in selected:
                weights[i, j, valid[(end > r["start"]) & (start < r["end"])]] = 2
        if i % 2 == 0 or str(i - 1) not in corrections:
            result = repair(row, good, 42 + i)
            if result:
                corrections[str(i)], item = result
                repairs.append(dict(item, index=START + i))
    write(DATA / "process-labels.jsonl", labels)
    write(DATA / "repairs.jsonl", repairs)
    # Retain the original seed-42 audit draw after fixing errors exposed by review.
    audit = read(Path(__file__).with_name("process-audit.lock.json"))
    lookup = {(r["id"], r["start"]): r for r in labels}
    sample = [lookup[tuple(k)] for k in audit["keys"]]
    if digest([r["text"] for r in sample]) != audit["text_digest"]:
        raise ValueError("Process audit sample changed")
    save_json(DATA / "audit.json", **audit, revised=Counter(r["label"] for r in sample))
    write(DATA / "audit-sample.jsonl", sample)

    def save(path):
        with path.open("wb") as f:
            np.savez_compressed(f, weights=weights, **corrections)

    write_atomic(DATA / "process.npz", save)
    save_json(
        DATA / "process-summary.json",
        counts=stats,
        correct_units=int((weights[:, 0] == 2).sum()),
        random_units=int((weights[:, 1] == 2).sum()),
        repairs=len(repairs),
        steps=len(labels),
    )


if __name__ == "__main__":
    prepare()
