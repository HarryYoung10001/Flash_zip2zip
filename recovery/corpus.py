"""Build a deterministic, evaluation-first, disjoint set of tasks and mixed documents."""

import argparse
import ast
import builtins
import json
import re
from array import array
from collections import Counter
from itertools import batched, islice
from multiprocessing import get_context

import ahocorasick
import xxhash

from quality.data import _jsonl

from .corpus_verify import LOCK, ROOT, sha256, verification_manifest

EXCLUSIONS = ROOT / "eval/exclude.jsonl"
ULTRA = "HuggingFaceH4/ultrachat_200k"
STACK = "devngho/the-stack-llm-annotations-v2"
COUNT = 33000
WORD = re.compile(r"\w+|[+=^<>*/-]")
NUMBER = re.compile(r"\d+(?:[.,]\d+)*")
FENCE = re.compile(r"^```(?:python|py)?[ \t]*\r?\n(.*?)\n```", re.MULTILINE | re.IGNORECASE | re.DOTALL)
TURN = re.compile(r"<\|user\|>\s*(.*?)<\|end\|>", re.DOTALL)


def code_keys(source):
    """Ignore names, annotations and docstrings. Preserve operators and constants."""
    try:
        tree = ast.parse(source)
        for func in tree.body:
            if not isinstance(func, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            if ast.get_docstring(func) is not None:
                del func.body[0]
            if not func.body:
                continue
            renames = {}
            for node in ast.walk(func):
                field = (
                    "name"
                    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
                    else "arg"
                    if isinstance(node, ast.arg)
                    else "id"
                    if isinstance(node, ast.Name)
                    else None
                )
                if field:
                    name = getattr(node, field)
                    if name not in vars(builtins):
                        setattr(node, field, renames.setdefault(name, f"v{len(renames)}"))
                if isinstance(node, ast.arg):
                    node.annotation = None
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    node.returns = None
            yield xxhash.xxh3_128_digest(ast.dump(func).encode())
    except (SyntaxError, ValueError, RecursionError, MemoryError, OverflowError):
        return


def normalized(text):
    return " ".join(WORD.findall(NUMBER.sub(" NUM ", text.casefold())))


def trigrams(text):
    words = text.split()
    digest = xxhash.xxh3_64_intdigest
    return {digest((a + " " + b + " " + c).encode()) for a, b, c in zip(words, words[1:], words[2:])}


def signature(template, frequent):
    # Order is shared by all documents. Move common trigrams to the tail to
    # avoid very large postings lists for phrases like "what is the".
    values = trigrams(template)
    rare = values.difference(frequent)
    return array("Q", sorted(rare) + sorted(values - rare))


def prepare(uid, texts, codes, frequent, *, heldout=None, document=None):
    if heldout and document is not None and next(heldout.iter(" " + normalized(document) + " "), None):
        return "contained_eval"
    pending = []
    for text in texts:
        template = normalized(text)
        if not template:
            continue
        if heldout and document is None and next(heldout.iter(" " + template + " "), None):
            return "contained_eval"
        pending.append((xxhash.xxh3_128_digest(template.encode()), signature(template, frequent)))
    if not pending:
        return "empty"
    # Complete and Instruct may share one problem stem.
    stem = uid.rsplit("_", 1)[0] if uid.startswith("kod/") else uid
    return stem, {key for code in codes for key in code_keys(code)}, pending


def features(row, heldout, frequent):
    source = row["source"]
    if "text" in row:
        return prepare(row["id"], [row["text"]], [row.get("code", "")], frequent, heldout=heldout)
    text = row["answer"]
    turns = TURN.findall(text) if source == ULTRA else [text]
    if source == ULTRA and (not turns or len(turns) != text.count("<|user|>")):
        return "turn_parse"
    codes = FENCE.findall(text)
    if source == STACK or re.search(r"^def \w+\(", text, re.MULTILINE):
        codes.append(text)
    return prepare(row["id"], turns, codes, frequent, heldout=heldout, document=text)


class Seen:
    def __init__(self, frequent=()):
        self.templates = set()
        self.asts = set()
        self.ids = set()
        self.postings = {}
        self.grams = []
        self.heldout = ahocorasick.Automaton()
        self.frequent = frequent

    def near(self, grams):
        # Jaccard >= .8 implies at most floor(n / 5) missing grams in each
        # set. Whichever sorted prefix ends first must contribute at least
        # prefix_length - floor(n / 5) shared grams to the other prefix.
        n = len(grams)
        if not n:
            return False
        hits = Counter(idx for key in grams[: n // 4 + 1] for idx in self.postings.get(key, ()))
        lookup = None
        for idx, count in hits.items():
            old = self.grams[idx]
            m = len(old)
            if min(n, m) * 5 < max(n, m) * 4 or count <= min(n // 4 - n // 5, m // 4 - m // 5):
                continue
            if lookup is None:
                lookup = set(grams)
            if len(lookup.intersection(old)) * 9 >= (n + m) * 4:
                return True
        return False

    def add(self, record, *, evaluation=False, check_only=False):
        if isinstance(record, str):
            return record
        stem, asts, pending = record
        if not evaluation:
            if stem in self.ids:
                return "same_id"
            if not self.asts.isdisjoint(asts):
                return "ast"
            for key, grams in pending:
                if key in self.templates:
                    return "template"
                if self.near(grams):
                    return "near"
        if check_only:
            return None
        self.ids.add(stem)
        self.asts.update(asts)
        for key, grams in pending:
            self.templates.add(key)
            idx = len(self.grams)
            for word in grams[: len(grams) // 4 + 1]:
                self.postings.setdefault(word, []).append(idx)
            self.grams.append(grams)
        return None

    def exclude(self, rows):
        for row in rows:
            texts = [row["prompt"]]
            if row["code"]:
                for node in ast.parse(row["code"]).body:
                    if isinstance(node, ast.FunctionDef) and ast.get_docstring(node):
                        texts.append(ast.get_docstring(node))
            for text in texts:
                template = normalized(text)
                if template.count(" ") >= 5:
                    self.heldout.add_word(" " + template + " ", True)
            self.add(prepare(row["id"], texts, [row["code"]], self.frequent), evaluation=True)
        self.heldout.make_automaton()


def worker_init(heldout, frequent):
    global worker_filter
    worker_filter = heldout, frequent


def worker_batch(rows):
    return [(row, features(row, *worker_filter)) for row in rows]


def verified(domain):
    manifest = verification_manifest(domain)
    for i, (name, expected) in enumerate(sorted(manifest["shards"].items())):
        path = ROOT / f"{domain}-verified" / name
        if name != f"{i:04}.json" or sha256(path) != expected:
            raise ValueError(f"Corrupt or missing verification shard: {path}")
        yield from json.loads(path.read_text())["rows"]


def repaired():
    path = ROOT / "mix-repaired.jsonl"
    manifest = json.loads(path.with_suffix(".json").read_text())
    if sha256(path) != manifest["sha256"]:
        raise ValueError("Mixed corpus changed")
    with path.open() as fp:
        for line in fp:
            yield json.loads(line)


def write(pool, index, rows, domain, count=None):
    target = ROOT / f"{domain}.jsonl"
    temporary = target.with_suffix(".partial")
    stats = Counter()
    sources = Counter()
    with temporary.open("w") as out:
        batches = pool.imap(worker_batch, batched(rows, 128))
        for i, (row, record) in enumerate(item for batch in batches for item in batch):
            reason = index.add(record)
            stats[reason or "kept"] += 1
            if not reason:
                sources[row["source"]] += 1
                row.pop("text", None)
                row.pop("code", None)
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
            if i % 25000 == 0:
                print(domain, i, stats, flush=True)
                if domain == "mix":
                    out.flush()
                    progress = ROOT / "mix-progress.json"
                    tmp = progress.with_suffix(".tmp")
                    tmp.write_text(
                        json.dumps({"processed": i + 1, "kept": stats["kept"], "offset": out.tell()})
                    )
                    tmp.replace(progress)
            if stats["kept"] == count:
                break
    if count is not None and stats["kept"] < count:
        raise ValueError(
            f"Insufficient {domain} candidates: {stats}. Rerun corpus_verify with higher --count"
        )
    if target.exists() and sha256(target) != sha256(temporary):
        raise ValueError(f"Refusing to overwrite a different candidate set: {target}")
    temporary.replace(target)
    manifest = {
        "counts": stats,
        "sources": sources,
        "sha256": sha256(target),
        "exclusions_sha256": sha256(EXCLUSIONS),
    }
    print(domain, manifest, flush=True)
    (ROOT / f"{domain}-audit.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def build(through="mix", workers=8):
    heldout = _jsonl(EXCLUSIONS)
    if (
        len(heldout) != 4878
        or sha256(EXCLUSIONS) != json.loads((EXCLUSIONS.parent / "manifest.json").read_text())["exclusions"]
    ):
        raise ValueError("Incomplete or changed evaluation suite")
    samples = [row["prompt"] for row in heldout]
    for domain in ("math", "code"):
        samples.extend(row["text"] for row in islice(verified(domain), 4000))
    if through == "mix":
        samples.extend(row.get("text") or row["answer"] for row in islice(repaired(), 6000))
    counts = Counter(key for sample in samples for key in trigrams(normalized(sample)))
    index = Seen({key for key, freq in counts.items() if freq > 1})
    del counts
    index.exclude(heldout)
    manifest = {"datasets": LOCK, "heldout_count": len(heldout)}
    with get_context("fork").Pool(workers, worker_init, (index.heldout, index.frequent)) as pool:
        for domain in ("math", "code", "mix"):
            if domain == "mix":
                manifest[domain] = write(pool, index, repaired(), domain)
            else:
                manifest[domain] = write(pool, index, verified(domain), domain, COUNT)
            if through == domain:
                break
    if through == "mix":
        (ROOT / "corpus.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--through", choices=["math", "code", "mix"], default="mix")
    parser.add_argument("--workers", type=int, default=8)
    build(**vars(parser.parse_args()))
