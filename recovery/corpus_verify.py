"""Fetch the pinned external shards and validate candidate solutions in source order."""

import argparse
import ast
import hashlib
import json
import os
import shutil
from collections import Counter
from functools import cache
from http.client import IncompleteRead
from importlib.metadata import version
from itertools import islice, zip_longest
from multiprocessing import get_context
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

import pyarrow.parquet as pq

from quality import data
from runtime.request_state_setup import DEFAULT_MODEL_DIR

ROOT = Path("data/recovery")
CODE = "KodCode/KodCode-V1"
MATH = "nvidia/OpenMathInstruct-2"
LOCK = json.loads(Path(__file__).with_name("corpus.lock.json").read_text())
END = "<|end|>"


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def shards(repo):
    pin = LOCK[repo]
    for filename, expected in pin["shards"].items():
        path = ROOT / "sources" / Path(filename).name
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            url = f"https://huggingface.co/datasets/{repo}/resolve/{pin['revision']}/{filename}"
            tmp = path.with_suffix(".download")
            for endpoint in (url, url + "?download=true"):
                try:
                    with urlopen(endpoint, timeout=120) as response, tmp.open("wb") as fp:
                        shutil.copyfileobj(response, fp)
                    if sha256(tmp) == expected:
                        break
                except (IncompleteRead, URLError, TimeoutError):
                    continue
            else:
                raise ValueError(f"Bad download: {url}")
            tmp.replace(path)
        if sha256(path) != expected:
            raise ValueError(f"Unexpected digest: {path}")
        yield path


def example(uid, source, question, answer, *, prefix="", **metadata):
    if any(marker in question + prefix + answer for marker in ("<|", "<s>", "</s>")):
        return "control_string"
    prompt = f"<|user|>\n{question}{END}\n<|assistant|>\n{prefix}"
    return dict(id=uid, source=source, prompt=prompt, answer=answer + END, **metadata)


def contains_yield(node):
    # Calling a generator returns an iterator without running its assertions.
    # A nested generator used to produce test inputs is safe to keep.
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
        return False
    return isinstance(node, (ast.Yield, ast.YieldFrom)) or any(
        contains_yield(child) for child in ast.iter_child_nodes(node)
    )


def adapt_tests(text, entry):
    """Only support simple, fixture-free tests. Never silently drop a test or assertion."""
    tree = ast.parse(text)
    names = []
    imported = False
    keep = []
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.module == "solution":
            if len(node.names) != 1 or node.names[0].name != entry or node.names[0].asname:
                return None
            imported = True
            continue
        if isinstance(node, ast.Import) and len(node.names) == 1 and node.names[0].name == "pytest":
            # KodCode sometimes supplies an unused import even without pytest features.
            continue
        if isinstance(node, ast.FunctionDef) and node.name.startswith("test_"):
            if node.decorator_list or ast.unparse(node.args) or node.name in names:
                return None
            if any(contains_yield(n) for n in node.body):
                return None
            if not any(isinstance(n, ast.Assert) for n in node.body):
                return None
            if not any(
                isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == entry
                for n in ast.walk(node)
            ):
                return None
            names.append(node.name)
        elif not isinstance(node, (ast.ImportFrom, ast.Import)):
            return None
        keep.append(node)
    if not imported or len(names) < 2:
        return None
    tree.body = keep
    if any(isinstance(n, ast.Name) and n.id == "pytest" for n in ast.walk(tree)):
        return None
    return ast.unparse(tree) + "\n" + "\n".join(f"{name}()" for name in names)


@cache
def sandbox():
    from quality.scoring import Sandbox

    return Sandbox()


def code_example(row):
    similarity = row["benchmark_similarity"]
    if row["filter_reason"] or similarity is None or not 0 <= similarity < 0.8:
        return "contamination"
    solution = row["solution"].strip()
    if len(solution) > 12000 or "```" in solution:
        return "format"
    try:
        tree = ast.parse(solution)
        functions = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
        if len(functions) != 1:
            return "interface"
        function = functions[0]
        if function.decorator_list:
            return "interface"
        tests = adapt_tests(row["test"], function.name)
        if not tests:
            return "unsupported_tests"
        if row["style"] == "complete":
            if not ast.get_docstring(function):
                return "missing_docstring"
            line = function.body[0].end_lineno
            prefix = "```python\n" + "".join(solution.splitlines(keepends=True)[:line])
            body = "".join(solution.splitlines(keepends=True)[line:])
            if not body.strip() or not body.startswith((" ", "\t")):
                return "missing_body"
            question = "Complete the Python function, preserving indentation, and close the code block."
            # The upstream question may include all the tests. Use only the verified
            # implementation's imports, signature and docstring for completion.
            task_text = ast.get_docstring(function)
        else:
            prefix = ""
            body = "```python\n" + solution
            task_text = row["question"].strip()
            question = (
                task_text
                + "\nReturn only complete Python code, including imports, in one Python code block.\n"
                + f"def {function.name}({ast.unparse(function.args)}):"
            )
    except (SyntaxError, RecursionError, ValueError, MemoryError, OverflowError):
        return "syntax_error"
    result = sandbox().run(solution, tests)
    if result != "passed":
        return result
    return example(
        f"kod/{row['question_id']}",
        f"KodCode/{row['style']}",
        question,
        body + "\n```",
        prefix=prefix,
        subset=row["subset"],
        benchmark_similarity=similarity,
        text=task_text,
        code=solution,
        test_sha256=hashlib.sha256(tests.encode()).hexdigest(),
    )


def final_box(solution):
    start = solution.rfind(r"\boxed{")
    if start < 0:
        return None
    depth = 1
    for end in range(start + 7, len(solution)):
        depth += (solution[end] == "{") - (solution[end] == "}")
        if not depth:
            if len(solution[end + 1 :].strip()) > 48:
                return None
            return solution[start + 7 : end].strip()


def symbolic_match(expected, predicted):
    from math_verify import LatexExtractionConfig, parse, verify

    def parsed(value):
        return parse(
            f"${value}$",
            extraction_config=[LatexExtractionConfig()],
            parsing_timeout=2,
            fallback_mode="no_fallback",
        )

    if not expected or not predicted or max(len(expected), len(predicted)) > 256:
        return False
    gold, actual = parsed(expected), parsed(predicted)
    return bool(gold and actual and verify(gold, actual, timeout_seconds=2))


def math_example(row):
    reference = row["expected_answer"]
    answer = row["generated_solution"].strip()
    if len(answer) < 100 or not symbolic_match(reference, final_box(answer)):
        return "unverified"
    problem = row["problem"].strip()
    source = row["problem_source"]
    return example(
        f"omi/{row['index']}",
        f"OpenMathInstruct-2/{source}",
        problem,
        answer,
        text=problem,
        expected=reference,
        gold_source="original" if source == "math" else "majority",
    )


@cache
def tokenizer():
    from tokenizers import Tokenizer

    return Tokenizer.from_file(str(DEFAULT_MODEL_DIR / "tokenizer.json"))


def validated(row):
    result = code_example(row) if "style" in row else math_example(row)
    if isinstance(result, str):
        return result
    t = tokenizer()
    ids = t.encode(result["prompt"] + result["answer"], add_special_tokens=False).ids
    prefix = t.encode(result["prompt"], add_special_tokens=False).ids
    if len(ids) > 2048 or ids[-1] != 32007 or ids[: len(prefix)] != prefix:
        return "token_boundary_or_length"
    return result


def code_rows():
    cols = [
        "style",
        "subset",
        "question_id",
        "question",
        "solution",
        "test",
        "benchmark_similarity",
        "filter_reason",
    ]

    def read(path):
        for batch in pq.ParquetFile(path).iter_batches(1024, columns=cols):
            for row in batch.to_pylist():
                if row["style"] in ("instruct", "complete"):
                    yield row

    # Shards are sorted by style and source. Interleave to cover both families.
    for rows in zip_longest(*(read(path) for path in shards(CODE))):
        yield from (row for row in rows if row)


def math_rows():
    paths = list(shards(MATH))
    for source in ("math", "augmented_math"):
        offset = 0
        for path in paths:
            for batch in pq.ParquetFile(path).iter_batches(4096):
                for i, label in enumerate(batch.column("problem_source").to_pylist()):
                    if label == source:
                        yield dict(batch.slice(i, 1).to_pylist()[0], index=offset + i)
                offset += len(batch)


def cache_info(domain):
    tokenizer_hash = sha256(DEFAULT_MODEL_DIR / "tokenizer.json")
    if tokenizer_hash != data.TOKENIZER_FILES["tokenizer.json"]:
        raise ValueError("Unexpected tokenizer")
    dependencies = ["pyarrow", "tokenizers", "wasmtime" if domain == "code" else "math-verify"]
    return {
        "verifier_version": 1,
        "tokenizer": tokenizer_hash,
        "source": LOCK[CODE if domain == "code" else MATH],
        "runtime": data.CORE["python-3.12.0.wasm"][0] if domain == "code" else None,
        "versions": {name: version(name) for name in dependencies},
    }


def verification_manifest(domain):
    path = ROOT / f"{domain}-verified.json"
    info = cache_info(domain)
    if not path.exists():
        return {"info": info, "shards": {}}
    manifest = json.loads(path.read_text())
    if manifest["info"] != info:
        raise ValueError(f"Stale verification cache: {path}")
    return manifest


def save_manifest(domain, manifest):
    data._write(ROOT / f"{domain}-verified.json", json.dumps(manifest, indent=2) + "\n")


def verify_corpus(domain, workers, count):
    if domain == "code":
        data.resource("python-3.12.0.wasm")
    manifest = verification_manifest(domain)
    out = ROOT / f"{domain}-verified"
    out.mkdir(parents=True, exist_ok=True)
    rows = code_rows() if domain == "code" else math_rows()
    totals = Counter()
    os.environ["RAYON_NUM_THREADS"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    with get_context("spawn").Pool(workers) as pool:
        for index in range(10000):
            target = out / f"{index:04}.json"
            batch = list(islice(rows, 2048))
            if not batch:
                raise ValueError(f"Exhausted {domain} source after {totals['passed']} candidates")
            if target.name in manifest["shards"]:
                if sha256(target) != manifest["shards"][target.name]:
                    raise ValueError(f"Corrupt verification shard: {target}")
                stats = json.loads(target.read_text())["stats"]
            else:
                results = pool.map(validated, batch, chunksize=8)
                valid = [row for row in results if isinstance(row, dict)]
                stats = Counter(row for row in results if isinstance(row, str))
                stats["passed"] = len(valid)
                tmp = target.with_suffix(".partial")
                tmp.write_text(json.dumps({"stats": stats, "rows": valid}, ensure_ascii=False))
                tmp.replace(target)
                manifest["shards"][target.name] = sha256(target)
                save_manifest(domain, manifest)
            totals.update(stats)
            print(domain, index, totals, flush=True)
            if totals["passed"] >= count:
                break


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("domain", choices=["math", "code"])
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--count", type=int)
    args = parser.parse_args()
    args.count = args.count or (60000 if args.domain == "code" else 44000)
    verify_corpus(**vars(args))
