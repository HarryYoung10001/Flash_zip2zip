"""Build deterministic, locally pinned quality splits. Only send case['prompt'] to generation."""

import argparse
import ast
import builtins
import collections
import hashlib
import json
import re
import warnings
from itertools import zip_longest
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "quality"
FLASH = ROOT.parent / "flash_zip" / "data"
GSM = "https://raw.githubusercontent.com/openai/grade-school-math/3101c7d5072418e28b9008a6636bde82a006892c/grade_school_math/data"
GOOGLE = "https://raw.githubusercontent.com/google-research/google-research/49a903f099d140bc4793760b115ded6cc2845e2b"
HE = "7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544/openai_humaneval/test-00000-of-00001.parquet"
# Relative path under data/quality, SHA-256 and upstream fallback for a fresh checkout.
CORE = {
    "gsm8k-train.jsonl": ("17f347dc51477c50d4efb83959dbb7c56297aba886e5544ee2aaed3024813465", f"{GSM}/train.jsonl"),
    "gsm8k-test.jsonl": ("3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14", f"{GSM}/test.jsonl"),
    "mbpp.jsonl": ("ccf64ceae9c5403bf50a044cb6d505bfd2a2963ee58338ba268fd65beab92a9f", f"{GOOGLE}/mbpp/mbpp.jsonl"),
    "humaneval.parquet": ("2f2871a15fbc95b6c683043359f4ed8e144c5a1c4f24f25f66bc51f598dfcfb6",
                          f"https://huggingface.co/datasets/openai/openai_humaneval/resolve/{HE}"),
    "python-3.12.0.wasm": ("e5dc5a398b07b54ea8fdb503bf68fb583d533f10ec3f930963e02b9505f7a763",
                           "https://github.com/vmware-labs/webassembly-language-runtimes/releases/download/"
                           "python/3.12.0%2B20231211-040d5a6/python-3.12.0.wasm"),
}
LOCAL = {
    "gsm8k-test.jsonl": ROOT / "data/gsm8k-test.jsonl",
    "humaneval.parquet": FLASH / "test/humaneval" / HE,
    "python-3.12.0.wasm": FLASH / "wasi/python-3.12.0.wasm",
}
SEED = 42


def checksum(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resource(name, specs=CORE, *, offline=False):
    expected, url = specs[name]
    target = DATA / name
    if not target.exists() and name in LOCAL and LOCAL[name].is_file():
        target = LOCAL[name]
    if not target.exists():
        if offline:
            raise FileNotFoundError(f"Missing pinned asset {target}. Run python -m quality.data to prepare.")
        target.parent.mkdir(parents=True, exist_ok=True)
        with urlopen(url, timeout=120) as response:
            payload = response.read()
        if hashlib.sha256(payload).hexdigest() != expected:
            raise ValueError(f"Unexpected download SHA-256 for {url}")
        target.write_bytes(payload)
    if checksum(target) != expected:
        raise ValueError(f"SHA-256 mismatch for {target}")
    return target


def _jsonl(path):
    with path.open(encoding="utf-8") as src:
        return [json.loads(line) for line in src]


def _rank(case):
    return hashlib.sha256(f"{SEED}/{case['id']}".encode()).digest()


def math_prompt(question):
    return question + "\nShow your work and finish with #### followed by the final number."


def _math(row, source, index):
    return dict(id=f"gsm8k/{source}/{index}", task="gsm8k", answer=row["answer"],
                prompt=math_prompt(row["question"]))


def _mbpp(row):
    # Export public signatures only. The name and arguments disambiguate the required interface.
    code = row["code"].replace("\r\n", "\n")
    tree = ast.parse(code)
    names = {node.id for node in ast.walk(ast.parse("\n".join(row["test_list"]))) if isinstance(node, ast.Name)}
    signatures = [f"def {node.name}({ast.unparse(node.args)}):" for node in tree.body
                  if isinstance(node, ast.FunctionDef) and node.name in names]
    if not signatures:
        raise ValueError(f"No public function for MBPP {row['task_id']}")
    prompt = (row["text"] + "\nReturn only complete Python code including any required imports. "
              "Use the following function signature(s).\n" + "\n".join(signatures))
    return dict(id=f"mbpp/{row['task_id']}", task="mbpp", prompt=prompt, answer=code,
                test_setup_code=row["test_setup_code"], test_list=row["test_list"])


def _human(row):
    return dict(id=row["task_id"].lower(), task="humaneval", answer=row["canonical_solution"],
                prompt="Complete the Python function. Return only the continuation with its original indentation.\n\n"
                       + row["prompt"],
                prefix=row["prompt"], entry_point=row["entry_point"], test=row["test"])


def _code_key(code):
    tree = ast.parse(code)
    renames = {}
    for node in ast.walk(tree):
        field = ("name" if isinstance(node, (ast.FunctionDef, ast.ClassDef)) else
                 "arg" if isinstance(node, ast.arg) else "id" if isinstance(node, ast.Name) else None)
        if field:
            name = getattr(node, field)
            if name not in vars(builtins):
                setattr(node, field, renames.setdefault(name, f"v{len(renames)}"))
    return ast.dump(tree)


class _Seen:
    """Reject exact normalized templates, near-duplicate wording and renamed Python solutions."""

    def __init__(self):
        self.exact = {}
        self.index = collections.defaultdict(list)
        self.grams = {}
        self.conflicts = {}

    def add(self, case, *, keep=False):
        task = case["task"]
        if task == "humaneval":
            text = case["prefix"]
        elif task == "mbpp":
            text = case["prompt"].split("\nReturn only complete Python")[0]
        else:
            text = case["prompt"].split("\nShow your work")[0]
        words = re.findall(r"\w+", re.sub(r"\d[\d,.]*", " NUM ", text.casefold()))
        keys = [("prompt", tuple(words))]
        if task in {"humaneval", "mbpp"}:
            keys.append(("solution", _code_key(case.get("prefix", "") + case["answer"])))
        grams = set(zip(words, words[1:], words[2:], strict=False))
        match = next((self.exact[k] for k in keys if k in self.exact), None)
        if match is None and grams:
            # Integer comparison for Jaccard >= 0.80. Resolve ties independent of Python hash seed.
            hits = collections.Counter(i for g in grams for i in self.index.get(g, ()))
            match = min((i for i, n in hits.items() if 9 * n >= 4 * (len(grams) + self.grams[i])), default=None)
        if match is not None:
            self.conflicts[case["id"]] = match
            if not keep:
                return False
        for k in keys:
            self.exact.setdefault(k, case["id"])
        for g in grams:
            self.index[g].append(case["id"])
        self.grams[case["id"]] = len(grams)
        return True


def _take(pool, count, seen):
    picked = []
    while len(picked) < count:
        try:
            row = next(pool)
        except StopIteration:
            raise ValueError(f"Insufficient disjoint cases, found {len(picked)} of {count}") from None
        if seen.add(row):
            picked.append(row)
    return picked


def _mix(*groups):
    return [case for batch in zip_longest(*groups) for case in batch if case is not None]


def core(paths):
    import pyarrow.parquet as pq

    math = [_math(r, "train", i) for i, r in enumerate(_jsonl(paths["gsm8k-train.jsonl"]))]
    official = [_math(r, "test", i) for i, r in enumerate(_jsonl(paths["gsm8k-test.jsonl"]))]
    human = sorted((_human(r) for r in pq.read_table(paths["humaneval.parquet"]).to_pylist()),
                   key=lambda r: int(r["id"].split("/")[-1]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)  # Upstream regex literals in reference code.
        mbpp = {r["task_id"]: _mbpp(r) for r in _jsonl(paths["mbpp.jsonl"])}
        if (len(math), len(official), len(human), len(mbpp)) != (7473, 1319, 164, 974):
            raise ValueError("Unexpected dataset sizes")
        seen = _Seen()
        mb_test = [mbpp[i] for i in range(11, 511)]
        # Keep all official evaluation cases. Exposures and reserve sets block reuse.
        for row in official + human + mb_test + math[:64] + [mbpp[i] for i in (*range(1, 11), *range(601, 665))]:
            seen.add(row, keep=True)
        gs_pool = iter(sorted(math[64:], key=_rank))
        gs_test = _take(gs_pool, 512, seen)
        gs_dev = _take(gs_pool, 90, seen)
        gs_train = _take(gs_pool, 256, seen)
        mb_pool = iter([mbpp[i] for i in range(511, 601)] + sorted([mbpp[i] for i in range(665, 975)], key=_rank))
        mb_dev = _take(mb_pool, 90, seen)
        mb_train = _take(mb_pool, 256, seen)
    return {
        "train": _mix(gs_train, mb_train),
        "dev": _mix(gs_dev, mb_dev),
        "test": _mix(gs_test, mb_test, human[16:]),
        "history": official + human[:16],
    }, seen.conflicts


RULER = "https://raw.githubusercontent.com/NVIDIA/RULER/db43f92ff634bbce1c33d1fb15858aec4bba509a/scripts"
IF_DIR = "instruction_following_eval"
EXTRA = {
    "nltk/tokenizers/punkt_tab.zip": (
        "e57f64187974277726a3417ca6f181ec5403676c717672eef6a748a7b20e0106",
        "https://raw.githubusercontent.com/nltk/nltk_data/gh-pages/packages/tokenizers/punkt_tab.zip"),
}
IF_FILES = {
    "instructions.py": "60e086f5342a03ce8e18b64bbcccf86308f523c08aa826707a562150a52f3edf",
    "instructions_registry.py": "ec92d72c264f6d906978613085db262356174300370a3fffe6fefd5969ce9cfc",
    "instructions_util.py": "a73797261eee5bf447e279d82a2b700b1bdd3cb1193412dbab1270a85832bc6b",
    "evaluation_lib.py": "35decc06000718487f44d7deafa6d3f48a8ec0886281edf40162c0265b7d248c",
    "data/input_data.jsonl": "67ffeee0fcb87c317c5b08a2de85557b4a7e96ada6178aa645b4954fe4b53d49",
}
RULER_FILES = {
    "data/tokenizer.py": "c2e4bfab607eef87a86334558303c1811bc8e93f22a5c4b129f302726d2357a4",
    "data/manifest_utils.py": "ecac79322f28ce9a12388b12e35d560ecb7cdad6b9888467a5a13b0eff2db91e",
    "data/synthetic/niah.py": "53f2e2e0c61607d3814303c7f22b2f419fd004eb3bfe92a00ecf811e31aa8451",
    "data/synthetic/constants.py": "6296e901d495ec6200dc3f68993ea13d8282e3c0dbe1a8c47967f111105d1fde",
    "eval/synthetic/constants.py": "6740467c17b8dc06b6b30f4f97e54ce8de81db0dd879f1538d0b6b5727f4bd5f",
    "synthetic.yaml": "34bc71dcacdc41a829a170f04b528fbf48d62c616338005ab4991680fbf8cb0b",
}
EXTRA.update({f"{IF_DIR}/{k}": (h, f"{GOOGLE}/{IF_DIR}/{k}") for k, h in IF_FILES.items()})
EXTRA.update({f"ruler/{k}": (h, f"{RULER}/{k}") for k, h in RULER_FILES.items()})
RULER_HASHES = {
    4096: "22b9e2b6ff2ec964e3d48c9773c6108f5590367c532989ca86fed0a55032acf0",
    8192: "9c13890f0ea484536c829e8638e422ef1d5712c0adb6aa142c3268e152320856",
    16384: "694538371555c9a4339d768d1833191550aec6a0f5799506c03ed44480ed8d9b",
    32768: "58cc600a1b968b23afa1982c999aa6c30c99c3fb1894f83dd03a312662cb9112",
}
TOKENIZER_FILES = {
    "tokenizer.json": "3cb815b904d82b82b25dcd90edd00e71a5ee5443472ad611bcb84f1339300647",
    "tokenizer_config.json": "78f1699f672ba5c8c958fa9f69040560a0310967db88fcba80746d299738f13c",
    "special_tokens_map.json": "474d699677e264edd3851559548cbbb61801ad8da6b249c81455007602313c34",
    "chat_template.jinja": "78d976a442bcde2f0be15aafbb8e3050e1104f86732266f68403251b89982a90",
}


def _generate_ruler(length, target, *, count=25, keys=1):
    """Run the pinned NVIDIA NIAH generator on the local Phi tokenizer, offline."""
    import os
    import runpy
    import shutil
    import subprocess
    import sys

    import yaml

    with TemporaryDirectory() as tmp:
        work = Path(tmp)
        tokenizer = work / "model"
        tokenizer.mkdir()
        from runtime.request_state_setup import DEFAULT_MODEL_DIR
        model = DEFAULT_MODEL_DIR
        for name, expected in TOKENIZER_FILES.items():
            if checksum(model / name) != expected:
                raise ValueError(f"Unexpected Phi tokenizer resource {name}")
            shutil.copyfile(model / name, tokenizer / name)
        for name in RULER_FILES:
            (work / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(resource(f"ruler/{name}", EXTRA, offline=True), work / name)
        config = runpy.run_path(str(work / "data/synthetic/constants.py"))["TASKS"]["niah"]
        kwargs = yaml.safe_load((work / "synthetic.yaml").read_text())["niah_single_1"]["args"]
        kwargs["num_needle_k"] = keys
        subprocess.run([
            sys.executable, str(work / "data/synthetic/niah.py"), "--save_dir", tmp, "--save_name", "samples",
            "--tokenizer_type", "hf", "--tokenizer_path", str(tokenizer), "--max_seq_length", str(length),
            "--tokens_to_generate", str(config["tokens_to_generate"]), "--num_samples", str(count),
            "--random_seed", str(SEED), "--template", config["template"] + config["answer_prefix"],
            *(f"--{k}={v}" for k, v in kwargs.items()),
        ], cwd=tmp, check=True, timeout=300, env={**os.environ, "HF_HUB_OFFLINE": "1", "CUDA_VISIBLE_DEVICES": "",
                                                  "TOKENIZERS_PARALLELISM": "false"})
        result = work / "samples/validation.jsonl"
        if count == 25 and keys == 1 and checksum(result) != RULER_HASHES[length]:
            raise ValueError(f"RULER output differs for {length}. Check Phi and wonderwords versions.")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(result, target)


def regression(*, offline):
    from zipfile import ZipFile

    assets = {k: resource(k, EXTRA, offline=offline) for k in EXTRA}
    archive = assets["nltk/tokenizers/punkt_tab.zip"]
    with ZipFile(archive) as z:
        for name in z.namelist():
            if name.startswith("punkt_tab/english/"):
                z.extract(name, archive.parent)

    prompts = _jsonl(assets[f"{IF_DIR}/data/input_data.jsonl"])
    if len(prompts) != 541:
        raise ValueError("Unexpected IFEval size")
    ifeval = sorted([dict(id=f"ifeval/{r['key']}", task="ifeval", answer="", **r) for r in prompts], key=_rank)[:100]
    ruler = []
    for length, expected in RULER_HASHES.items():
        path = DATA / f"ruler/generated/{length}/validation.jsonl"
        if not path.exists():
            _generate_ruler(length, path)
        if checksum(path) != expected:
            raise ValueError(f"Unexpected RULER samples {path}")
        for r in _jsonl(path):
            ruler.append(dict(id=f"ruler/{length}/{r['index']}", task="ruler", prompt=r["input"],
                              answer=r["outputs"][0], target_length=length, length=length,
                              group="niah_single_1", token_position_answer=r["token_position_answer"]))
    return ifeval + ruler


def _write(path, content):
    with NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as tmp:
        tmp.write(content)
    Path(tmp.name).replace(path)


def prepare(output, *, core_only=False, offline=False):
    paths = {k: resource(k, offline=offline) for k in CORE}
    suites, conflicts = core(paths)
    assets = dict(CORE)
    if not core_only:
        suites["regression"] = regression(offline=offline)
        assets.update(EXTRA)
    output.mkdir(parents=True, exist_ok=True)
    locked = json.loads(Path(__file__).with_name("splits.lock.json").read_text())
    manifest = dict(seed=SEED, sources={k: {"sha256": h, "url": url} for k, (h, url) in assets.items()},
                    conflicts=conflicts, splits={})
    if not core_only:
        manifest["ruler"] = dict(generated_sha256=RULER_HASHES, phi_tokenizer_sha256=TOKENIZER_FILES)
    for name, rows in suites.items():
        path = output / f"{name}.jsonl"
        content = "".join(json.dumps(c, ensure_ascii=False, sort_keys=True) + "\n" for c in rows)
        if hashlib.sha256(content.encode()).hexdigest() != locked[name]["sha256"]:
            raise ValueError(f"Unexpected {name} split. Check source revisions and the installed Python version.")
        _write(path, content)
        counts = dict(collections.Counter(c["task"] for c in rows))
        manifest["splits"][name] = dict(counts=counts, sha256=checksum(path), ids=[c["id"] for c in rows])
        print(path, counts, flush=True)
    _write(output / "manifest.json", json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DATA / "splits")
    parser.add_argument("--core-only", action="store_true")
    parser.add_argument("--offline", action="store_true")
    prepare(**vars(parser.parse_args()))
