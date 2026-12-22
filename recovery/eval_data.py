"""Pinned evaluation inputs and exclusions for recovery experiments."""
import hashlib
import json
import random
import runpy
from pathlib import Path
from urllib.request import urlopen

import pyarrow as pa
import pyarrow.parquet as pq

from quality import data

ROOT = Path("data/recovery/eval")
HARNESS = "https://raw.githubusercontent.com/EleutherAI/lm-evaluation-harness/v0.4.9/lm_eval/tasks"
HF = "https://huggingface.co/datasets"
ASSETS = {
    "math500.jsonl": ("35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132",
                      f"{HF}/HuggingFaceH4/MATH-500/resolve/6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be/test.jsonl"),
    "wiki-doc.parquet": ("e7fc7d4c385d027e0360f7eb320866df61adb68f385986e5c7f4f3911d62f4eb",
                         f"{HF}/EleutherAI/wikitext_document_level/resolve/647234772b9554e208af6c826f23b99e3cac88c8/wikitext-2-raw-v1/wikitext-2-raw-v1-test.parquet"),
    "val.jsonl.zst": ("264c875d8bbd355d8daa9d032b75fd8fb91606218bb84dd1155b203fcd5fab92",
                      f"{HF}/mit-han-lab/pile-val-backup/resolve/2f5e46ae6a69cf0dce4b12f78241c408936ca0e4/val.jsonl.zst"),
    "tasks_minerva_math_utils.py": ("7d8b058afbb950487cf7c72daedabbeef29f298fda94eadfd386d9943be067b6",
                                    f"{HARNESS}/minerva_math/utils.py"),
    "tasks_wikitext_preprocess_wikitext.py": ("a44020374b172159bf5be80a64d2c4194c9d5c77284f696ac666361338c8da7d",
                                             f"{HARNESS}/wikitext/preprocess_wikitext.py"),
}


def asset(name):
    expected, url = ASSETS[name]
    path = ROOT / name
    if not path.exists():
        ROOT.mkdir(exist_ok=True, parents=True)
        temp = path.with_suffix(path.suffix + ".partial")
        with urlopen(url, timeout=180) as src, temp.open("wb") as output:
            for chunk in iter(lambda: src.read(1 << 20), b""):
                output.write(chunk)
        temp.replace(path)
    with path.open("rb") as src:
        if hashlib.file_digest(src, "sha256").hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch for {path}")
    return path


def ppl_documents():
    detok = runpy.run_path(str(asset("tasks_wikitext_preprocess_wikitext.py")))["wikitext_detokenizer"]
    pages = pq.read_table(asset("wiki-doc.parquet")).to_pylist()
    if len(pages) != 62:
        raise ValueError("Unexpected WikiText-2 document split")
    for i, page in enumerate(pages):
        yield dict(id=f"wikitext/{i}", task="wikitext", prompt=detok(page), bytes=len(page["page"].encode()))

    indices = sorted(random.Random(1234).sample(range(214670), 1000))
    if hashlib.sha256(json.dumps(indices).encode()).hexdigest() != (
            "df088ba49e1c7ba8ae5e011a7196794e60121f7170cd0a7916c2bbe33cd77ad1"):
        raise ValueError("Pile subset differs from upstream")
    indices = set(indices)
    with pa.input_stream(str(asset("val.jsonl.zst")), compression="zstd") as stream:
        import io
        for i, line in enumerate(io.BufferedReader(stream)):
            if i in indices:
                text = json.loads(line)["text"]
                yield dict(id=f"pile/{i}", task="pile", prompt=text, bytes=len(text.encode()))
        if i + 1 != 214670:
            raise ValueError("Unexpected Pile validation set length")


def exclusions(splits, math, ifeval, papers):
    for r in math:
        yield dict(id="math500/" + r["unique_id"], prompt=r["problem"], answer=r["solution"], code="")
    for r in ifeval:
        yield dict(id=f"ifeval/{r['key']}", prompt=r["prompt"], answer="", code="")
    for r in papers:
        yield dict(id=r["id"], prompt=r["prompt"], answer="", code="")
    for name in ("test", "history", "dev", "regression"):
        for r in splits[name]:
            if r["task"] == "ifeval":
                continue
            is_code = r["task"] in ("humaneval", "mbpp")
            prompt = r.get("prefix", r["prompt"]).split("\nReturn only complete Python")[0].split("\nShow your work")[0]
            yield dict(id=r["id"], prompt=prompt, answer=r["answer"],
                       code=(r.get("prefix", "") + r["answer"]) if is_code else "")


def read_sources():
    splits = {}
    lock = json.loads(Path("quality/splits.lock.json").read_text())
    for name in ("test", "history", "dev", "regression"):
        path = data.DATA / "splits" / (name + ".jsonl")
        if data.checksum(path) != lock[name]["sha256"]:
            raise ValueError(f"Unexpected {name} split")
        splits[name] = data._jsonl(path)
    math = data._jsonl(asset("math500.jsonl"))
    ifeval = data._jsonl(data.resource(f"{data.IF_DIR}/data/input_data.jsonl", data.EXTRA, offline=True))
    papers = list(ppl_documents())
    heldout = list(exclusions(splits, math, ifeval, papers))
    data._write(ROOT / "exclude.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in heldout))
    return splits, math, ifeval, papers


COUNTS = {"humaneval": 164, "mbpp": 500, "math500": 500, "ifeval": 541, "ruler": 100,
          "gsm8k": 1319, "gsm8k_zero": 1319, "wikitext": 62, "pile": 1000,
          "humaneval_local": 164, "math500_local": 500}
P0 = ("math500", "humaneval", "mbpp")
PPL = ("wikitext", "pile")


def generation_cases(tok, splits, math, ifeval):
    from quality import paper_gsm

    def chat(messages, prefill=False):
        return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=not prefill,
                                       continue_final_message=prefill)

    def user(text):
        return dict(role="user", content=text)

    def assistant(text):
        return dict(role="assistant", content=text)

    utils = runpy.run_path(str(asset("tasks_minerva_math_utils.py")))
    examples = []
    for doc in utils["list_fewshot_samples"]():
        examples += [user(utils["doc_to_text"](doc)), assistant(doc["solution"])]
    if len(examples) != 8:
        raise ValueError("Expected four fixed Minerva demonstrations")
    for r in math:
        gold = utils["normalize_final_answer"](utils["remove_boxed"](utils["last_boxed_only_string"](r["solution"])))
        question = utils["doc_to_text"](r)
        yield dict(id="math500/" + r["unique_id"], task="math500", answer=r["solution"], gold=gold,
                   prompt=chat(examples + [user(question)]))
        single = r["problem"] + "\nShow your work and finish with the final answer in \\boxed{}."
        yield dict(id="math500_local/" + r["unique_id"], task="math500_local", answer=r["solution"],
                   gold=gold, prompt=chat([user(single)]))
    for r in splits["test"] + splits["history"]:
        if r["task"] == "humaneval":
            message = "Write a solution to the following problem and make sure that it passes the tests:\n```"
            prefix = "Here is the completed function:\n```python\n" + r["prefix"] + "\n"
            yield dict(r, prompt=chat([user(message + r["prefix"]), assistant(prefix)], prefill=True))
            yield dict(r, id="local/" + r["id"], task="humaneval_local", prompt=chat([user(r["prompt"])]))
        elif r["task"] == "mbpp":
            yield dict(r, prompt=chat([user(r["prompt"])]))
        elif r["id"].startswith("gsm8k/test/"):
            yield dict(r, id="zero/" + r["id"], task="gsm8k_zero", prompt=chat([user(r["prompt"])]))
    gsm = {r["id"]: r["answer"] for r in splits["history"] if r["task"] == "gsm8k"}
    for r in paper_gsm.prompts(tok):
        yield dict(r, answer=gsm[r["id"]])
    for r in ifeval:
        yield dict(r, id=f"ifeval/{r['key']}", task="ifeval", original=r["prompt"], prompt=chat([user(r["prompt"])]))
    for r in splits["regression"]:
        if r["task"] == "ruler":
            yield dict(r, prompt=chat([user(r["prompt"])]))


def tokenizer_config():
    from transformers import AutoTokenizer

    from runtime.request_state_setup import DEFAULT_MODEL_DIR

    for name, expected in data.TOKENIZER_FILES.items():
        if data.checksum(DEFAULT_MODEL_DIR / name) != expected:
            raise ValueError(f"Unexpected tokenizer asset {name}")
    tok = AutoTokenizer.from_pretrained(DEFAULT_MODEL_DIR, local_files_only=True)
    cfg = json.loads((DEFAULT_MODEL_DIR / "zip2zip_config.json").read_text())["compression"]
    return tok, dict(cfg, pad_token_id=tok.pad_token_id)


def prepare():
    from collections import Counter
    from itertools import chain

    from zip2zip_compression import LZWCompressor

    from quality.evaluation import atomic, base_ids, fingerprint
    from tokenization.holdout_probe import reachable_answer

    if not (data.DATA / "splits" / "regression.jsonl").exists():
        data.prepare(data.DATA / "splits")
    tok, cfg = tokenizer_config()
    codec = LZWCompressor(**cfg)
    splits, math, ifeval, papers = read_sources()
    cases = list(chain(generation_cases(tok, splits, math, ifeval), papers))
    if Counter(r["task"] for r in cases) != COUNTS or len({r["id"] for r in cases}) != len(cases):
        raise ValueError("Unexpected task sizes or duplicate IDs")
    for r in cases:
        prompt = base_ids(tok, r["prompt"])
        r.update(prompt_hash=fingerprint(prompt), input_base=len(prompt))
        if r["task"] in P0:
            full = base_ids(tok, r["prompt"] + r["answer"])
            if full[:len(prompt)] != prompt:
                raise ValueError(f"Unstable reference boundary at {r['id']}")
            answer = full[len(prompt):]
            _, gold = reachable_answer(prompt, answer, cfg, codec, False)
            r.update(reference_base=len(answer), reference_units=len(gold))
    cases.sort(key=lambda x: (list(COUNTS).index(x["task"]), x["input_base"], x["id"]))
    data._write(ROOT / "cases.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in cases))
    manifest = dict(assets=ASSETS, cases=data.checksum(ROOT / "cases.jsonl"),
                    exclusions=data.checksum(ROOT / "exclude.jsonl"), counts=COUNTS,
                    max_input={k: max(r["input_base"] for r in cases if r["task"] == k) for k in COUNTS})
    atomic(ROOT / "manifest.json", manifest)
    print(json.dumps(manifest, indent=2), flush=True)
