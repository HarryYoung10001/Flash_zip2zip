"""GSM8K comparison against zip2zip++ v1, Tables 6 and 8. No task-specific answer stops."""
import argparse
import hashlib
import json
import random
from pathlib import Path

from . import data, report, storage
from .schedule import Job, Pool

ROOT = Path("outputs/paper")
SEED, BUDGET = 1234, 256
UNTIL = ("Question:", "</s>", "<|im_end|>")
UPSTREAM = "e4125ad10b51419104cf648998aec0640f520560"
OUTCOMES_SHA = "12dcf08fb7624bf7d6f15ee987b411f81b587eae56763315627d04fc62e1b4d0"


def source():
    test = data._jsonl(data.resource("gsm8k-test.jsonl", offline=True))
    train = data._jsonl(data.resource("gsm8k-train.jsonl", offline=True))
    if (len(test), len(train)) != (1319, 7473):
        raise ValueError("Expected the official GSM8K split")
    return test, train


def messages(train, question, examples):
    def user(text):
        return {"role": "user", "content": f"Question: {text}\nAnswer:"}
    turns = []
    for i in examples:
        turns += [user(train[i]["question"]), {"role": "assistant", "content": train[i]["answer"]}]
    return turns + [user(question)]


def prompts(tok):
    test, train = source()
    # lm-eval 0.4.12 uses one Random instance for the entire task. Draw in
    # dataset order, BEFORE batching or sharding, not once per GPU.
    rng = random.Random(SEED)
    cases = []
    for i, row in enumerate(test):
        indices = rng.sample(range(len(train)), 2)
        chat = messages(train, row["question"], indices)
        prompt = tok.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)
        cases.append(dict(id=f"gsm8k/test/{i}", task="gsm8k", template=False,
                          examples=indices, prompt=prompt))
    return cases


def worker(root, arm, batch, shard, shards):
    import os

    import torch

    from .evaluation import DEFAULT_MODEL_DIR, PHI, atomic, fingerprint, generate, load
    dest = root / f"b{batch}" / arm
    model, tok, cfg = load(arm, "cuda")
    cases = prompts(tok)
    meta = dict(arm=arm, batch=batch, cap=BUDGET, seed=SEED, prompts=fingerprint(cases),
                zip=str(DEFAULT_MODEL_DIR.resolve()), phi=str(PHI.resolve()),
                device=torch.cuda.get_device_name(), torch=str(torch.__version__), precision="bf16", backend="sdpa")
    file = dest / "settings.json"
    if file.exists() and json.loads(file.read_text()) != meta:
        raise ValueError("Stale output directory")
    atomic(file, meta)
    atomic(dest / f"gpu-{shard}.json", dict(devices=os.environ.get("CUDA_VISIBLE_DEVICES"), shards=shards))
    done = {r["id"] for r in storage.entries(dest / "rows")}
    journal = storage.Journal(dest / "rows", shard)
    cases.sort(key=lambda r: (len(r["prompt"]), r["id"]))
    try:
        for begin in range(shard * batch, len(cases), shards * batch):
            group = cases[begin:begin+batch]
            if all(r["id"] in done for r in group):
                continue
            results = generate(model, tok, cfg, group, arm, BUDGET, emitted_budget=True, compact=False)
            for case, row in zip(group, results, strict=True):
                if row["id"] not in done:
                    row["examples"] = case["examples"]
                    journal.append(row)
            print(arm, begin, len(results), flush=True)
    finally:
        journal.close()


def launch(root, batch, gpus):
    todo = []
    for arm in ("R2", "R0"):
        where = root / f"b{batch}" / arm / "rows"
        if storage.count(where) == 1319:
            continue
        for i in range(6):
            args = ("quality.paper_gsm", "worker", "--root", root, "--batch", batch, "--shard", i, "--arm", arm)
            todo.append(Job(f"paper-b{batch}-{arm}-{i}", args, 30000 if arm == "R2" else 21000))
    if todo:
        Pool(root, gpus).execute(todo)


def score(text, answer):
    """lm-eval's two GSM8K filters, then the paper's strict-if-present selector."""
    import re

    def normalized(value):
        return value.replace(",", "").replace("$", "").removesuffix(".")
    gold = normalized(answer.rsplit("#### ", 1)[-1])
    for marker in UNTIL:
        text = text.partition(marker)[0]
    strict = re.search(r"#### (-?[0-9.,]+)", text)
    numbers = re.findall(r"-?[$0-9.,]{2,}|-?[0-9]+", text)
    s_ok = bool(strict and normalized(strict[1]) == gold)
    f_ok = bool(numbers and normalized(numbers[-1]) == gold)
    return dict(strict=s_ok, flexible=f_ok, correct=s_ok if strict else f_ok,
                given_the_function="Given the function" in text, boxed=r"\boxed" in text)


def outcomes(root, test):
    import csv
    from urllib.request import urlopen

    path = root / "sources/4B_gsm8k.csv"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://raw.githubusercontent.com/epfl-dlab/zip2zip-plus-plus/{UPSTREAM}/results/paired_significance/4B_gsm8k.csv"
        with urlopen(url, timeout=60) as response:
            payload = response.read()
        if hashlib.sha256(payload).hexdigest() != OUTCOMES_SHA:
            raise ValueError("Unexpected official scores")
        path.write_bytes(payload)
    if data.checksum(path) != OUTCOMES_SHA:
        raise ValueError("Official comparison file differs")
    with path.open() as file:
        by_hash = {r["problem_sha256"]: int(r["zip2zippp"]) for r in csv.DictReader(file)}
    keys = [hashlib.sha256(r["question"].encode()).hexdigest() for r in test]
    if set(keys) != set(by_hash) or len(by_hash) != len(test):
        raise ValueError("Mismatched problems")
    return {f"gsm8k/test/{i}": bool(by_hash[k]) for i, k in enumerate(keys)}


def zero_shot_comparison(folder, test):
    """Regrade the previous zero-shot run, if explicitly requested, on the same questions."""
    from .evaluation import fingerprint

    cases = data._jsonl(data.DATA / "splits/history.jsonl")
    settings = json.loads((folder / "settings.json").read_text())
    if (settings["dataset"] != fingerprint(cases) or settings["arm"] != "R2"
            or settings["budget"] != 512 or settings.get("options") or settings["checkpoint"] is not None):
        raise ValueError("Expected the unmodified zero-shot R2 run")
    old = report.read_run(folder, [r["id"] for r in cases])
    rows = {r["id"]: r for r in old if r["task"] == "gsm8k"}
    if len(rows) != len(test):
        raise ValueError("Incomplete history")
    rescored = [score(rows[f"gsm8k/test/{i}"]["text"], r["answer"]) for i, r in enumerate(test)]
    return dict(n=len(rows), previous_correct=sum(r["correct"] for r in rows.values()),
                rescored=sum(d["correct"] for d in rescored),
                given_the_function=sum(d["given_the_function"] for d in rescored))


def summarize(root, batch, previous=None):
    from transformers import AutoTokenizer

    from .evaluation import DEFAULT_MODEL_DIR, EOS, PHI, base_ids, fingerprint

    dest = root / f"b{batch}"
    tok = AutoTokenizer.from_pretrained(DEFAULT_MODEL_DIR, local_files_only=True)
    test, _ = source()
    authors = outcomes(root, test)
    samples = prompts(tok)
    lookup = {r["id"]: r for r in samples}
    result = {"authors": {"correct": sum(authors.values()), "n": len(authors), "sha256": OUTCOMES_SHA}}
    rows = {}
    for arm in ("R0", "R2"):
        settings = json.loads((dest / arm / "settings.json").read_text())
        expected = dict(arm=arm, prompts=fingerprint(samples), batch=batch, cap=BUDGET, seed=SEED,
                        zip=str(DEFAULT_MODEL_DIR.resolve()), phi=str(PHI.resolve()), backend="sdpa", precision="bf16")
        if any(settings[k] != val for k, val in expected.items()):
            raise ValueError("Unexpected run settings")
        records = report.read_run(dest / arm, authors)
        emitted = expanded = 0
        decisions = []
        for r in sorted(records, key=lambda x: int(x["id"].rsplit("/", 1)[1])):
            sample = lookup[r["id"]]
            prompt = base_ids(tok, sample["prompt"])
            if r["prompt_hash"] != fingerprint(prompt) or r["examples"] != sample["examples"]:
                raise ValueError("Unexpected prompt")
            ids, units = r["expanded_ids"], r["emitted_ids"]
            eos = units[-1] in EOS
            if not (0 < len(units) <= BUDGET and (eos or len(units) == BUDGET)
                    and len(units) <= len(ids) <= 4 * len(units) and len(prompt)+len(ids) <= 4096
                    and r["truncated"] == (not eos) and r["overshoot"] == 0
                    and len(ids) == r["output_base"] and len(units) == r["output_units"]):
                raise ValueError(f"Invalid emission accounting: {r['id']}")
            # Decode behind a newline as in the published adapter. Textual stops
            # are applied at scoring time. Keep their count explicit in the report.
            text = tok.decode([13, *ids], skip_special_tokens=True, clean_up_tokenization_spaces=False)
            if not text.startswith("\n"):
                raise ValueError("Unexpected newline prefix")
            result_row = score(text[1:], test[len(decisions)]["answer"])
            stopped = any(s in text for s in UNTIL)
            decisions.append(dict(id=r["id"], task="gsm8k", prompt_hash=r["prompt_hash"],
                                  hit_cap=not eos and not stopped, stop_string=stopped, **result_row))
            emitted += len(units) - eos
            expanded += len(ids) - eos
        fields = ("correct", "strict", "flexible", "given_the_function", "boxed", "hit_cap", "stop_string")
        counts = {key: sum(r[key] for r in decisions) for key in fields}
        result[arm] = dict(n=len(decisions), counts=counts, accuracy=counts["correct"]/len(decisions),
                           emitted=emitted, expanded=expanded, raw_cgen=expanded/emitted)
        rows[arm] = decisions
    result["vs_phi_combined"] = report.paired(rows["R2"], rows["R0"])["tasks"]["gsm8k"]
    # Table 8 uses plain flexible extraction for the original, unadapted Phi.
    result["R0"]["table8_accuracy"] = result["R0"]["counts"]["flexible"] / len(rows["R0"])
    same = sum(d["correct"] == authors[d["id"]] for d in rows["R2"])
    result["vs_authors"] = dict(agreement=same,
        only_here=sum(d["correct"] and not authors[d["id"]] for d in rows["R2"]),
        only_authors=sum(not d["correct"] and authors[d["id"]] for d in rows["R2"]))
    if sum(authors.values()) != 894:
        raise ValueError("Expected the frozen v1 score")
    if previous is not None:
        result["zero_shot"] = zero_shot_comparison(previous, test)
    report.save(dest / "decisions.json", rows)
    report.save(dest / "summary.json", result)
    print(json.dumps(result, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("worker", "generate", "report", "all"))
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--arm", choices=("R0", "R2"))
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--shard", type=int)
    p.add_argument("--gpus", default="auto")
    p.add_argument("--previous", type=Path, help="Optional existing outputs/quality/history/R2 run to regrade")
    args = p.parse_args()
    if args.batch <= 0:
        p.error("Batch size must be positive")
    if args.action == "worker" and (args.arm is None or args.shard not in range(6)):
        p.error("Worker needs --arm and --shard in 0..5")
    if args.action == "worker":
        worker(args.root, args.arm, args.batch, args.shard, 6)
    if args.action in ("all", "generate"):
        launch(args.root, args.batch, args.gpus)
    if args.action in ("all", "report"):
        summarize(args.root, args.batch, args.previous)


if __name__ == "__main__":
    main()
