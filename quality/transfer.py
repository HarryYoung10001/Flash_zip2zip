"""Development, lock and paired validation of opt-in Zip2Zip++ interventions."""
import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

from . import report, storage
from .alternatives import Options
from .run import digest
from .schedule import Job, Pool

ROOT = Path("outputs/transfer")
INPUT = Path("data/quality/transfer")
DEV = Path("data/quality/splits/dev.jsonl")
ARMS = {
    "base": Options(),
    "stop": Options(stop_math=True),
    "fence": Options(stop_math=True, code_prefix=True),
    "w35": Options(stop_math=True, phi_weight=.35),
    "w70": Options(stop_math=True, phi_weight=.70),
    "rope": Options(stop_math=True, phi_rope=True),
    "rope35": Options(stop_math=True, phi_weight=.35, phi_rope=True),
    "rope70": Options(stop_math=True, phi_weight=.70, phi_rope=True),
    "bonus": Options(phi_weight=.70, dynamic_bonus=1.),
    "ropebonus": Options(phi_weight=.70, phi_rope=True, dynamic_bonus=1.),
    "strong": Options(phi_weight=.70, phi_rope=True, dynamic_bonus=2.),
    "raw70": Options(phi_weight=.70, phi_rope=True),
    "balanced": Options(phi_weight=.70, phi_rope=True, dynamic_bonus=1.5, code_prefix=True),
    "light": Options(phi_weight=.35, phi_rope=True, dynamic_bonus=.65, code_prefix=True, stop_math=True),
}


def jobs(root, split, dataset, names, shards, batch, *, arms=ARMS):
    total = len(dataset.read_text().splitlines())
    for name in names:
        dest = root / split / name
        policy = Options() if name == "phi" else arms[name]
        if storage.count(dest / "rows") == total:
            continue
        for part in range(shards):
            args = ("quality.evaluation", "--arm", "R0" if name == "phi" else "R2", "--data", dataset, "--output", dest,
                    "--journal", "--batch-size", batch, "--shard", part, "--shards", shards, *policy.flags())
            yield Job(f"{split}-{name}-{part}", args, 20500 if batch <= 16 else 30000)


def develop(root, gpus):
    pool = Pool(root, gpus)
    names = list(ARMS)[1:] if Path("outputs/quality/dev/R2/settings.json").exists() else list(ARMS)
    pool.execute(list(jobs(root, "dev", DEV, names, 1, 16)))


def datasets():
    from .extra_code import EXTERNAL_SHA256
    from .fresh import FRESH_SHA256

    lock = json.loads(Path(__file__).with_name("splits.lock.json").read_text())
    tasks = {"dev": DEV, "reuse": DEV.with_name("test.jsonl"),
             "regression": DEV.with_name("regression.jsonl"),
             "fresh": INPUT / "fresh.jsonl", "external": INPUT / "external.jsonl"}
    expected = {"dev": lock["dev"]["sha256"], "reuse": lock["test"]["sha256"],
                "regression": lock["regression"]["sha256"], "fresh": FRESH_SHA256, "external": EXTERNAL_SHA256}
    for key, path in tasks.items():
        if digest(path) != expected[key]:
            raise ValueError(f"Unrecognized {key} samples")
    return tasks


def checked(root, split, name, path, batch, *, arms=ARMS):
    from runtime.request_state_setup import DEFAULT_MODEL_DIR

    from .audit import saved_positions, validate_trace
    from .evaluation import PHI, fingerprint

    cases = [json.loads(line) for line in path.read_text().splitlines()]
    folder = root / split / name
    if not folder.exists() and name == "base" and split in ("dev", "reuse", "regression"):
        folder = Path("outputs/quality") / ("test" if split == "reuse" else split) / "R2"
    meta = json.loads((folder / "settings.json").read_text())
    policy = Options() if name == "phi" else arms[name]
    if (meta["dataset"] != fingerprint(cases) or meta["batch_size"] != batch or meta["arm"] != ("R0" if name == "phi" else "R2")
            or meta["backend"] != "sdpa" or meta["budget"] != 512 or meta["checkpoint"] is not None
            or meta["zip"] != str(DEFAULT_MODEL_DIR.resolve()) or meta["phi"] != str(PHI.resolve())
            or Options(**meta.get("options", {})) != policy):
        raise ValueError(f"Stale run: {folder}")
    tasks = {r["id"]: r["task"] for r in cases}
    rows = report.read_run(folder, tasks)
    for row in rows:
        if tasks[row["id"]] != row["task"]:
            raise ValueError("Task mismatch")
        validate_trace(row, stop_math=policy.stop_math)
    stats = report.summarize(rows)
    stats["stops"] = sum("stop_char" in r for r in rows)
    if split != "regression":
        stats["saved_positions"] = saved_positions(rows)
    return stats, rows


def choose(stats):
    # The first round protocol uses equal task weights and six savings ratios.
    # Keep a code floor so a math format fix cannot mask a code regression.
    base = stats["base"]
    eligible = [name for name, m in stats.items() if report.admissible(m, base)
                and all(m["tasks"][t]["accuracy"] >= base["tasks"][t]["accuracy"] for t in report.DEV)]
    return report.rank(stats, eligible, base)


def specialize(stats, domain):
    task = {"math": "gsm8k", "code": "mbpp"}[domain]
    baseline = stats["base"]["savings"][domain]
    eligible = [key for key, value in stats.items() if all(
        value["savings"][domain][part] >= .9 * original - 1e-12 for part, original in baseline.items())]
    def ranking(key):
        t = stats[key]["tasks"][task]
        return t["accuracy"], t.get("strict", 0.), t["output_saving"]
    return max(eligible, key=ranking)


def freeze(root):
    inputs = datasets()
    lock = root / "selection.json"
    protocol = dict(data={s: digest(p) for s, p in inputs.items()}, arms={k: asdict(v) for k, v in ARMS.items()})
    if lock.exists():
        record = json.loads(lock.read_text())
        if record["protocol"] != protocol:
            raise ValueError("Frozen policies or dataset changed")
        return record
    metrics = {name: checked(root, "dev", name, DEV, 16)[0] for name in ARMS}
    for m in metrics.values():
        m["preserves_savings"] = report.admissible(m, metrics["base"])
    selected = choose(metrics)
    routed = {d: specialize(metrics, d) for d in ("math", "code")}
    record = dict(protocol=protocol, selected=selected, options=asdict(ARMS[selected]), routed=routed, dev=metrics)
    report.save(lock, record)
    print("Locked", selected, routed, flush=True)
    print(report.table(metrics), flush=True)
    return record


def pair(rows, baseline, policy, cases):
    if not policy.code_prefix:
        return report.paired(rows, baseline)
    # In a prefix experiment, verify both actual input hashes against the same source
    # question. Only the explicitly allowed assistant prefix may differ.
    from transformers import AutoTokenizer

    from runtime.request_state_setup import DEFAULT_MODEL_DIR
    from tokenization.run_model_eval import base_ids, render

    from .alternatives import assistant_prefix
    from .evaluation import fingerprint

    tok = AutoTokenizer.from_pretrained(DEFAULT_MODEL_DIR, local_files_only=True)
    base_hashes = {r["id"]: r["prompt_hash"] for r in baseline}
    matched = []
    for row in rows:
        case = cases[row["id"]]
        question = render(tok, case["prompt"]) if case.get("template", True) else case["prompt"]
        clean_hash = fingerprint(base_ids(tok, question))
        full_hash = fingerprint(base_ids(tok, question + assistant_prefix(case, policy)))
        if base_hashes[row["id"]] != clean_hash or row["prompt_hash"] != full_hash:
            raise ValueError(f"Unexpected input change for {row['id']}")
        matched.append(dict(row, prompt_hash=clean_hash))
    return report.paired(matched, baseline)


def effective(policy, domain):
    if domain == "math":
        return replace(policy, code_prefix=False)
    if domain == "code":
        return replace(policy, stop_math=False)
    return replace(policy, stop_math=False, code_prefix=False)


def source(root, split, path, domain):
    if split in ("external", "regression"):
        return path
    target = root / "sources" / f"{split}-{domain}.jsonl"
    target.parent.mkdir(parents=True, exist_ok=True)
    # Same question order and batch membership. The original driver batches per task.
    content = "".join(line for line in path.read_text().splitlines(keepends=True)
                      if (json.loads(line)["task"] == "gsm8k") == (domain == "math"))
    if target.exists():
        if target.read_text() != content:
            raise ValueError(f"Source subset drift: {target}")
    else:
        target.write_text(content)
    return target


def plan(root, record):
    """Deduplicate identical per-domain policies before inference, without reusing different prompts."""
    tasks = datasets()
    selected = record["selected"]
    routed = record["routed"]
    work = {}
    mapping = {}
    for split in ("fresh", "external", "regression", "reuse"):
        batch = 16 if split in ("fresh", "external") else 32
        profiles = {"base": dict(math="base", code="base"),
                    "single": dict(math=selected, code=selected), "routed": routed}
        domains = ("math", "code")
        if split == "fresh":
            profiles["stop"] = dict(math="stop", code="base")
        if split == "external":
            domains = ("code",)
        if split == "regression":
            # General mode falls back to R2. Also stress-test the math model outside its task.
            profiles = {"base": dict(general="base"), "single": dict(general=selected),
                        "math_stress": dict(general=routed["math"])}
            domains = ("general",)
        mapping[split] = {}
        for domain in domains:
            peers = {}
            for profile, choices in profiles.items():
                name = choices[domain]
                opts = effective(ARMS[name], domain)
                if opts == Options() or (split == "fresh" and opts == ARMS["stop"]):
                    key = (split, "base" if opts == Options() else "stop")
                    path = tasks[split]
                elif opts in peers:
                    key = peers[opts]
                    path = work[key][0]
                else:
                    key = (split if split in ("external", "regression") else f"{split}-{domain}", name)
                    path = source(root, split, tasks[split], domain)
                peers[opts] = key
                work[key] = path, batch
                mapping[split].setdefault(profile, {})[domain] = key
        if split in ("fresh", "external"):
            work[split, "phi"] = tasks[split], batch
            mapping[split]["phi"] = {d: (split, "phi") for d in domains}
    return work, mapping


def evaluate(root, gpus):
    record = freeze(root)
    work, _ = plan(root, record)
    todo = []
    for (folder, name), (path, batch) in work.items():
        if name == "base" and folder in ("reuse", "regression") and not (root / folder / name).exists():
            legacy = Path("outputs/quality") / ("test" if folder == "reuse" else folder) / "R2"
            if (legacy / "settings.json").exists():
                checked(root, folder, name, path, batch)
                continue
        count = len(path.read_text().splitlines())
        replay = storage.count(root / folder / name / "generations") == count
        shards = min(5, (count + batch - 1) // batch)
        if folder == "regression":
            shards = 5
        for job in jobs(root, folder, path, [name], 1 if replay else shards, batch):
            if replay:
                job = Job(job.name, (*job.args, "--score-only"), 0)
            todo.append(job)
    todo.sort(key=lambda j: j.mib == 0)
    if todo:
        Pool(root, gpus).execute(todo)
    summarize(root, record)


def combine(groups, cases):
    pieces = {}
    for domain, values in groups.items():
        for row in values:
            if domain == "general" or (row["task"] == "gsm8k") == (domain == "math"):
                if row["id"] in pieces:
                    raise ValueError("Duplicate profile assignment")
                pieces[row["id"]] = row
    if set(pieces) != set(cases):
        raise ValueError("Missing or unexpected profile samples")
    return list(pieces.values())


def prefix_audit(rows, baseline):
    """Count exact prefixes, since a changed batch mask can affect floating point decoding."""
    before = {row["id"]: row for row in baseline}
    sample = [row for row in rows if row["task"] == "gsm8k"]
    counts = {k: sum(row[k] == before[row["id"]][k][:len(row[k])] for row in sample)
              for k in ("emitted_ids", "expanded_ids", "text")}
    return dict(n=len(sample), **counts)


def summarize(root, record):
    from .audit import saved_positions

    inputs = datasets()
    work, mapping = plan(root, record)
    runs = {key: checked(root, *key, path, batch)[1] for key, (path, batch) in work.items()}
    result = {"selected": record["selected"], "routed": record["routed"]}
    for split, profiles in mapping.items():
        cases = {r["id"]: r for r in map(json.loads, inputs[split].read_text().splitlines())}
        by_name = {name: combine({d: runs[k] for d, k in parts.items()}, cases) for name, parts in profiles.items()}
        stats = {name: report.summarize(rows) for name, rows in by_name.items()}
        delta = {}
        for name, rows in by_name.items():
            metrics = stats[name]
            metrics["stops"] = sum("stop_char" in row for row in rows)
            code = ARMS[profiles[name]["code"][1]] if name != "phi" and "code" in profiles[name] else Options()
            if name != "base":
                delta[name] = pair(rows, by_name["base"], code, cases)
            if split != "regression":
                metrics["saved_positions"] = saved_positions(rows)
                metrics["actual_positions"] = {
                    task: {k: sum(r[k] for r in rows if r["task"] == task)
                           for k in ("input_units", "output_units", "output_base")} for task in metrics["tasks"]}
                metrics["retains_absolute_savings"] = all(
                    metrics["saved_positions"][domain][key] * 10 >= value * 9
                    for domain, parts in stats["base"]["saved_positions"].items() for key, value in parts.items())
            if split in ("fresh", "reuse"):
                metrics["preserves_savings"] = report.admissible(metrics, stats["base"])
                metrics["math_diagnostics"] = report.marked_summary(rows, cases)
            if split == "external":
                metrics["by_level"] = {}
                for level in ("Easy", "Medium"):
                    subset = [r for r in rows if cases[r["id"]]["difficulty"] == level]
                    metrics["by_level"][level] = dict(n=len(subset), passed=sum(r["correct"] for r in subset))
        section = dict(metrics=stats, versus_base=delta, sources=profiles)
        if split in ("fresh", "reuse"):
            if profiles["single"]["code"] == profiles["routed"]["code"]:
                section["routed_vs_single"] = report.paired(by_name["routed"], by_name["single"])
            if effective(ARMS[record["selected"]], "math") == ARMS["stop"]:
                section["stop_prefixes"] = prefix_audit(by_name["single"], by_name["base"])
        if split == "fresh":
            section["routed_vs_stop"] = pair(by_name["routed"], by_name["stop"],
                                             ARMS[record["routed"]["code"]], cases)
        report.save(root / split / "summary.json", section)
        result[split] = section
    report.save(root / "summary.json", result)
    print("Wrote", root / "summary.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("dev", "freeze", "final", "report", "all"))
    parser.add_argument("--output", type=Path, default=ROOT)
    parser.add_argument("--gpus", default="auto")
    args = parser.parse_args()
    root = args.output
    root.mkdir(parents=True, exist_ok=True)
    if args.action in ("all", "dev") and not (root / "selection.json").exists():
        develop(root, args.gpus)
    if args.action == "freeze":
        freeze(root)
    if args.action in ("all", "final"):
        evaluate(root, args.gpus)
    if args.action == "report":
        summarize(root, freeze(root))


if __name__ == "__main__":
    main()
