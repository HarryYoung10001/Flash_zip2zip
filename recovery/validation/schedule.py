"""Dependency-aware train and evaluation queues for one validation run."""

import json
import subprocess
import sys
import time
import traceback
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait

from quality import storage

from .matrix import DATA, E0, GROUPS, OUT, TRAIN
from .worker import LOGS, job, lock, pilot, training


def read(path):
    return json.loads(path.read_bytes())


def prepare(pool):
    from .data import manifest

    if not (OUT / "manifest.json").exists():
        DATA.mkdir(exist_ok=True, parents=True)
        for task in ("ruler", "freeze"):
            subprocess.run(
                [sys.executable, "-m", "recovery.validation.data", task], check=True
            )
        if not (DATA / "process-summary.json").exists():
            subprocess.run(
                [sys.executable, "-m", "recovery.validation.process"], check=True
            )
        if not (DATA / "unit-summary.json").exists():
            job("units", pool, ["recovery.validation.units"], threshold=32000)
    manifest()


def status():
    from .worker import PILOTS

    data = {
        "prepared": (OUT / "manifest.json").exists(),
        "pilots": {},
        "training": {},
        "evaluations": {},
        "frozen": {},
    }
    for section, folder, keys in (
        ("training", "train", TRAIN),
        ("pilots", "pilot", PILOTS),
    ):
        for name in keys:
            path = OUT / folder / name
            if (path / "metrics.jsonl").exists():
                events = [
                    json.loads(s)
                    for s in (path / "metrics.jsonl").read_bytes().splitlines(True)
                    if s.endswith(b"\n")
                ]
                if events:
                    data[section][name] = {
                        "step": events[-1]["step"],
                        "done": (path / "done.json").exists(),
                    }
    for path in sorted((OUT / "eval").glob("*/*/settings.json")):
        info = path.parent / "done.json"
        data["evaluations"][str(path.parent.relative_to(OUT / "eval"))] = {
            "n": read(info)["n"]
            if info.exists()
            else storage.count(path.parent / "rows"),
            "done": info.exists(),
        }
    for path in (OUT / "frozen").glob("*.json"):
        data["frozen"][path.stem] = read(path)["winner"]
    data["boundary"] = (OUT / "pilot/boundary.json").exists()
    data["complete"] = (OUT / "complete.json").exists()
    return data


def finished(name, suite):
    parent = OUT / "probe" / name if suite == "probe" else OUT / "eval" / name / suite
    return (parent / "done.json").is_file()


def evaluate(name, suite, pool):
    if suite == "probe":
        cmd = ["recovery.validation.probe", name]
    else:
        cmd = ["recovery.validation.bench", name, suite]
    with lock(OUT / f"locks/{name}-{suite}"):
        if not finished(name, suite):
            threshold = 26000 if suite == "long" and name != "R0" else 42000
            job(f"eval-{name}-{suite}", pool, cmd, threshold=threshold)
        if not finished(name, suite):
            raise RuntimeError(f"No completion record for {name}/{suite}")


def freeze(path, fn, *args):
    from quality.evaluation import atomic

    if not path.exists():
        atomic(path, fn(*args))
    return read(path)


def queue():
    from .stats import choose_strength, freeze_winner, long_name

    # Keep E0 and dev tuning independent of training. Ready training runs can
    # enter the evaluation queue as soon as their checkpoint is verified.
    jobs = [(k, "long") for k in E0]
    jobs.extend((k, s) for k in ("R2-B", "E2-B", "E3-B") for s in ("dev", "main"))
    for base in ("E2", "R2"):
        tune = [f"E7-{base}-{x}" for x in (2, 4)]
        jobs.extend((k, "dev") for k in tune)
        if all(finished(k, "dev") for k in tune):
            freeze(OUT / f"strength-{base}.json", choose_strength, base)
            for s in ("dev", "main"):
                local = f"E7-{base}-local"
                jobs.append((local, s))
                if finished(local, s):
                    jobs.append((f"E7-{base}-random", s))
        jobs.extend((f"E7-{base}-standard", s) for s in ("dev", "main"))
    for k in ["E3-B", *GROUPS["E5-ablation"][1]]:
        jobs.append((k, "probe"))
        jobs.extend((k, s) for s in ("dev", "main"))
    for k in [*TRAIN, "E5-0", "E5-1"]:
        if k not in TRAIN or (OUT / "train" / k / "done.json").is_file():
            jobs.extend((k, s) for s in ("dev", "main"))
            if k.startswith("E8"):
                jobs.append((k, "probe"))
    jobs.extend((k, s) for k in E0 for s in ("dev", "main"))
    for k in ("R0", "R2-B", "E1-B", "E2-B", "E3-B"):
        jobs.append((k, "regression"))
        if k != "R0":
            jobs.append((k, "off"))
    for direction, (ref, names) in GROUPS.items():
        if not all(
            finished(k, s) for k in [ref, *names, "R2-B"] for s in ("main", "dev")
        ):
            continue
        chosen = freeze(
            OUT / f"frozen/{direction}.json", freeze_winner, direction, ref, names
        )
        for k in (ref, chosen["winner"]):
            for s in ("regression", "off", "long", "heldout"):
                target = long_name(k) if s == "long" else k
                if k.endswith("-random"):
                    local = k.replace("-random", "-local")
                    jobs.append((local, s))
                    if not finished(local, s):
                        continue
                jobs.append((target, s))
    return list(dict.fromkeys(jobs))


def run(pool, train_limit, eval_limit):
    from quality.evaluation import atomic

    prepare(pool)
    failed = set()
    LOGS.mkdir(exist_ok=True, parents=True)

    def train_all():
        pilot(pool, train_limit)
        for name in TRAIN:
            with lock(OUT / f"locks/training-{name}"):
                training(name, pool, train_limit)

    with ThreadPoolExecutor(1 + eval_limit) as executor:
        train_future = executor.submit(train_all)
        running = {}
        completed = 0
        while True:
            jobs = queue()
            for key in jobs:
                if len(running) >= eval_limit:
                    break
                if key not in failed and key not in running and not finished(*key):
                    running[key] = executor.submit(evaluate, *key, pool)
            if not running and train_future.done():
                train_future.result()
                if failed:
                    raise RuntimeError(f"Rerun to retry failed jobs {failed}")
                # Resolve follow-up jobs unlocked between the queue and completion checks.
                if any(not finished(*k) for k in queue()):
                    continue
                if len(list((OUT / "frozen").glob("*.json"))) != len(GROUPS):
                    raise ValueError("Incomplete winner selection")
                break
            pending = [*running.values()]
            if not train_future.done():
                pending.append(train_future)
            wait(pending, timeout=60, return_when=FIRST_COMPLETED)
            for key, future in list(running.items()):
                if future.done():
                    del running[key]
                    try:
                        future.result()
                    except (
                        RuntimeError,
                        ValueError,
                        OSError,
                        subprocess.SubprocessError,
                    ):
                        failed.add(key)
                        traceback.print_exc()
            progress = status()
            atomic(OUT / "status.json", progress)
            n = sum(int(info["done"]) for info in progress["evaluations"].values())
            if n != completed:
                completed = n
                # Refresh the human-readable interim report in a separate process.
                with (LOGS / "report.log").open("a") as log:
                    subprocess.run(
                        [sys.executable, "-m", "recovery.validation", "report"],
                        stdout=log,
                        stderr=log,
                        check=False,
                    )
    from .report import report

    report(final=True)
    atomic(OUT / "complete.json", {"at": time.time(), "seed": 42, "updates": 18000})
