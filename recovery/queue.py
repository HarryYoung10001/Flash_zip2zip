"""Single-host tmux queue. Rerun the same command after a host or scheduler restart."""

import argparse
import fcntl
import json
import os
import shlex
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from quality.storage import count

from .setup import LOCK, ROOT, sha256

OUT = Path("outputs/recovery")
LOGS = OUT / "queue"
ARMS = ("E1", "E2", "E3")
PYTHON = sys.executable


def active(session):
    return (
        subprocess.run(
            ["tmux", "has-session", "-t", "=" + session], capture_output=True, check=False
        ).returncode
        == 0
    )


def launch(name, command, devices=()):
    """Job output is append-only. A restarted parent can attach to a live child."""
    session = "z2z-" + name
    logfile = LOGS / (name + ".log")
    result = LOGS / (name + ".exit")
    if not active(session):
        result.unlink(missing_ok=True)
        env = [
            "env",
            "OMP_NUM_THREADS=4",
            "OPENBLAS_NUM_THREADS=1",
            "RAYON_NUM_THREADS=2",
            "TOKENIZERS_PARALLELISM=false",
            "PYTHONUNBUFFERED=1",
            "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True",
            "CUDA_VISIBLE_DEVICES=" + ",".join(map(str, devices)),
        ]
        cmd = shlex.join([*env, *command])
        print(time.ctime(), session, cmd, flush=True)
        script = f"{cmd} >>{logfile} 2>&1; echo $? >{result}"
        subprocess.run(
            ["tmux", "new-session", "-d", "-s", session, "-c", os.getcwd(), "bash", "-c", script], check=True
        )
    while active(session):
        time.sleep(3)
    if not result.exists() or result.read_text().strip() != "0":
        raise RuntimeError(f"{session} failed, inspect {logfile}")
    print(time.ctime(), session, "complete", flush=True)


def memory(pool):
    query = ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"]
    table = {
        int(i): int(m)
        for i, m in (line.split(",") for line in subprocess.check_output(query, text=True).splitlines())
    }
    return {i: table[i] for i in pool}


def choose(free, maximum, threshold):
    available = sorted((i for i in free if free[i] >= threshold), key=free.get, reverse=True)
    for n in (4, 2, 1):
        if n <= min(maximum, len(available)):
            return available[:n]
    return []


def train(arm, pool, pilot):
    name = ("pilot-" if pilot else "train-") + arm
    maximum = min(len(pool), 4)
    for attempt in range(4):
        while not (devices := choose(free := memory(pool), maximum, 32_000)):
            time.sleep(30)
        command = [
            PYTHON,
            "-m",
            "torch.distributed.run",
            "--standalone",
            f"--nproc-per-node={len(devices)}",
            "-m",
            "recovery.train",
            "--arm",
            arm,
        ]
        if pilot:
            command.append("--pilot")
        if attempt or min(free[i] for i in devices) < 45_000:
            command.append("--low-memory")
        try:
            launch(name, command, devices)
        except RuntimeError:
            if attempt == 3:
                raise
            maximum = max(1, len(devices) // 2)
            time.sleep(30)
            continue
        break
    folder = OUT / ("pilot" if pilot else "train") / arm
    expected = 2 if pilot else 8000
    if json.loads((folder / "done.json").read_text())["steps"] != expected:
        raise RuntimeError(f"Incomplete {name}")
    if pilot:
        launch("smoke-" + arm, [PYTHON, "-m", "recovery.smoke", str(folder / "step-00002")], devices[:1])


def evaluate(arm, pool):
    for off in (False, True):
        name = arm + ("-off" if off else "")
        command = [
            PYTHON,
            "-m",
            "recovery.evaluate",
            "run",
            "--arm",
            arm,
            "--checkpoint",
            str(OUT / "train" / arm / "step-08000"),
        ]
        if off:
            command.append("--off")
        for attempt in range(5):
            while not (devices := choose(memory(pool), 1, 42_000)):
                time.sleep(60)
            try:
                launch("eval-" + name, command, devices)
                break
            except RuntimeError:
                if attempt == 4:
                    raise
                time.sleep(60)


def check_inputs():
    """Check that each window file comes from the frozen, post-exclusion selection."""
    for name, expected in LOCK["inputs"].items():
        if sha256(ROOT / name) != expected:
            raise ValueError(f"Input mismatch: {name}")
    if sha256(ROOT / "mix-final.jsonl") != json.loads((ROOT / "mix-final-audit.json").read_text())["sha256"]:
        raise ValueError("Changed mixed corpus")
    excluded = json.loads((ROOT / "demo-exclude.json").read_text())
    for domain in ("math", "code"):
        selected = json.loads((OUT / "selection" / domain / "selection.json").read_text())
        if (
            selected["scored"] < 32000
            or selected["source_sha256"] != sha256(ROOT / f"{domain}.jsonl")
            or selected["excluded_demonstrations"] != excluded[domain]
        ):
            raise ValueError("Incomplete selection or changed pool")
        blocked = set(excluded[domain])
        for split in ("dev", "E1", "E2"):
            path = ROOT / split / f"{domain}.jsonl"
            if sha256(path) != selected[f"{split}_sha256"]:
                raise ValueError(f"Unexpected {split} input")
            with path.open() as f:
                ids = [json.loads(line)["id"] for line in f]
            if (
                len(ids) != (128 if split == "dev" else 16000)
                or len(set(ids)) != len(ids)
                or blocked.intersection(ids)
            ):
                raise ValueError(f"Duplicate or excluded task in {path}")
            if split == "dev":
                blocked.update(ids)


def evaluate_and_report(arm, devices):
    # Baseline workers have their own supervisor and may still be running.
    while any(count(OUT / "eval" / "full" / name / "rows") < 6169 for name in ("R2", "R0", "R2-off")):
        supervisor = OUT / "eval" / "supervisor.json"
        if supervisor.exists() and json.loads(supervisor.read_text())["failed"]:
            raise RuntimeError(f"Baseline recovery stopped, see {supervisor}")
        time.sleep(60)
    evaluate(arm, devices)
    launch("report-" + arm, [PYTHON, "-m", "recovery.evaluate", "report", "--arm", arm])


def speculative_control(pool):
    """Run the paired control once, after all recovery reports are available."""
    root = OUT / "eval"
    missing = [arm for arm in ARMS if not (root / f"{arm}.json").is_file()]
    if missing:
        raise RuntimeError(f"Recovery reports missing for {missing}. Resume the main queue first.")
    command = [PYTHON, "-m", "recovery.speculative"]
    if (root / "speculative/full/report.json").is_file():
        launch("report-speculative", [*command, "report"])
        return
    while not (devices := choose(memory(pool), 1, 24_000)):
        time.sleep(60)
    launch("eval-speculative", [*command, "run"], devices)


def run(gpus, evaluation_gpus):
    check_inputs()
    launch("verify-models", [PYTHON, "-m", "recovery.setup", "--models"])
    for part in ("mix", "dev", "E1", "E2"):
        launch("windows-" + part, [PYTHON, "-m", "recovery.windows", part])
    # Pilots have a separate checkpoint namespace. Do not advance on failure.
    with ThreadPoolExecutor(3) as pool, ThreadPoolExecutor(1) as evaluator:
        free = memory(gpus)
        ready = sorted([i for i in gpus if free[i] >= 32000], key=free.get, reverse=True)
        if len(ready) >= 3:
            futures = [pool.submit(train, arm, [gpu], True) for arm, gpu in zip(ARMS, ready, strict=False)]
            for future in futures:
                future.result()
        else:
            for arm in ARMS:
                train(arm, gpus, True)
        # Give each concurrent formal run four disjoint devices. Reuse the
        # same deterministic data order even after a smaller-world restart.
        groups = [gpus[:4]]
        if len(gpus) >= 8:
            groups.append(gpus[4:8])
        reports = []
        for start in range(0, len(ARMS), len(groups)):
            jobs = list(zip(ARMS[start:], groups, strict=False))
            futures = [pool.submit(train, arm, group, False) for arm, group in jobs]
            for future in futures:
                future.result()
            for arm, group in jobs:
                if evaluation_gpus:
                    reports.append(evaluator.submit(evaluate_and_report, arm, evaluation_gpus))
                else:
                    evaluate_and_report(arm, group)
        for future in reports:
            future.result()
    speculative_control(evaluation_gpus or gpus)
    print(time.ctime(), "All training and evaluation runs complete", flush=True)


def status():
    for domain in ("math", "code"):
        directory = OUT / "selection" / domain
        prepared = directory / "prepare.json"
        if prepared.exists():
            cache = Path(json.loads(prepared.read_text())["manifest"]).parent
            print(
                domain,
                "complete"
                if (directory / "selection.json").exists()
                else f"{len(list(cache.glob('*.npz')))} shards",
            )
    for kind in ("pilot", "train"):
        for arm in ARMS:
            folder = OUT / kind / arm
            log = folder / "metrics.jsonl"
            if not log.exists():
                continue
            events = [
                json.loads(line)
                for line in log.read_bytes().splitlines(keepends=True)
                if line.endswith(b"\n")
            ]
            recent = [r for r in events if r["event"] == "update"][-30:]
            if recent:
                last = recent[-1]
                seconds = sum(r["seconds"] for r in recent) / len(recent)
                points = sorted(p.parent.name for p in folder.glob("step-*/verified.json"))
                print(
                    kind,
                    arm,
                    "step",
                    last["step"],
                    "loss",
                    round(last["loss"], 4),
                    "grad",
                    round(last["grad_norm"], 4),
                    "seconds/update",
                    round(seconds, 2),
                    "verified",
                    points[-1:] or "pending",
                    "updated",
                    time.ctime(last["at"]),
                )
    for name in ("R0", "R2", "R2-off", "E1", "E1-off", "E2", "E2-off", "E3", "E3-off"):
        print("eval", name, count(OUT / "eval" / "full" / name / "rows"))
    print("speculative pairs", count(OUT / "eval/speculative/full/rows"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("run", "status", "speculative"))
    parser.add_argument("--gpus", default=os.getenv("CUDA_VISIBLE_DEVICES", "0,1,2,3"))
    parser.add_argument("--eval-gpus", help="Separate pool for evaluation alongside subsequent arms")
    parser.add_argument(
        "--wait", action="store_true", help="Wait for data jobs (run) or the current recovery queue (speculative)"
    )
    args = parser.parse_args()
    if args.action == "status":
        status()
        return
    gpus = [int(i) for i in args.gpus.split(",")]
    evaluation_gpus = [int(i) for i in args.eval_gpus.split(",")] if args.eval_gpus else []
    if args.action == "speculative" and evaluation_gpus:
        gpus = []
    if len(set(gpus + evaluation_gpus)) != len(gpus + evaluation_gpus):
        parser.error("List unique GPU indices")
    LOGS.mkdir(exist_ok=True, parents=True)
    with (LOGS / "lock").open("a") as lock:
        if args.action == "speculative":
            if args.wait:
                print(time.ctime(), "Waiting for the recovery queue lock", flush=True)
            fcntl.flock(lock, fcntl.LOCK_EX | (0 if args.wait else fcntl.LOCK_NB))
            speculative_control(evaluation_gpus or gpus)
            return
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.wait:
            pending = [
                ROOT / "mix-final-audit.json",
                *(OUT / "selection" / d / "selection.json" for d in ("math", "code")),
            ]
            for file in pending:
                print(time.ctime(), "Waiting for", file, flush=True)
                while not file.exists():
                    time.sleep(10)
            while active("z2z-windows"):
                time.sleep(10)
        run(gpus, evaluation_gpus)


if __name__ == "__main__":
    main()
