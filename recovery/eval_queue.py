"""Resume baseline workers without overlapping original tmux sessions or training jobs."""
import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from quality import storage
from quality.schedule import free_memory

from .eval_data import COUNTS, ROOT

# The original jobs are allowed to finish. Their session owns its device until exit.
ORIGINAL = {"z2z-eval-r2": (2, ("R2",)), "z2z-eval-base": (6, ("R0", "R2-off"))}
OUT = Path("outputs/recovery/eval")
NAMES = ("R2", "R0", "R2-off")
TOTAL = sum(COUNTS.values())


def sessions():
    result = subprocess.run(["tmux", "list-sessions", "-F", "#{session_name}"],
                            capture_output=True, text=True, check=True)
    return set(result.stdout.splitlines())


def retryable(status, tail):
    return status in (-9, -15, 137, 143) or any(word in tail.lower() for word in (
        "out of memory", "input/output error", "stale file handle", "device is busy",
        "cuda error: unknown error", "cuda error: initialization error",
    ))


def check_output(folder):
    path = folder / "rows"
    # Do not treat a journal with repeated IDs as a complete evaluation.
    if storage.count(path) < TOTAL:
        return False
    with (ROOT / "cases.jsonl").open() as file:
        expected = {r["id"]: r["prompt_hash"] for r in map(json.loads, file)}
    for row in storage.entries(path):
        if expected.pop(row["id"], None) != row["prompt_hash"]:
            raise ValueError(f"Duplicate or mismatched prediction in {path}")
    if expected:
        raise ValueError(f"Incomplete baseline {path}")
    return True


def launch(name, gpu, attempt, lock):
    args = [sys.executable, "-u", "-m", "recovery.evaluate", "run", "--arm", name.removesuffix("-off")]
    if name.endswith("-off"):
        args.append("--off")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS="3", RAYON_NUM_THREADS="2",
               TOKENIZERS_PARALLELISM="false", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    (OUT / f"{name}.exit").unlink(missing_ok=True)
    with (OUT / f"{name}.log").open("a") as log:
        print(f"Resuming {name} on GPU {gpu}, attempt {attempt}", file=log, flush=True)
        # Keep the exclusive lock alive through the last child, even if this supervisor exits.
        return subprocess.Popen(args, env=env, stdout=log, stderr=subprocess.STDOUT, pass_fds=(lock.fileno(),))


def supervise(lock, devices, interval):
    running, done, attempts, failures = {}, set(), {}, {}
    while True:
        busy = {}
        for session in sessions() & ORIGINAL.keys():
            gpu, names = ORIGINAL[session]
            if session == "z2z-eval-base" and (OUT / "R0.exit").exists():
                names = ("R2-off",)
            busy.update(dict.fromkeys(names, gpu))
        for name, (proc, gpu) in list(running.items()):
            rc = proc.poll()
            if rc is None:
                busy[name] = gpu
            else:
                del running[name]
                (OUT / f"{name}.exit").write_text(f"{rc}\n")
        try:
            free = free_memory() if devices - set(busy.values()) else {}
        except (OSError, subprocess.CalledProcessError, ValueError) as error:
            print(f"Unable to read GPU memory, deferring launches. {error}", flush=True)
            free = {}
        for name in NAMES:
            if name in busy or name in done or name in failures:
                continue
            where = OUT / "full" / name
            if check_output(where):
                (OUT / f"{name}.exit").write_text("0\n")
                done.add(name)
                continue
            exit_path = OUT / f"{name}.exit"
            log = OUT / f"{name}.log"
            if exit_path.exists():
                code = int(exit_path.read_text().strip())
                if not retryable(code, log.read_text(errors="replace")[-6000:]):
                    failures[name] = f"Non-transient exit {code}, see {log}"
                    continue
            previous, attempts_so_far = attempts.get(name, (-1, 0))
            count = storage.count(where / "rows")
            attempt = 1 if count > previous else attempts_so_far + 1
            if attempt > 4:
                failures[name] = f"No progress after four retries, see {log}"
                continue
            if name == "R2-off" and "R0" not in done:
                if "R0" in failures:
                    failures[name] = "R0 failed"
                continue
            available = {i: free[i] for i in devices - set(busy.values()) if free.get(i, 0) >= 40000 + 3000*attempt}
            if available:
                gpu = max(available, key=available.get)
                running[name] = (launch(name, gpu, attempt, lock), gpu)
                attempts[name] = (count, attempt)
                busy[name] = gpu
        progress = dict(reserved=busy, complete=sorted(done), failed=failures, retries=attempts, at=time.time())
        print(json.dumps(progress), flush=True)
        temp = OUT / "supervisor.tmp"
        temp.write_text(json.dumps(progress, indent=2) + "\n")
        temp.replace(OUT / "supervisor.json")
        if len(done) + len(failures) == len(NAMES):
            if failures:
                raise RuntimeError(failures)
            return
        time.sleep(interval)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gpus", default="2,6")
    parser.add_argument("--interval", type=int, default=30)
    args = parser.parse_args()
    devices = {int(x) for x in args.gpus.split(",")}
    if not devices or args.interval < 1:
        parser.error("Set a positive interval and at least one GPU")
    OUT.mkdir(exist_ok=True, parents=True)
    with (OUT / "supervisor.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        supervise(lock, devices, args.interval)


if __name__ == "__main__":
    main()
