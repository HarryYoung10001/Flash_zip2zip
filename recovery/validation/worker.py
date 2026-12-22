"""Isolated single-host workers. A lock is inherited by each live subprocess."""

import fcntl
import json
import os
import subprocess
import sys
import time
from contextlib import ExitStack, contextmanager

from recovery.queue import choose, memory

from .matrix import OUT, experiment

PY = sys.executable
LOGS = OUT / "logs"
PILOTS = ("E4-3", "E5-5", "E6-3", "E8-1", "E8-2")


@contextmanager
def lock(path, blocking=True):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX | (0 if blocking else fcntl.LOCK_NB))
        yield f


@contextmanager
def devices(pool, maximum, threshold, train=False, root=OUT, prefer_free=False):
    while True:
        with ExitStack() as stack:
            with lock(root / "locks/allocate"):
                free = memory(pool)
                for i in pool:
                    try:
                        stack.enter_context(lock(root / f"locks/gpu-{i}", False))
                    except BlockingIOError:
                        free.pop(i)
                if train:
                    selected = choose(free, maximum, threshold)
                else:
                    # During evaluation sweeps, prefer cards with the most headroom.
                    selected = sorted(
                        (i for i in free if free[i] >= threshold),
                        key=free.get,
                        reverse=prefer_free,
                    )[:1]
                # Acquire just the selected devices before releasing the allocator lock.
                stack.close()
                handles = [
                    stack.enter_context(lock(root / f"locks/gpu-{i}")) for i in selected
                ]
            if selected:
                yield (
                    selected,
                    min(free[i] for i in selected),
                    [f.fileno() for f in handles],
                )
                return
        time.sleep(20)


def job(
    key,
    pool,
    command,
    maximum=1,
    threshold=32000,
    train=False,
    root=OUT,
    prefer_free=False,
):
    logs = root / "logs"
    logs.mkdir(exist_ok=True, parents=True)
    log = logs / (key + ".log")
    for attempt in range(4):
        with devices(pool, maximum, threshold, train, root, prefer_free) as (
            selected,
            free,
            fds,
        ):
            env = dict(
                os.environ,
                CUDA_VISIBLE_DEVICES=",".join(map(str, selected)),
                TOKENIZERS_PARALLELISM="false",
                OMP_NUM_THREADS="4",
                RAYON_NUM_THREADS="2",
                OPENBLAS_NUM_THREADS="1",
                PYTHONUNBUFFERED="1",
                PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True",
            )
            args = [PY, "-m"]
            if train:
                args += [
                    "torch.distributed.run",
                    "--standalone",
                    f"--nproc-per-node={len(selected)}",
                    "-m",
                ]
            args += command
            if train and (attempt or free < threshold + 14000):
                args += ["--low-memory"]
            print(time.ctime(), key, selected, args, flush=True)
            with log.open("ab") as out:
                start = time.time()
                p = subprocess.Popen(
                    args, env=env, stdout=out, stderr=subprocess.STDOUT, pass_fds=fds
                )
                code = p.wait()
            with (root / "jobs.jsonl").open("a") as f:
                print(
                    json.dumps(
                        {
                            "key": key,
                            "gpus": selected,
                            "command": args,
                            "started": start,
                            "seconds": time.time() - start,
                            "status": code,
                        }
                    ),
                    file=f,
                )
            if code == 0:
                return
            if train and attempt:
                maximum = max(1, len(selected) // 2)
            if not train and attempt == 0:
                with log.open("rb") as f:
                    f.seek(max(0, f.seek(0, 2) - 8192))
                    if b"out of memory" in f.read().lower():
                        threshold = min(54000, threshold + 6000)
        time.sleep(15)
    raise RuntimeError(f"{key} failed, see {log}")


def training(name, pool, limit, pilot=False):
    exp = experiment(name)
    folder = "pilot" if pilot else "train"
    dest = OUT / folder / name
    command = [
        "recovery.train",
        "--arm",
        exp.base,
        "--validation",
        name,
        "--output",
        str(OUT),
    ]
    if pilot:
        command += ["--pilot"]
    if not (dest / "done.json").exists():
        job(
            folder + "-" + name,
            pool,
            command,
            limit,
            42000 if name.startswith("E8") else 32000,
            True,
        )
    step = json.loads((dest / "done.json").read_bytes())["steps"]
    expected = (2 if name.startswith("E5") else 6002) if pilot else exp.step
    point = dest / f"step-{expected:05d}"
    if step != expected or not (point / "verified.json").exists():
        raise ValueError("Missing final checkpoint")
    if pilot and not (point / "smoke.json").exists():
        job("smoke-" + name, pool, ["recovery.smoke", str(point)])


def pilot(pool, limit):
    for name in PILOTS:
        training(name, pool, limit, True)
    if not (OUT / "pilot/boundary.json").exists():
        job("boundary", pool, ["recovery.validation.boundary"])
