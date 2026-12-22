"""A local process pool for independent single-GPU jobs with bounded OOM retries."""
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass


@dataclass(frozen=True)
class Job:
    name: str
    args: tuple
    mib: int = 20000


def free_memory():
    text = subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.free",
                                    "--format=csv,noheader,nounits"], text=True)
    return {int(x): int(y) for x, y in (line.split(",") for line in text.splitlines())}


def allowed(gpus):
    available = set(free_memory())
    visible = os.getenv("CUDA_VISIBLE_DEVICES")
    if visible is not None:
        available.intersection_update(int(v) for v in visible.split(",") if v.strip())
    if gpus != "auto":
        available.intersection_update(int(v) for v in gpus.split(",") if v.strip())
    if not available:
        raise RuntimeError("No visible GPU")
    return available


class Pool:
    def __init__(self, root, gpus, *, timeout=1800):
        self.logs = root / "logs"
        self.logs.mkdir(exist_ok=True, parents=True)
        self.devices = allowed(gpus)
        self.timeout = timeout

    def execute(self, jobs):
        running = {}
        waiting = [(j, 0, None) for j in jobs]
        last = time.monotonic()
        try:
            while waiting or running:
                for gpu, (process, job, attempt, log) in list(running.items()):
                    status = process.poll()
                    if status is None:
                        continue
                    del running[gpu]
                    last = time.monotonic()
                    if status:
                        tail = log.read_text(errors="replace")[-4000:]
                        if "out of memory" in tail.lower() and attempt < 2:
                            waiting.append((job, attempt + 1, gpu))
                            print("retry", job.name, "after GPU memory pressure", flush=True)
                        else:
                            raise RuntimeError(f"{job.name} failed ({status}) in {log}\n{tail}")
                    else:
                        print("completed", job.name, flush=True)
                if waiting:
                    memory = free_memory()
                    idle = sorted(self.devices - set(running), key=memory.get, reverse=True)
                    for gpu in idle:
                        index = next((i for i, (j, attempt, avoid) in enumerate(waiting)
                                      if memory[gpu] >= j.mib + attempt * 2048 and
                                      (avoid != gpu or not any(
                                          x != gpu and x not in running and memory[x] >= j.mib + attempt * 2048
                                          for x in idle))), None)
                        if index is None:
                            continue
                        job, attempt, _ = waiting.pop(index)
                        args = [str(a) for a in job.args]
                        if attempt and args[:2] == ["quality.training", "train"] and "--checkpointing" not in args:
                            args.append("--checkpointing")
                        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS="3",
                                   RAYON_NUM_THREADS="2", MKL_NUM_THREADS="3", TOKENIZERS_PARALLELISM="false",
                                   HF_HUB_OFFLINE="1", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
                        path = self.logs / (job.name + ".log")
                        with path.open("a") as file:
                            print(json.dumps(dict(gpu=gpu, args=args, attempt=attempt, free_mib=memory[gpu],
                                                  at=time.time())), file=file, flush=True)
                            child = subprocess.Popen([sys.executable, "-u", "-m", *args],
                                                     stdout=file, stderr=subprocess.STDOUT, env=env)
                        print("launched", job.name, "GPU", gpu, "PID", child.pid, flush=True)
                        running[gpu] = child, job, attempt, path
                        last = time.monotonic()
                if not running and waiting and time.monotonic() - last > self.timeout:
                    raise RuntimeError(f"Timed out waiting for GPU memory, {waiting[0][0].name} pending")
                if running or waiting:
                    time.sleep(3)
        finally:
            for proc, *_ in running.values():
                if proc.poll() is None:
                    proc.terminate()
            for proc, *_ in running.values():
                proc.wait()
