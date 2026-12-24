"""Run one single-process CUDA benchmark on an idle H100 and log competing jobs."""

import argparse
import csv
import fcntl
import itertools
import json
import os
import subprocess
import time
from contextlib import ExitStack, contextmanager
from functools import cache
from pathlib import Path

LOCKS = Path("outputs/recovery/longrope/locks")
FIELDS = "index,uuid,name,utilization.gpu,memory.used,memory.total,power.draw,clocks.sm,temperature.gpu,driver_version"


def query(kind, fields, uuid=None):
    cmd = ["nvidia-smi", f"--query-{kind}={fields}", "--format=csv,noheader,nounits"]
    if uuid:
        cmd += ["-i", uuid]
    data = subprocess.check_output(cmd, text=True, timeout=10)
    return list(
        csv.DictReader(
            data.splitlines(), fieldnames=fields.split(","), skipinitialspace=True
        )
    )


@cache
def nvml_device(uuid):
    import pynvml

    pynvml.nvmlInit()
    return pynvml, pynvml.nvmlDeviceGetHandleByUUID(uuid)


def nvml_snapshot(uuid):
    """Avoid launching two nvidia-smi processes per GPU per sample on busy hosts."""
    nv, handle = nvml_device(uuid)
    mem = nv.nvmlDeviceGetMemoryInfo(handle, version=nv.nvmlMemory_v2)
    return {
        "index": str(nv.nvmlDeviceGetIndex(handle)),
        "uuid": nv.nvmlDeviceGetUUID(handle),
        "name": nv.nvmlDeviceGetName(handle),
        "utilization.gpu": str(nv.nvmlDeviceGetUtilizationRates(handle).gpu),
        "memory.used": str(mem.used // 2**20),
        "memory.total": str(mem.total // 2**20),
        "power.draw": str(nv.nvmlDeviceGetPowerUsage(handle) / 1000),
        "clocks.sm": str(nv.nvmlDeviceGetClockInfo(handle, nv.NVML_CLOCK_SM)),
        "temperature.gpu": str(
            nv.nvmlDeviceGetTemperature(handle, nv.NVML_TEMPERATURE_GPU)
        ),
        "driver_version": nv.nvmlSystemGetDriverVersion(),
        "pids": [p.pid for p in nv.nvmlDeviceGetComputeRunningProcesses(handle)],
        "time": time.time(),
    }


def snapshot(uuid):
    if os.environ.get("FLASHZIP_NVML") == "1":
        return nvml_snapshot(uuid)
    [row] = query("gpu", FIELDS, uuid)
    apps = query("compute-apps", "gpu_uuid,pid,used_memory", uuid)
    return {**row, "time": time.time(), "pids": [int(app["pid"]) for app in apps]}


def idle(row):
    return (
        "H100" in row["name"]
        and not row.get("pids")
        and int(row["memory.used"]) < 256
        and int(row["utilization.gpu"]) == 0
    )


@contextmanager
def reserve(pool, seconds):
    """Respect the existing queue locks, checking again after acquiring one."""
    stop = time.monotonic() + seconds
    LOCKS.mkdir(parents=True, exist_ok=True)
    while True:
        for gpu in query("gpu", FIELDS):
            if int(gpu["index"]) not in pool or not idle(gpu):
                continue
            with ExitStack() as stack:
                try:
                    handle = stack.enter_context(
                        (LOCKS / ("gpu-" + gpu["index"])).open("a+")
                    )
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                before = [snapshot(gpu["uuid"])]
                if not idle(before[0]):
                    continue
                time.sleep(1)
                before.append(snapshot(gpu["uuid"]))
                if idle(before[-1]):
                    yield before, handle.fileno()
                    return
        if time.monotonic() >= stop:
            raise TimeoutError("No idle H100 available within the requested wait")
        time.sleep(2)


def summarize(before, samples):
    # nvidia-smi reports host PIDs even when Python runs in a PID namespace.
    pids = sorted({pid for row in samples for pid in row["pids"]})
    gaps = [b["time"] - a["time"] for a, b in itertools.pairwise(samples)]
    gap = max(gaps, default=0)
    clean = (
        len(before) == 2
        and all(idle(row) for row in before)
        and len(pids) == 1
        and gap < 3
        and all(row["uuid"] == before[0]["uuid"] for row in samples)
    )
    return {
        "before": before,
        "samples": len(samples),
        "compute_pids": pids,
        "max_gap_seconds": gap,
        "single_process_observed": clean,
    }


def run(out, pool, seconds, command):
    out.mkdir(parents=True, exist_ok=False)
    print("Waiting for an idle device in", pool, flush=True)
    with reserve(pool, seconds) as (before, fd):
        gpu = before[-1]
        print("Reserved", gpu, flush=True)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu["uuid"])
        samples = []
        with (
            (out / "samples.jsonl").open("x") as stream,
            subprocess.Popen(command, env=env, pass_fds=(fd,)) as process,
        ):
            try:
                while process.poll() is None:
                    row = snapshot(gpu["uuid"])
                    samples.append(row)
                    print(json.dumps(row), file=stream, flush=True)
                    try:
                        process.wait(timeout=0.85)
                    except subprocess.TimeoutExpired:
                        pass
            except BaseException:
                # Terminate only the benchmark started here, never other jobs.
                if process.poll() is None:
                    process.terminate()
                raise
        result = summarize(before, samples)
        result.update(command=command, returncode=process.returncode)
        (out / "monitor.json").write_text(json.dumps(result, indent=2) + "\n")
        print("Monitor", result, flush=True)
        return process.returncode or (0 if result["single_process_observed"] else 2)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--output", type=Path, required=True, help="Fresh monitoring directory"
    )
    p.add_argument(
        "--gpus", required=True, help="Allowed physical indices, comma-separated"
    )
    p.add_argument(
        "--wait", default=0, type=float, help="Maximum idle-device wait in seconds"
    )
    p.add_argument("command", nargs=argparse.REMAINDER)
    args = p.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command or args.wait < 0:
        p.error("Expected a nonnegative wait and a command following --")
    raise SystemExit(
        run(args.output, [int(i) for i in args.gpus.split(",")], args.wait, command)
    )


if __name__ == "__main__":
    main()
