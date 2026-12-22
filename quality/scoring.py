"""Offline scoring. Model-generated Python only executes in a fresh WASI instance."""

import json
import os
import re
import secrets
from decimal import Decimal
from functools import cached_property
from tempfile import NamedTemporaryFile
from threading import Lock, Timer

from .data import resource

NUMBER = r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
# Brute-force reference programs exhaust the default fuel during compatibility checks.
# Use the same limits for each arm, regardless of the generated program.
DEFAULT_LIMITS = (1_500_000_000, 3)
EXTENDED = {"humaneval/75": (15_000_000_000, 15), "humaneval/147": (15_000_000_000, 15),
            "mbpp/123": (2_000_000_000_000, 240)}


def math_score(reference, text):
    from tokenization.run_model_eval import score_answer

    gold = reference.rsplit("####", 1)[-1].strip().replace(",", "")
    if not re.fullmatch(NUMBER, gold):
        raise ValueError("Invalid GSM8K reference")
    strict = score_answer(text, gold, "gsm8k")
    last_line = bool(re.fullmatch(r"####\s*(" + NUMBER + r")", text.strip().split("\n")[-1].strip()))
    # Use the first marked number, otherwise the last number. Never select using the gold.
    marked = re.search(r"####\s*\$?\s*(" + NUMBER + r")", text)
    numbers = [marked[1]] if marked else re.findall(NUMBER, text)
    parsed = Decimal(numbers[-1].replace(",", "")) if numbers else None
    return dict(correct=parsed == Decimal(gold), strict=strict, last_line=last_line,
                parsed=parsed is not None, extraction="hash" if marked else "last" if numbers else "none")


# The candidate and the trusted tests are separate compilation units so an unfinished
# comment or triple-quoted string cannot suppress tests. No host filesystem is mounted.
GUEST = r"""
import json, sys
candidate, tests, marker = json.load(sys.stdin)
scope = {"__name__": "__candidate__"}
exec(compile(candidate, "<candidate>", "exec"), scope)
exec(compile(tests, "<tests>", "exec"), scope)
print("\n" + marker, flush=True)
"""


class Sandbox:
    def __init__(self):
        import wasmtime

        # A network-backed TMPDIR can cost seconds per test case. Keep just the
        # short-lived, private WASI stdin file on tmpfs where it is available.
        self.stdin_dir = "/dev/shm" if os.access("/dev/shm", os.W_OK | os.X_OK) else None
        self.wasm = wasmtime
        config = wasmtime.Config()
        config.consume_fuel = True
        config.epoch_interruption = True
        self.engine = wasmtime.Engine(config)
        path = resource("python-3.12.0.wasm", offline=True)
        self.module = wasmtime.Module.from_file(self.engine, str(path))
        self.linker = wasmtime.Linker(self.engine)
        self.linker.define_wasi()
        # Epoch interrupts only fire in guest code. A host-side sleep could exceed the deadline.
        def reject_wait(*_):
            raise wasmtime.Trap("Blocking waits are disabled")

        self.linker.allow_shadowing = True
        for imp in self.module.imports:
            if imp.name == "poll_oneoff":
                self.linker.define_func(imp.module, imp.name, imp.type, reject_wait)
        self.linker.allow_shadowing = False
        self.lock = Lock()
        if self.run("x = 1", "assert x == 1") != "passed":
            raise RuntimeError("Failed to start pinned WASI Python")

    def run(self, candidate, tests, *, limits=DEFAULT_LIMITS, detailed=False):
        marker = secrets.token_hex(16)
        out, err = bytearray(), bytearray()
        limit = 65536

        def collect(buf):
            def append(data):
                buf.extend(data[:limit + 1 - len(buf)])
            return append

        wasm = self.wasm
        # Epoch interruption is scoped to the engine. Never share an active epoch.
        with self.lock, NamedTemporaryFile(dir=self.stdin_dir) as file, wasm.Store(self.engine) as store:
            store.set_limits(memory_size=128 * 1024 * 1024)
            store.set_fuel(limits[0])
            store.set_epoch_deadline(1)
            wasi = wasm.WasiConfig()
            wasi.argv = ["python", "-I", "-B", "-c", GUEST]
            file.write(json.dumps([candidate, tests, marker]).encode())
            file.flush()
            wasi.stdin_file = file.name
            wasi.stdout_custom = collect(out)
            wasi.stderr_custom = collect(err)
            store.set_wasi(wasi)
            instance = self.linker.instantiate(store, self.module)
            timer = Timer(limits[1], self.engine.increment_epoch)
            timer.start()
            try:
                instance.exports(store)["_start"](store)
            except wasm.ExitTrap as exc:
                if exc.code:
                    if b"Fatal Python error" in err:
                        raise RuntimeError("WASI Python crashed") from exc
                    if detailed:
                        line = bytes(err).rstrip().split(b"\n")[-1].split(b":")[0]
                        if line in (b"SyntaxError",b"IndentationError",b"TabError"):
                            return "syntax"
                        return "assertion" if line == b"AssertionError" else "runtime"
                    return "failed"
            except wasm.Trap as exc:
                if exc.trap_code in {wasm.TrapCode.OUT_OF_FUEL, wasm.TrapCode.INTERRUPT}:
                    return "timeout"
                return "trapped"
            finally:
                timer.cancel()
                timer.join()
        if max(len(out), len(err)) > limit:
            return "output_limit"
        return "passed" if out.endswith(f"\n{marker}\n".encode()) else "failed"


def _program(case, text):
    fenced = re.search(r"^```(?:python|py)?[ \t]*\r?\n(.*?)(?:\n```|\Z)", text, re.S | re.I | re.M)
    body = fenced[1] if fenced else text
    if case["task"] == "mbpp":
        if case.get("id", "").startswith("leetcode/"):
            # The separate transfer benchmark supplies Python types needed at class definition.
            return case["test_setup_code"] + "\n" + body, "\n".join(case["test_list"])
        return body, "\n".join([case["test_setup_code"], *case["test_list"]])
    entry = case["entry_point"]
    if not re.search(rf"^def\s+{re.escape(entry)}\s*\(", body, re.M):
        body = case["prefix"] + body
    return body, f"{case['test']}\ncheck({entry})\n"


class Scorer:
    @cached_property
    def sandbox(self):
        return Sandbox()

    @cached_property
    def ifeval(self):
        import sys

        import langdetect
        import nltk

        from .data import DATA, EXTRA, IF_DIR, IF_FILES, SEED

        for name in IF_FILES:
            resource(f"{IF_DIR}/{name}", EXTRA, offline=True)
        langdetect.DetectorFactory.seed = SEED
        nltk.data.path.insert(0, str(DATA / "nltk"))
        sys.path.insert(0, str(DATA))
        try:
            from instruction_following_eval import evaluation_lib
        finally:
            sys.path.pop(0)
        return evaluation_lib

    def score(self, case: dict, text: str) -> dict:
        task = case["task"]
        if task == "gsm8k":
            return math_score(case["answer"], text)
        if task in {"mbpp", "humaneval"}:
            status = self.sandbox.run(*_program(case, text), limits=EXTENDED.get(case["id"], DEFAULT_LIMITS))
            return dict(correct=status == "passed", program_status=status, verifiable=True)
        if task == "ruler":
            # Official niah_single_1 string_match_all for one seven-digit reference.
            return dict(correct=case["answer"].lower() in text.lower(),
                        exact_copy=text.strip() == case["answer"])
        if task == "ifeval":
            example = self.ifeval.InputExample(case["key"], case["instruction_id_list"], case["prompt"], case["kwargs"])
            score = self.ifeval.test_instruction_following_strict(example, {case["prompt"]: text})
            return dict(correct=score.follow_all_instructions, instruction_results=score.follow_instruction_list)
        raise ValueError(f"Unknown task {task}")


def preflight(splits, output):
    """Report reference compatibility, preserving every case and every failure."""
    from collections import Counter
    from importlib.metadata import version

    from .data import CORE, _jsonl, _write, checksum

    output.mkdir(parents=True, exist_ok=True)
    report = dict(wasmtime=version("wasmtime"), runtime_sha256=CORE["python-3.12.0.wasm"][0],
                  limits_fuel_seconds={"default": DEFAULT_LIMITS, **EXTENDED},
                  reason="Three brute-force reference programs exhausted the default fuel.", splits={})
    scorer = Scorer()
    for split in ("dev", "test", "train", "history"):
        path = splits / f"{split}.jsonl"
        results = []
        for case in _jsonl(path):
            if case["task"] in {"mbpp", "humaneval"}:
                results.append(dict(id=case["id"], task=case["task"], **scorer.score(case, case["answer"])))
        counts = {task: dict(Counter(r["program_status"] for r in results if r["task"] == task))
                  for task in sorted({r["task"] for r in results})}
        report["splits"][split] = dict(sha256=checksum(path), counts=counts,
                                      failed_ids=[r["id"] for r in results if not r["correct"]])
        _write(output / f"{split}.jsonl", "".join(json.dumps(r) + "\n" for r in results))
        _write(output / "report.json", json.dumps(report, indent=2) + "\n")
        print(split, counts, flush=True)
    return report


if __name__ == "__main__":
    import argparse
    from pathlib import Path

    from .data import DATA, ROOT

    parser = argparse.ArgumentParser(description="Check code references inside pinned WASI Python.")
    parser.add_argument("--splits", type=Path, default=DATA / "splits")
    parser.add_argument("--output", type=Path, default=ROOT / "outputs/quality/preflight")
    preflight(**vars(parser.parse_args()))
