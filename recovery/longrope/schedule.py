"""E9 precedes optimization screening. Holdout is read only after selection."""

import json
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed

from quality.evaluation import atomic
from recovery.setup import sha256
from recovery.validation.data import read
from recovery.validation.stats import choose_strength

from .jobs import BRANCHES, LINES, OUT, job, train
from .matrix import CONTROLS, label
from .report import compare, comparison_pair, report

MAIN = ("dev", "main")
EXTRA = ("regression", "off", "long")
FULL = MAIN + EXTRA

# Observed H100 peaks are below 24 GiB for dev, regression and retrieval,
# and below 32 GiB for main and off. Keep headroom for CUDA and allocator overhead.
EVAL_MEMORY_MIB = {"dev": 28000, "regression": 28000, "long": 28000}


def status():
    state = {}
    for metrics in sorted(OUT.glob("[0-9]*/[BC]/train/*/metrics.jsonl")):
        with metrics.open("rb") as f:
            f.seek(max(0, f.seek(0, 2) - 65536))
            updates = [
                json.loads(x)
                for x in f.readlines()[1:]
                if x.endswith(b"\n") and b'"update"' in x
            ]
        state[str(metrics.parent.relative_to(OUT))] = (
            updates[-1] if updates else "starting"
        )
    return {
        "training": state,
        "evaluations": len(list(OUT.glob("*/*/eval/*/*/done.json"))),
        "prepared": (OUT / "inputs.json").exists(),
        "pilot": (OUT / "pilot/boundary.json").exists(),
        "complete": (OUT / "complete.json").exists(),
    }


class Queue:
    def __init__(self, pool, limit, executor):
        self.pool = pool
        self.limit = limit
        self.executor = executor
        self.pending = {}

    def evaluate(self, root, name, suites):
        for suite in suites:
            key = f"{root.parent.name}-{root.name}-{name}-{suite}"
            if (
                key in self.pending
                or (root / "eval" / name / suite / "done.json").exists()
            ):
                continue
            if name.endswith("-random"):
                self.evaluate(root, name.replace("-random", "-local"), [suite])
                self.wait()
            from .reuse import reuse

            if reuse(root, name, suite):
                continue
            cmd = ["recovery.longrope.matrix", str(root), name, suite]
            self.pending[key] = self.executor.submit(
                job,
                key,
                self.pool,
                cmd,
                threshold=EVAL_MEMORY_MIB.get(suite, 37000),
                prefer_free=True,
            )

    def wait(self):
        for f in as_completed(self.pending.values()):
            f.result()
        self.pending.clear()

    def fit(self, root, name):
        seed = int(root.parent.name)
        if (
            root == OUT / "42/B"
            and name != "E9"
            and "path" in read(OUT / "history.json")[name]
        ):
            return
        directory = root / "data"
        directory.mkdir(exist_ok=True, parents=True)
        if name.startswith("E6"):
            shutil.copyfile(OUT / "data/process.npz", directory / "process.npz")
        if name.startswith("E4"):
            source = sha256(root / "train/E2/step-06000/verified.json")
            marker = directory / "unit-source.json"
            identity = {"checkpoint": source, "rope": root.name}
            if marker.exists() and read(marker) != identity:
                raise ValueError("E4 source changed")
            atomic(marker, identity)
            if not (directory / "unit-summary.json").exists():
                job(
                    f"units-{seed}-{root.name}",
                    self.pool,
                    ["recovery.longrope.matrix", str(root), "units", "score"],
                    threshold=42000,
                )
        return train(self.pool, self.limit, seed, root.name, name)

    def paired(self):
        with ThreadPoolExecutor(2 if self.limit >= 6 else 1) as workers:
            futures = {}
            for mode in "CB":
                group = self.pool
                if self.limit >= 6:
                    split = 4 if self.limit >= 8 else 2
                    group = self.pool[split:] if mode == "C" else self.pool[:split]
                root = OUT / "42" / mode
                futures[
                    workers.submit(train, group, min(4, self.limit), 42, mode, "E9")
                ] = root
            for future in as_completed(futures):
                future.result()
                root = futures[future]
                for infer in "BC":
                    self.evaluate(root, f"E9-{root.name}{infer}", FULL)
                self.evaluate(root, "R2", MAIN)
                if root.name == "C":
                    self.evaluate(root, "R0", ("main", "regression", "long"))
        self.wait()
        report()

    def tune(self, root, base):
        dest = root / f"strength-{base}.json"
        if not dest.exists():
            for strength in (2, 4):
                self.evaluate(root, f"E7-{base}-{strength}", ("dev",))
            self.wait()
            atomic(dest, choose_strength(base, root))

    def screen(self):
        for mode in "CB":
            root = OUT / "42" / mode
            for name in (*LINES, *BRANCHES):
                self.fit(root, name)
                self.evaluate(root, name, FULL if name in LINES else MAIN)
                if name in ("E2", "E3"):
                    self.evaluate(root, name + "-7000", MAIN)
                if name == "E2":
                    self.evaluate(root, "E2-2000", MAIN)
            for base in ("E9", "E2"):
                self.tune(root, base)
                for policy in ("local", "random"):
                    self.evaluate(root, f"E7-{base}-{policy}", MAIN)
        self.wait()

    def confirm(self, seed, names):
        root = OUT / str(seed) / "C"
        other = root.parent / "B"
        if seed != 42:
            needed = set()
            for name in names:
                if name == "E9":
                    self.fit(other, "E9")
                    needed.add("E9")
                else:
                    needed.add(CONTROLS[name].split("-")[0])
                    if not name.startswith("E7"):
                        needed.add(name)
            self.evaluate(root, "R2", MAIN)
            for name in ("E9", *LINES, *BRANCHES):
                if name in needed:
                    self.fit(root, name)
            for name in names:
                if name.startswith("E7"):
                    self.tune(root, name.split("-")[1])
        comparisons = {}
        pairs = {}
        for key in names:
            name = label(key, "C")
            baseline, ref = comparison_pair(root, key)
            if seed == 42:
                primary = compare(root, name, baseline, ref, False)
                if not primary["screened"] and key not in (*LINES, "E9"):
                    comparisons[key] = primary
                    continue
            for path, target in ((root, name), (baseline, ref)):
                self.evaluate(path, target, FULL)
            pairs[key] = (root, name, baseline, ref)
        self.wait()
        for key, args in pairs.items():
            comparisons[key] = compare(*args)
        atomic(root.parent / "comparisons.json", comparisons)
        return comparisons


def select(results):
    names = [k for k, r in results.items() if k == "E9" and r.get("promising")]
    candidates = [k for k, r in results.items() if k != "E9" and r.get("promising")]

    def rank(k):
        r = results[k]
        return r["math_gain"], r["score_gain"], -r["cost"]

    if candidates:
        names.append(max(candidates, key=rank))
    return names


def revalidate_selection(frozen, results):
    """A previous selection cannot open a holdout after failing the current checks."""
    return [
        key
        for key in frozen
        if results[key].get("promising")
        and (results[key].get("retrieval") or {}).get("passed")
    ]


def run(pool, limit, eval_limit):
    if not read(OUT / "pilot/boundary.json")["identical_logits"]:
        raise ValueError("Boundary check failed")
    with ThreadPoolExecutor(eval_limit) as executor:
        queue = Queue(pool, min(limit, len(pool)), executor)
        queue.paired()
        queue.screen()
        results = queue.confirm(42, ["E9", *CONTROLS])
        choice = OUT / "selection.json"
        if not choice.exists():
            atomic(choice, select(results))
        names = revalidate_selection(read(choice), results)
        report()
        if names:
            for seed in (42, 43, 44):
                if seed != 42:
                    queue.confirm(seed, names)
                root = OUT / str(seed) / "C"
                for key in names:
                    queue.evaluate(root, label(key, "C"), ["heldout"])
                    queue.evaluate(*comparison_pair(root, key), ["heldout"])
                queue.wait()
        report()
        atomic(OUT / "complete.json", {"confirmed": names})
