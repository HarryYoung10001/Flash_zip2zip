"""Single entry point for the Zip2Zip++ quality study and resumable experiment queue."""
import argparse
import fcntl
import hashlib
import json
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

from . import report, storage
from .schedule import Job, Pool

WEIGHTS = "zip2zip_encoders.safetensors"
FIRST = ("A1", "A2", "B1", "R3")
BASE = ("R0", "R1", "R2")


@dataclass(frozen=True)
class Policy:
    arm: str
    epoch: int = 0
    mode: str = ""
    threshold: float = 0.0

    def weights(self, root):
        if not self.epoch:
            return ()
        return ("--checkpoint", root / self.arm / f"epoch-{self.epoch}" / WEIGHTS)

    def arguments(self, root):
        args = ("--arm", self.mode or self.arm, *self.weights(root))
        if self.mode == "C2":
            args += ("--gate", root / "gate/model.json")
        if self.mode:
            args += ("--threshold", self.threshold)
        return args


def epochs(arms):
    return {f"{a}-{i}": Policy(a, i) for i in range(1, 4) for a in arms}


def pick(stats, arms):
    return report.rank(stats, [key for key in epochs(arms) if key in stats], stats["R2"])


def select_gate(stats, candidates, parent):
    eligible = [k for k in candidates if report.admissible(stats[k], stats["R2"])]
    best = report.rank(stats, eligible or candidates, stats["R2"])
    adopt = bool(eligible and stats[best]["score"] > max(stats[parent]["score"], stats["C1"]["score"]) + 1e-12)
    return best, adopt


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4 << 20), b""):
            result.update(block)
    return result.hexdigest()


def verify_selection(root, record):
    for path, expected in record["artifacts"].items():
        if digest(root / path) != expected:
            raise ValueError(f"Frozen model or gate differs: {path}")


def run_cpu(*args):
    subprocess.run([sys.executable, "-m", *map(str, args)], check=True)


class Study:
    def __init__(self, args):
        self.root = args.output
        self.data = args.data
        self.args = args
        self.dev = {k: Policy(k) for k in BASE}
        self.stats = {}
        self.manifest = json.loads((self.data / "manifest.json").read_text())
        locked = json.loads(Path(__file__).with_name("splits.lock.json").read_text())
        if set(self.manifest["splits"]) != set(locked):
            raise ValueError("Incomplete split manifest")
        for name, item in self.manifest["splits"].items():
            if item["sha256"] != locked[name]["sha256"]:
                raise ValueError(f"{name} differs from the committed lock")
            if digest(self.data / f"{name}.jsonl") != item["sha256"]:
                raise ValueError(f"{name} differs from manifest")
        self.pool = Pool(self.root, args.gpus)
        settings = dict(data=self.manifest["splits"], seed=42, batch_size=args.batch_size, final_batch_size=args.final_batch_size, budget=512)
        lock = self.root / "protocol.json"
        if lock.exists() and json.loads(lock.read_text()) != settings:
            raise ValueError("Run configuration changed. Use a new --output directory")
        report.save(lock, settings)

    def ids(self, split):
        return self.manifest["splits"][split]["ids"]

    def training(self, action, arm="R3", *, teacher=None, parent=None):
        args = ("quality.training", action, "--data", self.data / "train.jsonl", "--output", self.root,
                "--arm", arm)
        if teacher:
            args += ("--teacher", teacher)
        if parent:
            args += ("--parent", parent)
        suffix = teacher if action == "cache" else arm
        return Job(f"{action}-{suffix}", args, 14000 if action == "cache" else 23000)

    def eval_jobs(self, split, policies, shards=1):
        jobs = []
        batch = self.args.batch_size if split == "dev" else self.args.final_batch_size
        for name, policy in policies.items():
            dest = self.root / split / name
            data = self.data / f"{split}.jsonl"
            settings_path = dest / "settings.json"
            if settings_path.exists():
                # A dry resume must not silently mix protocols or different checkpoints.
                meta = json.loads(settings_path.read_text())
                if (meta["arm"] != (policy.mode or policy.arm) or meta["threshold"] != policy.threshold
                        or meta["budget"] != 512 or meta["batch_size"] != batch or meta["backend"] != "sdpa"):
                    raise ValueError(f"Policy changed at {dest}")
                if policy.epoch:
                    path = policy.weights(self.root)[1]
                    if meta["checkpoint"] != [str(path.resolve()), path.stat().st_mtime_ns, path.stat().st_size]:
                        raise ValueError(f"Checkpoint changed at {dest}")
                if storage.count(dest / "rows") == len(self.ids(split)):
                    report.read_run(dest, self.ids(split))
                    continue
            # Sealed control generations can be graded by one CPU worker per model.
            replay = storage.count(dest / "generations") == len(self.ids(split))
            parts = 1 if replay else shards
            for part in range(parts):
                code = f"{split}-{name}-{part}"
                cmd = ("quality.evaluation", "--data", data, "--output", dest, *policy.arguments(self.root),
                       "--batch-size", batch, "--shard", part, "--shards", parts, "--journal")
                if replay:
                    cmd += ("--score-only",)
                jobs.append(Job(code, cmd, 0 if replay else 30000 if split == "regression" or batch > 16 else 20000))
        return jobs

    def summary(self, split, policies):
        folder = self.root / split
        stats = report.summarize_split(folder, list(policies), self.ids(split))
        if split in ("dev", "test"):
            cases = {r["id"]: r for r in map(json.loads, (self.data / f"{split}.jsonl").read_text().splitlines())}
            report.error_analysis(folder, policies, cases)
        return stats

    def development(self, extra=()):
        self.dev.update(extra)
        self.pool.execute(self.eval_jobs("dev", self.dev, self.args.dev_shards))
        self.stats, _ = self.summary("dev", self.dev)
        print(report.table(self.stats), flush=True)

    def initial(self):
        if not (self.root / "check/R3/done.json").exists():
            self.pool.execute([self.training("check")])
        result = json.loads((self.root / "check/R3/done.json").read_text())
        if not result["loss_decreased"] or not result["reloaded"]:
            raise RuntimeError("Training preflight failed")
        prep = [self.training("cache", teacher=t) for t in ("R0", "R1")
                if not (self.root / f"cache/{t}/done.json").is_file()]
        self.pool.execute(prep + self.eval_jobs("dev", self.dev))
        self.pool.execute([self.training("train", a) for a in FIRST if not (self.root / a / "done.json").is_file()])
        self.development(epochs(FIRST))

    def train_more(self):
        pair = pick(self.stats, ["A1", "A2"])
        teacher = "R0" if self.dev[pair].arm == "A1" else "R1"
        if not (self.root / "A3/done.json").exists():
            self.pool.execute([self.training("train", "A3", teacher=teacher)])
        self.development(epochs(["A3"]))
        best = pick(self.stats, ["A1", "A2", "A3"])
        parent = self.dev[best].arm
        if not (self.root / "B2/done.json").exists():
            self.pool.execute([self.training("train", "B2", teacher=teacher, parent=parent)])
        self.development(epochs(["B2"]))
        report.save(self.root / "parents.json", dict(A3_teacher=teacher, B2_parent=parent))

    def diagnostics(self, selected):
        folder = self.root / "diagnostics"
        def job(name):
            return Job("diag-" + name, ("quality.diagnostics", "--data", self.data / "dev.jsonl",
                       "--output", folder, "--name", name, *self.dev[name].weights(self.root)), 18500)
        if not (folder / "R2.json").exists():
            self.pool.execute([job("R2")])
        self.pool.execute([job(name) for name in selected if not (folder / (name + ".json")).exists()])

    def gate(self, parent):
        policy = self.dev[parent]
        folder = self.root / "gate"
        path = folder / "model.json"
        if not path.exists():
            self.pool.execute([Job("gate", ("quality.gate", "--data", self.data / "train.jsonl",
                       "--output", folder, "--device", "cuda", *policy.weights(self.root)), 20000)])
        fit = json.loads(path.read_text())
        checkpoint = str(policy.weights(self.root)[1]) if policy.epoch else None
        if fit["checkpoint"] != checkpoint or fit["sha256"] != digest(self.data / "train.jsonl"):
            raise ValueError("Gate was fit on a different model or dataset")
        choices = {f"C2-{i+1}": Policy(policy.arm, policy.epoch, "C2", t)
                   for i, t in enumerate(dict.fromkeys(fit["thresholds"]))}
        self.development(choices)
        best = report.rank(self.stats, choices, self.stats["R2"])
        rate = self.stats[best].get("gate", {}).get("rate", 0.)
        self.development({"C1": Policy(policy.arm, policy.epoch, "C1", rate)})
        best, adopt = select_gate(self.stats, list(choices), parent)
        return best, adopt

    def freeze(self):
        saved = self.root / "selection.json"
        if saved.exists():
            return json.loads(saved.read_text())
        names = [pick(self.stats, [arm]) for arm in ("A1", "A2", "A3", "B1", "B2")]
        ce = pick(self.stats, ["R3"])
        best = report.rank(self.stats, names, self.stats["R2"])
        parent = report.rank(self.stats, ["R2", *names], self.stats["R2"])
        gate, adopt = self.gate(parent)
        # Even if every training arm fails on dev, report an explicitly labelled negative control.
        selected = gate if adopt else best
        locks = dict(best_epochs=names, R3=ce, C0=parent, C2=gate, gate_adopted=adopt,
                     selected=selected, candidate=asdict(self.dev[selected]),
                     dev_improved=self.stats[selected]["score"] > self.stats["R2"]["score"] + 1e-12
                                  and report.admissible(self.stats[selected], self.stats["R2"]),
                     ce=asdict(self.dev[ce]))
        raw = self.dev[selected]
        locks["weights"] = str(raw.weights(self.root)[1].relative_to(self.root)) if raw.epoch else None
        locks["gate_path"] = "gate/model.json" if raw.mode == "C2" else None
        files = [self.dev[ce].weights(self.root)[1], self.root / "gate/model.json"]
        if raw.epoch:
            files.append(raw.weights(self.root)[1])
        locks["artifacts"] = {str(p.relative_to(self.root)): digest(p) for p in files}
        report.save(saved, locks)
        return locks

    def final(self, record):
        verify_selection(self.root, record)
        candidate = Policy(**record["candidate"])
        models = dict(R0=Policy("R0"), R1=Policy("R1"), R2=Policy("R2"),
                      R3=Policy(**record["ce"]), candidate=candidate)
        compact = {k: models[k] for k in ("R2", "candidate")}
        jobs = []
        for split, policies in (("test", models), ("regression", compact), ("history", compact)):
            jobs.extend(self.eval_jobs(split, policies, self.args.shards))
        # Give generation jobs first choice of GPUs, including while some controls
        # can be replayed on CPU from sealed traces.
        jobs.sort(key=lambda job: job.mib == 0)
        self.pool.execute(jobs)
        stats, delta = self.summary("test", models)
        regressions, changes = self.summary("regression", compact)
        historical, _ = self.summary("history", compact)
        conclusion = report.verdict("candidate", stats, delta, changes["candidate"]["tasks"])
        if not record["dev_improved"]:
            conclusion = "开发集未通过，正式结果仅作负对照"
        combined = {}
        for k in compact:
            rows = report.read_run(self.root / "test" / k) + report.read_run(self.root / "history" / k)
            combined[k] = report.summarize([r for r in rows if r["task"] == "humaneval"])["tasks"]["humaneval"]
        versus_ce = report.paired(report.read_run(self.root / "test/candidate"), report.read_run(self.root / "test/R3"))
        summary = dict(selection=record, conclusion=conclusion, test=stats, versus_ce=versus_ce,
                       paired=delta, regression=regressions, regression_paired=changes["candidate"],
                       history=historical, humaneval_164=combined)
        report.save(self.root / "final.json", summary)
        report.final_notes(self.root)
        print(conclusion, flush=True)

    def run(self):
        if self.args.command == "final":
            self.final(json.loads((self.root / "selection.json").read_text()))
            return
        saved = self.root / "selection.json"
        if saved.exists():
            record = json.loads(saved.read_text())
            self.dev.update(epochs([*FIRST, "A3", "B2"]))
            self.diagnostics(record["best_epochs"] + [record["R3"]])
            report.diagnostic_notes(self.root, record)
            if self.args.command == "all":
                self.final(record)
            return
        if (self.root / "parents.json").exists() and self.args.command in ("all", "select"):
            # Written only after all 18 checkpoints have completed development.
            self.development(epochs([*FIRST, "A3", "B2"]))
        else:
            self.initial()
            if self.args.command == "initial":
                return
            self.train_more()
            if self.args.command == "train":
                return
        record = self.freeze()
        self.diagnostics(record["best_epochs"] + [record["R3"]])
        report.diagnostic_notes(self.root, record)
        if self.args.command == "all":
            self.final(record)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("prepare", "all", "initial", "train", "select", "final", "status"))
    p.add_argument("--gpus", default="auto", help="Physical GPU indices, e.g. 1,3,4")
    p.add_argument("--data", type=Path, default=Path("data/quality/splits"))
    p.add_argument("--output", type=Path, default=Path("outputs/quality"))
    p.add_argument("--shards", type=int, default=6)
    p.add_argument("--dev-shards", type=int, default=2)
    p.add_argument("--final-batch-size", type=int, default=32)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--offline", action="store_true")
    args = p.parse_args()
    if min(args.batch_size, args.final_batch_size, args.shards, args.dev_shards) <= 0:
        p.error("Invalid batch or shard size")
    if args.command == "status":
        for name in ("R3", "A1", "A2", "A3", "B1", "B2"):
            file = args.output/name/"train.jsonl"
            if file.exists():
                steps = [json.loads(line) for line in file.read_text().splitlines() if '"step"' in line]
                if steps:
                    print(name, steps[-1]["step"], "/", steps[-1]["total_steps"])
        for stage in ("dev", "test", "regression", "history"):
            for dest in sorted((args.output / stage).glob("*/settings.json")):
                print(stage, dest.parent.name, "scored", storage.count(dest.parent / "rows"),
                      "generated", storage.count(dest.parent / "generations"))
        return
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / "scheduler.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.command == "prepare" or not (args.data / "manifest.json").is_file():
            run_cpu("quality.data", "--output", args.data, *(["--offline"] if args.offline else []))
        if args.command == "prepare":
            run_cpu("quality.scoring", "--splits", args.data, "--output", args.output / "preflight")
            return
        preflight = args.output / "preflight/report.json"
        if not preflight.exists():
            run_cpu("quality.scoring", "--splits", args.data, "--output", args.output / "preflight")
        checks = json.loads(preflight.read_text())["splits"]
        for split in ("train", "dev", "test", "history"):
            if (checks[split]["failed_ids"] or checks[split]["sha256"] != digest(args.data / (split + ".jsonl"))):
                raise RuntimeError(f"Reference validation failed or stale for {split}, check preflight")
        Study(args).run()


if __name__ == "__main__":
    main()
