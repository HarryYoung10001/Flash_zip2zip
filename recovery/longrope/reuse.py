"""Import only completed predictions for an identical checkpoint and protocol."""

from functools import lru_cache
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from quality import evaluation, storage
from recovery.validation import bench, stats
from recovery.validation.data import read
from recovery.validation.matrix import OUT as HISTORY

from .jobs import BRANCHES, LINES, OUT
from .matrix import resolve


@lru_cache(maxsize=5)
def cases(suite):
    return bench.cases(suite, OUT / "data")


def source(root, name, suite):
    if suite == "heldout":
        return None
    if name == "R2" and root.parent.name in ("43", "44"):
        return OUT / "42" / root.name, name
    if root != OUT / "42/B":
        return None
    if name in LINES:
        return HISTORY, name + "-B"
    if name in BRANCHES or name.startswith("E7-E2-"):
        return HISTORY, name
    return None


def reuse(root, name, suite):
    target = root / "eval" / name / suite
    old = source(root, name, suite)
    if old is None or (target / "done.json").exists():
        return False
    directory, original = old
    src = directory / "eval" / original / suite
    if not (src / "done.json").is_file():
        return False
    spec = resolve(root, name)
    records = cases(suite)
    settings = bench.settings(spec, suite, records, explicit=True, compact=bench.batch_protocol(root))
    previous = read(src / "settings.json")
    if previous.pop("packed_impl", "dense") != "dense":
        return False
    for key in ("name", "base"):
        previous["experiment"][key] = settings["experiment"][key]
    if previous != settings:
        return False
    if spec.policy in ("local", "random"):
        choice = root / "strength-E2.json"
        if (
            not choice.exists()
            or read(choice)["strength"]
            != read(directory / "strength-E2.json")["strength"]
        ):
            return False
        if spec.policy == "random":
            local = Path("eval/E7-E2-local") / suite / "done.json"
            if (
                not (root / local).exists()
                or read(root / local)["rates"] != read(directory / local)["rates"]
            ):
                return False
    expected = {r["id"]: r["prompt_hash"] for r in records}
    done = read(src / "done.json")
    if done["n"] != len(expected) or len(expected) != len(records):
        return False
    target.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=OUT) as tmp:
        stage = Path(tmp) / "result"
        journal = storage.Journal(stage / "rows", 0)
        try:
            for row in storage.entries(src / "rows"):
                if (
                    row["id"] not in expected
                    or expected.pop(row["id"]) != row["prompt_hash"]
                ):
                    return False
                if "emitted_ids" in row:
                    ids = row["emitted_ids"]
                    row["first_eos"] = bool(ids and ids[0] in evaluation.EOS)
                journal.append(row)
        finally:
            journal.close()
        if expected:
            return False
        evaluation.atomic(stage / "settings.json", settings)
        evaluation.atomic(stage / "done.json", dict(done, reused_from=str(src)))
        if target.exists():
            archive = OUT / "interrupted" / target.relative_to(OUT) / uuid4().hex
            archive.parent.mkdir(parents=True, exist_ok=True)
            target.rename(archive)
        stage.rename(target)
    print("Reused", src, "for", target, flush=True)
    return True


if __name__ == "__main__":
    root = OUT / "42/B"
    for name in (*LINES, *BRANCHES):
        for suite in (
            ("dev", "main", "regression", "long", "off")
            if name in LINES
            else ("dev", "main")
        ):
            reuse(root, name, suite)
    for strength in (2, 4):
        reuse(root, f"E7-E2-{strength}", "dev")
    choice = root / "strength-E2.json"
    if not choice.exists() and all(
        (root / f"eval/E7-E2-{i}/dev/done.json").exists() for i in (2, 4)
    ):
        evaluation.atomic(choice, stats.choose_strength("E2", root))
    for policy in ("local", "random"):
        for suite in ("dev", "main"):
            reuse(root, "E7-E2-" + policy, suite)
