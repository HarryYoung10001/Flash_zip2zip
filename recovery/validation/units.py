"""Project base-token measurements onto actual next-unit labels."""

import random

import numpy as np

from quality import data
from quality.training import save_json, write_atomic
from recovery import windows as w
from recovery.selection import difficulty, prefixes, score_batch
from recovery.setup import sha256

from .data import DATA, OUT, ROOT, read
from .rope import configure

START = 12000
COUNT = 2000
SOURCE = OUT.parent / "train/E2/step-06000"


def math_rows():
    path = ROOT / "E2/math.jsonl"
    if (
        sha256(path)
        != read(ROOT / "windows/E2/manifest.json")["info"]["sources"][path.name]
    ):
        raise ValueError("Math replay source changed")
    return data._jsonl(path)[START : START + COUNT]


def spans(row):
    # Prediction at query t covers input t+1, except for the final END.
    n = int(row[7, 0])
    ends = w.lengths(row[0, :n], row[2:6].T).cumsum()
    valid = np.flatnonzero(row[1, : n - 1] != w.IGNORE)
    return valid, ends[valid], ends[valid + 1]


def choose(row, logp, start, seed):
    valid, lo, hi = spans(row)
    delta, _ = difficulty(logp)
    if not len(valid) or lo.min() < start or hi.max() > start + len(delta) - 1:
        raise ValueError("Invalid label offsets")
    diffs = delta.sum(1)
    first = diffs[lo - start]
    mean = np.array([diffs[a - start : b - start].mean() for a, b in zip(lo, hi)])
    count = (len(valid) + 9) // 10
    rng = random.Random(seed)
    weights = np.ones((3, w.WIDTH), dtype=np.uint8)
    for weight, score in zip(
        weights, (rng.sample(range(len(valid)), len(valid)), first, mean)
    ):
        weight[valid[np.argsort(-np.asarray(score), kind="stable")[:count]]] = 2
    interior = np.zeros(len(delta), bool)
    for a, b in zip(lo, hi):
        interior[a - start + 1 : b - start] = True
    top = np.argsort(-delta[:, 0], kind="stable")[: (len(delta) + 9) // 10]
    return weights, len(top), int(interior[top].sum())


def score(source=SOURCE, directory=DATA, mode="B"):
    from quality.evaluation import load
    from recovery.model import load_candidate

    cfg = w.config()
    phi, _, _ = load("R0", "cuda")
    model = load_candidate(source)
    for lm in (phi, model.base_model):
        configure(lm, mode)
        lm.requires_grad_(False)
    rows = math_rows()
    windows = w.Windows(ROOT, "E2")
    parts = directory / "scores"
    parts.mkdir(exist_ok=True, parents=True)
    weights = []
    total = inside = 0
    for i in range(0, COUNT, 40):
        path = parts / f"{i}.npz"
        group = rows[i : i + 40]
        paths = []
        for r in group:
            ids, mask = w.tokenize(r, False)
            paths.append(prefixes(cfg, ids, mask.index(True)))
        if not path.exists():
            results = []
            for j in range(0, len(paths), 4):
                results.extend(score_batch(phi, model, cfg, paths[j : j + 4]))
            write_atomic(
                path,
                lambda tmp, results=results, group=group: save_arrays(
                    tmp, results, group
                ),
            )
        with np.load(path) as saved:
            if saved["ids"].tolist() != [r["id"] for r in group]:
                raise ValueError("Score IDs changed")
            for j, (r, p) in enumerate(zip(group, paths)):
                row = windows.read("math", START + i + j)
                if not np.array_equal(row, w.encode_task(r)):
                    raise ValueError("Window differs from replay")
                result, n, k = choose(
                    row, saved[f"arr_{j}"], p.prompt_size, 42 + START + i + j
                )
                total += n
                inside += k
                weights.append(result)
        print("Scored", i + len(group), inside / total, flush=True)
    file = directory / "unit-weights.npy"
    write_atomic(file, lambda tmp: save_weights(tmp, weights))
    save_json(
        directory / "unit-summary.json",
        count=len(weights),
        sha256=sha256(file),
        source=sha256(source / "verified.json"),
        rope=mode,
        top_adaptation=total,
        interior=inside,
        fraction=inside / total,
    )


def save_arrays(tmp, results, group):
    with tmp.open("wb") as f:
        np.savez(f, *results, ids=[r["id"] for r in group])


def save_weights(tmp, weights):
    with tmp.open("wb") as f:
        np.save(f, weights)


if __name__ == "__main__":
    score()
