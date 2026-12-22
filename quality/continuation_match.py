"""Compare complete generated problem lines with the raw Zip2Zip-1B train split."""
import json
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq

from .report import read_run, save

RAW = Path("data/quality/z2z1b")
OUT = Path("outputs/continuation_cause")
START = "Given the function"
RUNS = {"test": Path("outputs/quality/history/R2"), "fresh": Path("outputs/transfer/fresh/base")}


def generated(path):
    lines = Counter()
    for row in read_run(path):
        if row["task"] != "gsm8k":
            continue
        _, sep, rest = row["text"].partition("\n" + START)
        if sep:
            first, nl, _ = rest.partition("\n")
            if nl or not row["truncated"]:
                lines[START + first] += 1
    return lines


def collect(root, targets):
    counts = defaultdict(Counter)
    examples = {}
    all_lines = Counter()
    prefs = {length: Counter() for length in [24, 39, 60, 80, 100]}
    paths = sorted(root.glob("train-*.parquet"))
    if len(paths) != 7:
        raise ValueError("Expected all seven training shards")
    for path in paths:
        offset = 0
        for batch in pq.ParquetFile(path).iter_batches(1024, columns=["source", "text"]):
            for row in batch.to_pylist():
                src, doc = row["source"], row["text"]
                source = counts[src]
                source["docs"] += 1
                if START in doc:
                    for j, line in enumerate(doc.split("\n")):
                        if not line.startswith(START):
                            continue
                        source["line"] += 1
                        source["internal" if j else "start"] += 1
                        all_lines[line] += 1
                        for length, index in prefs.items():
                            if len(line) >= length:
                                index[line[:length]] += 1
                        if line in targets:
                            source["exact"] += 1
                            examples.setdefault(line, dict(file=path.name, index=offset, line=j, source=src))
                offset += 1
    return counts, examples, all_lines, prefs


def main():
    groups = {name: generated(path) for name, path in RUNS.items()}
    corpus, examples, lines, prefs = collect(RAW, set().union(*groups.values()))
    result = dict(sources=corpus, top=lines.most_common(5), groups={})
    for name, group in groups.items():
        result["groups"][name] = dict(
            complete=sum(group.values()), unique=len(group), exact=sum(n for t, n in group.items() if t in lines),
            distinct_exact=len(group.keys() & lines.keys()),
            matched_prefix={k: sum(n for t, n in group.items() if t[:k] in index)
                            for k, index in prefs.items()},
            common=[dict(line=line, generated=n, raw=lines[line], example=examples.get(line),
                         prefixes={k: index[line[:k]] for k, index in prefs.items()})
                    for line, n in group.most_common()]
        )
    save(OUT / "match.json", result)
    print(json.dumps(corpus, ensure_ascii=False))
    for name, group in result["groups"].items():
        print(name, {k: v for k, v in group.items() if k != "common"}, group["common"][:3])


if __name__ == "__main__":
    main()
