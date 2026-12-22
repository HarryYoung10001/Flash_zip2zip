"""Reconstruct exact single-question records and collect boundary examples."""
import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import pyarrow.parquet as pq

from .report import save

ROOT = Path("data/quality")
OUT = Path("outputs/continuation_cause/boundaries")
NUMINA = "AI-MO/NuminaMath-1.5"
SOURCE = {
    "numina": (NUMINA, "1b05109f9e5c1ad06c0663519502416c30b300f8", [
        "1e37cedcc5104c0d5a9afbf8b26328a59d7005cd37c2bd08352419f5f0e03214",
        "bc48fdddc1ab4e559727ad4f1f03b0263785c1c16b7964fb885fba07e18d6a39",
        "951aa899fe2a1b64f5b40c6636372d35b9db4f0b9c922e874d4bf357db64da66",
    ]),
    "z2z1b": ("epfl-dlab/zip2zip-1B", "bbe6b0fd07035063244c4ccc9faaf89b1deedff0", [
        "3e90cf4a3c0e701f02ff9a057904f03e96cfe1eda1fb0a0587cb156695e4df9d",
        "8d3d48847a97de1c0158d9ca875e91d8250840647af14ba72045b673fa27cdde",
        "34382f59f942759a185e0d7a6b8ce544e047dffd0474d0bd0bfb1effdf310790",
        "9a1260b5cd044ad429f9869c4d56043ad0d551c9ce9a0aed1d43aba4ed573aff",
        "9915da3a7919779fbf725f41dd3c9edee8992213b123702e47a02c7bd824ced3",
        "8327792f234d52dcfeef556bc1204f31eb45ab6e7981e0fa1296aba0eb919416",
        "fc61340e2b2b0261f02d2e01c7b7981ec1a3bfa02147572490aead4247d252f8",
    ]),
}


def records(name, columns, download):
    repo, revision, hashes = SOURCE[name]
    for i, expected in enumerate(hashes):
        filename = f"train-{i:05d}-of-{len(hashes):05d}.parquet"
        path = ROOT / name / filename
        if not path.is_file() and download:
            from huggingface_hub import hf_hub_download
            path.parent.mkdir(parents=True, exist_ok=True)
            cached = hf_hub_download(repo, "data/" + filename, repo_type="dataset", revision=revision)
            path.symlink_to(Path(cached).resolve())
        digest = hashlib.sha256()
        with path.open("rb") as fp:
            for chunk in iter(lambda: fp.read(1 << 20), b""):
                digest.update(chunk)
        if digest.hexdigest() != expected:
            raise ValueError(f"Unexpected digest for {path}")
        for batch in pq.ParquetFile(path).iter_batches(1024, columns=columns):
            yield from zip(*(batch.column(k).to_pylist() for k in columns))


def build_index(pairs):
    # Keep all source bytes, including whitespace. Unify duplicate records.
    index = defaultdict(set)
    for p, s in pairs:
        if p and s and p.strip() and s.strip():
            key = (p[:32] + "\n\n" + s[:32])[:32]
            index[key if len(key) == 32 else key[:4]].add((p, s))
    return index


def split(doc, index):
    """Accept only a unique full parse using a single LF between examples."""
    @lru_cache(None)
    def parse(pos):
        unique = None
        key = doc[pos:pos + 32]
        candidates = index.get(key, set()) if len(key) == 32 else set()
        for p, s in candidates.union(index.get(key[:4], ())):
            end = pos + len(p) + 2 + len(s)
            if not (doc.startswith(p, pos) and doc.startswith("\n\n", pos + len(p))
                    and doc.startswith(s, pos + len(p) + 2)):
                continue
            if end == len(doc):
                tail = ()
            elif doc.startswith("\n", end):
                tail = parse(end + 1)
                if tail is None:
                    continue
            else:
                continue
            if unique is not None or tail is False:
                return False
            unique = ((p, s),) + tail
        return unique

    match = parse(0)
    parse.cache_clear()
    return match


def audit(documents, index):
    samples, totals, lengths = [], Counter(), Counter()
    openers = [Counter() for _ in range(3)]
    for src, doc in documents:
        if src != NUMINA:
            continue
        totals["math"] += 1
        parts = split(doc, index)
        if not parts:
            continue
        totals["exact"] += 1
        lengths[len(parts)] += 1
        if len(samples) < 3000 and len(parts) > 1 and "\\boxed" in parts[0][1]:
            samples.append(dict(first="\n\n".join(parts[0]), second="\n\n".join(parts[1])))
        for i, (p, solution) in enumerate(parts):
            if i:
                for n, table in enumerate(openers):
                    match = re.match(r"^\s*(\w+" + r"(?:\s+\w+)" * n + ")", p)
                    if match:
                        table[" ".join(match[1].split())] += 1
            elif re.match(r"^Given the function\b", p):
                totals["first_given"] += 1
            kind = "internal" if i + 1 < len(parts) else "end"
            totals[kind] += 1
            if "\\boxed" in solution.rstrip()[-128:]:
                totals["box_" + kind] += 1
    return dict(counts=totals, lengths=lengths, starts=[t.most_common(5) for t in openers]), samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    index = build_index(records("numina", ["problem", "solution"], args.download))
    stats, samples = audit(records("z2z1b", ["source", "text"], args.download), index)
    save(OUT / "counts.json", stats)
    print(stats)
    (OUT / "pairs.jsonl").write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in samples))


if __name__ == "__main__":
    main()
