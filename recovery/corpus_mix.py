"""Restore Numina task boundaries before decontaminating the mixed corpus."""

import argparse
import json
from collections import Counter

from quality.continuation_corpus import NUMINA, build_index, records, split

from .corpus_verify import ROOT, example, sha256


def prepare_mix(download=False):
    index = build_index(records("numina", ["problem", "solution"], download))
    target = ROOT / "mix-repaired.jsonl"
    target.parent.mkdir(exist_ok=True, parents=True)
    temp = target.with_suffix(".partial")
    stats = Counter()
    with temp.open("w") as out:
        for i, (source, doc) in enumerate(records("z2z1b", ["source", "text"], download)):
            stats["documents"] += 1
            if source == NUMINA:
                pairs = split(doc, index)
                if not pairs:
                    stats["ambiguous" if pairs is False else "incomplete"] += 1
                    continue
                stats["restored"] += 1
                for j, (problem, solution) in enumerate(pairs):
                    item = example(f"mix/{i}/{j}", source, problem, solution, text=problem)
                    if isinstance(item, str):
                        stats[item] += 1
                        continue
                    stats["tasks"] += 1
                    out.write(json.dumps(item, ensure_ascii=False) + "\n")
            else:
                item = {"id": f"mix/{i}", "source": source, "prompt": "", "answer": doc}
                out.write(json.dumps(item, ensure_ascii=False) + "\n")
            if i % 50000 == 0:
                print(stats, flush=True)
    print(stats)
    temp.replace(target)
    (ROOT / "mix-repaired.json").write_text(
        json.dumps({"stats": stats, "sha256": sha256(target)}, indent=2) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    prepare_mix(**vars(parser.parse_args()))
