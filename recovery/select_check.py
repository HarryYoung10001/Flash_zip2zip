"""Cross-check diagnostic prefixes against materialized windows or full native forwards."""

import argparse
import json
from collections import Counter
from types import SimpleNamespace

import numpy as np
import torch

from quality.evaluation import PHI
from quality.training import save_json
from runtime.request_state_setup import DEFAULT_MODEL_DIR
from tokenization.run_model_eval import set_arm

from .select import OUTPUT, ROOT, load_models
from .selection import prefixes, score_batch
from .setup import sha256
from .windows import BASE, END, IGNORE, config, tokenize


def verify_windows(split, domain):
    source = ROOT / split / f"{domain}.jsonl"
    folder = ROOT / "windows" / split
    manifest = json.loads((folder / "manifest.json").read_text())
    if manifest["info"]["sources"][source.name] != sha256(source):
        raise ValueError(f"Stale windows for {source}")
    data = np.load(folder / f"{domain}.npy", mmap_mode="r")
    counts = Counter()
    with source.open() as stream:
        for line, x in zip(stream, data, strict=True):
            row = json.loads(line)
            ids, mask = tokenize(row, False)
            path = prefixes(config(), ids, mask.index(True))
            n, total, missing, _ = map(int, x[7, :4])
            labels = x[1, :n]
            if (
                total != len(ids)
                or not np.array_equal(np.array(path.last)[path.committed], x[0, :n])
                or not np.array_equal(np.array(path.active)[path.committed], x[6, :n])
                or labels[-1] != END
                or not np.all((labels == IGNORE) | (labels < BASE + x[6, :n]))
            ):
                raise ValueError(f"Window or active dictionary mismatch for {row['id']}")
            counts.update(rows=1, units=n, unavailable=missing)
    return counts


@torch.inference_mode()
def compare_native(uid):
    with (ROOT / "math.jsonl").open() as stream:
        row = next(r for r in map(json.loads, stream) if r["id"] == uid)
    ids, mask = tokenize(row, False)
    path = prefixes(config(), ids, mask.index(True))
    start = path.prompt_size
    inner = [i for i in range(start, len(ids)) if not path.committed[i - 1]]
    sites = sorted({start, start + 1, *inner[:3], *inner[-1:], len(ids) - 1})
    phi, model = load_models(SimpleNamespace(phi_dir=PHI, model_dir=DEFAULT_MODEL_DIR), "cpu")
    for dtype in (torch.bfloat16, torch.float32):
        values = score_batch(phi.to(dtype), model.to(dtype), config(), [path])[0]
        rows = []
        for i in sites:
            codec = set_arm(model, config(), "trim")
            units, _, book = codec.encode(ids[:i])
            t = torch.tensor([units])
            logits = (
                model(input_ids=t, attention_mask=torch.ones_like(t), use_cache=False).logits[0, -1].float()
            )
            if (
                model.codebook_manager.position_ids[0, -1].item() != i - 1
                or book.to_list(False) != path.definitions[: path.active[i - 1]]
            ):
                raise ValueError(f"Native prefix mismatch at {i}")
            matches = [ids[i], *(u for u, v in book.to_dict().items() if v[0] == ids[i])]
            actual = logits[matches].logsumexp(0) - logits.logsumexp(0)
            rows.append(
                {
                    "site": i,
                    "interior": i in inner,
                    "active": path.active[i - 1],
                    "actual": actual.item(),
                    "packed": float(values[i - start, 2]),
                }
            )
        error = max(abs(r["actual"] - r["packed"]) for r in rows)
        print(uid, dtype, "max absolute error", error, flush=True)
        save_json(OUTPUT / f"native-{dtype}.json", id=uid, rows=rows, error=error)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--windows", nargs="+", choices=("dev", "E1", "E2"))
    parser.add_argument("--native", metavar="MATH_ID", help="Compare BF16 and FP32 CPU cold starts")
    args = parser.parse_args()
    if not args.windows and not args.native:
        parser.error("Provide --windows or --native")
    for split in args.windows or []:
        checks = {domain: verify_windows(split, domain) for domain in ("math", "code")}
        print(split, checks, flush=True)
        save_json(OUTPUT / f"windows-{split}.json", **checks)
    if args.native:
        compare_native(args.native)


if __name__ == "__main__":
    main()
