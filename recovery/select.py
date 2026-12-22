"""Stratified E1 sampling and resumable P0/P1/P2 scoring for E2 and E3."""

import argparse
import json
import os
import random
import time
from collections import defaultdict
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from tokenizers import Tokenizer
from transformers import AutoModelForCausalLM
from zip2zip import Zip2ZipModel
from zip2zip_compression import LZWCompressor

from quality.training import PHI, digest, save_json, write_atomic
from runtime.request_state_setup import DEFAULT_MODEL_DIR

from .selection import REGIONS, difficulty, prefixes, regions, score_batch
from .setup import sha256

ROOT = Path("data/recovery")
OUTPUT = Path("outputs/recovery/selection")
SEED = 42
SIZE = 16_000
DEV = 128
SHARD = 256


def split(items, size=SIZE, dev=DEV, blocked=frozenset()):
    """Allocate quartets by largest remainder, keeping exactly 2:1:1 in each stratum."""
    if not blocked.issubset(items):
        raise ValueError("Demonstration exclusions refer to an unknown candidate")
    if size <= 0 or size % 4 or dev < 1 or len(items) - len(blocked) < dev + 2 * size:
        raise ValueError("Require two candidates per training task plus independent development rows")
    keys = sorted(items)
    random.Random(SEED).shuffle(keys)
    keys = [k for k in keys if k not in blocked]
    pools = defaultdict(list)
    for key in keys[dev:]:
        item = items[key]
        # Logarithmic length bins, 10 percentage point saving bins.
        n = item["length"]
        bucket = (item["source"], max(7, n.bit_length() - 1), (n - item["units"]) * 10 // n)
        pools[bucket].append(key)
    capacity = {b: len(pool) // 4 for b, pool in pools.items()}
    total = sum(capacity.values())
    if total * 4 < size:
        raise ValueError("Too few complete quartets")
    quota = {b: cap * (size // 4) // total for b, cap in capacity.items()}
    order = sorted(pools, key=lambda b: -(capacity[b] * (size // 4) % total))
    for b in order[: size // 4 - sum(quota.values())]:
        quota[b] += 1
    return keys[:dev], [(pool, quota[b]) for b, pool in pools.items()]


def choose(pools, scores=None):
    chosen = {}
    for pool, n in pools:
        if not n:
            continue
        if scores is None:
            chosen.update(dict.fromkeys(pool[: 4 * n], "random"))
            continue
        chosen.update(dict.fromkeys(pool[: 2 * n], "random"))
        # Alternate rankings so a task high on both axes is assigned only once.
        rankings = [iter(sorted(pool[2 * n :], key=lambda k: -scores[k][j])) for j in range(2)]
        for i in range(n):
            for j in (i % 2, 1 - i % 2):
                key = next(k for k in rankings[j] if k not in chosen)
                chosen[key] = ("adapt", "compress")[j]
    return chosen


def write_lines(path, records):
    def save(tmp):
        with tmp.open("w") as stream:
            for record in records:
                print(json.dumps(record, ensure_ascii=False, allow_nan=False), file=stream)

    write_atomic(path, save)


def publish(path, rows, selected):
    ids = sorted(selected)
    random.Random(SEED).shuffle(ids)
    write_lines(path, (rows[k] for k in ids))
    return sha256(path)


def describe(rows, cfg, tokenizer):
    codec = LZWCompressor(**cfg)
    for key, row in rows.items():
        prompt = tokenizer.encode(row["prompt"], add_special_tokens=False).ids
        ids = tokenizer.encode(row["prompt"] + row["answer"], add_special_tokens=False).ids
        if (
            not prompt
            or len(prompt) >= len(ids) - 1
            or ids[: len(prompt)] != prompt
            or ids[-1] != 32007
            or len(ids) > 2048
        ):
            raise ValueError(f"Invalid prompt boundary, answer or length for {key}")
        yield {
            "id": key,
            "source": row["source"],
            "length": len(ids),
            "prompt": len(prompt),
            "units": len(codec.encode(ids)[0]),
        }


def load_models(args, device):
    common = {
        "device_map": {"": device},
        "dtype": torch.bfloat16,
        "attn_implementation": "sdpa",
        "local_files_only": True,
    }
    phi = AutoModelForCausalLM.from_pretrained(args.phi_dir, trust_remote_code=False, **common).eval()
    model = Zip2ZipModel.from_pretrained(str(args.model_dir), **common).eval()
    if model.zip2zip_config.position_mode != "base_token_end":
        raise ValueError("Expected Zip2Zip++")
    return phi, model


def score_shard(ids, rows, items, domain, cfg, tokenizer, models, budget, path):
    logprobs, labels, sizes, targets = [], [], [], []
    i = 0
    while i < len(ids):
        longest = ((items[ids[i]]["length"] + 7) // 8) * 8
        batch = ids[i : i + max(1, budget // longest)]
        paths = []
        for key in batch:
            row = rows[key]
            encoded = tokenizer.encode(row["prompt"] + row["answer"], add_special_tokens=False)
            start = items[key]["prompt"]
            paths.append(prefixes(cfg, encoded.ids, start))
            labels.append(regions(domain, row, encoded.offsets[start:]))
            sizes.append(len(encoded.ids) - start)
            targets.extend(encoded.ids[start:])
        logprobs.extend(score_batch(*models, cfg, paths))
        i += len(batch)
    values = np.concatenate(logprobs)
    if len(values) != sum(sizes) or not np.isfinite(values).all():
        raise FloatingPointError(f"Invalid scores in {path}")

    def save(tmp):
        with tmp.open("wb") as fp:
            np.savez(
                fp,
                ids=ids,
                sizes=sizes,
                logp=values,
                labels=np.concatenate(labels),
                targets=np.asarray(targets, dtype=np.int32),
            )

    write_atomic(path, save)


def read_scores(jobs, blocked=frozenset()):
    totals = {}
    scores = {}
    for ids, path in jobs:
        with np.load(path) as z:
            if z["ids"].tolist() != ids:
                raise ValueError(f"Changed shards at {path}")
            labels, values, sizes = z["labels"], z["logp"], z["sizes"]
        if sum(sizes) != len(values) or len(labels) != len(values):
            raise ValueError(f"Inconsistent target lengths at {path}")
        # The scoring layout is stable even when a new few-shot match is
        # identified. Remove it from all aggregates and both rankings.
        keep = np.repeat([k not in blocked for k in ids], sizes)
        deltas = np.maximum(0, values[:, :-1] - values[:, 1:])
        for j, name in enumerate(REGIONS):
            group = deltas[keep & ((labels & (1 << j)) != 0)]
            if len(group):
                counts = totals.setdefault(name, np.zeros(3))
                counts[0] += len(group)
                counts[1:] += group.sum(axis=0, dtype=np.float64)
        for key, segment in zip(ids, np.split(values, sizes.cumsum()[:-1]), strict=True):
            if key not in blocked:
                scores[key] = difficulty(segment)[1].tolist()
    summary = {
        name: {"count": int(n), "adapt": a / n, "compress": c / n} for name, (n, a, c) in totals.items()
    }
    return scores, summary


def barrier():
    if dist.is_initialized():
        dist.barrier()


def run(args, domain, rank, world, cfg, tokenizer, models):
    source = args.root / f"{domain}.jsonl"
    with source.open() as stream:
        records = [json.loads(line) for line in stream]
    rows = {r["id"]: r for r in records}
    if len(records) != len(rows):
        raise ValueError("Non-unique task IDs")
    size, dev = (4, 1) if args.pilot else (SIZE, DEV)
    if len(rows) < dev + 2 * size:
        raise ValueError(f"{domain}: need {dev + 2 * size} eligible rows, got {len(rows)}")
    blocked = set() if args.pilot else set(json.loads((args.root / "demo-exclude.json").read_text())[domain])
    info = {
        "excluded_demonstrations": sorted(blocked),
        "domain": domain,
        "source_sha256": sha256(source),
        "seed": SEED,
        "size": size,
        "dev": dev,
        "device_backend": "sdpa",
        "dtype": "bfloat16",
        "batch_tokens": args.batch_tokens,
        "phi": str(args.phi_dir.resolve()),
        "model": str(args.model_dir.resolve()),
        "compression": cfg,
        "tokenizer": sha256(args.model_dir / "tokenizer.json"),
        "torch": torch.__version__,
        "scripts": [sha256(Path(__file__).with_name(s)) for s in ("select.py", "selection.py")],
    }
    output = args.output / domain
    cache = output / digest(info)
    manifest = cache / "tasks.jsonl"
    if rank == 0 and not manifest.exists():
        write_lines(manifest, describe(rows, cfg, tokenizer))
    barrier()
    items = {r["id"]: r for r in map(json.loads, manifest.read_text().splitlines())}
    held, pools = split(items, size, dev, blocked)
    e1 = choose(pools)
    if rank == 0:
        info["dev_sha256"] = publish(args.root / "dev" / source.name, rows, held)
        info["E1_sha256"] = publish(args.root / "E1" / source.name, rows, e1)
        save_json(output / "prepare.json", **info, manifest=str(manifest))
        print(f"{domain}: E1={len(e1)}, dev={len(held)}", flush=True)
    if args.prepare_only:
        return
    # Keep demonstrations at fixed offsets in the raw shards. No scores
    # for them enter the ranking or the diagnostic statistics.
    pending = sorted(set(items).difference(held), key=lambda k: (-items[k]["length"], k))
    jobs = [(pending[i : i + SHARD], cache / f"{i:06d}.npz") for i in range(0, len(pending), SHARD)]
    for i, (ids, path) in enumerate(jobs):
        if i % world != rank or path.exists():
            continue
        if not models:
            models.extend(load_models(args, args.device))
        started = time.monotonic()
        score_shard(ids, rows, items, domain, cfg, tokenizer, models, args.batch_tokens, path)
        elapsed = time.monotonic() - started
        tokens = sum(items[k]["length"] for k in ids)
        print(f"{domain}: rank {rank} published shard {i + 1}/{len(jobs)} in {elapsed:.2f}s "
              f"({tokens} base IDs, {tokens / elapsed:.0f} ID/s)", flush=True)
    barrier()
    if rank == 0:
        scores, summary = read_scores(jobs, blocked)
        e2 = choose(pools, scores)
        info["E2_sha256"] = publish(args.root / "E2" / source.name, rows, e2)
        write_lines(
            cache / "scores.jsonl",
            (
                dict(**items[k], adapt=a, compress=c, E1=e1.get(k), E2=e2.get(k))
                for k, (a, c) in scores.items()
            ),
        )
        save_json(
            output / "selection.json",
            **info,
            cache=str(cache),
            scored=len(scores),
            regions=summary,
            label_order=REGIONS,
        )
        print(f"{domain}: scored={len(scores)}, E2=E3={len(e2)}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--domain", choices=["math", "code", "both"], default="both")
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--output", type=Path, default=OUTPUT)
    p.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    p.add_argument("--phi-dir", type=Path, default=Path(os.environ.get("PHI_MODEL_DIR") or PHI))
    p.add_argument("--device", default="cuda")
    p.add_argument("--batch-tokens", type=int, default=8192)
    p.add_argument("--prepare-only", action="store_true", help="Build E1 and dev without models")
    p.add_argument("--pilot", action="store_true", help="Use a separate dataset of at least 9 examples")
    args = p.parse_args()
    if args.pilot and (args.root.resolve() == ROOT.resolve() or args.output.resolve() == OUTPUT.resolve()):
        p.error("Pilot requires separate --root and --output")
    if args.batch_tokens <= 0:
        p.error("Batch token budget must be positive")
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    tokenizer = Tokenizer.from_file(str(args.model_dir / "tokenizer.json"))
    if tokenizer.to_str() != Tokenizer.from_file(str(args.phi_dir / "tokenizer.json")).to_str():
        raise ValueError("P0 and Zip tokenizers differ")
    cfg = json.loads((args.model_dir / "zip2zip_config.json").read_text())["compression"]
    cfg["pad_token_id"] = tokenizer.token_to_id("<|endoftext|>")
    world, rank = int(os.environ.get("WORLD_SIZE", "1")), int(os.environ.get("RANK", "0"))
    if world > 1:
        if args.device == "cuda":
            args.device = "cuda:" + os.environ["LOCAL_RANK"]
            torch.cuda.set_device(args.device)
        dist.init_process_group("gloo", timeout=timedelta(hours=4))
    models = []
    for domain in ("math", "code") if args.domain == "both" else [args.domain]:
        run(args, domain, rank, world, cfg, tokenizer, models)
    if world > 1:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
