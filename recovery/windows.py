"""Materialize deterministic, rank-independent windows for the paper budget."""

import argparse
import json
import os
import random
import tempfile
from concurrent.futures import ProcessPoolExecutor
from functools import cache
from itertools import islice
from pathlib import Path

import numpy as np
import torch
from tokenizers import Tokenizer
from zip2zip_compression import LZWCompressor

from quality.training import save_json
from runtime.request_state_setup import DEFAULT_MODEL_DIR

from .model import BASE, PAD
from .setup import ROOT, core, sha256

WIDTH = 2048
MIX_SHARDS = 24
STEPS = 8000
END = 32007
ASSISTANT = 32001
IGNORE = 65535
DOMAINS = ("mix", "math", "code")
ULTRA = "HuggingFaceH4/ultrachat_200k"


@cache
def config():
    cfg = json.loads((DEFAULT_MODEL_DIR / "zip2zip_config.json").read_text())["compression"]
    return dict(cfg, pad_token_id=PAD)


@cache
def tokenizer():
    return Tokenizer.from_file(str(DEFAULT_MODEL_DIR / "tokenizer.json"))


def tokenize(row, mix):
    prompt = row["prompt"]
    ids = tokenizer().encode(prompt + row["answer"], add_special_tokens=False).ids
    if prompt:
        prefix = tokenizer().encode(prompt, add_special_tokens=False).ids
        if ids[: len(prefix)] != prefix or ids[-1] != END:
            raise ValueError(f"Invalid task boundary {row['id']}")
        mask = [False] * len(prefix) + [True] * (len(ids) - len(prefix))
    elif mix and row["source"] == ULTRA:
        mask = []
        assistant = False
        for unit in ids:
            mask.append(assistant)
            if unit in (ASSISTANT, END, 32010, PAD):
                assistant = unit == ASSISTANT
    elif mix:
        mask = [True] * len(ids)
    else:
        raise ValueError("Independent tasks require a prompt")
    if mix:
        # Keep document EOS supervised, including when it doubles as padding.
        if ids and ids[-1] == PAD:
            ids.pop()
            mask.pop()
        return [1, *ids, PAD], [False, *mask, True]
    return ids, mask


def lengths(units, definitions):
    spans = np.ones_like(units, dtype=np.int32)
    dynamic = units >= BASE
    spans[dynamic] = (definitions[units[dynamic] - BASE] != PAD).sum(-1)
    if not spans.all():
        raise ValueError("Uninitialized input row")
    return spans


def installed(ids, spans, disabled):
    # In canonical LZW a miss installs prev + first(current) when current
    # arrives. Reaching the span cap or a protected token resets the buffer.
    enabled = ~np.isin(ids, disabled)
    update = enabled[:-1] & enabled[1:] & (spans[:-1] < 4)
    return np.cumsum(np.r_[False, update], dtype=np.int32)


def encode_task(row):
    ids, mask = tokenize(row, False)
    codec = LZWCompressor(**config())
    units, _, book = codec.encode(ids)
    if len(units) > WIDTH + 1 or codec.decode(units)[0] != ids:
        raise ValueError(f"Task too long or corrupt: {row['id']}")
    # Use exactly the same span projection as the upstream mixed LM stream.
    ds = core("data").Zip2ZipDataset
    supervised = ds._compressed_loss_mask(ds_proxy(), units, np.array(mask), book).numpy()[1:]
    labels = np.where(supervised, units[1:], -100)
    if labels[-1] != END:
        raise ValueError("Missing answer terminator")
    return pack(units[:-1], labels, book.to_list(False), len(ids))


@cache
def ds_proxy():
    # The upstream mask method only reads initial_vocab_size.
    from types import SimpleNamespace

    return SimpleNamespace(initial_vocab_size=BASE)


def pack(ids, labels, entries, total_base):
    n = len(ids)
    buffer = np.zeros((8, WIDTH), dtype=np.uint16)
    buffer[0].fill(PAD)
    buffer[0, :n] = ids
    buffer[1].fill(IGNORE)
    buffer[1, :n] = np.where(np.asarray(labels) == -100, IGNORE, labels)
    table = buffer[2:6].T
    table.fill(PAD)
    if isinstance(entries, np.ndarray):
        table[:] = entries[:WIDTH]
    else:
        for i, entry in enumerate(entries[:WIDTH]):
            table[i, : len(entry)] = entry
    spans = lengths(buffer[0, :n], table)
    active = installed(buffer[0, :n], spans, config()["disabled_ids"])
    labels = buffer[1, :n]
    unavailable = (labels != IGNORE) & (labels >= BASE + active)
    if np.any(labels[unavailable] != BASE + active[unavailable]):
        raise ValueError("Target beyond the one legal LZW lookahead")
    labels[unavailable] = IGNORE
    if not (labels != IGNORE).any():
        raise ValueError("No supervised tokens")
    buffer[6, :n] = active
    # Counts cover the full T+1 base window and the T nonpadding inputs.
    buffer[7, :4] = (n, total_base, int(unavailable.sum()), max(1, int(active[-1]), int(max(ids)) - BASE + 1))
    return buffer


def task_file(job):
    path, dest, count = job
    array = np.lib.format.open_memmap(dest, mode="w+", dtype=np.uint16, shape=(count, 8, WIDTH))
    with path.open() as fp:
        for i, line in enumerate(fp):
            array[i] = encode_task(json.loads(line))
    if i + 1 != count:
        raise ValueError(f"Expected {count} rows in {path}")
    array.flush()


def mix_file(job):
    lines, dest, count = job
    import array

    full, mask = array.array("H"), bytearray()
    # Tokenize only enough shuffled documents for the selected windows,
    # leaving headroom for underfilled or fully masked chunks.
    for line in lines:
        ids, valid = tokenize(json.loads(line), True)
        full.extend(ids)
        mask.extend(valid)
        if len(full) >= int(count * 1.3) * 2 * WIDTH:
            break
    materialize(full, mask, dest, count)


def materialize(full, mask, dest, count):
    with tempfile.TemporaryDirectory() as d:
        shard = Path(d)
        np.save(shard / "shard_0.npy", np.frombuffer(full, dtype=np.uint16))
        np.save(shard / "mask_0.npy", np.frombuffer(mask, dtype=bool))
        dataset = core("data").Zip2ZipDataset(
            d,
            WIDTH,
            **config(),
            bos_token_id=1,
            eos_token_id=PAD,
            remap_codebook=False,
            max_active_codebook_size=WIDTH,
        )
        array_out = np.lib.format.open_memmap(dest, mode="w+", dtype=np.uint16, shape=(count, 8, WIDTH))
        offset = 0
        for i, (sample, labels) in enumerate(islice(dataset, count)):
            if dataset._offset <= offset:
                raise ValueError("Insufficient unique mixed windows")
            offset = dataset._offset
            ids = sample["input"].numpy()
            entries = sample["codebook"].numpy()
            if i == 0:
                first = offset - 2 * WIDTH
                decoded = LZWCompressor(**config()).decode(ids.tolist())[0]
                if decoded != list(full[first : first + len(decoded)]):
                    raise ValueError("Mixed expansion mismatch")
            array_out[i] = pack(ids, labels.numpy(), entries, sample["n_base_tokens"])
        array_out.flush()


def build(root, part, workers, steps=STEPS):
    dest = root / "windows" / part
    dest.mkdir(parents=True, exist_ok=True)
    if part == "mix":
        inputs = [root / "mix-final.jsonl"]
    else:
        inputs = [root / part / f"{d}.jsonl" for d in DOMAINS[1:]]
    info = {
        "steps": steps,
        "sources": {p.name: sha256(p) for p in inputs},
        "config": config(),
        "script": sha256(Path(__file__)),
        "tokenizer": sha256(DEFAULT_MODEL_DIR / "tokenizer.json"),
    }
    manifest = dest / "manifest.json"
    if manifest.exists():
        old = json.loads(manifest.read_text())
        if old["info"] != info:
            raise ValueError(f"Stale windows {dest}, move aside before rebuilding")
        if all(sha256(dest / k) == v for k, v in old["files"].items()):
            return
    with ProcessPoolExecutor(workers) as pool:
        if part == "mix":
            with inputs[0].open("rb") as f:
                rows = list(f)
            random.Random(42).shuffle(rows)
            shards = MIX_SHARDS if steps >= MIX_SHARDS else 1
            jobs = [(rows[i::shards], dest / f"mix-{i:02d}.npy", 12 * steps // shards) for i in range(shards)]
            fn = mix_file
        else:
            jobs = [(p, dest / f"{p.stem}.npy", 128 if part == "dev" else steps * 2) for p in inputs]
            fn = task_file
        for i, _ in enumerate(pool.map(fn, jobs)):
            print(part, i + 1, "/", len(jobs), flush=True)
    save_json(manifest, info=info, files={p.name: sha256(p) for _, p, _ in jobs})


def collate(rows):
    data = np.stack(rows)
    n = int(data[:, 7, 0].max())
    width = int(data[:, 7, 3].max())
    ids = data[:, 0, :n].astype(np.int64)
    labels = data[:, 1, :n].astype(np.int64)
    labels[labels == IGNORE] = -100
    defs = data[:, 2:6, :width].transpose(0, 2, 1).copy()
    active = data[:, 6, :n]
    valid = np.arange(n)[None] < data[:, 7, :1]
    spans = np.stack([lengths(x, table) for x, table in zip(ids, defs)])
    positions = np.where(valid, np.cumsum(spans, axis=1) - 1, 0)
    counts = np.array(
        [data[:, 7, 1].sum(), valid.sum(), (labels != -100).sum(), data[:, 7, 2].sum(), (ids >= BASE).sum()],
        dtype=np.int64,
    )
    return [
        torch.as_tensor(x, dtype=torch.long) for x in (ids, labels, positions, defs, active, valid)
    ], counts


class Windows:
    def __init__(self, root, arm, dev=False):
        self.arrays = {}
        self.digests = {}
        for part in ["dev"] if dev else ["mix", "E2" if arm == "E3" else arm]:
            path = root / "windows" / part
            manifest = path / "manifest.json"
            self.digests[part] = sha256(manifest)
            for file in json.loads(manifest.read_text())["files"]:
                key = file.split("-")[0].split(".")[0]
                self.arrays.setdefault(key, []).append(np.load(path / file, mmap_mode="r"))

    def read(self, domain, index):
        files = self.arrays[domain]
        return files[index % len(files)][index // len(files)]

    def update(self, step, rank, world, micro):
        for domain, count in zip(DOMAINS, (12, 2, 2)):
            start = (step - 1) * count
            # Rotate the two task pairs across ranks. A rank always sees 16/world windows.
            offset = 0 if domain != "code" else 2
            indices = [start + i for i in range(count) if (i + offset) % world == rank]
            for i in range(0, len(indices), micro):
                yield domain, collate([self.read(domain, j) for j in indices[i : i + micro]])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("part", choices=["mix", "E1", "E2", "dev"])
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    torch.set_num_threads(1)
    build(args.root, args.part, args.workers)
