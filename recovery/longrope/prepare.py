"""Original EOS-fixed Phi recipe, shared by both E9 arms."""

import array
import json
import os
import re
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from quality.training import save_json
from recovery import windows as w
from recovery.setup import sha256

OUT = Path("outputs/recovery/longrope")
SOURCE = Path("data/quality/z2z1b")
DEST = OUT / "windows/original"


def original(row):
    text = row["text"]
    spans = []
    if row["source"] == w.ULTRA:
        parts = re.split(r"(<\|user\|>|<\|assistant\|>)", text)
        chat = ""
        for role, content in zip(parts[1::2], parts[2::2]):
            content = content.strip().removesuffix("<|end|>").strip()
            if content:
                chat += role + "\n"
                start = len(chat)
                chat += content + "<|end|>\n"
                if role == "<|assistant|>":
                    spans.append((start, len(chat) - 1))
        if spans and "<|user|>" in text:
            text = chat + "<|endoftext|>"
        else:
            spans = []
    enc = w.tokenizer().encode(text, add_special_tokens=False)
    ids = enc.ids
    mask = [
        int(a != b and (not spans or any(a < hi and b > lo for lo, hi in spans)))
        for a, b in enc.offsets
    ]
    if not ids or ids[0] != 1:
        ids.insert(0, 1)
        mask.insert(0, 0)
    if ids[-1] != w.PAD:
        ids.append(w.PAD)
        mask.append(1)
    return ids, mask


def shard(i):
    path = DEST / f"mix-{i:02}.npy"
    if not path.exists():
        full, mask = array.array("H"), bytearray()
        for j in order[i::32]:
            row = {k: table[k][int(j)].as_py() for k in ("text", "source")}
            if row["text"]:
                ids, valid = original(row)
                full.extend(ids)
                mask.extend(valid)
            if len(full) >= 20500000:
                break
        tmp = path.with_suffix(".tmp")
        w.materialize(full, mask, tmp, 4000)
        tmp.replace(path)
    data = np.load(path, mmap_mode="r")
    sizes = data[:, 7, 1]
    if (
        len(data) != 4000
        or sizes.max() > 4096
        or sizes.min() < 2049
        or not (data[:, 7, 0] == 2048).all()
    ):
        raise ValueError(path)
    print(path, sizes.mean(), sizes.max(), flush=True)
    return path.name, sha256(path), int(sizes.sum()), int(sizes.max())


def prepare():
    global table, order
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    w.torch.set_num_threads(1)
    DEST.mkdir(parents=True, exist_ok=True)
    inputs = {}
    for meta in json.loads((SOURCE / "files.json").read_text()):
        p = SOURCE / Path(meta["path"]).name
        if p.name.startswith("train-"):
            inputs[p.name] = sha256(p)
            if inputs[p.name] != meta["lfs"]["oid"]:
                raise ValueError(p)
    if len(inputs) != 7:
        raise ValueError(inputs)
    table = pq.read_table(
        [SOURCE / k for k in sorted(inputs)],
        columns=["text", "source"],
        use_threads=False,
    )
    order = np.random.default_rng(42).permutation(len(table))
    with get_context("fork").Pool(32) as pool:
        results = pool.map(shard, range(32))
    save_json(
        DEST / "manifest.json",
        inputs=inputs,
        files={r[0]: r[1] for r in results},
        mean=sum(r[2] for r in results) / 128000,
        maximum=max(r[3] for r in results),
        windows=128000,
    )


class Original(w.Windows):
    def __init__(self):
        self.arrays = {"mix": []}
        manifest = DEST / "manifest.json"
        self.digests = {"original": sha256(manifest)}
        for name in sorted(json.loads(manifest.read_text())["files"]):
            self.arrays["mix"].append(np.load(DEST / name, mmap_mode="r"))

    def update(self, step, rank, world, micro):
        rows = [self.read("mix", (step - 1) * 16 + i) for i in range(rank, 16, world)]
        for i in range(0, len(rows), micro):
            yield "mix", w.collate(rows[i : i + micro])


if __name__ == "__main__":
    prepare()
