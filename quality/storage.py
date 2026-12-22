"""Append-only results for shared filesystems, compatible with per-example JSON runs."""
import json
from pathlib import Path
from threading import Lock
from uuid import uuid4


def entries(folder):
    """Ignore an interrupted, unterminated last write. Never append to an old file."""
    for path in sorted(folder.glob("part-*.jsonl")):
        with path.open("rb") as f:
            for line in f:
                if line.endswith(b"\n"):
                    yield json.loads(line)


def read_all(folder):
    rows = [json.loads(path.read_bytes()) for path in sorted(folder.glob("*.json"))]
    rows.extend(entries(folder))
    return rows


def count(folder):
    total = len(list(folder.glob("*.json")))
    for path in folder.glob("part-*.jsonl"):
        with path.open("rb") as f:
            total += sum(line.endswith(b"\n") for line in f)
    return total


class Journal:
    """One owner per new file. A single newline-terminated write commits one record."""
    def __init__(self, directory: Path, shard: int):
        self.path = directory / f"part-{shard}-{uuid4().hex}.jsonl"
        self.lock = Lock()
        self.stream = None

    def append(self, row):
        data = (json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n").encode()
        with self.lock:
            if self.stream is None:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self.stream = self.path.open("xb", buffering=0)
            if self.stream.write(data) != len(data):
                raise OSError(f"Short write: {self.path}")

    def close(self):
        if self.stream is not None:
            self.stream.close()
