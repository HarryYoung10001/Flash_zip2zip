import json
from types import SimpleNamespace

import numpy as np
import pytest

from quality.training import digest

from .setup import sha256
from .verify import counts_report, recount, uninterrupted, verify
from .windows import BASE, IGNORE, WIDTH


def fixture():
    row = np.zeros((1, 8, WIDTH), dtype=np.uint16)
    row[0, 7, :4] = [2, 4, 0, 1]
    row[0, 1].fill(IGNORE)
    row[0, 1, 0] = 7
    row[0, 0, 1] = BASE
    row[0, 6, 1] = 1
    shard = np.broadcast_to(row, (402, 8, WIDTH))
    return SimpleNamespace(digests={}, arrays={"mix": [shard] * 6, "math": [shard], "code": [shard]})


def updates():
    return [{"event": "start", "step": 0, "at": 0}] + [
        dict(event="update", step=i, at=i, loss=2, grad_norm=1, seconds=1, domains={"math": 2})
        for i in range(1, 202)
    ]


def test_verify_first_checkpoint_and_post_reload_progress(tmp_path):
    data = fixture()
    config = {"arm": "E1", "inputs": data.digests}
    fp = digest(config)
    (tmp_path / "config.json").write_text(json.dumps(dict(config, fingerprint=fp)))
    point = tmp_path / "step-00200"
    point.mkdir()
    files = {}
    for name in ("weights.pt", "optimizer.pt"):
        (point / name).write_bytes(b"ok")
        files[name] = sha256(point / name)
    meta = dict(arm="E1", fingerprint=fp, step=200, at=200, files=files, totals=recount(data, 200).tolist())
    (point / "verified.json").write_text(json.dumps(meta))
    records = updates()
    records[-1]["totals"] = counts_report(recount(data, 201))
    assert records[-1]["totals"]["mix"]["supervised"] == 12 * 201
    journal = tmp_path / "metrics.jsonl"
    journal.write_text("".join(json.dumps(r) + "\n" for r in records))
    with pytest.raises(ValueError, match="progress"):
        verify(tmp_path, "E1", data)
    records.insert(-1, dict(event="reloaded", step=200, at=200.1))
    journal.write_text("".join(json.dumps(r) + "\n" for r in records) + '{"event"')
    assert verify(tmp_path, "E1", data)["consecutive"] == 201
    (point / "weights.pt").write_bytes(b"bad")
    with pytest.raises(ValueError, match="mismatch"):
        verify(tmp_path, "E1", data)


def test_restarts_gaps_and_nonfinite_gradients_do_not_count():
    with pytest.raises(ValueError, match="consecutive"):
        uninterrupted(updates() + updates()[:100])
    events = updates()
    events[50]["grad_norm"] = float("nan")
    with pytest.raises(ValueError, match="update 50"):
        uninterrupted(events)
    del events[50]
    with pytest.raises(ValueError, match="update 50"):
        uninterrupted(events)
