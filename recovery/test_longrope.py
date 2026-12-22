import pytest

from . import windows as w
from .longrope.matrix import CONTROLS, resolve
from .longrope.prepare import Original, original
from .longrope.report import gain, recovery, stable
from .longrope.schedule import select
from .validation.rope import summary


def test_boundaries():
    b, c = map(summary, "BC")
    assert b["4095"] == b["4096"] == b["4097"]
    assert c["4095"] == c["4096"] != c["4097"]
    assert c["4096"] != b["4096"]
    assert c["attention"] == pytest.approx((1 + 5 / 12) ** 0.5)


def test_cross(tmp_path):
    for train in "BC":
        a, b = [resolve(tmp_path / train, "E9-" + train + i) for i in "BC"]
        assert a.path == b.path and a.rope == "B" and b.rope == "C"
        assert a.config()["path"] == str(a.path)
        for name, control in CONTROLS.items():
            assert (
                resolve(tmp_path / train, name).step
                == resolve(tmp_path / train, control).step
            )


def test_order(monkeypatch):
    data = Original.__new__(Original)
    data.read = lambda _, index: index
    monkeypatch.setattr(w, "collate", lambda rows: rows)
    for world in (1, 2, 4):
        assert sorted(
            i
            for rank in range(world)
            for _, batch in data.update(2, rank, world, 1)
            for i in batch
        ) == list(range(16, 32))


def test_mask():
    ids, mask = original({"source": "math", "text": "problem\n\nanswer"})
    assert ids[0] == 1 and ids[-1] == w.PAD and not mask[0] and all(mask[1:])
    ids, mask = original(
        {"source": w.ULTRA, "text": "<|user|>Q<|end|>\n<|assistant|>A<|end|>"}
    )
    assert [m for i, m in zip(ids, mask) if i == w.END] == [0, 1]


def test_selection():
    assert gain(2, -2) and gain(0, 2) and not gain(2, -2.1)
    assert recovery(40, 30, 25, 35)["recovered_pct"] == 50
    assert recovery(30, 30, 25, 29)["recovered_pct"] is None
    a = {"promising": True, "math_gain": 2, "score_gain": 3, "cost": 2}
    assert select({"E9": a, "E1": a, "E2": dict(a, cost=1)}) == ["E9", "E2"]
    assert not stable([a])


def test_eval_gpu_pool(monkeypatch, tmp_path):
    from contextlib import ExitStack

    from .longrope.schedule import EVAL_MEMORY_MIB
    from .validation import worker

    pool = list(range(8))
    available = dict.fromkeys(pool, 40000)
    available[1] = 80000
    available[5] = 20000
    monkeypatch.setattr(worker, "memory", lambda ids: available.copy())
    with ExitStack() as stack:
        stack.enter_context(worker.lock(tmp_path / "locks/gpu-3"))
        chosen = []
        for _ in range(6):
            cards, _, _ = stack.enter_context(
                worker.devices(
                    pool, 1, EVAL_MEMORY_MIB["dev"], root=tmp_path, prefer_free=True
                )
            )
            chosen.extend(cards)
        assert chosen[0] == 1
        assert sorted(chosen) == [0, 1, 2, 4, 6, 7]
