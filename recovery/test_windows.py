import random
from collections import Counter

import numpy as np
from zip2zip_compression import CodebookManager, CompressionConfig, LZWCompressor

from .windows import BASE, END, PAD, Windows, collate, installed, pack


def test_installation_counts_match_real_decoder_and_mask_kwkwk(monkeypatch):
    cfg = {
        "initial_vocab_size": BASE,
        "max_subtokens": 4,
        "max_codebook_size": 128,
        "pad_token_id": PAD,
        "disabled_ids": [END, 6, PAD],
    }
    rand = random.Random(42)
    monkeypatch.setattr("recovery.windows.config", lambda: cfg)
    for ids in [[7] * 15, [9, 10, 9, 10, END], rand.choices(range(2, 10), k=170)]:
        units, _, book = LZWCompressor(**cfg).encode(ids)
        mgr = CodebookManager(CompressionConfig(**cfg))
        counts, spans = [], []
        for unit in units:
            phrase = book.to_dict().get(unit, [unit])
            mgr.update_codebooks([phrase])
            counts.append(len(mgr.get_codebooks()[0].to_list(False)))
            spans.append(len(phrase))
        assert installed(np.array(units), np.array(spans), cfg["disabled_ids"]).tolist() == counts
    row = pack([7, BASE, BASE + 1], [BASE, BASE + 1, END], [[7, 7], [7, 7, 7]], 7)
    tensors, stats = collate([row, pack([7], [END], [], 2)])
    assert tensors[1].tolist() == [[-100, -100, END], [END, -100, -100]]
    assert tensors[2].tolist() == [[0, 2, 5], [0, 0, 0]]
    assert tensors[-1].tolist() == [[1, 1, 1], [1, 0, 0]]
    assert stats.tolist() == [9, 4, 2, 2, 2]


def test_budget_and_order_independent_of_world_size(monkeypatch):
    obj = Windows.__new__(Windows)
    obj.read = lambda key, i: (key, i)
    monkeypatch.setattr("recovery.windows.collate", lambda rows: rows)
    for step in (1, 17, 8000):
        reference = []
        for world in (1, 2, 4):
            full = []
            for rank in range(world):
                local = [r for _, rows in obj.update(step, rank, world, 2) for r in rows]
                assert len(local) == 16 // world
                full.extend(local)
            assert len(set(full)) == 16
            assert Counter(k for k, i in full) == {"mix": 12, "math": 2, "code": 2}
            if reference:
                assert sorted(full) == reference
            reference = sorted(full)
