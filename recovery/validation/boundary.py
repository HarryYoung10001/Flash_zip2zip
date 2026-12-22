"""Force a real short-to-long transition, compare rebuilt KV and a fresh full prefix."""

import torch

from quality import evaluation
from quality.packed import Packed
from recovery import windows as w

from .bench import load
from .matrix import OUT, experiment


@torch.inference_mode()
def check(exp=None, output=OUT):
    model, tok, cfg = load(exp or experiment("E2-C"), "C")
    text = " ".join(["river"] * 4096)
    ids = evaluation.base_ids(tok, text)
    if len(ids) != 4096:
        raise ValueError("Invalid transition fixture")
    # Force one non-EOS base prediction followed by another to observe the rebuilt cache.
    recorded = []

    def force(logits, *args):
        recorded.append(logits[0].clone())
        logits.fill_(-torch.inf)
        logits[:, 42] = 0
        return logits

    sample = {"prompt": text, "id": "boundary", "task": "ruler", "template": False}
    rotary = model.base_model.model.rotary_emb
    short = rotary.inv_freq.clone()
    [row] = evaluation.generate(
        model, tok, cfg, [sample], "R2", 2, policy=force, rebuild_rope=True
    )
    long = rotary.inv_freq
    if (
        not row["cache_rebuilt"]
        or torch.equal(short, long)
        or long.dtype != torch.float32
    ):
        raise ValueError("LongRoPE boundary switch failed")
    units = w.LZWCompressor(**cfg).encode(ids)[0] + [42]
    engine = Packed(model, cfg, [units], 1)
    logits, cache = engine.step(
        [units], torch.ones(1, len(units), device="cuda", dtype=torch.long), None, True
    )
    torch.testing.assert_close(recorded[1], logits[0], rtol=0, atol=0)
    if engine.offset.item() != 4097 or cache.get_seq_length() != len(units):
        raise ValueError("Wrong KV or semantic position")
    evaluation.atomic(
        output / "pilot/boundary.json",
        {
            "position": 4096,
            "cache_units": len(units),
            "rebuilt": True,
            "frequency_change": (long - short).abs().max().item(),
            "identical_logits": True,
        },
    )


if __name__ == "__main__":
    check()
