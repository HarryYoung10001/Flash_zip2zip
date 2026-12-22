"""Reload an unmerged training checkpoint through native, packed and cached inference."""

import argparse
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer
from zip2zip_compression import LZWCompressor

from prefix_cache.prefix_snapshot import PrefixCacheEngine
from quality.evaluation import generate
from quality.training import save_json
from runtime.request_state_setup import DEFAULT_MODEL_DIR

from .model import BASE, load_candidate
from .windows import config


@torch.inference_mode()
def check(checkpoint, device, *, fp32=False):
    model = load_candidate(checkpoint, device)
    if fp32:
        model.float()
    tok = AutoTokenizer.from_pretrained(DEFAULT_MODEL_DIR, local_files_only=True)
    cfg = config()
    prefix = "<|user|>\nRepeat: blue river, blue river, blue river<|end|>"
    prompt = prefix + "\n<|assistant|>\nblue river, blue river, "
    full = tok.encode(prompt, add_special_tokens=False)
    start = tok.encode(prefix, add_special_tokens=False)
    units = LZWCompressor(**cfg).encode(full)[0]
    engine = PrefixCacheEngine(model, cfg)
    snapshot = engine.build_snapshot(start)
    if max(units[snapshot.U_P :]) < BASE or max(units[: snapshot.U_P]) < BASE:
        raise ValueError("Expected dynamic units on both sides of snapshot")
    cold = engine.run_cold(full, 2)
    cached = engine.run_with_snapshot(snapshot, full, 2, "shallow")
    for key in ("prefill_unit_ids", "prefill_position_ids", "prefill_codebook"):
        if cached[key] != cold[key]:
            raise ValueError(f"Cache mismatch: {key}")
    a = cached["first_logits"]
    b = cold["first_logits"]
    finite = b.isfinite()
    if not torch.equal(a.isfinite(), finite) or not finite[:BASE].all():
        raise ValueError("Invalid output vocabulary")
    cosine = torch.cosine_similarity(a[finite].double(), b[finite].double(), 0).item()
    precision_check = {}
    if cosine < 0.999 and not fp32 and "rope" in json.loads((Path(checkpoint) / "verified.json").read_text()):
        if cached["generated_unit_ids"] != cold["generated_unit_ids"]:
            raise ValueError("Different cached and cold generations")
        # Full and split prefills use different BF16 GEMM shapes. Recheck the
        # entire cache path in FP32 to distinguish rounding from a state error.
        exact = check(checkpoint, device, fp32=True)
        precision_check["fp32_cosine"] = exact["cosine"]
    elif cosine < (0.99999 if fp32 else 0.999):
        raise ValueError(f"Unexpected cached logits {cosine}")
    model.codebook_manager.reset()
    ids = torch.tensor([units], device=device)
    native = model.generate(
        input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=2, do_sample=False
    )[0, len(units) :].tolist()
    sample = [{"id": "cache", "task": "code", "prompt": prompt, "template": False}]
    packed = generate(model, tok, cfg, sample, "R2", 2, emitted_budget=True)[0]
    off = generate(model, tok, cfg, sample, "R1", 2, emitted_budget=True)[0]
    if not native or packed["emitted_ids"][0] != native[0] or max(off["emitted_ids"]) >= BASE:
        raise ValueError("Packed, native or base-only decode failed")
    return {
        **precision_check,
        "cosine": cosine,
        "native": native,
        "packed": packed["emitted_ids"],
        "off": off["emitted_ids"],
        "cached": cached["generated_unit_ids"],
        "cold": cold["generated_unit_ids"],
        "base": len(full),
        "units": len(units),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    result = check(args.checkpoint, args.device)
    print(json.dumps(result))
    save_json(args.checkpoint / "smoke.json", **result)
