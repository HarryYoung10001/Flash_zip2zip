"""In-memory interpolation of the Zip2Zip++ Phi-3 backbone with a local Phi checkpoint."""
import json
import math
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors import safe_open

# About 16 MiB per FP32 operand. Split even the embedding and output matrices.
_BLOCK_ELEMENTS = 4 * 1024 * 1024


def _shards(directory):
    index = directory / "model.safetensors.index.json"
    if not index.exists():
        return {"model.safetensors": None}
    mapping = json.loads(index.read_text())["weight_map"]
    grouped = defaultdict(set)
    for key, filename in mapping.items():
        if Path(filename).name != filename or not filename.endswith(".safetensors"):
            raise ValueError(f"Invalid Phi shard filename {filename!r}")
        grouped[filename].add(key)
    return grouped


def _validate(backbone, directory, stack):
    """Check all headers before writing any parameters, including later shards."""
    target = dict(backbone.named_parameters(remove_duplicate=False))
    if not target:
        raise ValueError("Empty backbone")
    sources = {}
    storage = set()
    for filename, names in _shards(directory).items():
        f = stack.enter_context(safe_open(directory / filename, framework="pt", device="cpu"))
        keys = f.keys()
        if names is not None and names != set(keys):
            raise ValueError(f"Phi shard keys disagree with the index in {filename}")
        for key in keys:
            if key not in target:
                raise ValueError(f"Unexpected Phi parameter {key}")
            param = target[key]
            if param.is_meta or param.dtype not in (torch.bfloat16, torch.float16, torch.float32):
                raise ValueError(f"Expected materialized floating point parameter {key}")
            where = (param.device, param.untyped_storage().data_ptr())
            if where in storage:
                raise ValueError(f"Shared parameter storage is unsupported for {key}")
            storage.add(where)
            source = f.get_slice(key)
            if source.get_dtype() not in ("BF16", "F16", "F32"):
                raise ValueError(f"Unexpected Phi dtype for {key}")
            if list(param.shape) != source.get_shape() or not param.ndim or not param.numel():
                raise ValueError(f"Phi shape mismatch for {key}")
            sources[key] = source
    missing = target.keys() - sources.keys()
    if missing:
        raise ValueError(f"Missing Phi parameters {sorted(missing)}")
    return target, sources


@torch.no_grad()
def blend_backbone(model, phi_dir, alpha):
    """Move the currently loaded backbone toward Phi by alpha and return the same model.

    Call once on a freshly loaded model before generation. Each call interpolates
    from the current weights. Positions, RoPE, dynamic encoders and generation
    settings remain those of Zip2Zip++, even at alpha=1. Files are read only.
    Discard the in-memory model on an I/O or device error during interpolation.
    """
    alpha = float(alpha)
    if not math.isfinite(alpha) or not 0 <= alpha <= 1:
        raise ValueError("alpha must be finite and in [0, 1]")
    if alpha == 0:
        return model
    with ExitStack() as stack:
        target, sources = _validate(model.base_model, Path(phi_dir), stack)
        # The HF Zip2Zip++ input and output wrappers expose the native embedding
        # and lm_head Parameters. Both dynamic encoders live outside base_model.
        for key, source in sources.items():
            param = target[key]
            rows = max(1, _BLOCK_ELEMENTS // math.prod(param.shape[1:]))
            for start in range(0, len(param), rows):
                part = slice(start, min(start + rows, len(param)))
                dest = param[part]
                src = source[part].to(device=dest.device, dtype=torch.float32)
                if alpha == 1:
                    dest.copy_(src)
                else:
                    # FP32 arithmetic and a single cast back to the loaded dtype.
                    dest.copy_(torch.lerp(dest.float(), src, alpha))
    # Any preexisting computed dynamic rows used the previous base embeddings.
    model.codebook_manager.reset()
    return model
