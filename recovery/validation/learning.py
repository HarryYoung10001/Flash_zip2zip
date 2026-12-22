"""Validation-only data overlays, explicit parent identity and teacher alignment."""

from contextlib import ExitStack, contextmanager

import numpy as np
import torch
from torch.nn import functional as F

from quality.training import digest
from recovery import model, windows
from recovery.setup import sha256

from .data import DATA, OUT, read
from .matrix import LAYOUTS, TRAIN
from .rope import configure
from .units import START

PARENTS = {
    "E2": "92a7522e74b7f76339d8e55f54e68b160602a01a486fdb682e6422e9c55e760c",
    "E3": "fba4024565f61d90f72486918f5df1addf70ac51326e70ac68b2bd6d71002290",
}


def parent(arm, inputs, output=None, mode=None, seed=42):
    path = (output if mode else OUT.parent) / "train" / arm
    config = read(path / "config.json")
    fingerprint = config.pop("fingerprint")
    point = path / "step-06000"
    meta = read(point / "verified.json")
    if not (
        digest(config) == fingerprint == meta["fingerprint"]
        and (
            fingerprint == PARENTS[arm]
            if not mode
            else config["rope"]["mode"] == mode
            and config["seed"] == seed
            and config["rope"] == meta["rope"]
        )
        and config["inputs"] == inputs
        and meta["arm"] == arm
        and meta["step"] == 6000
        and set(meta["files"]) == {"weights.pt", "optimizer.pt"}
    ):
        raise ValueError("Unverified fork source")
    return point, fingerprint


def layout(name):
    return LAYOUTS.get(name, (32, 8 if name.startswith("E8") else 32, False))


def overlay(name):
    if name not in TRAIN:
        raise ValueError(name)
    if name.startswith("E4") and name != "E4-0":
        return DATA / "unit-weights.npy"
    if name.startswith("E6"):
        return DATA / "process.npz"


class Replay(windows.Windows):
    def __init__(self, root, arm, name, directory=None):
        super().__init__(root, arm)
        self.name = name
        self.repairs = {}
        self.weights = None
        file = overlay(name)
        if directory and file:
            file = directory / file.name
        self.dependencies = {}
        if file:
            self.dependencies[file.name] = sha256(file)
            if name.startswith("E4"):
                if (
                    read(file.parent / "unit-summary.json")["sha256"]
                    != self.dependencies[file.name]
                ):
                    raise ValueError("Unit weights changed")
                self.weights = np.load(file)[:, int(name[-1]) - 1]
            else:
                with np.load(file) as arrays:
                    if name == "E6-3":
                        self.repairs = {
                            int(k) + START: arrays[k]
                            for k in arrays.files
                            if k != "weights"
                        }
                    else:
                        self.weights = arrays["weights"][:, int(name[-1]) - 1]

    def read(self, domain, index):
        if domain == "math" and index in self.repairs:
            return self.repairs[index]
        return super().read(domain, index)

    def update(self, step, rank, world, micro):
        math_indices = iter(
            (step - 1) * 2 + i - START for i in range(2) if i % world == rank
        )
        for domain, (batch, counts) in super().update(step, rank, world, micro):
            if domain == "math" and self.weights is not None:
                idx = next(math_indices)
                if not 0 <= idx < len(self.weights) or micro != 1:
                    raise ValueError("Expected single replay windows")
                batch.append(
                    torch.as_tensor(self.weights[idx : idx + 1, : batch[0].size(1)])
                )
            if domain != "mix" and self.name in ("E8-1", "E8-2"):
                batch.extend([torch.ones_like(batch[0]), expand(batch)])
            yield domain, (batch, counts)


def expand(batch):
    ids, _, pos, defs, _, valid = batch[:6]
    if len(ids) != 1:
        raise ValueError("Expected one task per microbatch")
    x = ids[0][valid[0].bool()]
    dyn = x.ge(model.BASE)
    rows = F.pad(x[:, None], (0, 3), value=model.PAD)
    rows[dyn] = defs[0, x[dyn] - model.BASE]
    keep = rows.ne(model.PAD)
    keep[:, 0] = True
    if not torch.equal(keep.sum(1).cumsum(0) - 1, pos[0, : len(x)]):
        raise ValueError("Misaligned teacher")
    return rows[keep][None]


def alignment(ids, valid):
    dyn = ids.ge(model.BASE)
    return (dyn | F.pad(dyn[:, :-1], (1, 0))) & valid.bool()


@contextmanager
def capture(decoder, objective, indices, layers=(8, 16, 24)):
    """Capture post-block hidden states or K and V directly from fused QKV before RoPE."""
    states = []

    # Tensor ops inside temporary hooks would be missing during activation
    # recomputation. Keep references only until the original forward returns.
    raw = []

    def hook(module, args, output):
        raw.append(output)

    with ExitStack() as stack:
        for n in layers:
            block = decoder.layers[n - 1]
            target = block if objective == "hidden" else block.self_attn.qkv_proj
            stack.enter_context(target.register_forward_hook(hook))
        yield states
    for output in raw:
        selected = output[0].index_select(0, indices)
        if objective == "hidden":
            states.append(selected)
        else:
            _, k, v = selected.chunk(3, -1)
            states.extend((k, v))


def distance(a, b):
    losses = [
        1 - F.cosine_similarity(x.float(), y.float(), dim=-1)
        for x, y in zip(a, b, strict=True)
    ]
    return torch.stack(losses).sum() / max(1, len(losses) * losses[0].numel())


class Distiller:
    def __init__(self, source, device, objective, mode="B"):
        self.objective = objective
        self.teacher = model.load_candidate(source, device).base_model
        configure(self.teacher, mode)
        self.last = None

    def forward(self, student, expanded, batch, decoder):
        ids, _, pos, _, _, valid = batch[:6]
        ix = alignment(ids, valid)[0].nonzero().flatten()
        with (
            torch.no_grad(),
            capture(self.teacher.model, self.objective, pos[0, ix]) as targets,
        ):
            # Direct base embeddings omit consumed_hyper, which shuts off every specialized branch.
            embeds = F.embedding(expanded, self.teacher.get_input_embeddings().weight)
            self.teacher.model(inputs_embeds=embeds, use_cache=False)
        with capture(decoder, self.objective, ix) as actual:
            loss = student(*batch)
        aux = distance(actual, targets)
        self.last = aux.detach()
        return loss + 0.1 * aux


class Objective(model.Trainable):
    def __init__(self, student, distiller=None):
        super().__init__(student)
        self.distiller = distiller

    def forward(self, *batch):
        if len(batch) == 8:
            return self.distiller.forward(
                super().forward, batch[-1], batch[:-1], self.zip.base_model.model
            )
        return super().forward(*batch)
