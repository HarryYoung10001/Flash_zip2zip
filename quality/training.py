"""Teacher caches and differentiable Zip2Zip++ combiner training, microbatch one."""
import argparse
import hashlib
import json
import math
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from tokenizers import Tokenizer
from torch import nn
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from zip2zip_compression import CodebookManager, CompressionConfig, LZWCompressor

from runtime.request_state_setup import DEFAULT_MODEL_DIR, REPO_ROOT, load_model
from tokenization.run_model_eval import render, set_arm

PHI = REPO_ROOT.parent / "flash_zip/models/phi/2fe192450127e6a83f7441aef6e3ca586c338b77"
LAYERS = (4, 16, 32)
WEIGHTS = "zip2zip_encoders.safetensors"
ARMS = ("R3", "A1", "A2", "A3", "B1", "B2")
CACHE_VERSION = "1"


def digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def write_atomic(path, fn):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        fn(tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def save_json(path, **values):
    write_atomic(path, lambda p: p.write_text(json.dumps(values, indent=2, allow_nan=False) + "\n"))


def log(path, **values):
    line = json.dumps(values, allow_nan=False)
    print(line, flush=True)
    with path.open("a") as f:
        f.write(line + "\n")


@dataclass
class Sample:
    id: str
    task: str
    ids: list  # Full uncompressed chat + answer, including <|end|>
    units: list  # Prompt + answer excluding final target
    gold: list  # Compressed answer only
    positions: list  # Expanded end positions for each input unit
    sizes: list  # Number of installed rows BEFORE each prediction
    definitions: list  # Immutable, padded in slot order
    tails: list  # (prediction index, ID) lists for subtoken offsets 1, 2, 3

    @property
    def start(self):
        return len(self.units) - len(self.gold)

    @property
    def sites(self):
        return self.positions[self.start:]


def prepare(row, tok, codec, cfg, max_length=1024):
    """Advance the upstream Rust manager once per answer unit, never from future IDs."""
    raw = render(tok, row["prompt"])
    prompt = tok.encode(raw, add_special_tokens=False)
    ids = tok.encode(raw + row["answer"] + "<|end|>", add_special_tokens=False)
    if ids[:len(prompt)] != prompt or ids[-1] != 32007:
        raise ValueError(f'{row["id"]}: chat boundary or end ID changed')
    if len(ids) > max_length:
        raise ValueError(f'{row["id"]}: {len(ids)} tokens exceeds {max_length}, filter the split first')
    base, width, pad = (cfg[k] for k in ("initial_vocab_size", "max_subtokens", "pad_token_id"))
    mgr = CodebookManager(CompressionConfig(**cfg))
    reverse, definitions = {}, []

    def commit(units):
        rows, slots = mgr.update_codebooks([units])
        for j, slot in enumerate(slots[0]):
            if slot != len(definitions):
                raise ValueError("Non-contiguous or reused codebook slot")
            entry = rows[0][j * width:(j + 1) * width]
            phrase = tuple(x for x in entry if x != pad)
            if len(phrase) < 2 or phrase in reverse:
                raise ValueError("Invalid or repeated codebook entry")
            reverse[phrase] = base + slot
            definitions.append(entry)

    pre = codec.encode(prompt)[0]
    commit(pre)
    pos, cursor = [], 0
    for unit in pre:
        span = mgr.get_subtokens(unit, 0)
        if not span or ids[cursor:cursor + len(span)] != span:
            raise ValueError("Prompt expansion mismatch")
        cursor += len(span)
        pos.append(cursor - 1)
    if cursor != len(prompt):
        raise ValueError("Prompt length mismatch")
    gold, sizes, tails = [], [], [[] for _ in range(width - 1)]
    while cursor < len(ids):
        unit = ids[cursor]
        for length in range(min(width, len(ids) - cursor), 1, -1):
            match = reverse.get(tuple(ids[cursor:cursor + length]))
            if match is not None:
                unit = match
                break
        span = mgr.get_subtokens(unit, 0)
        if not span or ids[cursor:cursor + len(span)] != span or unit >= base + len(definitions):
            raise ValueError("Unreachable dynamic target")
        for k, token in enumerate(span[1:]):
            tails[k].append((len(gold), token))
        sizes.append(len(definitions))
        gold.append(unit)
        cursor += len(span)
        if cursor < len(ids):
            commit([unit])
            pos.append(cursor - 1)
    if gold[-1] != 32007 or pos[-1] != len(ids) - 2:
        raise ValueError("Expected a standalone final end token")
    return Sample(row["id"], row["task"], ids, pre + gold[:-1], gold, pos, sizes, definitions, tails)


def samples(args):
    cfg = json.loads((args.model_dir / "zip2zip_config.json").read_text())["compression"]
    tok = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True, use_fast=True)
    cfg["pad_token_id"] = tok.pad_token_id
    codec = LZWCompressor(**cfg)
    rows = [json.loads(line) for line in args.data.read_text().splitlines() if line.strip()]
    if args.limit:
        rows = rows[:args.limit]
    if not rows or len(set(r["id"] for r in rows)) != len(rows):
        raise ValueError("Expected non-empty data with unique IDs")
    return cfg, [prepare(r, tok, codec, cfg, args.max_length) for r in rows]


def selected_hidden(out, sites):
    # In HF Phi-3 the final state (index 32) includes RMS normalization.
    states = out.hidden_states
    return {f"hidden{i}": states[min(i, len(states)-1)][0, sites] for i in LAYERS}


@torch.no_grad()
def teacher_forward(decoder, s, base):
    weight = decoder.get_input_embeddings().weight
    ids = torch.tensor([s.ids[:-1]], device=weight.device)
    sites = torch.tensor(s.sites, device=weight.device)
    out = decoder.model(inputs_embeds=F.embedding(ids, weight[:base]),
                        attention_mask=torch.ones_like(ids),
                        position_ids=torch.arange(ids.size(1), device=ids.device)[None],
                        output_hidden_states=True, use_cache=False)
    head = decoder.get_output_embeddings()
    logits = F.linear(out.last_hidden_state[0, sites], head.weight[:base], head.bias)
    return dict(logits=logits, **selected_hidden(out, sites))


def teacher_dir(args):
    return args.phi_dir if args.teacher == "R0" else args.model_dir


def cache_path(args, s):
    key = digest([CACHE_VERSION, str(teacher_dir(args).resolve()), s.id, s.ids, s.sites])
    return args.output / "cache" / args.teacher / (key + ".safetensors")


def cached(args, s, base, dim):
    path = cache_path(args, s)
    if not path.is_file():
        return False
    with safe_open(path, framework="pt", device="cpu") as f:
        if f.metadata() != {"teacher": args.teacher, "version": CACHE_VERSION}:
            return False
        for key, width in [("logits", base)] + [(f"hidden{i}", dim) for i in LAYERS]:
            t = f.get_slice(key)
            if t.get_shape() != [len(s.gold), width] or t.get_dtype() != "BF16":
                return False
    return True


def store_teacher(args, s, tensors):
    data = {k: v.to(dtype=torch.bfloat16, device="cpu", copy=True).contiguous() for k, v in tensors.items()}
    if not all(torch.isfinite(v).all().item() for v in data.values()):
        raise FloatingPointError(f"Teacher has non-finite values on {s.id}")
    meta = {"teacher": args.teacher, "version": CACHE_VERSION}
    write_atomic(cache_path(args, s), lambda p: save_file(data, p, metadata=meta))


def cache(args, cfg, data):
    base = cfg["initial_vocab_size"]
    dim = json.loads((args.model_dir / "config.json").read_text())["hidden_size"]
    pending = [s for s in data if not cached(args, s, base, dim)]
    root = args.output / "cache" / args.teacher
    root.mkdir(parents=True, exist_ok=True)
    if pending:
        if args.teacher == "R0":
            tokenizers = [Tokenizer.from_file(str(p / "tokenizer.json")).to_str()
                          for p in (args.phi_dir, args.model_dir)]
            if tokenizers[0] != tokenizers[1]:
                raise ValueError("Teacher and student base tokenizers differ")
            decoder = AutoModelForCausalLM.from_pretrained(
                args.phi_dir, local_files_only=True, trust_remote_code=False,
                device_map={"": args.device}, dtype=torch.bfloat16, attn_implementation="eager").eval()
        else:
            model, _ = load_model(args.model_dir, device=args.device, dtype="bfloat16")
            decoder = model.base_model
        if decoder.config.vocab_size != base or decoder.config.hidden_size != dim:
            raise ValueError("Teacher dimensions differ from student")
        for n, s in enumerate(pending, 1):
            store_teacher(args, s, teacher_forward(decoder, s, base))
            if n == 1 or n % 50 == 0 or n == len(pending):
                log(root / "cache.jsonl", teacher=args.teacher, new=n, pending=len(pending), at=time.time())
    save_json(root / "done.json", teacher=args.teacher, model=str(teacher_dir(args).resolve()),
              samples=len(data), keys=digest([cache_path(args, s).stem for s in data]),
              data_sha256=hashlib.sha256(args.data.read_bytes()).hexdigest(), at=time.time())


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("cache", "check", "train"))
    p.add_argument("--data", type=Path, default=Path("data/quality/splits/train.jsonl"))
    p.add_argument("--output", type=Path, default=Path("outputs/quality"))
    p.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    p.add_argument("--phi-dir", type=Path, default=Path(os.environ.get("PHI_MODEL_DIR") or PHI))
    p.add_argument("--device", default="cuda")
    p.add_argument("--arm", choices=ARMS, default="R3")
    p.add_argument("--teacher", choices=("R0", "R1"), default="R0")
    p.add_argument("--parent", choices=("A1", "A2", "A3"))
    p.add_argument("--limit", type=int)
    p.add_argument("--max-length", type=int, default=1024)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--checkpointing", action="store_true")
    args = p.parse_args(argv)
    if args.action == "check" and args.limit is None:
        args.limit = 16
    if args.action != "cache":
        if args.arm == "B2" and args.parent is None:
            p.error("--arm B2 requires --parent A1/A2/A3")
        if args.parent is not None and args.arm != "B2":
            p.error("--parent applies only to B2")
        obj = args.parent or args.arm
        if obj in ("A1", "A2"):
            args.teacher = "R0" if obj == "A1" else "R1"
        elif obj in ("R3", "B1"):
            args.teacher = None
    if min(args.epochs, args.accum, args.max_length, args.lr) <= 0 or (args.limit is not None and args.limit <= 0):
        p.error("Positive hyperparameters required")
    return args


def main():
    args = parse_args()
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    torch.manual_seed(args.seed)
    cfg, data = samples(args)
    print(json.dumps(dict(action=args.action, samples=len(data), sites=sum(len(s.gold) for s in data),
                          max_base=max(len(s.ids) for s in data), teacher=args.teacher)), flush=True)
    if args.action == "cache":
        cache(args, cfg, data)
    else:
        train(args, cfg, data)


def grouped_log_probs(logits, first):
    """Log of the summed joint softmax by first ID, with stable segment logsumexp."""
    base = logits.size(1) - first.numel()
    if first.numel() == 0:
        return logits.log_softmax(-1)
    direct, extra = logits[:, :base], logits[:, base:]
    idx = first.expand(len(logits), -1)
    with torch.no_grad():
        peak = direct.scatter_reduce(1, idx, extra, "amax", include_self=True)
    mass = (direct - peak).exp().scatter_add(1, idx, (extra - peak.gather(1, idx)).exp())
    return (peak + mass.log()).log_softmax(-1)


def cast_call(module, dtype, *args):
    # FP32 AdamW master parameters, differentiably rounded to native BF16 for forward.
    weights = {name: p.to(dtype) for name, p in module.named_parameters()}
    return torch.func.functional_call(module, weights, args, strict=True)


class Combiners(nn.Module):
    """Only trainable parameters are registered here, including optional training-only heads."""

    def __init__(self, model, cfg, intra=False, checkpointing=False):
        super().__init__()
        model.eval().requires_grad_(False)
        self.base = cfg["initial_vocab_size"]
        self.pad = cfg["pad_token_id"]
        self.width = cfg["max_subtokens"]
        self.checkpointing = checkpointing
        self.input_encoder = model.input_encoder.float().requires_grad_(True)
        self.output_encoder = model.output_encoder.float().requires_grad_(True)
        self.aux = nn.ModuleList()
        if intra:
            weight = model.base_model.get_output_embeddings().weight
            dim = weight.shape[1]
            for _ in range(self.width - 1):
                proj = nn.Sequential(nn.Linear(dim, 128, bias=False), nn.Linear(128, dim, bias=False))
                nn.init.zeros_(proj[1].weight)
                self.aux.append(proj.to(weight.device))
        if checkpointing:
            model.base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            for layer in model.base_model.model.layers:
                # Enable checkpointing on the wrappers only. Dropout modules stay in eval.
                layer.training = True

    def compose(self, module, defs, weight):
        def encode(rows):
            return cast_call(module, weight.dtype, rows[None], weight, self.pad)[0]
        if self.checkpointing and torch.is_grad_enabled():
            return torch.utils.checkpoint.checkpoint(encode, defs, use_reentrant=False)
        return encode(defs)

    def forward(self, decoder, s, hidden=False):
        weight = decoder.get_input_embeddings().weight
        device = weight.device
        units = torch.tensor(s.units, device=device)
        defs = torch.tensor(s.definitions, dtype=torch.long, device=device).reshape(-1, self.width)
        emb = F.embedding(units.clamp_max(self.base - 1), weight)
        if len(defs):
            dyn = self.compose(self.input_encoder, defs, weight)
            selected = F.embedding((units - self.base).clamp_min(0), dyn)
            emb = torch.where((units >= self.base)[:, None], selected, emb)
        # Frozen weights still transmit gradients to the composed input embeddings.
        out = decoder.model(inputs_embeds=emb[None], attention_mask=torch.ones_like(units)[None],
                            position_ids=torch.tensor([s.positions], device=device),
                            output_hidden_states=hidden, use_cache=False)
        h = out.last_hidden_state[0, s.start:]
        head = decoder.get_output_embeddings()
        logits = F.linear(h, head.weight[:self.base], head.bias)
        if len(defs):
            rows = self.compose(self.output_encoder, defs, head.weight)
            extra = F.linear(h, rows)
            future = torch.arange(len(rows), device=device)[None] >= torch.tensor(s.sizes, device=device)[:, None]
            logits = torch.cat((logits, extra.masked_fill(future, -torch.inf)), dim=1)
        states = selected_hidden(out, slice(s.start, None)) if hidden else {}
        return logits.float(), h, defs[:, 0], states

    def intra_loss(self, head, h, tails):
        # All valid tail targets have identical weights, including rare fourth IDs.
        loss = h.new_zeros((), dtype=torch.float32)
        count = 0
        for proj, targets in zip(self.aux, tails, strict=True):
            if not targets:
                continue
            idx, labels = torch.tensor(targets, device=h.device).T
            x = h[idx]
            z = x + cast_call(proj, x.dtype, x)
            logits = F.linear(z, head.weight[:self.base], head.bias)
            loss = loss + F.cross_entropy(logits.float(), labels, reduction="sum")
            count += len(targets)
        return loss / max(count, 1)

    def loss(self, decoder, s, args):
        hidden = (args.parent or args.arm) == "A3"
        logits, h, first, states = self(decoder, s, hidden=hidden)
        ce = F.cross_entropy(logits, torch.tensor(s.gold, device=logits.device))
        losses = {"ce": ce}
        total = ce
        if args.teacher:
            with safe_open(cache_path(args, s), framework="pt", device="cpu") as f:
                teacher = f.get_tensor("logits").to(logits.device).float().softmax(-1)
                kl = F.kl_div(grouped_log_probs(logits, first), teacher, reduction="batchmean")
                losses["kl"] = kl
                total = total + 0.5 * kl
                if hidden:
                    distances = []
                    for key, hs in states.items():
                        ref = f.get_tensor(key).to(h.device)
                        distances.append(1 - F.cosine_similarity(hs.float(), ref.float(), dim=-1).mean())
                    losses["hidden"] = torch.stack(distances).mean()
                    total = total + 0.1 * losses["hidden"]
        if self.aux:
            losses["intra"] = self.intra_loss(decoder.get_output_embeddings(), h, s.tails)
            total = total + 0.2 * losses["intra"]
        return dict(loss=total, **losses)

    def export(self, path):
        tensors = {k: v.to(dtype=torch.bfloat16, device="cpu").contiguous()
                   for k, v in self.state_dict().items() if not k.startswith("aux.")}
        write_atomic(path, lambda p: save_file(tensors, p))


def step_lr(step, total, lr):
    # One-based optimizer step. End the cosine schedule after the final update.
    warmup = math.ceil(0.10 * total)
    if step <= warmup:
        return lr * step / warmup
    phase = (step - warmup) / (total - warmup + 1)
    return lr * (1 + math.cos(math.pi * phase)) / 2


def mean_stats(items):
    keys = list(items[0])
    vals = torch.stack([torch.stack([item[k].detach() for k in keys]) for item in items]).mean(0)
    if not torch.isfinite(vals).all():
        raise FloatingPointError(f"Non-finite loss {vals}")
    return dict(zip(keys, vals.tolist(), strict=True))


def gradient_norms(trainable, model):
    if any(p.grad is not None or p.requires_grad for p in model.base_model.parameters()):
        raise AssertionError("Frozen backbone received gradients")
    norms = {}
    for name, module in trainable.named_children():
        grads = [p.grad.norm() for p in module.parameters() if p.grad is not None]
        norms[name] = torch.stack(grads).norm().item() if grads else 0.0
    return norms


@torch.no_grad()
def prefix_check(model, cfg, modules, s):
    """Compare logits at independent native prefixes and verify future-row masking."""
    model.input_encoder.to(model.base_model.dtype)
    model.output_encoder.to(model.base_model.dtype)
    expected = {}
    for i in (0, len(s.gold) // 2):
        set_arm(model, cfg, "trim")
        ids = torch.tensor([s.units[:s.start + i + 1]], device=next(modules.parameters()).device)
        native = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False)
        expected[i] = native.logits[0, -1, :modules.base + len(s.definitions)].float().clone()
        if model.codebook_manager.position_ids[0].tolist() != s.positions[:s.start + i + 1]:
            raise AssertionError("Position drift")
    model.codebook_manager.reset()
    model.input_encoder.float()
    model.output_encoder.float()
    actual = modules(model.base_model, s)[0]
    if torch.isfinite(actual).sum(1).tolist() != [modules.base + n for n in s.sizes]:
        raise AssertionError("Invalid per-step dynamic mask")
    checks = []
    for i, ref in expected.items():
        if not torch.equal(torch.isfinite(actual[i]), torch.isfinite(ref)):
            raise AssertionError("Installed rows differ from native prefix")
        diff = (actual[i].softmax(0) - ref.softmax(0)).abs()
        checks.append(dict(site=i, max_prob_delta=diff.max().item(), tv=diff.sum().item() / 2,
                           argmax_equal=actual[i].argmax().item() == ref.argmax().item()))
    return checks


@torch.no_grad()
def verify_reload(model, modules, s, path):
    # Test that the deployment artifact alone reconstructs the rounded forward.
    previous = modules(model.base_model, s)[0]
    restored = load_file(path, device="cpu")
    result = modules.load_state_dict(restored, strict=False)
    if result.unexpected_keys or any(not key.startswith("aux.") for key in result.missing_keys):
        raise AssertionError(result)
    current = modules(model.base_model, s)[0]
    torch.testing.assert_close(previous, current, atol=0, rtol=0)
    return True


def train(args, cfg, data):
    check = args.action == "check"
    root = args.output / ("check" if check else "") / args.arm
    root.mkdir(parents=True, exist_ok=True)
    info = {k: str(v.resolve()) if isinstance(v, Path) else v for k, v in vars(args).items()
            if k not in ("device", "output")}
    info.update(data_sha256=hashlib.sha256(args.data.read_bytes()).hexdigest(), samples=len(data),
                schedule="cosine", warmup=0.1, weight_decay=0.01, grad_clip=1.0,
                precision="BF16 forward, FP32 master and losses", hidden_layers=list(LAYERS))
    # A memory-pressure retry may enable recomputation after a completed epoch.
    # This changes memory use but not the optimizer, examples or objective.
    fingerprint = digest(dict(info, checkpointing=False))
    if args.teacher:
        dim = json.loads((args.model_dir / "config.json").read_text())["hidden_size"]
        missing = [s.id for s in data if not cached(args, s, cfg["initial_vocab_size"], dim)]
        if missing:
            raise FileNotFoundError(f"{len(missing)} missing {args.teacher} caches, first {missing[0]}")
    manifest = root / "metadata.json"
    if manifest.exists() and json.loads(manifest.read_text())["fingerprint"] != fingerprint:
        raise ValueError(f"Different existing run at {root}, use a fresh output directory")
    if (root / "done.json").is_file():
        print(f"Run complete at {root}", flush=True)
        return
    model, env = load_model(args.model_dir, device=args.device, dtype="bfloat16")
    return run_training(args, cfg, data, model, env, root, info, fingerprint)


def run_training(args, cfg, data, model, env, root, info, fingerprint):
    check = args.action == "check"
    metrics = root / "train.jsonl"
    modules = Combiners(model, cfg, intra=args.arm in ("B1", "B2"), checkpointing=args.checkpointing)
    save_json(root / "metadata.json", fingerprint=fingerprint, config=info, env=env,
              trainable=sum(p.numel() for p in modules.parameters()))
    probe = {}
    if check:
        with torch.no_grad():
            probe["prefix"] = prefix_check(model, cfg, modules, data[0])
            probe["before"] = mean_stats([modules.loss(model.base_model, s, args) for s in data])
        log(metrics, **probe)

    opt = torch.optim.AdamW(modules.parameters(), lr=args.lr, weight_decay=0.01,
                            fused=next(modules.parameters()).is_cuda)
    state = root / "resume.pt"
    finished = 0
    if not check and state.exists():
        resume = torch.load(state, map_location="cpu", mmap=True, weights_only=True)
        if resume["fingerprint"] != fingerprint:
            raise ValueError("Resume state is from a different run")
        modules.load_state_dict(resume["model"])
        opt.load_state_dict(resume["optimizer"])
        finished = resume["epoch"]
        # A crash may occur after atomically replacing resume.pt but before publishing done.json.
        published = root / f"epoch-{finished}" / "done.json"
        if not published.exists():
            save_json(published, **resume["record"])
        del resume
    steps = math.ceil(len(data) / args.accum)
    step = finished * steps
    total = args.epochs * steps
    for epoch in range(finished + 1, args.epochs + 1):
        rows = list(data)
        random.Random(args.seed + epoch - 1).shuffle(rows)
        for start in range(0, len(rows), args.accum):
            step += 1
            lr = step_lr(step, total, args.lr)
            opt.param_groups[0]["lr"] = lr
            opt.zero_grad(set_to_none=True)
            group = rows[start:start + args.accum]
            stats = []
            for s in group:
                losses = modules.loss(model.base_model, s, args)
                if losses["loss"].requires_grad:
                    (losses["loss"] / len(group)).backward()
                stats.append({k: v.detach() for k, v in losses.items()})
                del losses
            if step == 1:
                norms = gradient_norms(modules, model)
                if not all(norms[k] > 0 and math.isfinite(norms[k])
                           for k in ("input_encoder", "output_encoder")):
                    raise AssertionError(f"Combiner gradients absent or invalid: {norms}")
                log(metrics, gradients=norms)
                probe["gradients"] = norms
            values = mean_stats(stats)
            norm = torch.nn.utils.clip_grad_norm_(modules.parameters(), 1.0, error_if_nonfinite=True)
            opt.step()
            log(metrics, epoch=epoch, step=step, total_steps=total, lr=lr, n=len(group),
                grad_norm=norm.item(), at=time.time(), **values)
        opt.zero_grad(set_to_none=True)
        if check and epoch < args.epochs:
            continue
        dest = root / f"epoch-{epoch}"
        modules.export(dest / WEIGHTS)
        record = dict(arm=args.arm, epoch=epoch, step=step, fingerprint=fingerprint, at=time.time())
        save_json(dest / "metadata.json", **record, config=info)
        if check:
            with torch.no_grad():
                probe["reloaded"] = verify_reload(model, modules, data[0], dest / WEIGHTS)
                probe["after"] = mean_stats([modules.loss(model.base_model, s, args) for s in data])
                probe["loss_decreased"] = probe["after"]["loss"] < probe["before"]["loss"]
            log(metrics, **probe)
        elif epoch < args.epochs:
            snapshot = dict(model=modules.state_dict(), optimizer=opt.state_dict(), epoch=epoch,
                            fingerprint=fingerprint, record=record)
            write_atomic(state, lambda p, snapshot=snapshot: torch.save(snapshot, p))
        save_json(dest / "done.json", **record)
    save_json(root / "done.json", fingerprint=fingerprint, steps=step, **probe)
    state.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
