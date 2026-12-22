"""Greedy, cold-start quality evaluation, independent codebooks and expanded budgets."""
import argparse
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
from threading import Lock

import torch
from torch.nn import functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from zip2zip import Zip2ZipModel
from zip2zip_compression import LZWCompressor

from quality import storage
from quality.alternatives import MathStop, Options, add_flags, assistant_prefix
from quality.packed import Packed, join_cache, select_cache
from runtime.request_state_setup import DEFAULT_MODEL_DIR, REPO_ROOT
from tokenization.holdout_probe import reachable_answer
from tokenization.run_model_eval import base_ids, render, set_arm

PHI = Path(os.environ.get("PHI_MODEL_DIR") or
           REPO_ROOT.parent / "flash_zip/models/phi/2fe192450127e6a83f7441aef6e3ca586c338b77")
EOS = {32007, 32001, 32000}
DEFAULT_OPTIONS = Options()


def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp-" + str(os.getpid()))
    tmp.write_text(json.dumps(data, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def load(arm, device, checkpoint=None, backend="sdpa"):
    path = PHI if arm == "R0" else DEFAULT_MODEL_DIR
    tok = AutoTokenizer.from_pretrained(DEFAULT_MODEL_DIR, local_files_only=True)
    cfg = json.loads((DEFAULT_MODEL_DIR / "zip2zip_config.json").read_text())["compression"]
    cfg["pad_token_id"] = tok.pad_token_id
    options = dict(local_files_only=True, device_map={"": device},
                   dtype=torch.bfloat16, attn_implementation=backend)
    if arm == "R0":
        if tok.backend_tokenizer.to_str() != AutoTokenizer.from_pretrained(
                path, local_files_only=True).backend_tokenizer.to_str():
            raise ValueError("Phi source vocabulary differs")
        model = AutoModelForCausalLM.from_pretrained(path, trust_remote_code=False, **options)
    else:
        model = Zip2ZipModel.from_pretrained(str(path), **options)
        if checkpoint:
            if checkpoint.name != "zip2zip_encoders.safetensors" or not checkpoint.is_file():
                raise FileNotFoundError(checkpoint)
            model.load_pretrained_hyper_encoders(str(checkpoint.parent))
        elif arm not in {"R1", "R2", "C0", "C1", "C2"}:
            raise ValueError("Provide --checkpoint for a trained model")
    lm = model if arm == "R0" else model.base_model
    if set(lm.generation_config.eos_token_id) != EOS:
        raise ValueError("Unexpected EOS policy")
    return model.eval(), tok, cfg


def make_gate(mode, path, threshold, sample_id):
    if mode not in ("C1", "C2"):
        return None
    from quality.gate import Gate
    return Gate(path, mode, threshold, int(fingerprint([42, sample_id])[:8], 16))


def pad_left(rows, pad, device, *, as_lists=False):
    width = max(map(len, rows))
    padded = [[pad] * (width - len(r)) + r for r in rows]
    x = padded if as_lists else torch.tensor(padded, device=device)
    lengths = torch.tensor([len(r) for r in rows], device=device)
    mask = (torch.arange(width, device=device) >= width - lengths[:, None]).long()
    return x, mask


def forward_step(lm, engine, base, inputs, mask, cache):
    if engine is not None:
        return engine.step(inputs, mask, cache, cache is None)
    # Bypass both dynamic interfaces, including for the adapted R1 backbone.
    pos = mask.cumsum(-1).sub(1).clamp_min(0)[:, -inputs.size(1):]
    emb = F.embedding(inputs, lm.get_input_embeddings().weight[:base])
    out = lm.model(inputs_embeds=emb, attention_mask=mask, position_ids=pos,
                   past_key_values=cache, use_cache=True)
    head = lm.get_output_embeddings()
    logits = F.linear(out.last_hidden_state[:, -1], head.weight[:base], head.bias)
    return logits, out.past_key_values


@torch.inference_mode()
def generate(model, tok, cfg, samples, arm, budget=512, gate_path=None, threshold=0.0, *,
             options=DEFAULT_OPTIONS, final_line=False, emitted_budget=False,
             stop_check=None, max_context=None, policy=None, rebuild_rope=False, compact=True,
             max_live=None, packed_impl="dense", trace=None):
    """The only data exposed to the generator are the prompt, its ID and the policy."""
    if budget < 1 or not samples:
        raise ValueError("Empty batch or invalid token budget")
    compressed = arm not in ("R0", "R1")
    # The paper counts one model emission per step, even for a multi-ID unit.
    # The default quality protocol caps the number of expanded base IDs instead.
    base_cap = budget * cfg["max_subtokens"] if emitted_budget and compressed else budget
    lm = model if arm == "R0" else model.base_model
    device = lm.get_input_embeddings().weight.device
    base, pad = cfg["initial_vocab_size"], cfg["pad_token_id"]
    prompts = [base_ids(tok, (render(tok, row["prompt"]) if row.get("template", True) else row["prompt"])
                        + assistant_prefix(row, options)) for row in samples]
    reserve = max(budget, cfg["max_subtokens"] if compressed else 1)
    if max_context is not None and any(len(p) + reserve > max_context for p in prompts):
        raise ValueError("Prompt leaves insufficient room for the requested generation budget")
    stop = MathStop(tok, final_line=final_line) if options.stop_math else None
    ends = [None] * len(samples)
    codec = set_arm(model, cfg, "trim") if compressed else None
    units = [codec.encode(p)[0] for p in prompts] if compressed else prompts
    gates = [make_gate(arm, gate_path, threshold, x["id"]) for x in samples]
    for gate, prompt in zip(gates, prompts, strict=True):
        if gate is not None:
            gate.reset(prompt)
    n = len(samples)
    if max_live is not None:
        if max_live < 1 or not compact or rebuild_rope or policy is not None:
            raise ValueError("Refill requires compact decoding without custom policies or RoPE switches")
        boundary = getattr(lm.config, "original_max_position_embeddings", None)
        upper = max(map(len, prompts)) + base_cap
        if boundary and min(max_context or upper, upper) > boundary:
            raise ValueError("Refill requires prompts and outputs within the short RoPE range")
    capacity = n if max_live is None else min(n, max_live)

    def start(group):
        batch = [units[i] for i in group]
        x, mask = pad_left(batch, pad, device, as_lists=compressed)
        if compressed:
            return Packed(model, cfg, batch, budget, packed_impl, trace), x, mask
        return None, x, mask

    # Outputs and stopping state live in original order. Only forward inputs,
    # KV, dictionary access and the policy use the current row numbering.
    active = list(range(capacity))
    next_id = capacity
    engine, inputs, mask = start(active)
    slots = [0] * n
    pending = [True] * capacity
    emitted, expanded = ([[] for _ in samples] for _ in range(2))
    cache = None
    crossed = False
    if rebuild_rope:
        boundary = lm.config.original_max_position_embeddings
        if min(map(len,prompts)) <= boundary < max(map(len,prompts)):
            raise ValueError("Split mixed LongRoPE batches at the original context limit")
        short = len(prompts[0]) <= boundary
    while True:
        if rebuild_rope and short and any(pending[j] and len(prompts[i])+len(expanded[i]) > boundary
                                          for j, i in enumerate(active)):
            # All cached keys (including the prompt) were rotated with short factors.
            if n != 1:
                raise ValueError("Use a singleton for requests crossing the LongRoPE boundary")
            short, crossed, cache = False, True, None
            inputs = [units[0]+emitted[0]]
            if compressed:
                engine = Packed(model, cfg, units, budget-slots[0], packed_impl, trace)
            else:
                inputs = torch.tensor(inputs, device=device)
        logits, cache = forward_step(lm, engine, base, inputs, mask, cache)
        # Admit a block at a time to amortize prefill and KV alignment.
        if next_id < n and len(active) <= capacity // 2:
            incoming = list(range(next_id, min(n, next_id + capacity - len(active))))
            other, x, m = start(incoming)
            extra, other_cache = forward_step(lm, other, base, x, m, None)
            active.extend(incoming)
            pending.extend([True] * len(incoming))
            next_id += len(incoming)
            width = max(len(units[i]) + len(emitted[i]) for i in active)
            mask = join_cache(cache, other_cache, mask, m, width)
            if compressed:
                if trace:
                    trace.mark("kv_join")
                engine.append(other, cfg, [units[i] + emitted[i] for i in active])
                if trace:
                    trace.mark("table_join")
            logits = torch.cat((logits, extra))
            del other, other_cache, extra
        for i in active:
            slots[i] += 1
        if compressed:
            if options.dynamic_bonus:
                # Inactive slots remain at -inf. Leave all base logits untouched.
                logits = logits.float()
                logits[:, base:base + cfg["max_codebook_size"]] += options.dynamic_bonus
            rust = engine.rust
        if policy is not None:
            logits = policy(logits, [units[i] for i in active], [emitted[i] for i in active],
                            [expanded[i] for i in active], pending, rust if compressed else None)
        if trace:
            trace.mark("prepare_selection")
            trace.observe(logits, active, engine, slots)
        chosen = logits.argmax(-1)
        if trace:
            trace.mark("argmax")
        winners = chosen.tolist()
        if trace:
            trace.mark("readback", bytes=8 * len(winners), copies=1)
        booked = None
        if arm in ("C1", "C2") and any(active and v >= base for active, v in zip(pending, winners, strict=True)):
            booked = rust.get_codebooks()
            if arm == "C2":
                subset = [i for i, u in enumerate(winners) if pending[i] and u >= base]
                matrix = logits.index_select(0, torch.tensor(subset, device=device)).cpu().float()
                by_index = dict(zip(subset, matrix, strict=True))
        for j, u in enumerate(winners):
            if not pending[j]:
                winners[j] = pad
                continue
            i = active[j]
            span = rust.get_subtokens(u, j) if compressed else [u]
            if not span or not all(0 <= a < base for a in span):
                raise ValueError("Illegal output expansion")
            if max_context is not None and len(prompts[i]) + len(expanded[i]) + len(span) > max_context:
                pending[j] = False
                winners[j] = pad
                continue
            gate = gates[i]
            if gate is not None:
                if u >= base and gate.split(by_index[j] if arm == "C2" else None, u, booked[j].to_dict()):
                    u = winners[j] = span[0]
                    span = [u]
                gate.commit(span)
            emitted[i].append(u)
            expanded[i].extend(span)
            if stop and samples[i]["task"] in {"gsm8k", "math"}:
                ends[i] = stop.check(span, expanded[i], base_cap)
            if stop_check is not None:
                # A multi-ID unit may end beyond the visible response budget.
                excess = len(expanded[i]) - base_cap
                end = (stop_check(span[:-excess], expanded[i][:base_cap]) if excess > 0
                       else stop_check(span, expanded[i]))
                if end is not None:
                    ends[i] = end if ends[i] is None else min(end, ends[i])
            if (ends[i] is not None or u in EOS or slots[i] >= budget or len(expanded[i]) >= base_cap
                    or (max_context is not None and len(prompts[i]) + len(expanded[i]) == max_context)):
                pending[j] = False
        if not any(pending):
            if next_id == n:
                break
            active = list(range(next_id, min(n, next_id + capacity)))
            pending = [True] * len(active)
            next_id += len(active)
            cache = engine = None
            engine, inputs, mask = start(active)
            continue
        if compact and not all(pending):
            keep = [j for j, valid in enumerate(pending) if valid]
            indices = torch.tensor(keep, device=device, dtype=torch.long)
            if trace:
                trace.mark("stop")
            select_cache(cache, indices)
            if trace:
                trace.mark("kv_select")
            if compressed:
                engine.select(keep, indices)
                if trace:
                    trace.mark("table_select")
            if hasattr(policy, "select_rows"):
                policy = policy.select_rows(keep)
            mask = mask.index_select(0, indices)
            winners = [winners[j] for j in keep]
            active = [active[j] for j in keep]
            pending = [True] * len(keep)
        mask = torch.cat((mask, torch.tensor(pending, device=device, dtype=torch.long)[:, None]), 1)
        inputs = [[v] for v in winners] if compressed else torch.tensor(winners, device=device)[:, None]
    if compressed:
        model.codebook_manager.reset()
    rows = []
    for i, sample in enumerate(samples):
        if compressed and codec.batch_decode([units[i] + emitted[i]])[0][0] != prompts[i] + expanded[i]:
            raise ValueError(f"Round trip failed at {sample['id']}")
        ids = expanded[i][:base_cap]
        row = dict(id=sample["id"], task=sample["task"], prompt_hash=fingerprint(prompts[i]),
                   batch_slots=slots[i], batch_id=samples[0]["id"], batch_size=n,
                   max_live=capacity,
                   input_base=len(prompts[i]), input_units=len(units[i]),
                   output_base=len(expanded[i]), output_units=len(emitted[i]),
                   overshoot=len(expanded[i])-len(ids), truncated=emitted[i][-1] not in EOS,
                   text=tok.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False),
                   emitted_ids=emitted[i], expanded_ids=expanded[i])
        if rebuild_rope:
            row["cache_rebuilt"] = crossed
        if ends[i] is not None:
            row.update(stop_char=ends[i], truncated=False, text=row["text"][:ends[i]])
        prefix = assistant_prefix(sample, options)
        if prefix:
            # The opening fence is paid for at prefill and included in the rendered reply.
            row["text"] = prefix + row["text"]
        if gates[i]:
            row["gate"] = gates[i].stats()
        rows.append(row)
    return rows


def reference(model, tok, cfg, case, arm, gate_path, threshold, *, options=DEFAULT_OPTIONS):
    if case["task"] not in ("gsm8k", "mbpp", "humaneval") or not case.get("answer"):
        return {}
    text = render(tok, case["prompt"]) if case.get("template", True) else case["prompt"]
    text += assistant_prefix(case, options)
    prompt = base_ids(tok, text)
    full = base_ids(tok, text + case["answer"] + "<|end|>")
    if full[:len(prompt)] != prompt or full[-1] != 32007:
        raise ValueError(f"Unstable chat boundary for {case['id']}")
    answer = full[len(prompt):-1]
    if arm in ("R0", "R1"):
        units = len(answer)
    elif arm in ("C1", "C2"):
        from quality.gate import reference_stats
        stats = reference_stats(model, tok, cfg, case, make_gate(arm, gate_path, threshold, case["id"]))
        return dict(reference_units=stats["output_units"], reference_base=stats["output_base_tokens"])
    else:
        _, gold = reachable_answer(prompt, answer, cfg, LZWCompressor(**cfg), False)
        units = len(gold)
    return dict(reference_base=len(answer), reference_units=units)


def key(case):
    return fingerprint(case["id"])[:24]


def batch_mode(settings, path, requested):
    """A missing compact flag denotes a historical static-batch journal."""
    if path.exists():
        old = json.loads(path.read_bytes())
        if "compact" not in old:
            if requested:
                raise ValueError(f"Cannot change decoding for an existing journal: {path}")
            return False
        if requested is None:
            requested = old["compact"]
    settings["compact"] = True if requested is None else requested
    return settings["compact"]


def run(args):
    with ExitStack() as resources:
        def writer(folder):
            if getattr(args, "journal", False):
                log = storage.Journal(args.output / folder, args.shard)
                resources.callback(log.close)
                return lambda path, row: log.append(row)
            return atomic

        _evaluate(args, writer("generations"), writer("rows"))


def _evaluate(args, save_generation, save_result):
    records = [json.loads(s) for s in args.data.read_text().splitlines() if s.strip()]
    if args.limit:
        records = records[:args.limit]
    if len(set(r["id"] for r in records)) != len(records):
        raise ValueError("Duplicate sample ID")
    if not args.generate_only:
        from quality.scoring import Scorer
        scorer = Scorer()
    dest = args.output
    dest.mkdir(parents=True, exist_ok=True)
    def identity(path):
        return [str(path.resolve()), path.stat().st_mtime_ns, path.stat().st_size] if path else None
    settings = dict(arm=args.arm, checkpoint=identity(args.checkpoint), budget=args.budget,
                    dataset=fingerprint(records), backend=args.backend, gate=identity(args.gate),
                    batch_size=args.batch_size, threshold=args.threshold, version=1,
                    phi=str(PHI.resolve()), zip=str(DEFAULT_MODEL_DIR.resolve()), torch=str(torch.__version__))
    options = Options.parse(args)
    if options != Options():
        if args.arm != "R2" or args.checkpoint:
            raise ValueError("Transfer policies require a fresh R2")
        settings["options"] = asdict(options)
    info = dest / "settings.json"
    compact = batch_mode(settings, info, getattr(args, "compact", None))
    if info.exists() and json.loads(info.read_text()) != settings:
        raise ValueError(f"Run parameters changed, use another output directory: {dest}")
    atomic(info, settings)
    # Keep batch membership unchanged across shards and restarts, including partial batches.
    batches = []
    for task in sorted(set(x["task"] for x in records)):
        group = [x for x in records if x["task"] == task]
        group.sort(key=lambda x: (len(x["prompt"]), x["id"]))
        size = min(args.batch_size, 2) if task == "ruler" else min(args.batch_size, 8) if task == "ifeval" else args.batch_size
        batches.extend(group[i:i+size] for i in range(0, len(group), size))
    def result(case):
        return dest / "rows" / (key(case) + ".json")
    def raw(case):
        return dest / "generations" / (key(case) + ".json")

    # Split workers own disjoint sets of IDs. Snapshot completed files once to avoid
    # a network filesystem lookup for every missing result during a cold run.
    scored = set((dest / "rows").glob("*.json"))
    generated_files = set((dest / "generations").glob("*.json"))
    scored.update(result(row) for row in storage.entries(dest / "rows"))
    journal = {raw(row): row for row in storage.entries(dest / "generations")}
    generated_files.update(journal)
    scoring_lock = Lock()

    def score(case, row):
        # Serialize access to the scorer, including its lazy WASI and IFEval setup.
        with scoring_lock:
            row.update(scorer.score(case, row["text"]))
        if "correct" not in row:
            raise ValueError("Missing score")
        save_result(result(case), row)
        print(f"{case['id']} correct={row['correct']} units={row['output_units']} expanded={row['output_base']}", flush=True)

    def replay(case):
        path = raw(case)
        row = journal[path] if path in journal else json.loads(path.read_bytes())
        if row["id"] != case["id"]:
            raise ValueError("Generation identity mismatch")
        score(case, row)

    todo, pending = [], []
    for batch in batches[args.shard::args.shards]:
        missing = [case for case in batch if result(case) not in scored]
        if not args.generate_only:
            pending.extend(case for case in missing if raw(case) in generated_files)
        if any(raw(case) not in generated_files for case in missing):
            todo.append(batch)
    with ThreadPoolExecutor(4) as writers:
        list(writers.map(replay, pending))
    if not todo or args.score_only:
        return
    model, tok, cfg = load(args.arm, args.device, args.checkpoint, args.backend)
    options.configure(model, PHI)
    lm = model if args.arm == "R0" else model.base_model
    atomic(dest / f"hardware-{args.shard}.json", dict(device=args.device, visible=os.getenv("CUDA_VISIBLE_DEVICES"),
           name=torch.cuda.get_device_name(0) if args.device.startswith("cuda") else "cpu",
           dtype=str(lm.dtype), rope_scaling=lm.config.rope_scaling, backend=lm.config._attn_implementation))

    def finish(case, row):
        for field in ("length", "context_length", "target_length", "group"):
            if field in case:
                row[field] = case[field]
        save_generation(raw(case), row)
        if not args.generate_only:
            score(case, row)
        else:
            print(f"saved {case['id']}", flush=True)
    jobs = []
    with ThreadPoolExecutor(4) as pool:
        for batch in todo:
            generated = generate(model, tok, cfg, batch, args.arm, args.budget, args.gate,
                                 args.threshold, options=options, compact=compact)
            for case, row in zip(batch, generated, strict=True):
                if result(case) in scored or raw(case) in generated_files:
                    continue
                row.update(reference(model, tok, cfg, case, args.arm, args.gate, args.threshold, options=options))
                jobs.append(pool.submit(finish, case, row))
            while jobs and jobs[0].done():
                jobs.pop(0).result()
        for job in jobs:
            job.result()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--arm", required=True)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--device", default="cuda")
    p.add_argument("--backend", choices=("sdpa", "eager"), default="sdpa")
    p.add_argument("--gate", type=Path)
    p.add_argument("--threshold", type=float, default=0.)
    p.add_argument("--journal", action="store_true", help="Append per-shard JSONL instead of per-example files")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--generate-only", action="store_true")
    mode.add_argument("--score-only", action="store_true")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--budget", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--compact", action=argparse.BooleanOptionalAction, default=None,
                   help="Drop finished rows during decode (default on for new runs)")
    p.add_argument("--limit", type=int)
    add_flags(p)
    args = p.parse_args()
    if not (0 <= args.shard < args.shards and args.budget > 0 and args.batch_size > 0):
        p.error("Invalid shard, batch size or budget")
    if args.arm == "C2" and not args.gate:
        p.error("C2 requires --gate")
    run(args)


if __name__ == "__main__":
    main()
