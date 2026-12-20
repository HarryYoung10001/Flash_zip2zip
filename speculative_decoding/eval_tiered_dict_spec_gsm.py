"""Evaluate tiered dictionary speculative decoding on 4-shot GSM8K or replay the baseline on CPU."""
from __future__ import annotations

import argparse
import hashlib
from importlib.metadata import version
import json
import math
import os
from pathlib import Path
import statistics
import sys
from time import perf_counter, perf_counter_ns

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch

from prefix_cache.eval_gsm64_three_way import (
    BASE, BUDGET, CASE_COUNT, GSM_REV, GSM_SHA256, OUTPUT_DIR, SHOTS,
    add_workload_arguments, as_score, compression_config, detokenize, json_digest, load_workload,
    model_identity, processor_name, validate_record, workload_models,
)
from speculative_decoding.tiered_dict_spec import (
    DRAFT_MODES, Phi35SpeculativeEngine, STOP_IDS, TieredDraftIndex, match_draft,
)

BASELINE = OUTPUT_DIR / f"{BASE}.jsonl"
DEFAULT_OUTPUT = REPO_ROOT / "outputs/tiered_dict_spec"
OFFLINE_DRAFT_SIZES = (3, 5, 8)
COUNT_FIELDS = ("generated_tokens", "decode_forwards", "draft_steps", "proposed_tokens",
                "accepted_tokens", "private_hits", "prefix_hits")


def read_baseline(cases, tokenizer, path=BASELINE):
    data = path.read_bytes()
    rows, protocol_id = {}, None
    for line_number, line in enumerate(data.splitlines(), 1):
        try:
            row = json.loads(line)
            protocol_id = protocol_id or row["protocol_sha256"]
            index = validate_record(row, BASE, cases, protocol_id, tokenizer, STOP_IDS)
            if index in rows:
                raise ValueError(f"duplicate case {index}")
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{path}:{line_number}: {exc}") from exc
        rows[index] = row
    if set(rows) != set(range(CASE_COUNT)):
        raise ValueError(f"{path} must cover cases 0–{CASE_COUNT - 1}. "
                         "Complete the Phi-3.5 baseline with --max-cases 64.")
    return rows, hashlib.sha256(data).hexdigest()


def require_equal_ids(index, actual, baseline):
    if list(actual) == baseline:
        return
    offset = next((i for i, (a, b) in enumerate(zip(actual, baseline)) if a != b),
                  min(len(actual), len(baseline)))
    raise AssertionError(
        f"Case {index:02d} diverged at generated token {offset}: "
        f"tiered_dict_spec={list(actual[offset:offset + 1])}, baseline={baseline[offset:offset + 1]} "
        f"(generated lengths {len(actual)} and {len(baseline)})"
    )


def ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def metrics(generated_tokens, decode_forwards, draft_steps, proposed_tokens, accepted_tokens,
            private_hits, prefix_hits, *, cases=1):
    if not (0 <= draft_steps <= decode_forwards <= generated_tokens - cases
            and 0 <= accepted_tokens <= proposed_tokens and draft_steps <= proposed_tokens
            and 0 <= private_hits <= draft_steps and private_hits + prefix_hits == draft_steps
            and generated_tokens - cases - decode_forwards <= accepted_tokens
            <= generated_tokens - cases):
        raise ValueError("Invalid decode counters")
    return dict(
        generated_tokens=generated_tokens, decode_forwards=decode_forwards, draft_steps=draft_steps,
        proposed_tokens=proposed_tokens, accepted_tokens=accepted_tokens,
        private_hits=private_hits, prefix_hits=prefix_hits,
        tokens_per_forward=ratio(generated_tokens, decode_forwards + cases),
        decode_tokens_per_forward=ratio(generated_tokens - cases, decode_forwards),
        draft_trigger_rate=ratio(draft_steps, decode_forwards),
        draft_acceptance_rate=ratio(accepted_tokens, proposed_tokens),
        private_hit_share=ratio(private_hits, draft_steps),
        prefix_hit_share=ratio(prefix_hits, draft_steps),
    )


def percentile(values, fraction):
    return sorted(values)[math.ceil(fraction * len(values)) - 1] if values else None


def run_offline(prefix, cases, baseline, compression):
    index = TieredDraftIndex(prefix, compression=compression)
    for mode in DRAFT_MODES:
        for draft_k in OFFLINE_DRAFT_SIZES:
            generated = forwards = hits = proposed = accepted = private = shared = 0
            lookup_us, draft_cpu_us = [], []
            for case in cases:
                reference = tuple(baseline[case.index]["generated_base_ids"])
                request = index.new_request(case.ids[len(prefix):], mode=mode, draft_k=draft_k)
                request.append(reference[:1])
                offset = 1  # Suffix prefill predicts the first token.
                while offset < len(reference):
                    cap = min(draft_k, BUDGET - offset - 1)
                    candidates, source, lookup = (), None, 0
                    if cap:
                        start = perf_counter_ns()
                        proposal = request.propose()
                        candidates, source = proposal.tokens[:cap], proposal.source
                        lookup = (perf_counter_ns() - start) / 1000
                        lookup_us.append(lookup)
                    expected = reference[offset:offset + len(candidates) + 1]
                    emitted, matched = match_draft(candidates, expected, STOP_IDS)
                    if not emitted or emitted != reference[offset:offset + len(emitted)]:
                        raise AssertionError(f"Offline replay diverged at case {case.index}, token {offset}")
                    start = perf_counter_ns()
                    request.append(emitted)
                    draft_cpu_us.append(lookup + (perf_counter_ns() - start) / 1000)
                    offset += len(emitted)
                    forwards += 1
                    if candidates:
                        hits += 1
                        proposed += len(candidates)
                        accepted += matched
                        private += source == "private"
                        shared += source == "prefix"
                generated += offset
            row = metrics(generated, forwards, hits, proposed, accepted, private, shared, cases=len(cases))
            print(json.dumps(dict(
                mode=mode, draft_k=draft_k, cases=len(cases), **row,
                lookup_p50_us=statistics.median(lookup_us), lookup_p95_us=percentile(lookup_us, .95),
                lookup_max_us=max(lookup_us),
                lookup_and_update_p95_us=percentile(draft_cpu_us, .95),
            ), allow_nan=False), flush=True)


def make_protocol(prefix, cases, baseline_sha256, compression, chip, mode, draft_k, base_model_dir):
    return dict(
        schema=1, mode=mode, draft_k=draft_k, max_match_len=5, compression=compression,
        baseline_jsonl_sha256=baseline_sha256, gsm8k_revision=GSM_REV, gsm8k_sha256=GSM_SHA256,
        shots=SHOTS, case_count=CASE_COUNT, prefix_ids_sha256=json_digest(prefix),
        prompts_sha256=json_digest([case.prompt_sha256 for case in cases]),
        max_new_tokens=BUDGET, stop_ids=sorted(STOP_IDS), model=model_identity(base_model_dir),
        chip=chip, device="mps", dtype="bfloat16", attention="eager",
        packages={name: version(name) for name in
                  ("torch", "transformers", "zip2zip-compression", "tokenizers")},
        mps_flags={key: os.getenv(key) for key in
                   ("PYTORCH_ENABLE_MPS_FALLBACK", "PYTORCH_MPS_FAST_MATH")},
    )


def validate_result(row, cases, baseline, tokenizer, protocol_id, mode, draft_k):
    i = row["case_index"]
    if (type(i) is not int or not 0 <= i < len(cases) or row["protocol_sha256"] != protocol_id
            or row["mode"] != mode or row["draft_k"] != draft_k):
        raise ValueError("Invalid case index or incompatible evaluation protocol")
    case = cases[i]
    if row["prompt_sha256"] != case.prompt_sha256 or row["input_base_tokens"] != len(case.ids):
        raise ValueError("Saved prompt differs from the baseline workload")
    tokens = row["generated_base_ids"]
    if type(tokens) is not list or any(type(token) is not int for token in tokens):
        raise ValueError("Invalid generated token IDs")
    if row.get("token_exact") != (tokens == baseline[i]["generated_base_ids"]):
        raise ValueError("token_exact flag disagrees with baseline comparison")
    expected_stop = "eos" if tokens and tokens[-1] in STOP_IDS else "base_token_budget"
    if row["stop"] != expected_stop:
        raise ValueError("Saved stop reason disagrees with generated IDs")
    text = detokenize(tokenizer, tokens)
    if row["text"] != text or any(row[key] != value for key, value in as_score(text, case.gold).items()):
        raise ValueError("Saved score differs from generated IDs and gold")
    counts = [row[key] for key in COUNT_FIELDS]
    if (any(type(value) is not int for value in counts) or counts[0] != len(tokens)
            or row["proposed_tokens"] > draft_k * row["draft_steps"]):
        raise ValueError("Invalid generated token or draft counters")
    if any(row[key] != value for key, value in metrics(*counts).items()):
        raise ValueError("Saved rates differ from their counters")
    ttft, total = row["ttft_ms"], row["e2e_s"]
    if (not 0 < ttft / 1000 <= total < math.inf
            or row["ms_per_base_token"] != total * 1000 / len(tokens)):
        raise ValueError("Invalid request timings")
    lookup_p95 = row["lookup_p95_us"]
    if lookup_p95 is not None and (type(lookup_p95) not in (int, float) or not 0 <= lookup_p95 < math.inf):
        raise ValueError("Invalid CPU draft lookup timing")
    return i


def read_journal(stream, cases, baseline, tokenizer, protocol_id, mode, draft_k):
    rows = {}
    stream.seek(0)
    line_number = 0
    while raw := stream.readline():
        line_number += 1
        terminated = raw.endswith(b"\n")
        try:
            row = json.loads(raw)
        except (UnicodeDecodeError, ValueError) as exc:
            if terminated:
                raise ValueError(f"{stream.name}:{line_number}: invalid committed JSONL") from exc
            stream.truncate(stream.tell() - len(raw))
            stream.flush()
            os.fsync(stream.fileno())
            print(f"Recovered interrupted final write in {stream.name}", flush=True)
            break
        try:
            i = validate_result(row, cases, baseline, tokenizer, protocol_id, mode, draft_k)
            if i in rows:
                raise ValueError(f"Duplicate completed case {i}")
        except (AssertionError, KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"{stream.name}:{line_number}: {exc}") from exc
        rows[i] = row
        if not terminated:
            stream.write(b"\n")
            stream.flush()
            os.fsync(stream.fileno())
    return rows


def report(rows, baseline, mode, draft_k, target):
    complete = [rows[i] for i in range(target) if i in rows]
    if not complete:
        return
    counts = metrics(*(sum(row[key] for row in complete) for key in COUNT_FIELDS), cases=len(complete))
    total = sum(row["e2e_s"] for row in complete)
    prior = [baseline[row["case_index"]] for row in complete]
    exact_cases = sum(bool(row["token_exact"]) for row in complete)
    print(json.dumps(dict(
        mode=mode, draft_k=draft_k, target_cases=target, completed_cases=len(complete),
        verified_tokens=counts["generated_tokens"], token_exact_cases=exact_cases,
        token_exact_rate=exact_cases / len(complete),
        correct=sum(row["correct"] for row in complete),
        accuracy=sum(row["correct"] for row in complete) / len(complete), **counts,
        total_e2e_s=total, median_ttft_ms=statistics.median(row["ttft_ms"] for row in complete),
        median_ms_per_base_token=statistics.median(row["ms_per_base_token"] for row in complete),
        aggregate_ms_per_base_token=total * 1000 / counts["generated_tokens"],
        baseline_total_e2e_s=sum(row["e2e_s"] for row in prior),
        baseline_median_ttft_ms=statistics.median(row["ttft_ms"] for row in prior),
        baseline_median_ms_per_base_token=statistics.median(row["ms_per_base_token"] for row in prior),
        baseline_correct=sum(row["correct"] for row in prior),
    ), ensure_ascii=False, indent=2, allow_nan=False), flush=True)


def run_mps(prefix, cases, baseline, tokenizer, protocol, output_dir, target, models):
    import fcntl

    mode, draft_k = protocol["mode"], protocol["draft_k"]
    protocol_id = json_digest(protocol)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / f"tiered_dict_spec_{mode}_k{draft_k}.jsonl"
    with path.open("a+b") as stream:
        try:
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another evaluation is writing {path}") from exc
        rows = read_journal(stream, cases, baseline, tokenizer, protocol_id, mode, draft_k)
        pending = [case for case in cases[:target] if case.index not in rows]
        print(f"{target - len(pending)}/{target} already saved in {path}", flush=True)
        if pending:
            engine = Phi35SpeculativeEngine.from_pretrained(
                models.base, prefix, mode=mode, draft_k=draft_k, device="mps",
                zip2zip_model_dir=models.zip2zip,
            )
            engine.generate(cases[0].ids, max_new_tokens=8)  # Untimed warmup, as in the baseline.
            for case in pending:
                result = engine.generate(case.ids, max_new_tokens=BUDGET)
                tokens = list(result.generated_ids)
                reference = baseline[case.index]
                ref_ids = reference["generated_base_ids"]
                is_exact = (tokens == ref_ids)
                first_div = None if is_exact else next(
                    (idx for idx, (a, b) in enumerate(zip(tokens, ref_ids)) if a != b),
                    min(len(tokens), len(ref_ids)),
                )
                start = perf_counter()
                text = detokenize(tokenizer, tokens)
                total = result.total_s + (perf_counter() - start)
                counts = metrics(len(tokens), *(getattr(result, key) for key in COUNT_FIELDS[1:]))
                row = dict(
                    protocol_sha256=protocol_id, case_index=case.index, mode=mode, draft_k=draft_k,
                    prompt_sha256=case.prompt_sha256, input_base_tokens=len(case.ids),
                    generated_base_ids=tokens, token_exact=is_exact, first_divergence_offset=first_div,
                    text=text,
                    stop="eos" if tokens[-1] in STOP_IDS else "base_token_budget",
                    **as_score(text, case.gold), **counts,
                    ttft_ms=result.ttft_ms, e2e_s=total, ms_per_base_token=total * 1000 / len(tokens),
                    lookup_p95_us=percentile(result.draft_lookup_us, .95),
                )
                del result  # Release this request's KV before starting the next case.
                validate_result(row, cases, baseline, tokenizer, protocol_id, mode, draft_k)
                stream.write((json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
                              + "\n").encode("utf-8"))
                stream.flush()
                os.fsync(stream.fileno())
                rows[case.index] = row
                tag = "exact" if is_exact else f"bf16-div@{first_div}"
                print(f"Case {case.index:02d}  {len(tokens)} IDs ({tag})  {row['ttft_ms']:.1f} ms TTFT  "
                      f"{total:.2f} s  {counts['tokens_per_forward']:.3f} tokens/forward  "
                      f"correct={row['correct']}", flush=True)
        report(rows, baseline, mode, draft_k, target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_workload_arguments(parser)
    parser.add_argument("--baseline-jsonl", type=Path, default=BASELINE,
                        help="Complete 64-case Phi-3.5 baseline (default: %(default)s)")
    parser.add_argument("--offline", action="store_true", help="Replay all 64 saved outputs on CPU")
    parser.add_argument("--max-cases", type=int, default=10,
                        help="Target cases 0 to N-1 on MPS, including saved rows (default 10)")
    parser.add_argument("--mode", choices=DRAFT_MODES, default=DRAFT_MODES[0])
    parser.add_argument("--draft-k", type=int, default=5)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT,
                        help="MPS results (default: %(default)s)")
    args = parser.parse_args()
    if not 1 <= args.max_cases <= CASE_COUNT:
        parser.error("--max-cases must be between 1 and 64")
    if args.draft_k < 1:
        parser.error("--draft-k must be positive")
    models = workload_models(args)
    baseline_path = args.baseline_jsonl.expanduser().resolve()
    if not baseline_path.is_file():
        parser.error(f"Phi-3.5 baseline not found at {baseline_path}. Pass --baseline-jsonl or run "
                     f"python -m prefix_cache.eval_gsm64_three_way --arms {BASE} --max-cases 64 first.")
    try:
        prefix, cases, tokenizers = load_workload(models, args.gsm8k_path)
        tokenizer = tokenizers[BASE]
        baseline, baseline_sha256 = read_baseline(cases, tokenizer, baseline_path)
        compression = compression_config(models.zip2zip)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if args.offline:
        run_offline(prefix, cases, baseline, compression)
        return
    if not torch.backends.mps.is_available() or not torch.backends.mps.is_macos_or_newer(14, 0):
        parser.error("MPS BF16 is required for formal evaluation. Use --offline for CPU replay.")
    try:
        protocol = make_protocol(prefix, cases, baseline_sha256, compression, processor_name(),
                                 args.mode, args.draft_k, models.base)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    run_mps(prefix, cases, baseline, tokenizer, protocol, args.output_dir.expanduser().resolve(),
            args.max_cases, models)


if __name__ == "__main__":
    main()
