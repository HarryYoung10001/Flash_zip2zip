"""Run the local 4-shot GSM8K 64-case comparison on Apple MPS BF16.

Use --check-tokenizers for the input-ID gate or --self-test for the CPU FP32
smoke and resume checks. --max-cases N targets questions 0 through N-1 per arm.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import re
import statistics
import sys
import tempfile
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
from importlib.metadata import version
from pathlib import Path
from time import perf_counter

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache, Phi3Config, Phi3ForCausalLM
from transformers.cache_utils import DynamicLayer
from zip2zip_compression import CodebookManager as RustManager, LZWCompressor

from prefix_cache.eval_prefix_cache_phase1 import GSM, GSM_REV, GSM_SHA256, load_gsm, processor_name, split_chat
from prefix_cache.prefix_snapshot import PrefixCacheEngine, TrimUpdates
from runtime.request_state_setup import (
    DEFAULT_BASE_MODEL_DIR as BASE_MODEL_DIR,
    DEFAULT_MODEL_DIR as ZIP_MODEL_DIR,
    load_model,
    require_model_dir,
)

OUTPUT_DIR = REPO_ROOT / "outputs/gsm64_three_way"
BASE, NATIVE, OPT = ARMS = ("phi35_base_prefix_cache", "zip2zip_pp_native", "zip2zip_pp_opt")
CASE_COUNT, SHOTS, BUDGET = 64, tuple(range(64, 68)), 512
COLD_CASES = tuple(range(5))
END, ENDOFTEXT = 32007, 32000
STOP_IDS = frozenset({END, ENDOFTEXT})
SCHEMA = 1
MIB = 1024**2

SYSTEM = "Solve each math problem carefully and finish with #### followed by the final number."
QUESTION_SUFFIX = "\nShow your work and finish with #### followed by the final number."
DECIMAL = r"[+-]?(?:(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?|\.[0-9]+)"
NUMBER = re.compile(rf"(?P<numerator>{DECIMAL})(?:\s*/\s*(?P<denominator>{DECIMAL}))?")
ANSWER_MARKER = re.compile(r"(?P<hash>####)|\\boxed[ \t]*\{(?P<boxed_value>[^{}\r\n]*)\}")
HASH_VALUE_END = re.compile(r"[\r\n]|####|\\boxed[ \t]*\{")
FOLLOWUP = re.compile(
    r"<\|(?:user|assistant|system|end|endoftext)\|>"
    r"|^[ \t]*(?:#{1,6}[ \t]+)?(?:\d+[.)][ \t]+)?(?:\*\*)?"
    r"(?:(?:next|new|another|follow[- ]up)[ \t]+(?:question|problem|example)\b"
    r"|(?:question|problem|example|q)[ \t]*(?:\d+[ \t]*)?(?:\*\*)?[.:)\-]"
    r"|(?:question|problem|example)[ \t]+(?:[2-9]|[1-9][0-9]+)\b)"
    r"|(?<=\n)[ \t]*(?:given the function|find the value of|solve the following)\b",
    re.IGNORECASE | re.MULTILINE,
)


def number(raw):
    cleaned = raw.strip().replace("−", "-").replace(r"\$", "$")
    cleaned = re.sub(r"^([+-]?)[ \t]*\$[ \t]*", r"\1", cleaned)
    cleaned = cleaned.removesuffix("%").removesuffix("$").strip()
    match = NUMBER.fullmatch(cleaned)
    if match is None:
        return None
    top = Fraction(Decimal(match["numerator"].replace(",", "")))
    bottom = Fraction(Decimal(match["denominator"].replace(",", ""))) if match["denominator"] else 1
    return str(top / bottom) if bottom else None


def extract_first_question_answer(text):
    """Take the first explicit numeric answer before a new question or chat turn."""
    text = text.lstrip()
    followup = FOLLOWUP.search(text)
    first = text[:followup.start()] if followup else text
    for match in ANSWER_MARKER.finditer(first):
        if match["hash"]:
            end = HASH_VALUE_END.search(first, match.end())
            raw = first[match.end():end.start() if end else len(first)].strip()
            method = "first_hash"
        else:
            raw, method = match["boxed_value"].strip(), "first_boxed"
        value = number(raw.removesuffix("."))
        if value is not None:
            return value, method
    return None, "none"


def json_digest(value):
    blob = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(blob).hexdigest()


def require_same_ids(label, base, compressed):
    if base != compressed:
        index = next((i for i, (a, b) in enumerate(zip(base, compressed)) if a != b),
                     min(len(base), len(compressed)))
        raise AssertionError(
            f"{label} differs at token {index}: base={base[index:index+1]} "
            f"Zip2Zip++={compressed[index:index+1]} (lengths {len(base)}, {len(compressed)})"
        )


@dataclass(frozen=True)
class Case:
    index: int
    ids: tuple[int, ...]
    prompt_sha256: str
    gold: str


@dataclass(frozen=True)
class ModelDirs:
    base: Path = BASE_MODEL_DIR
    zip2zip: Path = ZIP_MODEL_DIR


def add_workload_arguments(parser):
    parser.add_argument("--base-model-dir", type=Path, default=BASE_MODEL_DIR,
                        help="Local Phi-3.5 directory (PHI35_BASE_MODEL_DIR or %(default)s)")
    parser.add_argument("--zip2zip-model-dir", "--model-dir", type=Path, default=ZIP_MODEL_DIR,
                        help="Local Zip2Zip++ export (ZIP2ZIP_MODEL_DIR or %(default)s)")
    parser.add_argument("--gsm8k-path", "--gsm8k", type=Path,
                        help=f"Original GSM8K test JSONL (default: {GSM})")


def workload_models(args):
    return ModelDirs(args.base_model_dir.expanduser().resolve(),
                     args.zip2zip_model_dir.expanduser().resolve())


def load_workload(models=ModelDirs(), gsm8k_path=None):
    gsm8k_path = GSM if gsm8k_path is None else Path(gsm8k_path).expanduser()
    if not gsm8k_path.is_file():
        raise FileNotFoundError(
            f"GSM8K test data not found at {gsm8k_path}. Pass --gsm8k-path with the original "
            f"test.jsonl at revision {GSM_REV}, or place it at {GSM}."
        )
    gsm = load_gsm(gsm8k_path)
    for directory, flag, env in ((models.base, "--base-model-dir", "PHI35_BASE_MODEL_DIR"),
                                 (models.zip2zip, "--zip2zip-model-dir", "ZIP2ZIP_MODEL_DIR")):
        if not (directory / "tokenizer.json").is_file():
            raise FileNotFoundError(
                f"Missing tokenizer.json in {directory}. Pass {flag} or set {env} to the local model directory."
            )
    tokenizers = [AutoTokenizer.from_pretrained(path, local_files_only=True, use_fast=True)
                  for path in (models.base, models.zip2zip)]
    history = [{"role": "system", "content": SYSTEM}]
    for i in SHOTS:
        history.extend(({"role": "user", "content": gsm[i]["question"]},
                        {"role": "assistant", "content": gsm[i]["answer"]}))
    questions = [(f"gsm8k/test/{i}", gsm[i]["question"] + QUESTION_SUFFIX) for i in range(CASE_COUNT)]
    if set(SHOTS).intersection(range(CASE_COUNT)) or (
        {gsm[i]["question"] for i in SHOTS} & {gsm[i]["question"] for i in range(CASE_COUNT)}
    ):
        raise AssertionError("Few-shot examples and evaluation questions overlap")
    (prefix, base_prompts), (zip_prefix, zip_prompts) = (
        split_chat(tokenizer, history, questions) for tokenizer in tokenizers
    )
    require_same_ids("4-shot prefix", prefix, zip_prefix)
    if prefix[-1] != END or any(t.convert_tokens_to_ids("<|end|>") != END or
                               t.convert_tokens_to_ids("<|endoftext|>") != ENDOFTEXT
                               for t in tokenizers):
        raise AssertionError("Unexpected chat terminator IDs")
    cases = []
    for i, (base, compressed) in enumerate(zip(base_prompts, zip_prompts, strict=True)):
        ids = base["full_base_ids"]
        require_same_ids(base["id"], ids, compressed["full_base_ids"])
        gold = number(gsm[i]["answer"].rsplit("####", 1)[1])
        if gold is None or ids[:len(prefix)] != prefix or len(ids) <= len(prefix):
            raise AssertionError(f"Invalid GSM8K fixture at {i}")
        cases.append(Case(i, tuple(ids), json_digest(ids), gold))
    print(f"Tokenizer check passed: {len(cases)}/64 full prompts, "
          f"{len(prefix)} prefix IDs ending at {END}, "
          f"{min(len(c.ids) for c in cases)}–{max(len(c.ids) for c in cases)} IDs per prompt.",
          flush=True)
    return tuple(prefix), cases, dict(zip(ARMS, (tokenizers[0], tokenizers[1], tokenizers[1])))


def sync(device):
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize(device)


def forward(model, ids, total_length, cache, device):
    return model(
        input_ids=torch.tensor([ids], dtype=torch.long, device=device),
        attention_mask=torch.ones((1, total_length), dtype=torch.long, device=device),
        past_key_values=cache,
        use_cache=True,
        logits_to_keep=1,
    )


def shallow_cache(kv_layers):
    # DynamicLayer.update appends by rebinding torch.cat results. The request owns
    # the layers, while their original tensors belong to the read-only snapshot.
    cache = DynamicCache()
    for key, value in kv_layers:
        layer = DynamicLayer()
        layer.keys, layer.values = key, value
        layer.dtype, layer.device = key.dtype, key.device
        layer.is_initialized = True
        cache.layers.append(layer)
    return cache


def tensor_bytes(tensor):
    return tensor.numel() * tensor.element_size()


class BaseRunner:
    def __init__(self, model, device, prefix):
        self.model, self.device, self.prefix = model, device, prefix
        self.stop_ids = base_stop_ids(model.config.eos_token_id, model.generation_config.eos_token_id)
        self.layers = ()

    def build_snapshot(self):
        out = forward(self.model, self.prefix, len(self.prefix), DynamicCache(), self.device)
        self.layers = tuple((layer.keys.detach(), layer.values.detach())
                            for layer in out.past_key_values.layers)
        if not self.layers or any(t.shape[-2] != len(self.prefix) for pair in self.layers for t in pair):
            raise RuntimeError("The base cache did not retain the complete prefix")
        return len(self.prefix), sum(tensor_bytes(t) for pair in self.layers for t in pair), 0, 0

    def prefill(self, ids, cold):
        if cold:
            suffix, cache = ids, DynamicCache()
        else:
            if not self.layers or ids[:len(self.prefix)] != self.prefix:
                raise ValueError("Base request does not match its prefix snapshot")
            suffix, cache = ids[len(self.prefix):], shallow_cache(self.layers)
        return forward(self.model, suffix, len(ids), cache, self.device), len(ids), 0, 0

    @staticmethod
    def expand(unit):
        return (unit,)


class ZipRunner:
    stop_ids = STOP_IDS

    def __init__(self, model, device, prefix, compression, optimized):
        self.model, self.device, self.prefix = model, device, prefix
        self.manager = model.codebook_manager
        self.optimized = optimized
        config = dict(compression, pad_token_id=self.manager.pad_token_id)
        self.codec = LZWCompressor(**config)
        self.engine = PrefixCacheEngine(model, config) if optimized else None
        self.snapshot = None

    def build_snapshot(self):
        if not self.optimized:
            return 0, 0, 0, 0
        self.snapshot = self.engine.build_snapshot(self.prefix)
        s = self.snapshot
        return s.U_P, s.kv_bytes, s.combiner_bytes, s.prefix_entries

    def prefill(self, ids, cold):
        if cold:
            raise ValueError("Use the native arm for full Zip2Zip++ prefill")
        units, masks, books = self.codec.batch_encode([ids], padding="do_not_pad", truncation=False)
        units = units[0]
        if masks[0] != [1] * len(units):
            raise RuntimeError("Unpadded Zip2Zip++ prompt has an invalid attention mask")
        entries = len(books[0].to_dict())
        prefix_entries = 0
        if self.optimized:
            snapshot = self.snapshot
            if ids[:len(self.prefix)] != self.prefix or tuple(units[:snapshot.U_P]) != snapshot.prefix_unit_ids:
                raise ValueError("Compressed request does not match its prefix snapshot")
            cache = self.engine._restore(snapshot, mode="shallow")
            suffix = units[snapshot.U_P:]
            prefix_entries = snapshot.prefix_entries
        else:
            # Reset the request dictionary and combiners. KV gets a fresh object.
            self.manager.reset()
            cache, suffix = DynamicCache(), units
        out = forward(self.model, suffix, len(units), cache, self.device)
        impl = self.manager.internal_codebook_manager
        rows = self.manager.updates.shape[1]
        updates = len(self.manager.updates_indices[0])
        expected_impl, expected_rows = (TrimUpdates, updates) if self.optimized else (RustManager, 4096)
        if (not isinstance(impl, expected_impl) or rows != expected_rows
                or prefix_entries + updates != entries):
            raise RuntimeError(f"Unexpected Zip2Zip++ prefill path: {type(impl).__name__}, "
                               f"{rows} rows, {prefix_entries}+{updates}/{entries} entries")
        return out, len(units), rows, updates

    def expand(self, unit):
        return self.manager.internal_codebook_manager.get_subtokens(unit, 0)


def append_expansion(base_ids, expansion, budget, stop_ids):
    if not expansion:
        raise ValueError("Generated unit has no base-token expansion")
    for token in expansion:
        base_ids.append(token)
        if token in stop_ids:
            return "eos"
        if len(base_ids) == budget:
            return "base_token_budget"
    return None


def base_stop_ids(*configured):
    result = set(STOP_IDS)
    for eos in configured:
        if eos is not None:
            result.update(eos if isinstance(eos, (list, tuple)) else [eos])
    return frozenset(result)


def detokenize(tokenizer, ids):
    # Keep generated role delimiters available to the first-question scorer.
    return tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)


@torch.inference_mode()
def greedy(runner, ids, budget=BUDGET, *, tokenizer=None, cold=False, observe_logits=None):
    sync(runner.device)
    start = perf_counter()
    out, prefill_units, rows, updates = runner.prefill(ids, cold)
    generated, expanded = [], []
    while True:
        logits = out.logits[0, -1]
        unit = int(logits.argmax().item())
        generated.append(unit)
        stop = append_expansion(expanded, runner.expand(unit), budget, runner.stop_ids)
        if len(generated) == 1:
            sync(runner.device)
            first_ready = perf_counter()
            first_count = len(expanded)
        if observe_logits is not None:
            observe_logits(logits)
        if stop:
            break
        out = forward(runner.model, (unit,), prefill_units + len(generated),
                      out.past_key_values, runner.device)
    sync(runner.device)
    generated_ready = perf_counter()
    text = detokenize(tokenizer, expanded) if tokenizer is not None else None
    end = perf_counter()
    return dict(ttft_ms=(first_ready - start) * 1000, e2e_s=end - start,
                decode_after_first_s=generated_ready - first_ready,
                generated_unit_ids=generated, generated_base_ids=expanded,
                first_output_base_tokens=first_count, text=text,
                decode_steps=len(generated), expanded_base_tokens=len(expanded),
                prefill_units=prefill_units, prefill_combiner_rows=rows,
                prefill_new_entries=updates, stop=stop)


def compression_config(model_dir=ZIP_MODEL_DIR):
    config = json.loads((require_model_dir(model_dir) / "zip2zip_config.json").read_text())["compression"]
    if ((config["initial_vocab_size"], config["max_codebook_size"], config["max_subtokens"])
            != (32064, 4096, 4) or not STOP_IDS.issubset(config["disabled_ids"])):
        raise ValueError("Unexpected Zip2Zip++ vocabulary, capacity, span or protected IDs")
    return config


def new_runner(arm, device, prefix, compression, tiny, models):
    if arm == BASE:
        if tiny:
            torch.manual_seed(1941)
            model = Phi3ForCausalLM(Phi3Config(
                vocab_size=32064, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=4096,
                sliding_window=262144, pad_token_id=ENDOFTEXT, eos_token_id=ENDOFTEXT,
                _attn_implementation="eager",
            )).eval()
        else:
            model = AutoModelForCausalLM.from_pretrained(
                models.base, local_files_only=True, trust_remote_code=False,
                attn_implementation="eager", torch_dtype=torch.bfloat16,
                device_map={"": "mps"},
            ).eval()
        runner, backbone = BaseRunner(model, device, prefix), model
    else:
        if tiny:
            from tokenization.run_model_eval import tiny_model
            model = tiny_model(models.zip2zip)
        else:
            model, _ = load_model(models.zip2zip, device="mps", dtype="bfloat16")
        runner, backbone = ZipRunner(model, device, prefix, compression, arm == OPT), model.base_model
    weight = backbone.get_input_embeddings().weight
    if (type(backbone) is not Phi3ForCausalLM or backbone.config._attn_implementation != "eager"
            or weight.device.type != device.type
            or weight.dtype != (torch.float32 if tiny else torch.bfloat16)):
        raise RuntimeError(f"Unexpected backbone, attention, device or dtype for {arm}")
    return runner


def model_identity(path):
    metadata = [path / name for name in ("config.json", "generation_config.json", "zip2zip_config.json")
                if (path / name).is_file()]
    weights = sorted(path.glob("*.safetensors"))
    if not weights:
        raise FileNotFoundError(f"No local safetensors at {path}")
    return dict(config_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in metadata},
                files={p.name: [p.stat().st_size, p.stat().st_mtime_ns]
                       for p in weights + sorted(path.glob("meta.pt"))})


def make_protocol(prefix, cases, compression, tiny, chip, models=ModelDirs()):
    base_eos = [ENDOFTEXT] if tiny else [
        json.loads((models.base / name).read_text()).get("eos_token_id")
        for name in ("config.json", "generation_config.json")
    ]
    return dict(schema=SCHEMA, mode="random_cpu_self_test" if tiny else "formal_mps_bf16",
                device="cpu" if tiny else "mps", dtype="float32" if tiny else "bfloat16",
                chip=chip, attn_implementation="eager", cache_type="DynamicCache",
                packages={name: version(name) for name in
                          ("torch", "transformers", "zip2zip", "zip2zip-compression", "tokenizers")},
                mps_flags={key: os.getenv(key) for key in
                           ("PYTORCH_ENABLE_MPS_FALLBACK", "PYTORCH_MPS_FAST_MATH")},
                gsm8k_revision=GSM_REV, gsm8k_sha256=GSM_SHA256, eval_indices=[0, CASE_COUNT - 1],
                shot_indices=list(SHOTS), prompt_ids_verified=len(cases),
                prefix_base_tokens=len(prefix), prefix_base_sha256=json_digest(prefix),
                prompt_set_sha256=json_digest([c.prompt_sha256 for c in cases]),
                stop_ids_by_arm={a: sorted(base_stop_ids(*base_eos) if a == BASE else STOP_IDS)
                                 for a in ARMS},
                compression=compression, max_new_base_tokens=BUDGET,
                model_identity=None if tiny else {
                    "phi35_base": model_identity(models.base), "zip2zip_pp": model_identity(models.zip2zip)
                })


def positive_time(value):
    return type(value) in (int, float) and math.isfinite(value) and value > 0


def as_score(text, gold):
    extracted, method = extract_first_question_answer(text)
    return dict(gold_answer=gold, extracted_answer=extracted, extract_method=method,
                correct=extracted == gold)


def validate_record(row, arm, cases, protocol_id, tokenizer, stop_ids):
    if not isinstance(row, dict):
        raise ValueError("row must be an object")
    i = row["case_index"]
    if (type(i) is not int or not 0 <= i < len(cases) or row["arm"] != arm
            or row["protocol_sha256"] != protocol_id):
        raise ValueError("invalid case, arm, or benchmark configuration")
    case = cases[i]
    if row["prompt_sha256"] != case.prompt_sha256 or row["input_base_tokens"] != len(case.ids):
        raise ValueError("prompt IDs differ from this benchmark")
    units, base = row["generated_unit_ids"], row["generated_base_ids"]
    if not all(type(ids) is list and all(type(i) is int and 0 <= i < limit for i in ids)
               for ids, limit in ((units, 32064 if arm == BASE else 32064 + 4096), (base, 32064))):
        raise ValueError("invalid generated IDs")
    if not (1 <= len(units) <= len(base) <= BUDGET
            and row["decode_steps"] == len(units) and row["expanded_base_tokens"] == len(base)):
        raise ValueError("invalid generated token counts")
    first_count = row["first_output_base_tokens"]
    if (type(first_count) is not int or not 1 <= first_count <= min(len(base), 4)
            or (arm == BASE and (units != base or first_count != 1))):
        raise ValueError("invalid first expansion or base arm IDs")
    if (set(base[:-1]).intersection(stop_ids)
            or (row["stop"] == "eos" and base[-1] not in stop_ids)
            or (row["stop"] == "base_token_budget" and (len(base) != BUDGET or base[-1] in stop_ids))
            or row["stop"] not in ("eos", "base_token_budget")):
        raise ValueError("invalid stop reason")
    after_first = row["decode_after_first_s"]
    if not (positive_time(row["ttft_ms"]) and positive_time(row["e2e_s"])
            and type(after_first) in (int, float) and math.isfinite(after_first) and after_first >= 0
            and row["e2e_s"] + 1e-9 >= row["ttft_ms"] / 1000 + after_first
            and row["ms_per_base_token"] == 1000 * row["e2e_s"] / len(base)):
        raise ValueError("invalid request timings")
    if (not 1 <= row["prefill_units"] <= len(case.ids)
            or (arm == BASE and row["prefill_units"] != len(case.ids))
            or (arm == NATIVE and row["prefill_combiner_rows"] != 4096)
            or (arm == OPT and row["prefill_combiner_rows"] != row["prefill_new_entries"])):
        raise ValueError("invalid prefill metadata")
    text = detokenize(tokenizer, base)
    if row["text"] != text or type(row["correct"]) is not bool or any(
        row[key] != value for key, value in as_score(text, case.gold).items()
    ):
        raise ValueError("saved score differs from generated IDs and gold")
    return i


def validate_setup(setup, arm, prior):
    if setup is None:
        if not prior:
            raise ValueError("first result is missing arm setup")
        return
    names = ("prefix_units", "prefix_kv_bytes", "combiner_snapshot_bytes", "prefix_entries")
    sizes = tuple(setup[key] for key in names)
    if any(type(v) is not int or v < 0 for v in sizes):
        raise ValueError("invalid snapshot sizes")
    if arm == NATIVE:
        if any(sizes) or setup["snapshot_build_ms"] is not None:
            raise ValueError("native arm cannot have a prefix snapshot")
    elif not positive_time(setup["snapshot_build_ms"]) or not all(sizes[:2]) \
            or (arm == BASE and any(sizes[2:])) or (arm == OPT and not all(sizes[2:])):
        raise ValueError("invalid prefix snapshot metadata")
    first = next(iter(prior.values()))["setup"] if prior else None
    if first and any(first[key] != setup[key] for key in names):
        raise ValueError("snapshot sizes changed between sessions")
    cold = setup.get("cold_ttft_ms")
    if arm == BASE and first is None:
        if not isinstance(cold, list) or len(cold) != len(COLD_CASES) or not all(map(positive_time, cold)):
            raise ValueError("base setup must include five cold TTFTs")
    elif cold is not None:
        raise ValueError("unexpected repeated or non-base cold TTFTs")


def write_json_line(stream, row):
    stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False, separators=(",", ":")) + "\n")
    stream.flush()
    os.fsync(stream.fileno())


def read_journal(path, arm, cases, protocol_id, tokenizer, stop_ids):
    rows = {}
    if not path.exists():
        return rows
    with path.open("r+b") as journal:
        line_number = 0
        while raw := journal.readline():
            line_number += 1
            terminated = raw.endswith(b"\n")
            try:
                row = json.loads(raw)
            except (UnicodeDecodeError, ValueError) as exc:
                if not terminated:
                    journal.truncate(journal.tell() - len(raw))
                    journal.flush()
                    os.fsync(journal.fileno())
                    print(f"{path.name}: recovered interrupted final write at line {line_number}", flush=True)
                    break
                raise ValueError(f"{path}:{line_number}: invalid committed JSONL") from exc
            try:
                i = validate_record(row, arm, cases, protocol_id, tokenizer, stop_ids)
                if "setup" in row and not isinstance(row["setup"], dict):
                    raise ValueError("setup must be an object")
                validate_setup(row.get("setup"), arm, rows)
                if i in rows:
                    raise ValueError(f"duplicate completed case {i}")
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{line_number}: {exc}") from exc
            rows[i] = row
            if not terminated:
                journal.write(b"\n")
                journal.flush()
                os.fsync(journal.fileno())
                break
    return rows


def aggregate(rows):
    records = list(rows.values())
    setup = [r["setup"] for r in records if "setup" in r]
    n = len(records)
    steps = sum(r["decode_steps"] for r in records)
    tokens = sum(r["expanded_base_tokens"] for r in records)
    correct = sum(r["correct"] for r in records)
    decode_ms_per_token = [
        1000 * r["decode_after_first_s"] / (r["expanded_base_tokens"] - r["first_output_base_tokens"])
        for r in records if r["expanded_base_tokens"] > r["first_output_base_tokens"]
    ]

    def metric(function, key):
        return function(r[key] for r in records) if n else None

    result = dict(completed_cases=n, complete=n == CASE_COUNT, case_indices=sorted(rows),
                  first_question_correct=correct, first_question_accuracy=correct / n if n else None,
                  total_inference_s=sum(r["e2e_s"] for r in records),
                  median_e2e_s=metric(statistics.median, "e2e_s"),
                  mean_e2e_s=metric(statistics.mean, "e2e_s"),
                  median_ms_per_base_token=metric(statistics.median, "ms_per_base_token"),
                  median_decode_ms_per_base_token=statistics.median(decode_ms_per_token)
                  if decode_ms_per_token else None,
                  median_ttft_ms=metric(statistics.median, "ttft_ms"),
                  mean_ttft_ms=metric(statistics.mean, "ttft_ms"),
                  total_decode_steps=steps, total_expanded_base_tokens=tokens,
                  mean_compression_ratio_base_per_step=tokens / steps if steps else None,
                  prefix_units=setup[0]["prefix_units"] if setup else None,
                  prefix_entries=setup[0]["prefix_entries"] if setup else None,
                  prefix_kv_mib=setup[0]["prefix_kv_bytes"] / MIB if setup else None,
                  combiner_snapshot_mib=setup[0]["combiner_snapshot_bytes"] / MIB if setup else None,
                  snapshot_build_ms_by_session=[s["snapshot_build_ms"] for s in setup
                                                if s["snapshot_build_ms"] is not None])
    if setup and "cold_ttft_ms" in setup[0]:
        cold = dict(zip(COLD_CASES, setup[0]["cold_ttft_ms"], strict=True))
        hits = {i: rows[i]["ttft_ms"] for i in COLD_CASES if i in rows}
        result["cold_prefill"] = dict(
            ttft_ms_by_case=cold, mean_ttft_ms=statistics.mean(cold.values()),
            median_ttft_ms=statistics.median(cold.values()), matched_cache_ttft_ms_by_case=hits,
            matched_cold_mean_ttft_ms=statistics.mean(cold[i] for i in hits) if hits else None,
            matched_cold_median_ttft_ms=statistics.median(cold[i] for i in hits) if hits else None,
            matched_cache_mean_ttft_ms=statistics.mean(hits.values()) if hits else None,
            matched_cache_median_ttft_ms=statistics.median(hits.values()) if hits else None,
        )
    return result


def compare_zip(native, optimized):
    common = sorted(native.keys() & optimized.keys())
    n = len(common)

    def equal(key):
        return sum(native[i][key] == optimized[i][key] for i in common)

    first_unit = sum(native[i]["generated_unit_ids"][0] == optimized[i]["generated_unit_ids"][0]
                     for i in common)
    first_base = sum(native[i]["generated_base_ids"][0] == optimized[i]["generated_base_ids"][0]
                     for i in common)
    first_expansion = sum(
        native[i]["generated_base_ids"][:native[i]["first_output_base_tokens"]]
        == optimized[i]["generated_base_ids"][:optimized[i]["first_output_base_tokens"]]
        for i in common
    )
    agreement = equal("correct")
    return dict(paired_cases=n, case_indices=common,
                first_output_unit_matches=first_unit, first_output_unit_match_rate=first_unit / n if n else None,
                first_output_base_token_matches=first_base,
                first_output_base_token_match_rate=first_base / n if n else None,
                first_output_expansion_matches=first_expansion,
                first_output_expansion_match_rate=first_expansion / n if n else None,
                full_unit_sequence_matches=equal("generated_unit_ids"),
                full_base_sequence_matches=equal("generated_base_ids"),
                extracted_answer_matches=equal("extracted_answer"),
                correctness_matches=agreement, correctness_agreement_rate=agreement / n if n else None,
                both_correct=sum(native[i]["correct"] and optimized[i]["correct"] for i in common),
                native_only_correct=sum(native[i]["correct"] and not optimized[i]["correct"] for i in common),
                opt_only_correct=sum(optimized[i]["correct"] and not native[i]["correct"] for i in common),
                both_incorrect=sum(not native[i]["correct"] and not optimized[i]["correct"] for i in common))


def write_summary(directory, all_rows, protocol, protocol_id, arms, limit):
    summary = dict(
        status="complete" if all(len(all_rows[a]) == CASE_COUNT for a in ARMS) else "partial",
        last_selected_arms=list(arms), last_target_cases_per_arm=limit,
        protocol_sha256=protocol_id, protocol=protocol,
        measurement=dict(
            ttft="From pretokenized IDs through first greedy output expansion, with device synchronization",
            e2e="Same start as TTFT, through output detokenization. Includes Zip2Zip++ codec, "
                "snapshot restore and generation. Excludes model load, warmups, snapshot build, "
                "scoring and writes.",
            warmup="One 8-base-token request on question 0 per arm and model load. "
                   "Base cold TTFT also uses one unmeasured full-prefill warmup.",
            cold="Questions 0–4 with fresh KV on the loaded base model; collected once per output directory.",
            token_count="Decode steps include the initial prediction and any stop ID. Expanded ID count "
                        "includes an emitted stop ID and is capped at 512, even within a final hypertoken.",
            ms_per_base_token="Median of per-request E2E ms divided by emitted base tokens.",
            decode_ms_per_base_token="Median after subtracting TTFT and detokenization time, "
                                     "with the first unit's expansion removed from the denominator.",
            accuracy="Exact numeric match of the first explicit #### or boxed answer before a follow-up.",
        ),
        arms={arm: aggregate(all_rows[arm]) for arm in ARMS},
        zip2zip_pp_native_vs_opt=compare_zip(all_rows[NATIVE], all_rows[OPT]),
    )
    temporary = None
    try:
        with tempfile.NamedTemporaryFile("w", dir=directory, prefix=".summary-", encoding="utf-8",
                                         delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(summary, stream, ensure_ascii=False, allow_nan=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        temporary.replace(directory / "summary.json")
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


@torch.inference_mode()
def run_arm(arm, directory, device, prefix, cases, pending, rows, protocol, protocol_id, tokenizer, tiny, models):
    print(f"{arm}: loading one {'random CPU FP32' if tiny else 'local MPS BF16'} model", flush=True)
    runner = new_runner(arm, device, prefix, protocol["compression"], tiny, models)
    stop_ids = protocol["stop_ids_by_arm"][arm]
    if set(stop_ids) != runner.stop_ids:
        raise RuntimeError("Loaded model stop IDs differ from the benchmark protocol")
    setup = {}
    if arm == BASE and not rows:
        greedy(runner, cases[0].ids, budget=1, cold=True)
        setup["cold_ttft_ms"] = [greedy(runner, cases[i].ids, budget=1, cold=True)["ttft_ms"]
                                 for i in COLD_CASES]
    sync(device)
    build_start = perf_counter()
    prefix_units, kv_bytes, combiner_bytes, prefix_entries = runner.build_snapshot()
    sync(device)
    setup.update(prefix_units=prefix_units, prefix_kv_bytes=kv_bytes, prefix_entries=prefix_entries,
                 combiner_snapshot_bytes=combiner_bytes,
                 snapshot_build_ms=(perf_counter() - build_start) * 1000 if arm != NATIVE else None)
    validate_setup(setup, arm, rows)
    if tiny:
        frozen = check_snapshot_aliasing(runner, arm)
    greedy(runner, cases[0].ids, budget=8)
    with (directory / f"{arm}.jsonl").open("a", encoding="utf-8") as journal:
        for case in pending:
            if tiny and arm == BASE:
                result = check_base_equivalence(runner, case, tokenizer)
            else:
                result = greedy(runner, case.ids, tokenizer=tokenizer)
            if tiny:
                check_snapshot_content(runner, arm, frozen)
            row = dict(arm=arm, case_index=case.index, protocol_sha256=protocol_id,
                       prompt_sha256=case.prompt_sha256, input_base_tokens=len(case.ids),
                       ms_per_base_token=1000 * result["e2e_s"] / result["expanded_base_tokens"],
                       **result, **as_score(result["text"], case.gold))
            if setup is not None:
                row["setup"], setup = setup, None
            validate_record(row, arm, cases, protocol_id, tokenizer, stop_ids)
            write_json_line(journal, row)
            rows[case.index] = row
            print(f"{arm} case {case.index:02d}  {row['ttft_ms']:.1f} ms TTFT  "
                  f"{row['e2e_s']:.2f} s  {row['expanded_base_tokens']} base IDs  "
                  f"correct={row['correct']}", flush=True)


@contextmanager
def lock_directory(directory):
    """Lock the formal MPS output directory, including during journal repair."""
    import fcntl

    fd = os.open(directory, os.O_RDONLY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another evaluator is using {directory}") from exc
        yield
    finally:
        os.close(fd)


def run_evaluation(directory, device, prefix, cases, tokenizers, protocol, arms, limit, *,
                   models=ModelDirs(), tiny=False):
    directory.mkdir(parents=True, exist_ok=True)
    # CPU tests use a private temporary directory and need no POSIX lock.
    with nullcontext() if tiny else lock_directory(directory):
        protocol_id = json_digest(protocol)
        all_rows = {
            arm: read_journal(directory / f"{arm}.jsonl", arm, cases, protocol_id,
                              tokenizers[arm], protocol["stop_ids_by_arm"][arm])
            for arm in ARMS
        }
        try:
            for arm in arms:
                rows = all_rows[arm]
                pending = [case for case in cases[:limit] if case.index not in rows]
                print(f"{arm}: {limit - len(pending)}/{limit} already saved", flush=True)
                if not pending:
                    continue
                try:
                    run_arm(arm, directory, device, prefix, cases, pending, rows, protocol,
                            protocol_id, tokenizers[arm], tiny, models)
                finally:
                    gc.collect()
                    if device.type == "mps":
                        sync(device)
                        torch.mps.empty_cache()
        finally:
            write_summary(directory, all_rows, protocol, protocol_id, arms, limit)


def snapshot_tensors(runner, arm):
    if arm == BASE:
        return runner.layers, ()
    if arm == OPT:
        s = runner.snapshot
        return s.kv_cache_layers, (s.hyper_embed_prefix, s.hyper_lm_head_prefix, s.hyper_spans_prefix)
    return (), ()


def check_snapshot_aliasing(runner, arm):
    layers, combiner = snapshot_tensors(runner, arm)
    original = tuple(t.clone() for pair in layers for t in pair) + tuple(t.clone() for t in combiner)
    if layers:
        restore = (lambda: shallow_cache(layers)) if arm == BASE else (
            lambda: runner.engine._restore(runner.snapshot, mode="shallow"))
        a, b = restore(), restore()
        assert a is not b and len(a.layers) == len(b.layers) == len(layers)
        for left, right, (key, value) in zip(a.layers, b.layers, layers, strict=True):
            assert type(left) is type(right) is DynamicLayer and left is not right
            assert left.keys is right.keys is key and left.values is right.values is value
        if arm == OPT:
            assert runner.manager.hyper_embedding_weight_cache[0].data_ptr() != combiner[0].data_ptr()
    return original


def check_snapshot_content(runner, arm, original):
    layers, combiner = snapshot_tensors(runner, arm)
    after = tuple(t for pair in layers for t in pair) + combiner
    assert all(torch.equal(a, b) for a, b in zip(original, after, strict=True)), arm
    if arm == OPT:
        s = runner.snapshot
        current = runner.engine._book()
        assert all(current[k] == span for k, span in s.prefix_codebook.items())
        assert all(k >= runner.manager.initial_vocab_size + s.prefix_entries
                   for k in current.keys() - s.prefix_codebook.keys())


def check_base_equivalence(runner, case, tokenizer):
    reference = []
    cold = greedy(runner, case.ids, cold=True, observe_logits=lambda logits: reference.append(logits.clone()))
    checked = 0
    max_diff = 0.0

    def compare(logits):
        nonlocal checked, max_diff
        expected = reference[checked]
        torch.testing.assert_close(expected, logits, atol=1e-5, rtol=1e-5)
        max_diff = max(max_diff, (expected - logits).abs().max().item())
        checked += 1

    hit = greedy(runner, case.ids, tokenizer=tokenizer, observe_logits=compare)
    assert checked == len(reference) and cold["generated_base_ids"] == hit["generated_base_ids"]
    print(f"CPU base case {case.index}: {checked} exact greedy IDs, max logit delta {max_diff:.3g}",
          flush=True)
    return hit


def self_test(prefix, cases, tokenizers, compression, models=ModelDirs()):
    if not __debug__:
        raise RuntimeError("Run --self-test with Python assertions enabled")
    torch.set_num_threads(1)
    for example, expected in (
        ("#### 1,200\nQuestion 2:\n\\boxed{999}", ("1200", "first_hash")),
        ("\\boxed{-12.50}\n#### 99", ("-25/2", "first_boxed")),
        ("#### −42 \\boxed{99}", ("-42", "first_hash")),
        ("#### -$42", ("-42", "first_hash")),
        ("#### \\boxed{15}", ("15", "first_boxed")),
        ("<|user|>\n#### 99", (None, "none")),
        ("Question 2:\n#### 99", (None, "none")),
        ("Some reasoning.\n\nGiven the function f(x), compute f(2).\n#### 99", (None, "none")),
        ("#### 1+2", (None, "none")),
        ("3 × 5 = 15", (None, "none")),
    ):
        assert extract_first_question_answer(example) == expected, example
    for span, budget, ids, stop in (
        ([42, 43, 44], 2, [42, 43], "base_token_budget"),
        ([42, END, 43], 3, [42, END], "eos"),
        ([ENDOFTEXT], 1, [ENDOFTEXT], "eos"),
    ):
        actual = []
        assert append_expansion(actual, span, budget, STOP_IDS) == stop and actual == ids
    device = torch.device("cpu")
    protocol = make_protocol(prefix, cases, compression, tiny=True, chip=None, models=models)
    with tempfile.TemporaryDirectory(prefix="gsm64-cpu-") as temp:
        directory = Path(temp)
        run_evaluation(directory, device, prefix, cases, tokenizers, protocol, ARMS, 1, models=models, tiny=True)
        paths = {a: directory / f"{a}.jsonl" for a in ARMS}
        previous = {a: p.read_bytes() for a, p in paths.items()}
        paths[BASE].write_bytes(previous[BASE].removesuffix(b"\n"))
        with paths[NATIVE].open("ab") as journal:
            journal.write(b'{"interrupted":')
        run_evaluation(directory, device, prefix, cases, tokenizers, protocol, ARMS, 2, models=models, tiny=True)
        for arm, path in paths.items():
            assert path.read_bytes().startswith(previous[arm])
            rows = [json.loads(line) for line in path.read_bytes().splitlines()]
            assert [r["case_index"] for r in rows] == [0, 1]
            if arm in (NATIVE, OPT):
                print(f"CPU {arm} prefill rows: {[r['prefill_combiner_rows'] for r in rows]}", flush=True)
        report = json.loads((directory / "summary.json").read_text())
        assert report["status"] == "partial"
        assert all(report["arms"][a]["completed_cases"] == 2 for a in ARMS)
        assert len(report["arms"][BASE]["cold_prefill"]["ttft_ms_by_case"]) == 5
        assert all(len(report["arms"][a]["snapshot_build_ms_by_session"]) == 2 for a in (BASE, OPT))
        paired = report["zip2zip_pp_native_vs_opt"]
        assert paired["full_unit_sequence_matches"] == paired["full_base_sequence_matches"] == 2
    print("PASS CPU self-test: all three arms, exact sequences, read-only snapshots, resume and summary.",
          flush=True)


def synthetic_self_test():
    """Exercise the same three CPU runners without downloading any benchmark assets."""
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PreTrainedTokenizerFast

    print("CPU self-test: using synthetic IDs and a temporary tokenizer (no GSM8K evaluation).", flush=True)
    prefix = (1, 17, 19, 23, 17, 19, 23, END)
    cases = []
    for i in COLD_CASES:
        ids = prefix + (31 + i, 41, 43, 41, 43, END)
        cases.append(Case(i, ids, json_digest(ids), str(i)))
    compression = dict(initial_vocab_size=32064, max_codebook_size=4096, max_subtokens=4,
                       disabled_ids=[0, 1, 2, ENDOFTEXT, 32001, END])
    vocab = {str(i): i for i in range(compression["initial_vocab_size"])}
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(WordLevel(vocab, unk_token="0")), pad_token=str(ENDOFTEXT)
    )
    with tempfile.TemporaryDirectory(prefix="gsm64-fixture-") as temp:
        directory = Path(temp)
        tokenizer.save_pretrained(directory)
        config = dict(format_version=2, base_model_name_or_path=".", position_mode="base_token_end",
                      encoder_type="res_latent_attn", encoder={}, compression=compression)
        (directory / "zip2zip_config.json").write_text(json.dumps(config), encoding="utf-8")
        self_test(prefix, cases, dict.fromkeys(ARMS, tokenizer), compression, ModelDirs(directory, directory))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_workload_arguments(parser)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-tokenizers", action="store_true", help="Verify all 64 prompts without loading weights")
    mode.add_argument("--self-test", action="store_true",
                      help="Run two random-weight CPU FP32 cases per arm (synthetic on a fresh checkout)")
    parser.add_argument("--arms", nargs="+", choices=ARMS, default=ARMS)
    parser.add_argument("--max-cases", type=int, default=CASE_COUNT,
                        help="target the first N cases per arm, including completed results (default: 64)")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR, help="Results (default: %(default)s)")
    args = parser.parse_args()
    if not 1 <= args.max_cases <= CASE_COUNT:
        parser.error("--max-cases must be between 1 and 64")
    models = workload_models(args)
    if (args.self_test and args.gsm8k_path is None and not GSM.exists()
            and models == ModelDirs() and not os.getenv("PHI35_BASE_MODEL_DIR")
            and not os.getenv("ZIP2ZIP_MODEL_DIR")):
        synthetic_self_test()
        return
    try:
        prefix, cases, tokenizers = load_workload(models, args.gsm8k_path)
        if args.check_tokenizers:
            return
        compression = compression_config(models.zip2zip)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if args.self_test:
        self_test(prefix, cases, tokenizers, compression, models)
        return
    if not torch.backends.mps.is_available() or not torch.backends.mps.is_macos_or_newer(14, 0):
        parser.error("formal evaluation requires Apple MPS with BF16 support; use --self-test for CPU")
    chip = processor_name()
    try:
        protocol = make_protocol(prefix, cases, compression, tiny=False, chip=chip, models=models)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    arms = tuple(arm for arm in ARMS if arm in args.arms)
    directory = args.output_dir.expanduser().resolve()
    run_evaluation(directory, torch.device("mps"), prefix, cases, tokenizers, protocol, arms, args.max_cases,
                   models=models)
    print(f"Summary: {directory / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
