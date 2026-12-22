"""Dictionary drafts with exact greedy verification on the original Phi-3.5."""

from __future__ import annotations

import hashlib
import json
import sys
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from types import MappingProxyType

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch
from transformers import DynamicCache, Phi3ForCausalLM
from transformers.cache_utils import DynamicLayer
from zip2zip_compression import LZWCompressor

from runtime.request_state_setup import (
    DEFAULT_BASE_MODEL_DIR as DEFAULT_MODEL_DIR,
    DEFAULT_MODEL_DIR as ZIP_MODEL_DIR,
    require_model_dir,
)


DRAFT_MODES = ("tiered_lzw_ngram", "lzw_only")


@dataclass(frozen=True, slots=True)
class DraftProposal:
    tokens: tuple[int, ...] = ()
    source: str | None = None
    method: str | None = None
    match_len: int = 0


_NO_DRAFT = DraftProposal()


def _project_compression_options(model_dir=ZIP_MODEL_DIR):
    model_dir = require_model_dir(model_dir)
    options = json.loads((model_dir / "zip2zip_config.json").read_text())["compression"]
    options["pad_token_id"] = json.loads((model_dir / "config.json").read_text())["pad_token_id"]
    return options


def _record_lzw_phrase(table, phrase):
    # Code assignments follow admission order. The newest phrase at each
    # proper prefix supplies the remaining base-token IDs.
    for length in range(1, len(phrase)):
        table[phrase[:length]] = phrase[length:]


@dataclass(frozen=True, slots=True)
class _PrefixDraftTables:
    suffix: tuple[int, ...]
    tokens: tuple[int, ...]
    lzw: Mapping[tuple[int, ...], tuple[int, ...]]
    ngram: Mapping[tuple[int, ...], int]


class TieredDraftIndex:
    """Read-only draft tables for one prefix, with independent request states.

    A layer selects the longest suffix with a continuation. LZW wins a tie
    within a layer. An n-gram hit copies from its latest occurrence with at
    least one known successor. LZW copies the remainder of its newest phrase.
    A private hit takes precedence over a shared hit of any match length.
    """

    def __init__(
        self,
        prefix_ids: Sequence[int],
        *,
        mode: str = "tiered_lzw_ngram",
        draft_k: int = 5,
        max_match_len: int = 5,
        compression: Mapping | None = None,
    ):
        self._check_policy(mode, draft_k)
        if max_match_len < 1:
            raise ValueError("max_match_len must be positive")
        self.mode, self.draft_k = mode, draft_k
        self.max_match_len = max_match_len
        options = _project_compression_options() if compression is None else dict(compression)
        options.setdefault("pad_token_id", 32000)
        self._disabled_ids = frozenset(options.get("disabled_ids") or ()) | {options["pad_token_id"]}
        self._capacity = options["max_codebook_size"]
        self._max_span = options["max_subtokens"]
        if self._max_span < 1:
            raise ValueError("max_subtokens must be positive")

        tokens = tuple(prefix_ids)
        _, _, codebook = LZWCompressor(**options).encode(list(tokens))
        lzw = {}
        for _, phrase in sorted(codebook.to_dict().items()):
            _record_lzw_phrase(lzw, tuple(phrase))
        ngram = {}
        for end in range(1, len(tokens)):
            for length in range(1, min(end, max_match_len) + 1):
                ngram[tokens[end - length:end]] = end
        self._prefix = _PrefixDraftTables(
            tokens[-max_match_len:], tokens, MappingProxyType(lzw), MappingProxyType(ngram)
        )

    @staticmethod
    def _check_policy(mode, draft_k):
        if mode not in DRAFT_MODES:
            raise ValueError(f"Unknown draft mode {mode!r}; expected one of {DRAFT_MODES}")
        if draft_k < 1:
            raise ValueError("draft_k must be positive")

    def new_request(
        self,
        prompt_suffix: Iterable[int],
        *,
        mode: str | None = None,
        draft_k: int | None = None,
    ) -> _RequestDraftIndex:
        mode = self.mode if mode is None else mode
        draft_k = self.draft_k if draft_k is None else draft_k
        self._check_policy(mode, draft_k)
        request = _RequestDraftIndex(self, mode, draft_k)
        request.append(prompt_suffix)
        return request


class _RequestDraftIndex:
    def __init__(self, index: TieredDraftIndex, mode: str, draft_k: int):
        self._prefix = index._prefix
        self._match_limit = index.max_match_len
        self._draft_k = draft_k
        self._use_ngram = mode == "tiered_lzw_ngram"
        self._disabled_ids = index._disabled_ids
        self._capacity = index._capacity
        self._max_span = index._max_span
        self._suffix = self._prefix.suffix
        self._tokens: list[int] = []
        self._lzw: dict[tuple[int, ...], tuple[int, ...]] = {}
        self._ngram: dict[tuple[int, ...], int] = {}
        self._phrases: set[tuple[int, ...]] = set()
        self._phrase: tuple[int, ...] = ()

    def append(self, ids: Iterable[int]):
        """Learn only the prompt suffix and verified generated base IDs."""
        suffix = self._suffix
        tokens = self._tokens
        for token in ids:
            end = len(tokens)
            if self._use_ngram:
                for length in range(1, min(end, self._match_limit) + 1):
                    self._ngram[suffix[-length:]] = end
            tokens.append(token)
            suffix = (suffix + (token,))[-self._match_limit:]
            self._observe_lzw(token)
        self._suffix = suffix

    def _observe_lzw(self, token):
        # The project encoder commits a phrase on an extension miss, at its
        # span limit, or at a protected token. The open phrase survives calls.
        if token in self._disabled_ids or self._max_span == 1:
            self._phrase = ()
            return
        single = (token,)
        extension = self._phrase + single
        if not self._phrase or extension in self._phrases:
            self._phrase = extension if len(extension) < self._max_span else ()
            return
        if len(self._phrases) < self._capacity:
            self._phrases.add(extension)
            _record_lzw_phrase(self._lzw, extension)
        self._phrase = single

    def _lookup(self, suffixes, lzw, ngram, tokens, source):
        for suffix in suffixes:
            phrase = lzw.get(suffix)
            if phrase:
                return DraftProposal(phrase[:self._draft_k], source, "lzw", len(suffix))
            if self._use_ngram:
                end = ngram.get(suffix)
                if end is not None:
                    continuation = tuple(tokens[end:end + self._draft_k])
                    return DraftProposal(continuation, source, "ngram", len(suffix))
        return _NO_DRAFT

    def propose(self) -> DraftProposal:
        suffixes = tuple(self._suffix[-length:] for length in range(len(self._suffix), 0, -1))
        proposal = self._lookup(suffixes, self._lzw, self._ngram, self._tokens, "private")
        if proposal.tokens:
            return proposal
        prefix = self._prefix
        return self._lookup(suffixes, prefix.lzw, prefix.ngram, prefix.tokens, "prefix")


STOP_IDS = frozenset({32007, 32000, 32001})


@dataclass(frozen=True, eq=False)
class Phi35PrefixSnapshot:
    prefix_ids: tuple[int, ...]
    layers: tuple[tuple[torch.Tensor, torch.Tensor], ...] = field(repr=False)
    draft_index: TieredDraftIndex = field(repr=False)
    first_token: int
    _model: Phi3ForCausalLM = field(repr=False)


@dataclass(frozen=True, eq=False)
class GenerationResult:
    generated_ids: tuple[int, ...]
    cache: DynamicCache = field(repr=False)
    ttft_ms: float
    total_s: float
    decode_forwards: int
    draft_steps: int
    proposed_tokens: int
    accepted_tokens: int
    private_hits: int
    prefix_hits: int
    draft_lookup_us: tuple[float, ...]
    stop_char: int | None = None


def shallow_cache(layers: tuple[tuple[torch.Tensor, torch.Tensor], ...]) -> DynamicCache:
    """Give the request its own layers; DynamicLayer appends by rebinding tensors."""
    cache = DynamicCache()
    for key, value in layers:
        layer = DynamicLayer()
        layer.keys, layer.values = key, value
        layer.dtype, layer.device = key.dtype, key.device
        layer.is_initialized = True
        cache.layers.append(layer)
    return cache


def snapshot_sha256(snapshot: Phi35PrefixSnapshot) -> str:
    """Hash prefix IDs, the prefix argmax, and the bytes of every KV tensor."""
    digest = hashlib.sha256()
    digest.update(json.dumps((snapshot.prefix_ids, snapshot.first_token)).encode())
    for pair in snapshot.layers:
        for tensor in pair:
            digest.update(str((tensor.shape, tensor.dtype)).encode())
            digest.update(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def match_draft(
    proposed: Sequence[int],
    greedy: Sequence[int],
    stop_ids: frozenset[int] = STOP_IDS,
) -> tuple[tuple[int, ...], int]:
    """Return committed outputs and the count of accepted draft tokens.

    Greedy position i predicts the token after input position i. An accepted
    stop token ends the output at that position, including the token itself.
    """
    accepted = 0
    for i, draft_token in enumerate(proposed):
        target = greedy[i]
        if draft_token != target:
            break
        accepted += 1
        if target in stop_ids:
            return tuple(proposed[:accepted]), accepted
    return (*proposed[:accepted], greedy[accepted]), accepted


def _assert_cache_length(cache: DynamicCache, expected: int, num_layers: int) -> None:
    if len(cache.layers) != num_layers or any(
        layer.keys.shape[-2] != expected or layer.values.shape[-2] != expected
        for layer in cache.layers
    ):
        raise RuntimeError(f"Every Phi-3.5 KV layer must contain exactly {expected} tokens")


class Phi35SpeculativeEngine:
    """Single-request greedy decoder with a shared read-only prefix snapshot.

    A request's cache includes exactly the prompt and every generated token
    except the most recent one. The pending token leads the next verifier input.
    """

    def __init__(
        self,
        model: Phi3ForCausalLM,
        prefix_ids: Iterable[int],
        *,
        mode: str = "tiered_lzw_ngram",
        draft_k: int = 5,
        stop_ids: Iterable[int] = STOP_IDS,
        compression: dict | None = None,
        snapshot: Phi35PrefixSnapshot | None = None,
    ) -> None:
        prefix_ids = tuple(prefix_ids)
        if not prefix_ids:
            raise ValueError("The shared prefix must contain at least one token")
        TieredDraftIndex._check_policy(mode, draft_k)
        if not isinstance(model, Phi3ForCausalLM) or model.config._attn_implementation != "eager":
            raise ValueError("Expected an eager Phi3ForCausalLM")
        self.model = model.eval().requires_grad_(False)
        self.device = model.get_input_embeddings().weight.device
        self.num_layers = model.config.num_hidden_layers
        self.mode, self.draft_k = mode, draft_k
        self.stop_ids = frozenset(stop_ids)
        if snapshot is None:
            self.snapshot = self._build_snapshot(prefix_ids, compression)
        else:
            if snapshot._model is not model or snapshot.prefix_ids != prefix_ids:
                raise ValueError("The snapshot belongs to a different model or prefix")
            if compression is not None:
                raise ValueError("Compression settings are fixed by the supplied snapshot")
            self.snapshot = snapshot

    @classmethod
    def from_pretrained(
        cls,
        model_dir: str | Path | None,
        prefix_ids: Iterable[int],
        *,
        device: str | torch.device = "mps",
        mode: str = "tiered_lzw_ngram",
        draft_k: int = 5,
        zip2zip_model_dir: str | Path = ZIP_MODEL_DIR,
    ) -> Phi35SpeculativeEngine:
        device = torch.device(device)
        if device.type == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("Apple MPS is unavailable in this process")
        compression = _project_compression_options(zip2zip_model_dir)
        model = Phi3ForCausalLM.from_pretrained(
            DEFAULT_MODEL_DIR if model_dir is None else Path(model_dir).expanduser(),
            local_files_only=True,
            attn_implementation="eager",
            dtype=torch.bfloat16,
            device_map={"": str(device)},
        )
        weight = model.get_input_embeddings().weight
        if weight.device.type != device.type or weight.dtype != torch.bfloat16:
            raise RuntimeError("Phi-3.5 did not load on the requested BF16 device")
        return cls(model, prefix_ids, mode=mode, draft_k=draft_k, compression=compression)

    def synchronize(self) -> None:
        if self.device.type == "mps":
            torch.mps.synchronize()
        elif self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def _forward(self, ids: tuple[int, ...], cache: DynamicCache, logits_to_keep: int):
        out = self.model(
            input_ids=torch.tensor([ids], dtype=torch.long, device=self.device),
            attention_mask=torch.ones(
                (1, cache.get_seq_length() + len(ids)), dtype=torch.long, device=self.device
            ),
            past_key_values=cache,
            use_cache=True,
            logits_to_keep=logits_to_keep,
        )
        if out.past_key_values is not cache:
            raise RuntimeError("Phi-3.5 did not return the request's DynamicCache")
        return out.logits[0]

    @torch.inference_mode()
    def _build_snapshot(
        self, prefix_ids: tuple[int, ...], compression: dict | None
    ) -> Phi35PrefixSnapshot:
        cache = DynamicCache()
        logits = self._forward(prefix_ids, cache, logits_to_keep=1)
        _assert_cache_length(cache, len(prefix_ids), self.num_layers)
        layers = tuple((layer.keys.detach(), layer.values.detach()) for layer in cache.layers)
        index = TieredDraftIndex(prefix_ids, compression=compression)
        return Phi35PrefixSnapshot(prefix_ids, layers, index, int(logits[-1].argmax().item()), self.model)

    @torch.inference_mode()
    def generate(
        self,
        prompt_ids: Iterable[int],
        *,
        max_new_tokens: int = 512,
        draft_override: Callable[[tuple[int, ...], int], Iterable[int]] | None = None,
        use_draft: bool = True,
        stop_check: Callable[[Sequence[int], list[int]], int | None] | None = None,
    ) -> GenerationResult:
        """Generate greedy outputs, keeping one token pending in the final KV.

        The optional override injects proposals for deterministic verifier tests.
        With use_draft=False, use the same KV snapshot for ordinary greedy decoding.
        A text stop can occur inside an accepted block, even at character zero.
        """
        if max_new_tokens < 1:
            raise ValueError("max_new_tokens must be positive")
        if not use_draft and draft_override is not None:
            raise ValueError("draft_override requires drafting")
        prompt = tuple(prompt_ids)
        prefix = self.snapshot.prefix_ids
        if prompt[:len(prefix)] != prefix:
            raise ValueError("The request prompt must begin with the snapshot prefix")
        suffix = prompt[len(prefix):]

        self.synchronize()
        start = perf_counter()
        cache = shallow_cache(self.snapshot.layers)
        if suffix:
            logits = self._forward(suffix, cache, logits_to_keep=1)
            first = int(logits[-1].argmax().item())
            del logits
        else:
            first = self.snapshot.first_token
        _assert_cache_length(cache, len(prompt), self.num_layers)
        self.synchronize()
        ttft_ms = (perf_counter() - start) * 1000

        generated = [first]
        stop_char = stop_check((first,), generated) if stop_check else None
        request = None
        if use_draft:
            request = self.snapshot.draft_index.new_request(
                suffix, mode=self.mode, draft_k=self.draft_k
            )
            request.append(generated)
        decode_forwards = draft_steps = proposed_tokens = accepted_tokens = 0
        private_hits = prefix_hits = 0
        lookup_us = []
        while stop_char is None and len(generated) < max_new_tokens and generated[-1] not in self.stop_ids:
            # Leave room for the verifier's correction or bonus token.
            cap = min(self.draft_k, max_new_tokens - len(generated) - 1)
            tokens, source = (), None
            if cap and request is not None:
                lookup_start = perf_counter()
                if draft_override is None:
                    proposal = request.propose()
                    tokens, source = proposal.tokens[:cap], proposal.source
                    lookup_us.append((perf_counter() - lookup_start) * 1e6)
                else:
                    tokens = tuple(draft_override((*prompt, *generated), cap))[:cap]
                    source = "private"
            if tokens:
                draft_steps += 1
                proposed_tokens += len(tokens)
                private_hits += source == "private"
                prefix_hits += source == "prefix"

            prev_cache_len = len(prompt) + len(generated) - 1
            verify_ids = (generated[-1], *tokens)
            logits = self._forward(verify_ids, cache, logits_to_keep=len(verify_ids))
            greedy = logits.argmax(dim=-1).tolist()
            del logits
            emitted, accepted = match_draft(tokens, greedy, self.stop_ids)
            if stop_check is None:
                generated.extend(emitted)
            else:
                for i, token in enumerate(emitted, 1):
                    generated.append(token)
                    stop_char = stop_check((token,), generated)
                    if stop_char is not None:
                        emitted = emitted[:i]
                        accepted = min(accepted, i)
                        break
            decode_forwards += 1
            accepted_tokens += accepted

            _assert_cache_length(cache, prev_cache_len + len(verify_ids), self.num_layers)
            # Cache last_tok and all emitted tokens except its pending tail.
            # When an accepted draft is EOS, that EOS is the pending tail.
            keep = prev_cache_len + len(emitted)
            cache.crop(keep)
            _assert_cache_length(cache, keep, self.num_layers)
            if request is not None:
                request.append(emitted)

        self.synchronize()
        return GenerationResult(
            tuple(generated), cache, ttft_ms, perf_counter() - start, decode_forwards,
            draft_steps, proposed_tokens, accepted_tokens, private_hits, prefix_hits,
            tuple(lookup_us), stop_char,
        )


def _cpu_greedy_reference(model, prompt_ids, budget, stop_ids=()):
    """Full prompt prefill followed by one ordinary target forward per token."""
    input_ids = torch.tensor([prompt_ids], dtype=torch.long)
    cache = DynamicCache()
    generated = []
    for _ in range(budget):
        attention_length = cache.get_seq_length() + input_ids.shape[1]
        output = model(
            input_ids=input_ids,
            attention_mask=torch.ones((1, attention_length), dtype=torch.long),
            past_key_values=cache,
            use_cache=True,
            logits_to_keep=1,
        )
        cache = output.past_key_values
        token = int(output.logits[0, -1].argmax().item())
        generated.append(token)
        if token in stop_ids or len(generated) == budget:
            return tuple(generated), cache
        input_ids = torch.tensor([[token]], dtype=torch.long)
    raise AssertionError("The CPU reference requires a positive output budget")


def _cpu_cache_max_diff(actual, expected, length, label):
    assert actual.get_seq_length() == expected.get_seq_length() == length, label
    assert len(actual.layers) == len(expected.layers) > 0, label
    max_diff = 0.0
    for index, (layer, reference) in enumerate(zip(actual.layers, expected.layers, strict=True)):
        for name in ("keys", "values"):
            tensor = getattr(layer, name)
            target = getattr(reference, name)
            assert tensor.shape == target.shape and tensor.shape[-2] == length, (label, index, name)
            assert tensor.dtype == target.dtype == torch.float32, (label, index, name)
            error = float((tensor - target).abs().max().item())
            assert error < 1e-5, (label, index, name, error)
            max_diff = max(max_diff, error)
    return max_diff


def _cpu_first_draft(prompt_ids, tokens):
    def propose(history, max_draft):
        assert history[:len(prompt_ids)] == prompt_ids
        if len(history) == len(prompt_ids) + 1:
            assert max_draft >= len(tokens), (max_draft, tokens)
            return tokens
        return ()

    return propose


@torch.inference_mode()
def run_cpu_self_test():
    """Exercise greedy parity, exact KV rollback, and shared snapshot isolation."""
    from transformers import Phi3Config, Phi3ForCausalLM

    if not __debug__:
        raise RuntimeError("Run --self-test with Python assertions enabled")
    original_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        vocab_size = 67
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(20261211)
            model = Phi3ForCausalLM(Phi3Config(
                vocab_size=vocab_size,
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                max_position_embeddings=256,
                original_max_position_embeddings=256,
                attention_dropout=0.0,
                bos_token_id=1,
                eos_token_id=2,
                pad_token_id=0,
                _attn_implementation="eager",
            )).to(device="cpu", dtype=torch.float32).eval()
        prefix = (1, 17, 19, 23, 17, 19, 23, 17, 19, 29, 2)
        compression = dict(
            initial_vocab_size=vocab_size,
            max_codebook_size=256,
            max_subtokens=4,
            pad_token_id=32000,
            disabled_ids=[],
        )
        budget = 8
        no_draft_prompt = prefix + (5, 31, 41)
        partial_prompt = prefix + (7, 13, 31, 43, 9)
        full_prompt = prefix + (11, 37, 13, 3, 17, 21)
        natural_prompt = prefix + tuple(range(vocab_size)) * 2
        partial_greedy, _ = _cpu_greedy_reference(model, partial_prompt, budget)
        full_greedy, _ = _cpu_greedy_reference(model, full_prompt, budget)
        partial_draft = (partial_greedy[1], (partial_greedy[2] + 1) % vocab_size, partial_greedy[3])
        full_draft = full_greedy[1:4]

        # Choose a synthetic EOS actually predicted by this model at the second
        # draft position. The third candidate must be discarded on rollback.
        for final_token in range(3, vocab_size):
            eos_prompt = prefix + (8, 42, 8, 6, final_token)
            eos_greedy, _ = _cpu_greedy_reference(model, eos_prompt, 4)
            if eos_greedy[2] not in eos_greedy[:2]:
                break
        else:
            raise AssertionError("Could not construct an interior draft EOS fixture")
        eos = eos_greedy[2]
        eos_draft = eos_greedy[1:4]
        assert eos_draft[1] == eos and eos_draft[0] != eos

        shared = Phi35SpeculativeEngine(
            model, prefix, stop_ids=(), compression=compression,
        ).snapshot
        restored = shallow_cache(shared.layers)
        for layer, (key, value) in zip(restored.layers, shared.layers, strict=True):
            assert layer.keys is key and layer.values is value
        digest = snapshot_sha256(shared)
        max_diff = 0.0
        num_checks = 0
        num_ids = 0

        for mode in ("tiered_lzw_ngram", "lzw_only"):
            engine = Phi35SpeculativeEngine(model, prefix, mode=mode, stop_ids=(), snapshot=shared)
            eos_engine = Phi35SpeculativeEngine(model, prefix, mode=mode, stop_ids=(eos,), snapshot=shared)
            assert engine.snapshot is eos_engine.snapshot is shared
            scenarios = (
                ("d=0", no_draft_prompt, engine, (), (), 0, 0, budget - 1),
                ("partial", partial_prompt, engine, (), partial_draft, 3, 1, budget - 2),
                ("full", full_prompt, engine, (), full_draft, 3, 3, budget - 4),
                ("interior EOS", eos_prompt, eos_engine, (eos,), eos_draft, 3, 2, 1),
                ("live private index", natural_prompt, engine, (), None, None, None, None),
                ("live shared index", prefix + (3,), engine, (), None, None, None, None),
                ("reused request", no_draft_prompt, engine, (), (), 0, 0, budget - 1),
            )
            for name, prompt, runner, stops, draft, proposed, accepted, forwards in scenarios:
                label = f"{mode} / {name}"
                expected_ids, expected_cache = _cpu_greedy_reference(model, prompt, budget, stops)
                override = None if draft is None else _cpu_first_draft(prompt, draft)
                result = runner.generate(prompt, max_new_tokens=budget, draft_override=override)
                assert result.generated_ids == expected_ids, (label, result.generated_ids, expected_ids)
                if draft is None:
                    hits = result.private_hits if name == "live private index" else result.prefix_hits
                    assert result.draft_steps > 0 and hits > 0, label
                else:
                    assert result.proposed_tokens == proposed, (label, result.proposed_tokens)
                    assert result.accepted_tokens == accepted, (label, result.accepted_tokens)
                    assert result.draft_steps == int(proposed > 0), (label, result.draft_steps)
                    assert result.decode_forwards == forwards, (label, result.decode_forwards)
                if stops:
                    assert len(expected_ids) == 3 and expected_ids[-1] == eos, (label, expected_ids)
                length = len(prompt) + len(expected_ids) - 1
                error = _cpu_cache_max_diff(result.cache, expected_cache, length, label)
                max_diff = max(max_diff, error)
                assert snapshot_sha256(shared) == digest, (label, "shared KV changed")
                num_checks += 1
                num_ids += len(expected_ids)
                print(f"PASS {label}: {len(expected_ids)} IDs, KV length={length}, max diff={error:.3e}")

        print(f"PASS CPU FP32: {num_checks} runs, {num_ids}/{num_ids} IDs, "
              f"max KV diff={max_diff:.3e}, unchanged snapshot SHA-256={digest}")
    finally:
        torch.set_num_threads(original_threads)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true", required=True, help="Run strict CPU FP32 checks")
    parser.parse_args()
    run_cpu_self_test()
