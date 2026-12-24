"""Measure fixed-shape decoder segments while keeping dynamic KV and SDPA eager.

This opt-in probe runs only the pinned Phi models on a single H100, batch 1.
The Zip2Zip++ dictionary, joint prefix, input and output heads and stopping
all use the original per-request implementation. CUDA graphs are local to
each layer, stream and model; no model files or shared classes are changed.
"""

import argparse
import gc
import json
import os
from pathlib import Path
from time import perf_counter

import torch
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.models.phi3.modeling_phi3 import apply_rotary_pos_emb

from prefix_cache import eval_gsm64_three_way as gsm
from quality import evaluation
from recovery.bench_gsm64 import ARMS, ROOT
from recovery.longrope.matrix import resolve
from recovery.setup import sha256
from recovery.validation import bench


class Segment:
    """A private fixed-shape graph with a live gate input and stable addresses."""

    def __init__(self, func, args, route):
        self.args = tuple(x.clone() for x in args)
        self.mask = route.get().clone() if route is not None else None
        token = route.set(self.mask) if route is not None else None
        self.graph = torch.cuda.CUDAGraph()
        try:
            func(*self.args)
            self.graph.capture_begin()
            self.out = func(*self.args)
            self.graph.capture_end()
        finally:
            if token is not None:
                route.reset(token)

    def __call__(self, args, route):
        for buf, src in zip(self.args, args, strict=True):
            if src.shape != buf.shape or src.dtype != buf.dtype:
                raise ValueError("Unexpected input to captured segment")
            buf.copy_(src)
        if self.mask is not None:
            self.mask.copy_(route.get())
        self.graph.replay()
        return self.out


class SplitLayer:
    def __init__(self, layer):
        self.layer = layer
        self.native = layer.forward
        self.attn = layer.self_attn
        self.route = getattr(self.attn.qkv_proj, "route", None)
        self.pre = self.post = None

    def first(self, x, cos, sin):
        a = self.attn
        projected = a.qkv_proj(self.layer.input_layernorm(x))
        q, k, v = (
            t.view(1, 1, -1, a.head_dim).transpose(1, 2)
            for t in projected.chunk(3, dim=-1)
        )
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        return q, k, v

    def second(self, x, context):
        out = self.attn.o_proj(context.reshape(1, 1, -1).contiguous())
        residual = x + self.layer.resid_attn_dropout(out)
        y = self.layer.mlp(self.layer.post_attention_layernorm(residual))
        return residual + self.layer.resid_mlp_dropout(y)

    def __call__(self, x, **kwargs):
        if x.shape[1] != 1:
            return self.native(x, **kwargs)
        a = self.attn
        kv = kwargs["past_key_values"]
        if (
            x.shape[0] != 1
            or a.training
            or a.num_key_value_groups != 1
            or a.config._attn_implementation != "sdpa"
            or not kv.get_seq_length(a.layer_idx)
        ):
            raise ValueError(
                "Expected batch 1 ungrouped Phi SDPA and a populated KV cache"
            )
        cos, sin = kwargs["position_embeddings"]
        inputs = (x, cos, sin)
        if self.pre is None:
            self.pre = Segment(self.first, inputs, self.route)
        q, k, v = self.pre(inputs, self.route)
        k, v = kv.update(
            k,
            v,
            a.layer_idx,
            {"cos": cos, "sin": sin, "cache_position": kwargs["cache_position"]},
        )
        context, _ = sdpa_attention_forward(
            a,
            q,
            k,
            v,
            kwargs["attention_mask"],
            scaling=a.scaling,
            dropout=0.0,
            sliding_window=a.config.sliding_window,
        )
        inputs = (x, context)
        if self.post is None:
            self.post = Segment(self.second, inputs, self.route)
        return self.post(inputs, self.route)


def toggle(layers, graph):
    for wrapper in layers:
        wrapper.layer.forward = wrapper if graph else wrapper.native


def read_reference(root, name):
    return [
        json.loads(line)
        for line in (root / name / "rows.jsonl").read_text().splitlines()
    ]


def run_one(name, prefix, cases, tokens, args):
    spec = resolve(ROOT, name)
    model, _, cfg = bench.load(spec, "C")
    device = torch.device("cuda")
    arm = gsm.BASE if name == "R0" else gsm.OPT
    lm = model if name == "R0" else model.base_model
    weight = lm.get_input_embeddings().weight
    if (
        weight.device.type != "cuda"
        or weight.dtype != torch.bfloat16
        or lm.config._attn_implementation != "sdpa"
        or set(lm.generation_config.eos_token_id) != evaluation.EOS
        or (name == "E3" and not getattr(lm.model, "uses_consumed_gate", False))
    ):
        raise ValueError("Unexpected model, precision, stop policy or attention")
    ref_settings = json.loads((args.reference / name / "settings.json").read_text())
    actual = {
        "experiment": spec.config(),
        "checkpoint": sha256(spec.path / "verified.json") if spec.path else None,
        "backend": "sdpa",
        "precision": "bf16",
        "rope": "C",
        "dataset": gsm.GSM_SHA256,
        "prefix": gsm.json_digest(prefix),
        "budget": gsm.BUDGET,
        "stop_ids": sorted(evaluation.EOS),
    }
    for key, value in actual.items():
        if ref_settings[key] != json.loads(json.dumps(value)):
            raise ValueError(f"Reference mismatch for {key}")
    wrappers = [SplitLayer(layer) for layer in lm.model.layers]
    token = tokens[arm]
    reference = read_reference(args.reference, name)
    runner = (
        gsm.BaseRunner(model, device, prefix)
        if name == "R0"
        else gsm.ZipRunner(model, device, prefix, cfg, optimized=True)
    )
    runner.stop_ids = frozenset(evaluation.EOS)
    runner.build_snapshot()
    frozen = gsm.check_snapshot_aliasing(runner, arm)
    gsm.greedy(runner, cases[0].ids, budget=8, tokenizer=token)
    start = perf_counter()
    toggle(wrappers, True)
    gsm.greedy(runner, cases[0].ids, budget=8, tokenizer=token)
    setup = perf_counter() - start
    if any(w.pre is None or w.post is None for w in wrappers):
        raise ValueError("No graph captured")
    print(name, "setup", round(setup, 3), flush=True)
    results = []
    for rnd in range(args.rounds):
        for case in cases[: args.n]:
            expected = reference[case.index]
            if expected["prompt_sha256"] != case.prompt_sha256:
                raise ValueError("Unexpected prompt")
            order = [False, True] if (rnd + case.index) % 2 == 0 else [True, False]
            for graph in [True] if args.graph_only else order:
                toggle(wrappers, graph)
                row = gsm.greedy(runner, case.ids, tokenizer=token)
                gsm.check_snapshot_content(runner, arm, frozen)
                checks = {
                    k: row[k] == expected[k]
                    for k in (
                        "generated_unit_ids",
                        "generated_base_ids",
                        "text",
                        "stop",
                    )
                }
                if not all(checks.values()):
                    raise ValueError((name, case.index, graph, checks))
                rec = dict(
                    name=name,
                    case=case.index,
                    round=rnd,
                    graph=graph,
                    setup=setup,
                    **row,
                )
                results.append(rec)
                with (args.output / "rows.jsonl").open("a") as stream:
                    print(json.dumps(rec, allow_nan=False), file=stream)
                print(
                    name,
                    rnd,
                    case.index,
                    graph,
                    row["decode_steps"],
                    round(row["e2e_s"], 3),
                    flush=True,
                )
    toggle(wrappers, False)
    return results


def summarize(records):
    result = {}
    for name in sorted({r["name"] for r in records}):
        pairs = result[name] = []
        for rnd in sorted({r["round"] for r in records}):
            row = {}
            for graph in (False, True):
                g = [
                    r
                    for r in records
                    if (r["name"], r["round"], r["graph"]) == (name, rnd, graph)
                ]
                if not g:
                    continue
                steps = sum(r["decode_steps"] - 1 for r in g)
                post = sum(r["decode_after_first_s"] for r in g)
                row["graph" if graph else "native"] = {
                    "n": len(g),
                    "decode_after_first_steps": steps,
                    "decode_ms_per_step": 1000 * post / steps,
                    "e2e_s": sum(r["e2e_s"] for r in g),
                    "ttft_ms": sum(r["ttft_ms"] for r in g) / len(g),
                    "one_warmup_capture_s": g[0]["setup"] if graph else 0,
                }
            if "native" in row:
                row["speedup"] = row["native"]["e2e_s"] / row["graph"]["e2e_s"]
            pairs.append(row)
    return result


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--reference",
        type=Path,
        default=Path("outputs/recovery/joint.3iscsCvT/prefix/round-1"),
    )
    p.add_argument("--n", type=int, default=4)
    p.add_argument("--graph-only", action="store_true")
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--models", nargs="+", choices=ARMS, default=list(ARMS))
    args = p.parse_args()
    if (
        not __debug__
        or torch.cuda.device_count() != 1
        or "H100" not in torch.cuda.get_device_name()
        or not 1 <= args.n <= gsm.CASE_COUNT
        or args.rounds <= 0
    ):
        p.error("Require Python assertions, one H100, 1–64 cases and positive rounds")
    args.output.mkdir(parents=True, exist_ok=False)
    prefix, cases, tokens = gsm.load_workload(
        gsm.ModelDirs(evaluation.PHI, evaluation.DEFAULT_MODEL_DIR)
    )
    evaluation.atomic(
        args.output / "settings.json",
        {
            "models": args.models,
            "graph_only": args.graph_only,
            "probe_sha": sha256(Path(__file__)),
            "rounds": args.rounds,
            "n": args.n,
            "reference": str(args.reference),
            "gpu": os.environ["CUDA_VISIBLE_DEVICES"],
            "torch": str(torch.__version__),
            "rope": "C",
            "dtype": "bfloat16",
            "attn": "sdpa",
            "budget": gsm.BUDGET,
        },
    )
    records = []
    for name in args.models:
        torch.manual_seed(42)
        with torch.cuda.stream(torch.cuda.Stream()):
            records.extend(run_one(name, prefix, cases, tokens, args))
            torch.cuda.synchronize()
        gc.collect()
        torch.cuda.empty_cache()
        evaluation.atomic(args.output / "summary.json", summarize(records))


if __name__ == "__main__":
    main()
