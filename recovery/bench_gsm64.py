"""One monitored H100 arm of the 4-shot GSM8K shared-prefix comparison."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter

import torch

from prefix_cache import eval_gsm64_three_way as gsm
from quality import evaluation
from recovery import decode_options
from recovery.longrope.jobs import OUT
from recovery.longrope.matrix import resolve
from recovery.setup import sha256
from recovery.validation import bench

ARMS = ("R0", "R2", "E3")
ROOT = OUT / "42/C"


def check_prefill(runner, ids):
    """Verify restored KV length, dictionary and expanded end positions outside timing."""
    result, length, _, _ = runner.prefill(ids, cold=False)
    if result.past_key_values.get_seq_length() != length:
        raise ValueError("Restored KV length differs from the full input")
    if isinstance(runner, gsm.BaseRunner):
        return
    units, book = runner.engine._encode(ids)
    if runner.engine._book() != book or len(units) != length:
        raise ValueError("Restored dictionary differs from full encoding")
    positions = (
        list(runner.snapshot.prefix_position_ids)
        + runner.manager.position_ids[0].tolist()
    )
    expanded = []
    for unit, end in zip(units, positions, strict=True):
        expanded.extend(book.get(unit, [unit]))
        if end != len(expanded) - 1:
            raise ValueError("Incorrect base position for compressed unit")
    if tuple(expanded) != ids or runner.manager.base_position_offset.item() != len(ids):
        raise ValueError("Incorrect expanded prompt or base position offset")


@torch.inference_mode()
def run(
    name,
    dest,
    pilot,
    *,
    decode_graph="off",
    lora_impl="native",
    measure_decode=False,
    loaded=None,
):
    decode = decode_options.config(name, decode_graph, lora_impl, measure_decode)
    if not __debug__:
        raise RuntimeError("Snapshot verification requires Python assertions")
    if torch.cuda.device_count() != 1 or "H100" not in torch.cuda.get_device_name():
        raise RuntimeError("Bind one H100 through recovery.idle_gpu")
    dest.mkdir(parents=True, exist_ok=False)
    torch.manual_seed(42)
    device = torch.device("cuda")
    models = gsm.ModelDirs(evaluation.PHI, evaluation.DEFAULT_MODEL_DIR)
    prefix, cases, tokenizers = gsm.load_workload(models)
    arm = gsm.BASE if name == "R0" else gsm.OPT
    tok = tokenizers[arm]
    spec = resolve(ROOT, name)
    model, _, cfg = loaded or bench.load(spec, "C")
    lm = model if arm == gsm.BASE else model.base_model
    weight = lm.get_input_embeddings().weight
    if (
        weight.device.type != "cuda"
        or weight.dtype != torch.bfloat16
        or lm.config._attn_implementation != "sdpa"
        or set(lm.generation_config.eos_token_id) != evaluation.EOS
    ):
        raise ValueError("Unexpected backbone or stop policy")
    if name == "E3" and not getattr(lm.model, "uses_consumed_gate", False):
        raise ValueError("Expected E3 input routing")
    runner = (
        gsm.BaseRunner(model, device, prefix)
        if arm == gsm.BASE
        else gsm.ZipRunner(model, device, prefix, cfg, optimized=True)
    )
    runner.stop_ids = frozenset(evaluation.EOS)
    settings = {
        "experiment": spec.config(),
        "checkpoint": sha256(spec.path / "verified.json") if spec.path else None,
        "device": os.environ["CUDA_VISIBLE_DEVICES"],
        "torch": str(torch.__version__),
        "backend": "sdpa",
        "precision": "bf16",
        "rope": "C",
        "pilot": pilot,
        "shots": gsm.SHOTS,
        "dataset": gsm.GSM_SHA256,
        "prefix": gsm.json_digest(prefix),
        "prefix_length": len(prefix),
        "prompts": gsm.json_digest([c.prompt_sha256 for c in cases]),
        "stop_ids": sorted(runner.stop_ids),
        "budget": gsm.BUDGET,
        "code": {
            Path(path).name: sha256(Path(path)) for path in (__file__, gsm.__file__)
        },
    }
    if decode:
        settings["decode"] = decode
    evaluation.atomic(dest / "settings.json", settings)
    protocol = gsm.json_digest(settings)

    def warmup():
        runner.build_snapshot()
        gsm.greedy(runner, cases[0].ids, budget=8, tokenizer=tok)

    if decode is None:
        warmup()
    with decode_options.session(model, name, decode, warmup) as runtime:
        gsm.sync(device)
        start = perf_counter()
        length, kv, combiner, entries = runner.build_snapshot()
        gsm.sync(device)
        build = perf_counter() - start
        frozen = gsm.check_snapshot_aliasing(runner, arm)
        selected = cases[:2] if pilot else cases
        with (dest / "rows.jsonl").open("x") as stream:
            for case in selected:
                if pilot:
                    check_prefill(runner, case.ids)
                result = gsm.greedy(runner, case.ids, tokenizer=tok)
                row = dict(
                    arm=arm,
                    case_index=case.index,
                    protocol_sha256=protocol,
                    prompt_sha256=case.prompt_sha256,
                    input_base_tokens=len(case.ids),
                    ms_per_base_token=1000
                    * result["e2e_s"]
                    / result["expanded_base_tokens"],
                    **result,
                    **gsm.as_score(result["text"], case.gold),
                )
                gsm.validate_record(row, arm, cases, protocol, tok, runner.stop_ids)
                gsm.check_snapshot_content(runner, arm, frozen)
                print(json.dumps(row, allow_nan=False), file=stream, flush=True)
                print(
                    name,
                    case.index,
                    row["stop"],
                    round(row["e2e_s"], 3),
                    row["correct"],
                    flush=True,
                )
        peak = torch.cuda.max_memory_allocated() if decode else None
    evaluation.atomic(
        dest / "done.json",
        {
            **({"decode": runtime, "peak_allocated_bytes": peak} if decode else {}),
            "n": len(selected),
            "build_s": build,
            "prefix_units": length,
            "kv_bytes": kv,
            "combiner_bytes": combiner,
            "entries": entries,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=ARMS)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--pilot", action="store_true", help="Verify offsets and stops on cases 0 and 1"
    )
    decode_options.add_arguments(parser)
    args = parser.parse_args()
    run(
        args.name,
        args.output,
        args.pilot,
        decode_graph=args.decode_graph,
        lora_impl=args.lora_impl,
        measure_decode=args.measure_decode,
    )
