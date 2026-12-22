"""BF16 Phi recovery trainer. One global update always consists of 12+2+2 windows."""

import argparse
import json
import math
import os
import time
from contextlib import ExitStack, nullcontext
from datetime import timedelta
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from quality.training import digest, log, save_json, write_atomic

from .model import ARMS, Trainable, build_model, checkpoint_layers, parameters, restore
from .setup import REVISION, ROOT, sha256
from .windows import DOMAINS, STEPS, Windows, collate

OUT = Path("outputs/recovery")
SEED = 42
WARMUP = 800
COLUMNS = ("base", "units", "supervised", "unavailable", "dynamic")


def rate(step):
    if step <= WARMUP:
        return 3e-4 * step / WARMUP
    progress = (step - WARMUP) / (STEPS - WARMUP)
    return 1e-5 + 0.5 * (3e-4 - 1e-5) * (1 + math.cos(math.pi * progress))


def sync():
    if dist.is_initialized():
        dist.barrier()


def reduce(tensor):
    if dist.is_initialized():
        dist.all_reduce(tensor)
    return tensor


def counts_report(totals):
    return {key: dict(zip(COLUMNS, row.tolist())) for key, row in zip(DOMAINS, totals)}


def checkpoints(path):
    return sorted(p.parent for p in path.glob("step-*/verified.json"))


def state(path):
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


def reload(path, model, optimizer, fingerprint):
    meta = json.loads((path / "verified.json").read_text())
    if meta["fingerprint"] != fingerprint:
        raise ValueError("Training data, code or configuration changed")
    for name, expected in meta["files"].items():
        if sha256(path / name) != expected:
            raise ValueError(f"Checkpoint damaged: {path / name}")
    restore(model, state(path / "weights.pt"))
    optimizer.load_state_dict(state(path / "optimizer.pt"))
    return meta["step"], np.asarray(meta["totals"], dtype=np.int64)


def save(path, model, optimizer, step, totals, fingerprint, arm):
    path.mkdir(parents=True, exist_ok=True)
    weights = parameters(model)
    files = {}
    for name, data in (
        ("weights.pt", weights),
        ("optimizer.pt", optimizer.state_dict()),
    ):
        dest = path / name
        write_atomic(dest, lambda tmp, data=data: torch.save(data, tmp))
        files[name] = sha256(dest)
        # Verify every saved tensor against live state before publishing this
        # directory as a resume point. Compare in chunks to bound host memory.
        loaded = state(dest)
        if name == "weights.pt":
            if loaded.keys() != weights.keys():
                raise ValueError("Missing checkpoint weights")
            for k, p in weights.items():
                if (
                    not torch.equal(p.detach().cpu(), loaded[k])
                    or not loaded[k].isfinite().all()
                ):
                    raise ValueError(f"Invalid checkpoint tensor {k}")
        else:
            if (
                loaded["param_groups"] != data["param_groups"]
                or loaded["state"].keys() != data["state"].keys()
            ):
                raise ValueError("Optimizer mismatch")
            for index, entry in data["state"].items():
                for key, tensor in entry.items():
                    saved = loaded["state"][index][key]
                    if (
                        not torch.equal(saved, tensor.cpu())
                        or not saved.isfinite().all()
                    ):
                        raise ValueError(f"Invalid optimizer tensor {index}/{key}")
        del loaded
    save_json(
        path / "verified.json",
        files=files,
        **({"rope": model.train_rope} if hasattr(model, "train_rope") else {}),
        arm=arm,
        layout=getattr(model, "adapter_layout", None),
        step=step,
        totals=totals.tolist(),
        fingerprint=fingerprint,
        at=time.time(),
    )


def forward(model, batch, device):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return model(*(x.to(device, non_blocking=True) for x in batch))


@torch.no_grad()
def dev_check(module, dev, rank, world, device):
    module.eval()
    results = {}
    for key in DOMAINS[1:]:
        total = torch.zeros((), device=device)
        for i in range(rank, 128, world):
            batch, _ = collate([dev.read(key, i)])
            total += forward(module, batch, device)
        results[key] = reduce(total).item() / 128
        if not math.isfinite(results[key]):
            raise FloatingPointError(f"Nonfinite dev score on {key}")
    module.train()
    return results


def train(args, rank, world, device):
    mode = getattr(args, "train_rope", None)
    seed = getattr(args, "seed", SEED)
    original = getattr(args, "original", False)
    if mode:
        from .validation.rope import configure, summary
        from .longrope.prepare import Original, OUT as stage

        if args.output != stage / str(seed) / mode:
            raise ValueError("Expected isolated seed and RoPE directory")
    elif original or seed != SEED:
        raise ValueError("Specify --train-rope for phase three")
    torch.manual_seed(seed)
    name = getattr(args, "validation", None)
    source = layout = teacher = None
    initial = 0
    if name:
        from .validation import learning as v

        layout = v.layout(name)
        if (
            args.micro != 1
            or args.arm != ("E3" if name.startswith("E8") else "E2")
            or (not mode and args.output != v.OUT)
        ):
            raise ValueError(
                "Validation requires matching base, isolated output and microbatch 1"
            )
        windows = v.Replay(
            args.data, args.arm, name, args.output / "data" if mode else None
        )
        if not name.startswith("E5"):
            source, parent_fingerprint = v.parent(
                args.arm, windows.digests, args.output, mode, seed
            )
            initial = 6000
    else:
        windows = Original() if original else Windows(args.data, args.arm)
    run = (
        args.output
        / ("pilot" if args.pilot else "train")
        / ("E9" if original else name or args.arm)
    )
    run.mkdir(parents=True, exist_ok=True)
    metrics = run / "metrics.jsonl"
    steps = (
        initial + 2 if args.pilot else (7000 if initial else 2000) if name else STEPS
    )
    dev = None if args.pilot else Windows(args.data, args.arm, dev=True)
    config = {
        "arm": args.arm,
        "steps": steps,
        "seed": seed,
        "rank": 32,
        "shared": 8 if args.arm == "E3" else 32,
        "precision": "bf16",
        "optimizer": "AdamW",
        "lr": 3e-4,
        "warmup": WARMUP,
        "min_lr": 1e-5,
        "weight_decay": 0.01,
        "type_loss": 0.05,
        "global_batch": 16,
        "window": 2048,
        "counts": [12, 2, 2],
        "upstream": REVISION,
        "torch": str(torch.__version__),
        "inputs": windows.digests,
        "dev": dev.digests if dev else {},
        "code": {
            f: sha256(Path(__file__).with_name(f))
            for f in ("windows.py", "model.py", "train.py")
        },
    }
    if name:
        config.update(
            validation=name,
            rank=layout[0],
            shared=layout[1],
            soft=layout[2],
            overlay=windows.dependencies,
            parent=sha256(source / "verified.json") if source else None,
            initial=initial,
        )
        for f in ("learning.py", "rope.py"):
            config["code"][f] = sha256(Path(v.__file__).with_name(f))
    if mode:
        config["rope"] = summary(mode)
        config["code"]["rope.py"] = sha256(Path(__file__).parent / "validation/rope.py")
        if original:
            config["counts"] = [16, 0, 0]
            config["code"]["original"] = sha256(
                Path(__file__).parent / "longrope/prepare.py"
            )
    fingerprint = digest(config)
    previous = checkpoints(run)
    if (run / "done.json").exists():
        if json.loads((run / "done.json").read_text())["fingerprint"] != fingerprint:
            raise ValueError("Completed run has different input")
        return
    model = build_model(args.arm, device, layout=layout)
    if mode:
        configure(model.base_model, mode)
        model.train_rope = config["rope"]
    elif name:
        v.configure(model.base_model, "B")
    if name in ("E8-1", "E8-2"):
        teacher = v.Distiller(
            source, device, "hidden" if name == "E8-1" else "kv", mode or "B"
        )
    if args.low_memory:
        checkpoint_layers(model.base_model)
    module = (v.Objective(model, teacher) if name else Trainable(model)).train()
    params = list(parameters(model).values())
    optimizer = torch.optim.AdamW(params, lr=rate(1), weight_decay=0.01, fused=True)
    begin, totals = 0, np.zeros((3, len(COLUMNS)), dtype=np.int64)
    if previous:
        begin, totals = reload(previous[-1], model, optimizer, fingerprint)
    elif source:
        begin, totals = reload(source, model, optimizer, parent_fingerprint)
    if name and (
        not initial <= begin <= steps
        or begin
        and optimizer.param_groups[0]["lr"] != rate(begin)
    ):
        raise ValueError("Wrong absolute step or learning rate")
    if rank == 0:
        save_json(run / "config.json", **config, fingerprint=fingerprint)
        log(
            metrics,
            event="start",
            step=begin,
            world=world,
            checkpoint_layers=args.low_memory,
            micro=args.micro,
            gpu=torch.cuda.get_device_name(),
            devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
            trainable=sum(t.numel() for t in params),
            at=time.time(),
        )
    network = (
        DistributedDataParallel(
            module,
            device_ids=[device.index],
            broadcast_buffers=False,
            gradient_as_bucket_view=True,
        )
        if world > 1
        else module
    )
    sync()
    for step in range(begin + 1, steps + 1):
        started = time.monotonic()
        optimizer.zero_grad(set_to_none=True)
        optimizer.param_groups[0]["lr"] = rate(step)
        stats = torch.zeros(3, device=device)
        aux = torch.zeros((), device=device)
        local = np.zeros_like(totals)
        batches = list(windows.update(step, rank, world, args.micro))
        seen = 0
        for i, (domain, (batch, counts)) in enumerate(batches):
            n = len(batch[0])
            seen += n
            local[DOMAINS.index(domain)] += counts
            # DDP averages synchronized gradients. Normalize each example
            # independently and weight every global window by exactly 1/16.
            with (
                network.no_sync()
                if world > 1 and i < len(batches) - 1
                else nullcontext()
            ):
                loss = forward(network, batch, device)
                (loss * (n * world / 16)).backward()
                stats[DOMAINS.index(domain)] += loss.detach() * n
                if teacher and domain != "mix":
                    aux += teacher.last
        if seen * world != 16:
            raise RuntimeError("Unequal rank batches")
        grad = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        stats = reduce(stats)
        if teacher:
            aux = reduce(aux) / 4
        loss = stats.sum().item() / 16
        if not math.isfinite(loss) or grad.item() <= 0:
            raise FloatingPointError(f"Invalid loss or gradient at {step}")
        if step == initial + 1:
            for label, obj in (
                ("input", model.input_encoder.norm),
                ("output", model.output_encoder.norm),
                ("adapter", model.base_model.model.layers[0].self_attn.qkv_proj),
            ):
                if not any(
                    p.grad is not None and p.grad.count_nonzero().item()
                    for p in obj.parameters()
                ):
                    raise RuntimeError(f"No {label} gradient")
        if (
            layout
            and layout[-1]
            and step == 2
            and not any(
                p.grad is not None and p.grad.count_nonzero()
                for p in model.base_model.model.context_gate.parameters()
            )
        ):
            raise RuntimeError("No soft gate gradient")
        optimizer.step()
        totals += reduce(torch.as_tensor(local, device=device)).cpu().numpy()
        if rank == 0:
            log(
                metrics,
                event="update",
                step=step,
                loss=loss,
                distance=aux.item() if teacher else None,
                grad_norm=grad.item(),
                lr=rate(step),
                domains=dict(
                    zip(
                        DOMAINS,
                        (
                            stats.cpu().numpy() / np.maximum(config["counts"], 1)
                        ).tolist(),
                    )
                ),
                totals=counts_report(totals),
                peak_mib=torch.cuda.max_memory_allocated() // 2**20,
                seconds=time.monotonic() - started,
                at=time.time(),
            )
        if not args.pilot and step % 1000 == 0:
            scores = dev_check(module, dev, rank, world, device)
            if rank == 0:
                log(metrics, event="dev", step=step, loss=scores, at=time.time())
        if args.pilot or step == 200 or step % 500 == 0:
            optimizer.zero_grad(set_to_none=True)
            path = run / f"step-{step:05d}"
            if rank == 0:
                save(path, model, optimizer, step, totals, fingerprint, args.arm)
                log(
                    metrics,
                    event="verified",
                    step=step,
                    checkpoint=str(path),
                    at=time.time(),
                )
            sync()
            if (args.pilot and step == initial + 1) or step == 200:
                # Exercise the real resume code before proceeding to the next update.
                recovered, counters = reload(path, model, optimizer, fingerprint)
                if recovered != step or not np.array_equal(totals, counters):
                    raise RuntimeError("Failed to restore training progress")
                sync()
                if rank == 0:
                    log(metrics, event="reloaded", step=step, at=time.time())
    if rank == 0:
        save_json(
            run / "done.json",
            fingerprint=fingerprint,
            totals=counts_report(totals),
            steps=steps,
        )
    sync()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", required=True, choices=ARMS)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--validation")
    parser.add_argument("--train-rope", choices=("B", "C"))
    parser.add_argument("--original", action="store_true")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument(
        "--low-memory", action="store_true", help="Recompute decoder activations"
    )
    parser.add_argument("--micro", type=int, choices=[1, 2, 3, 4], default=1)
    parser.add_argument("--data", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    world, rank = int(os.getenv("WORLD_SIZE", "1")), int(os.getenv("LOCAL_RANK", "0"))
    if world not in (1, 2, 4):
        parser.error("Use one, two or four local devices")
    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    if world > 1:
        dist.init_process_group("nccl", timeout=timedelta(minutes=30))
    try:
        with ExitStack() as stack:
            if args.train_rope and not args.original:
                # A manually advanced arm and the automatic queue may meet.
                # Keep every rank together until this job owns the run directory.
                from .validation.worker import lock

                folder = "pilot" if args.pilot else "train"
                path = args.output / folder / (args.validation or args.arm)
                ready = torch.zeros(1, device=device, dtype=torch.int32)
                while True:
                    if rank == 0:
                        try:
                            stack.enter_context(lock(path / ".writer", False))
                            ready.fill_(1)
                        except BlockingIOError:
                            pass
                    if world > 1:
                        dist.broadcast(ready, src=0)
                    if ready.item():
                        break
                    time.sleep(15)
            train(args, rank, world, device)
    finally:
        if world > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
