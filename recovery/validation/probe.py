"""Teacher-forced development diagnostics at identical compressed prefixes."""

import sys
from contextlib import ExitStack

import torch
from torch.nn import functional as F

from quality import data, evaluation
from recovery import windows as w

from .bench import load
from .data import ROOT
from .learning import alignment, capture, distance, expand
from .matrix import OUT, experiment


@torch.no_grad()
def probe(name):
    candidate = experiment(name)
    m, _tok, _cfg = load(candidate, "B")
    lm = m.base_model
    dest = OUT / "probe" / name
    teacher = None
    if name.startswith("E8"):
        from .learning import Distiller

        teacher = Distiller(
            OUT.parent / "train/E3/step-06000", "cuda", "hidden"
        ).teacher
    dev = w.Windows(ROOT, "E2", dev=True)
    for domain in ("math", "code"):
        cases = data._jsonl(ROOT / f"dev/{domain}.jsonl")
        for index, case in enumerate(cases):
            path = dest / f"{domain}-{index}.json"
            if path.exists():
                continue
            batch, _ = w.collate([dev.read(domain, index)])
            ids, labels, pos, defs, active, valid = [x.cuda() for x in batch]
            dyn = ids.ge(w.BASE)
            weight = lm.get_input_embeddings().weight
            head = lm.get_output_embeddings().weight
            embed = F.embedding(ids.masked_fill(dyn, 0), weight)
            table = m.input_encoder(defs, weight, w.PAD)
            embed = torch.where(
                dyn[..., None], table[0, (ids - w.BASE).clamp_min(0)], embed
            )
            extra = {}
            if getattr(lm.model, "uses_consumed_gate", False):
                first = labels[0].ne(-100).nonzero()[0, 0]
                extra = {
                    "consumed_hyper": dyn,
                    "gate_prefill": torch.arange(ids.size(1), device="cuda")[None]
                    <= first,
                }
            result = {"id": case["id"], "domain": domain}
            with ExitStack() as stack:
                if teacher:
                    ix = alignment(ids, valid)[0].nonzero().flatten()
                    states = {}
                    for key in ("hidden", "kv"):
                        states[key] = (
                            stack.enter_context(capture(lm.model, key, ix)),
                            stack.enter_context(
                                capture(teacher.model, key, pos[0, ix])
                            ),
                        )
                    teacher.model(
                        inputs_embeds=F.embedding(
                            expand(batch).cuda(), teacher.get_input_embeddings().weight
                        ),
                        use_cache=False,
                    )
                h = lm.model(
                    inputs_embeds=embed,
                    position_ids=pos,
                    attention_mask=valid,
                    use_cache=False,
                    **extra,
                ).last_hidden_state
            if teacher:
                for key, pair in states.items():
                    result[key] = distance(*pair).item()
                result["positions"] = len(ix)
            dynamic = torch.bmm(h, m.output_encoder(defs, head, w.PAD).transpose(1, 2))
            dynamic.masked_fill_(
                torch.arange(dynamic.size(-1), device="cuda") >= active[..., None],
                -torch.inf,
            )
            logits = torch.cat([F.linear(h, head[: w.BASE]), dynamic], -1)[
                labels != -100
            ].float()
            target = labels[labels != -100]
            best = logits.argmax(-1)
            result.update(
                n=len(target),
                nll=F.cross_entropy(logits, target).item(),
                top1=(best == target).float().mean().item(),
                dynamic=best.ge(w.BASE).float().mean().item(),
                prediction=best.tolist(),
                path=evaluation.fingerprint(
                    [
                        ids.tolist(),
                        pos.tolist(),
                        active.tolist(),
                        defs.tolist(),
                        target.tolist(),
                    ]
                ),
            )
            evaluation.atomic(path, result)
    evaluation.atomic(dest / "done.json", {"n": 256})


if __name__ == "__main__":
    probe(sys.argv[1])
