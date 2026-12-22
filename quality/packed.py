"""Batched, inference-only Zip2Zip++ decode with independent per-request state."""
import torch
from torch.nn import functional as F
from zip2zip_compression import CodebookManager, CompressionConfig

from tokenization.run_model_eval import TrimUpdates


class ActiveBooks(TrimUpdates):
    """Keep native request indices stable while the accelerator batch shrinks.

    The Rust manager has no select operation. A protected pad advances no
    dictionary entries. Only surviving rows reach the encoders and decoder.
    """

    def __init__(self, cfg, batch):
        super().__init__(CodebookManager(CompressionConfig(**cfg)), cfg["max_subtokens"])
        self.pad = cfg["pad_token_id"]
        self.capacity = batch
        self.rows = list(range(batch))

    def select(self, keep):
        self.rows = [self.rows[i] for i in keep]

    def update_codebooks(self, ids):
        if len(self.rows) == self.capacity:
            return super().update_codebooks(ids)
        full = [[self.pad]] * self.capacity
        for slot, tokens in zip(self.rows, ids, strict=True):
            full[slot] = tokens
        values, indices = super().update_codebooks(full)
        return [values[i] for i in self.rows], [indices[i] for i in self.rows]

    def get_subtokens(self, token, index):
        return self.rust.get_subtokens(token, self.rows[index])

    def get_codebooks(self):
        books = self.rust.get_codebooks()
        return [books[i] for i in self.rows]


def select_cache(cache, indices):
    """Select the same rows in every KV layer and in the optional soft gate."""
    cache.reorder_cache(indices)
    if getattr(cache, "gate_history", None) is not None:
        cache.gate_history = cache.gate_history.index_select(0, indices)


def join_cache(cache, incoming, mask, incoming_mask, width):
    """Merge valid left-padded suffixes, consuming the incoming Phi cache."""
    def align(x, dim):
        left = width - x.size(dim)
        if left <= 0:
            return x.narrow(dim, -left, width)
        return F.pad(x, (0, 0) * (x.ndim - dim - 1) + (left, 0))

    for a, b in zip(cache.layers, incoming.layers, strict=True):
        for name in ("keys", "values"):
            x, y = getattr(a, name), getattr(b, name)
            if x.size(2) != mask.size(1) or y.size(2) != incoming_mask.size(1):
                raise ValueError("Refill requires full-length dynamic KV")
            setattr(a, name, torch.cat((align(x, 2), align(y, 2))))
            # Release each copied tensor now to bound the peak for a large refill.
            setattr(b, name, None)
        # Phi's sliding-window layers track mask width separately from the KV.
        if hasattr(a, "cumulative_length"):
            a.cumulative_length = width
    if getattr(cache, "gate_history", None) is not None:
        cache.gate_history = torch.cat((cache.gate_history, incoming.gate_history))
    return torch.cat((align(mask, 1), align(incoming_mask, 1)))


IMPLEMENTATIONS = ("dense", "active", "bucket128")


def dynamic_head(h, outputs, spans, ends, impl, trace=None):
    cap = outputs.size(1)
    width = cap if impl == "dense" else max(ends)
    if impl == "bucket128":
        width = min(cap, (width + 127) // 128 * 128)
    if not width:
        return h.new_full((*h.shape[:2], cap), -torch.inf)
    table = outputs if width == cap else outputs[:, :width]
    joint = torch.bmm(h, table.transpose(-2, -1))
    if trace:
        trace.mark("bmm")
    joint.masked_fill_(spans[:, None, :width] == 0, -torch.inf)
    return joint if width == cap else F.pad(joint, (0, cap - width), value=-torch.inf)


class Packed:
    """Use a single scatter per cache for the entire batch, retaining native shapes."""

    def __init__(self, model, cfg, units, budget, impl="dense", trace=None):
        self.trace = trace
        self.impl = impl
        if impl not in IMPLEMENTATIONS:
            raise ValueError(impl)
        self.ends = [0] * len(units)
        if not units or budget < 1 or not all(units):
            raise ValueError("Expected a nonempty batch of prompts and a positive budget")
        self.model = model
        self.lm = model.base_model
        self.weight = self.lm.get_input_embeddings().weight
        self.head = self.lm.get_output_embeddings()
        self.batch = len(units)
        self.pad = cfg["pad_token_id"]
        self.base = cfg["initial_vocab_size"]
        self.width = cfg["max_subtokens"]
        self.cap = cfg["max_codebook_size"]
        self.rust = ActiveBooks(cfg, self.batch)
        shape = (self.batch, self.cap)
        self.inputs = self.weight.new_zeros((*shape, self.weight.shape[1]))
        self.outputs = self.head.weight.new_zeros((*shape, self.head.weight.shape[1]))
        self.spans = self.weight.new_zeros(shape, dtype=torch.long)
        self.offset = self.spans.new_zeros((self.batch, 1))
        self.batch_base = torch.arange(self.batch, device=self.weight.device)[:, None] * self.cap
        self.position_ids = None
        self.steps_remaining = budget

    def select(self, keep, indices):
        """Drop finished requests between two forwards, preserving slot IDs."""
        if self.impl != "dense" or self.trace:
            self.ends = [self.ends[i] for i in keep]
        self.rust.select(keep)
        self.batch = len(keep)
        self.batch_base = self.batch_base[:self.batch]
        for attr in ("inputs", "outputs", "spans", "offset", "position_ids"):
            setattr(self, attr, getattr(self, attr).index_select(0, indices))

    def append(self, other, cfg, consumed):
        """Attach a newly prefilled group without recomputing the existing KV."""
        self.batch += other.batch
        # The Rust API cannot append managers. Rebuild its small CPU index from
        # committed units only. The encoders' tables are already on the device.
        self.rust = ActiveBooks(cfg, self.batch)
        _, slots = self.rust.update_codebooks(consumed)
        if self.impl != "dense" or self.trace:
            self.ends = [max(row, default=-1) + 1 for row in slots]
        self.batch_base = torch.arange(self.batch, device=self.weight.device)[:, None] * self.cap
        for attr in ("inputs", "outputs", "spans", "offset"):
            setattr(self, attr, torch.cat((getattr(self, attr), getattr(other, attr))))
        self.position_ids = self.offset - 1
        self.steps_remaining = other.steps_remaining

    def _long(self, values):
        return torch.as_tensor(values, dtype=torch.long).to(self.weight.device, non_blocking=True)

    def _install(self, x_ids):
        rows, slots = self.rust.update_codebooks(x_ids)
        if self.trace:
            self.trace.mark("rust", added=sum(map(len, slots)))
        if self.impl != "dense" or self.trace:
            for i, row in enumerate(slots):
                if row:
                    self.ends[i] = max(self.ends[i], max(row) + 1)
        n = max(map(len, slots))
        if n == 0:
            return
        # Rust pads each batch member to the same number of updates. Only actual
        # rows participate in the scatter. No per-sequence GPU indexing or reads.
        source, dest = [], []
        for b, indices in enumerate(slots):
            source.extend(range(b * n, b * n + len(indices)))
            dest.extend(b * self.cap + i for i in indices)
        if self.trace:
            self.trace.mark("metadata")
        src, dst = self._long([source, dest]).unbind()
        updates = self._long(rows).view(self.batch, n, self.width)
        if self.trace:
            self.trace.mark("update_transfer", bytes=8 * (2 * len(source) + updates.numel()), copies=2)
        spans = updates.view(-1, self.width).index_select(0, src).ne(self.pad).sum(-1).clamp_min_(1)
        self.spans.view(-1).index_copy_(0, dst, spans)
        if self.trace:
            self.trace.mark("span_scatter")
        for table, encoder, weight in ((self.inputs, self.model.input_encoder, self.weight),
                                       (self.outputs, self.model.output_encoder, self.head.weight)):
            new = encoder(updates, weight, self.pad).flatten(0, 1)
            if self.trace:
                self.trace.mark("input_encoder" if table is self.inputs else "output_encoder")
            table.flatten(0, 1).index_copy_(0, dst, new.index_select(0, src))
            if self.trace:
                self.trace.mark("scatter")

    @torch.inference_mode()
    def step(self, x_ids, mask, cache, first):
        if self.steps_remaining < 1 or len(x_ids) != self.batch or first != (self.position_ids is None):
            raise ValueError("Invalid batch, prefill flag or generation length")
        self.steps_remaining -= 1
        if self.trace:
            self.trace.begin(first, self.batch)
        self._install(x_ids)
        ids = self._long(x_ids)
        if self.trace:
            self.trace.mark("ids_transfer", bytes=8 * ids.numel(), copies=1)
        valid = mask[:, -ids.size(1):].bool()
        dynamic = ids >= self.base
        slots = (ids - self.base).clamp_min(0)
        lengths = torch.where(dynamic, self.spans.gather(1, slots), 1).masked_fill_(~valid, 0)
        ends = self.offset + lengths.cumsum(-1)
        self.position_ids = (ends - 1).masked_fill_(~valid, 0)
        self.offset = ends[:, -1:]
        direct = F.embedding(ids.masked_fill(dynamic, 0), self.weight)
        extra = F.embedding(self.batch_base + slots, self.inputs.flatten(0, 1))
        embeds = torch.where(dynamic[..., None], extra, direct)
        route = {"consumed_hyper": dynamic} if getattr(self.lm.model, "uses_consumed_gate", False) else {}
        if self.trace:
            self.trace.mark("gather")
        out = self.lm.model(inputs_embeds=embeds, attention_mask=mask, position_ids=self.position_ids,
                            past_key_values=cache, use_cache=True, **route)
        h = out.last_hidden_state[:, -1:]
        if self.trace:
            self.trace.mark("prefill" if first else "decode")
        logits = F.linear(h, self.head.weight, self.head.bias)
        if self.trace:
            self.trace.mark("base_head")
        joint = dynamic_head(h, self.outputs, self.spans, self.ends, self.impl, self.trace)
        full = torch.cat((logits[:, :, :self.base], joint, logits[:, :, self.base:]), dim=-1)
        if self.trace:
            self.trace.mark("mask_cat", ends=self.ends.copy())
            self.trace.check(h, self, joint)
        return full[:, -1], out.past_key_values
