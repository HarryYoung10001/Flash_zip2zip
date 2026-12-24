"""Scoped inference optimizations for the pinned Phi-3.5 decoder.

Only the single-unit steps following prefill are optimized. Each context owns
one model, CUDA stream and set of captures; neither training code nor classes
on disk are modified. The model must not be used concurrently.
"""

from collections import Counter
from contextlib import ExitStack, contextmanager
from time import perf_counter
from weakref import ref

import torch
from torch.nn import functional as F
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.models.phi3.modeling_phi3 import apply_rotary_pos_emb

from recovery.decode_options import GRAPHS, KERNEL_IMPLS, LORA_IMPLS
from recovery.model import PROJECTIONS, RANK, SHARED, Projection


def _replace_forward(stack, module, forward):
    """Restore exactly the old instance override or the class descriptor."""
    if "forward" in vars(module):
        stack.callback(setattr, module, "forward", module.forward)
    else:
        stack.callback(delattr, module, "forward")
    module.forward = forward


class _Segment:
    """Capture only fixed-shape operations. All other state lives outside the graph."""

    def __init__(self, fn, *args):
        self.args = tuple(t.clone() for t in args)
        self.graph = torch.cuda.CUDAGraph()
        # Includes specialization of Triton kernels outside stream capture.
        fn(*self.args)
        self.graph.capture_begin()
        try:
            self.output = fn(*self.args)
        finally:
            self.graph.capture_end()

    def __call__(self, *args):
        for buf, src in zip(self.args, args, strict=True):
            if (
                src.shape != buf.shape
                or src.dtype != buf.dtype
                or src.device != buf.device
            ):
                raise ValueError("Unexpected graph input shape, dtype or device")
            buf.copy_(src)
        self.graph.replay()
        return self.output


class _Layer:
    """Phi-3.5 with dynamic SDPA and KV between two replayed segments."""

    def __init__(self, runtime, layer, index):
        self.runtime = runtime
        self.native = layer.forward
        self.layer = layer
        self.attn = layer.self_attn
        self.index = index
        self.captures = {}

    def before(self, x, cos, sin):
        a = self.attn
        packed = a.qkv_proj(self.layer.input_layernorm(x))
        q, k, v = (
            t.view(*x.shape[:2], -1, a.head_dim).transpose(1, 2)
            for t in packed.chunk(3, dim=-1)
        )
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        return q, k, v

    def after(self, x, context):
        out = self.attn.o_proj(context.reshape(*x.shape[:2], -1).contiguous())
        residual = x + self.layer.resid_attn_dropout(out)
        y = self.layer.mlp(self.layer.post_attention_layernorm(residual))
        return residual + self.layer.resid_mlp_dropout(y)

    def __call__(self, hidden_states, **kwargs):
        x = hidden_states
        rt = self.runtime
        cache = kwargs.get("past_key_values")
        if self.index == 0:
            rt._begin(x, cache)
        if not rt.replaying:
            return self.native(x, **kwargs)

        width = x.shape[0]
        pair = self.captures.get(width)
        cos, sin = kwargs["position_embeddings"]
        if pair is None:
            with rt._capture():
                pre = _Segment(self.before, x, cos, sin)
        else:
            pre, post = pair
        q, k, v = pre(x, cos, sin)
        a = self.attn
        k, v = cache.update(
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
        if pair is None:
            with rt._capture():
                post = _Segment(self.after, x, context)
            self.captures[width] = pre, post
        out = post(x, context)
        rt.replays += 2
        return out


def _projection(runtime, proj, kernel):
    """Use one query-local mask in every layer, with independent A/B weights."""
    a, b = proj.a, proj.b
    g = proj.groups
    mat = b[0] if g == 1 else b.transpose(1, 2)
    frozen, native = proj.frozen, proj.forward
    ordered = runtime.lora_impl == "skip24_ordered"
    skip = ordered or runtime.lora_impl == "skip24"

    def forward(x):
        gate = runtime.gate
        if gate is None:
            return native(x)
        y = frozen(x)
        if kernel is not None:
            return kernel(x, a, b, y, gate, skip=skip, preserve_order=ordered)
        z = F.linear(x, a).unflatten(-1, (g, RANK))
        z.mul_(gate)
        if g == 1:
            return y + F.linear(z.squeeze(-2), mat)
        flat = z.reshape(-1, g, RANK).transpose(0, 1)
        return y + torch.bmm(flat, mat).transpose(0, 1).reshape_as(y)

    return forward


class DecodeRuntime:
    """Warm up every batch width inside the context before start_measurement()."""

    def __init__(self, model, name, graph="off", lora_impl="native"):
        if graph not in GRAPHS or lora_impl not in LORA_IMPLS:
            raise ValueError("Unknown graph or LoRA mode")
        if name not in ("R0", "R2", "E3"):
            raise ValueError("Expected R0, R2 or E3")
        if lora_impl != "native" and name != "E3":
            raise ValueError("LoRA optimizations require E3")
        lm = model if name == "R0" else model.base_model
        self.decoder = lm.model
        self.name, self.graph, self.lora_impl = name, graph, lora_impl
        self._stack = None
        self._used = False
        self._measuring = False
        self._forced_prefill = False
        self._previous = None
        self._stream = None
        self._route = None
        self.gate = self._shared = None
        self._buffers = {}
        self._widths = set()
        self.capture_s = 0.0
        self.replaying = False
        self._reset_counts()

    def _reset_counts(self):
        self.prefills = self.replays = 0
        self._counts = Counter()

    def _configure_gate(self, stack):
        decoder = self.decoder
        if self.name != "E3":
            if getattr(decoder, "uses_consumed_gate", False):
                raise ValueError("Unexpected routed backbone for this arm")
            return
        if (
            not getattr(decoder, "uses_consumed_gate", False)
            or hasattr(decoder, "context_gate")
            or decoder.route_scale != 1
            or decoder.route_phase != "both"
        ):
            raise ValueError("Expected E3 hard routing without ablations")
        kernel = None
        if self.lora_impl in KERNEL_IMPLS:
            from recovery.lora_kernels import apply

            kernel = apply
        for layer in decoder.layers:
            for path, groups in PROJECTIONS.items():
                proj = layer.get_submodule(path)
                if (
                    not isinstance(proj, Projection)
                    or (proj.groups, proj.rank, proj.shared) != (groups, RANK, SHARED)
                    or proj.special != "all"
                    or proj.route is None
                    or (self._route is not None and proj.route is not self._route)
                ):
                    raise ValueError(
                        "Expected E3 rank-32 projections with a shared input gate"
                    )
                self._route = proj.route
                if self.lora_impl != "native":
                    _replace_forward(stack, proj, _projection(self, proj, kernel))
        if self.lora_impl == "reuse":
            self._shared = torch.arange(RANK, device=self.device) < SHARED

    def __enter__(self):
        if self._used or hasattr(self.decoder, "_decode_runtime"):
            raise RuntimeError("Use one fresh runtime per model and measurement")
        self._used = True
        model = self.decoder
        weight = model.embed_tokens.weight
        self.device, self.dtype = weight.device, weight.dtype
        if model.training:
            raise ValueError("DecodeRuntime is inference-only; call eval() first")
        if (self.graph == "segmented" or self.lora_impl in KERNEL_IMPLS) and (
            self.device.type != "cuda" or self.dtype != torch.bfloat16
        ):
            raise ValueError("Graphs and Triton paths require CUDA BF16")
        if self.graph == "segmented" and (
            model.config._attn_implementation != "sdpa"
            or any(layer.self_attn.num_key_value_groups != 1 for layer in model.layers)
        ):
            raise ValueError("Segmented graphs require ungrouped Phi-3.5 SDPA")

        with ExitStack() as stack:
            model._decode_runtime = self
            stack.callback(delattr, model, "_decode_runtime")
            stack.enter_context(torch.inference_mode())
            if self.device.type == "cuda":
                original = torch.cuda.current_stream(self.device)
                stream = self._stream = torch.cuda.Stream(device=self.device)
                stream.wait_stream(original)
                stack.enter_context(torch.cuda.stream(stream))
                stack.callback(original.wait_stream, stream)
            self._configure_gate(stack)
            for i, layer in enumerate(model.layers):
                # The first layer sees the real consumed-input gate after routing.
                if i == 0 or self.graph == "segmented":
                    _replace_forward(stack, layer, _Layer(self, layer, i))
            self._stack = stack.pop_all()
        return self

    def __exit__(self, *exc):
        try:
            return self._stack.__exit__(*exc)
        finally:
            self._stack = self._stream = None
            self.gate = self._shared = None
            self._buffers.clear()

    @contextmanager
    def prefill(self):
        """Mark a prompt suffix that might consist of one unit with existing KV."""
        previous = self._forced_prefill
        self._forced_prefill = True
        try:
            yield
        finally:
            self._forced_prefill = previous

    @contextmanager
    def _capture(self):
        if self._measuring:
            raise RuntimeError("Decode width was not warmed up before measurement")
        # During capture native E3 layers must also read the same stable storage.
        route = self._route if self.lora_impl == "native" else None
        token = route.set(self.gate) if route is not None else None
        t0 = perf_counter()
        try:
            yield
        finally:
            self.capture_s += perf_counter() - t0
            if route is not None:
                route.reset(token)

    def _begin(self, x, cache):
        if (
            self._stream is not None
            and torch.cuda.current_stream(self.device) != self._stream
        ):
            raise RuntimeError("DecodeRuntime cannot move between CUDA streams")
        self.gate = None
        self.replaying = False
        # The ungated Zip model leaves prefix_prefill set throughout a request.
        restored = getattr(cache, "prefix_prefill", False)
        if restored:
            restored = self._previous is None or self._previous() is not cache
            self._previous = ref(cache)
        if (
            self._forced_prefill
            or x.shape[1] != 1
            or cache is None
            or restored
            or not cache.get_seq_length(0)
        ):
            self.prefills += 1
            return
        width = x.shape[0]
        self.replaying = self.graph == "segmented"
        if self.replaying and width not in self._widths:
            if self._measuring:
                raise RuntimeError("Decode width was not warmed up before measurement")
            self._widths.add(width)
        self._counts[width] += 1
        if self._route is None or (not self.replaying and self.lora_impl == "native"):
            return
        mask = self._route.get()
        if mask is None or mask.shape != (width, 1) or mask.dtype != torch.bool:
            raise ValueError("Expected a boolean consumed-unit gate for each row")
        if self.lora_impl == "reuse":
            mask = (mask[..., None, None] | self._shared).to(self.dtype)
        if self.replaying:
            # Captured kernels reference this storage. Always refresh it, even
            # when the producer writes the current gate into the same tensor.
            if width not in self._buffers:
                self._buffers[width] = torch.empty_like(
                    mask, memory_format=torch.contiguous_format
                )
            self.gate = self._buffers[width].copy_(mask)
        else:
            self.gate = mask.contiguous()

    def start_measurement(self):
        if self._stack is None or self._measuring:
            raise RuntimeError("Measurement must start once inside DecodeRuntime")
        if self.graph == "segmented" and (
            not self._widths
            or any(
                self._widths != layer.forward.captures.keys()
                for layer in self.decoder.layers
            )
        ):
            raise RuntimeError("Warm up all decoder layers before measurement")
        if self._stream is not None:
            self._stream.synchronize()
        self._measuring = True
        self._reset_counts()

    def stats(self):
        calls = self._counts.total()
        graph_calls, remainder = divmod(self.replays, 2 * len(self.decoder.layers))
        if remainder or (self.graph == "segmented" and graph_calls != calls):
            raise RuntimeError("Incomplete graph coverage")
        return {
            "graph": self.graph,
            "lora_impl": self.lora_impl,
            "prefill_calls": self.prefills,
            "decode_calls": calls,
            "graph_calls": graph_calls,
            "graph_replays": self.replays,
            "graph_coverage": graph_calls / calls if calls else 0.0,
            "capture_s": self.capture_s,
            "graph_widths": sorted(self._widths),
            "decode_by_width": {str(k): v for k, v in self._counts.items()},
            "lora_calls": calls if self.lora_impl != "native" else 0,
        }
