"""Opt-in generation policies. No references, test cases or training labels are used here."""

from dataclasses import asdict, dataclass

from .answer_stop import find_stop


@dataclass(frozen=True)
class Options:
    phi_weight: float = 0.
    phi_rope: bool = False
    stop_math: bool = False
    code_prefix: bool = False
    dynamic_bonus: float = 0.

    def __post_init__(self):
        if not 0 <= self.dynamic_bonus <= 10:
            raise ValueError("Expected a finite dynamic bonus between 0 and 10")
        if not 0 <= self.phi_weight <= 1:
            raise ValueError("Expected phi_weight in [0,1]")

    @classmethod
    def parse(cls, args):
        return cls(**{k: getattr(args, k, v) for k, v in asdict(cls()).items()})

    def flags(self):
        result = []
        for key, value in asdict(self).items():
            if value:
                result.append("--" + key.replace("_", "-"))
                if not isinstance(value, bool):
                    result.append(str(value))
        return result

    def configure(self, model, source):
        if self.phi_weight:
            from .blend import blend_backbone
            blend_backbone(model, source, self.phi_weight)
        if self.phi_rope:
            from transformers import AutoConfig
            from transformers.models.phi3.modeling_phi3 import Phi3RotaryEmbedding
            cfg = AutoConfig.from_pretrained(source, local_files_only=True, trust_remote_code=False)
            base = model.base_model
            for key in ("hidden_size", "num_attention_heads", "rope_theta", "original_max_position_embeddings"):
                if getattr(cfg, key) != getattr(base.config, key):
                    raise ValueError(f"Phi and Zip2Zip++ differ on {key}")
            if cfg.rope_scaling.get("rope_type", cfg.rope_scaling.get("type")) != "longrope":
                raise ValueError("Expected Phi LongRoPE")
            base.config.rope_scaling = cfg.rope_scaling
            device = base.get_input_embeddings().weight.device
            base.model.rotary_emb = Phi3RotaryEmbedding(base.config, device=device).eval()


def add_flags(parser):
    parser.add_argument("--dynamic-bonus", type=float, default=0., help="Logit bonus for available dynamic units")
    parser.add_argument("--phi-weight", type=float, default=0.)
    parser.add_argument("--phi-rope", action="store_true")
    parser.add_argument("--stop-math", action="store_true", help="Stop after a complete numeric box or hash line")
    parser.add_argument("--code-prefix", action="store_true", help="Prefill a Python opening fence for code")


def assistant_prefix(sample, options):
    if options.code_prefix and sample["task"] in {"mbpp", "humaneval", "leetcode", "code"}:
        return "```python\n"
    return ""


class MathStop:
    """Decode only at possible marker ends. The returned index is in rendered text."""
    def __init__(self, tok, *, final_line=False):
        self.tok = tok
        self.boundary = {}
        self.final_line = final_line

    def check(self, span, ids, budget):
        for token in span:
            if token not in self.boundary:
                piece = self.tok.decode([token], skip_special_tokens=True, clean_up_tokenization_spaces=False)
                self.boundary[token] = "}" in piece or "\n" in piece
            if self.boundary[token]:
                text = self.tok.decode(ids[:budget], skip_special_tokens=True, clean_up_tokenization_spaces=False)
                return find_stop(text, final_line=self.final_line)
        return None
