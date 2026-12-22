"""Audit unmodified documents in homogeneous, source-specific 4096-ID windows."""

import ast
import json
import os
import warnings
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import batched
from pathlib import Path

from tokenizers import Tokenizer
from zip2zip_compression import LZWCompressor

from quality.continuation_corpus import records
from runtime.request_state_setup import DEFAULT_MODEL_DIR

STACK = "devngho/the-stack-llm-annotations-v2"


def measure(batch):
    tok = Tokenizer.from_file(str(DEFAULT_MODEL_DIR / "tokenizer.json"))
    cfg = json.loads((DEFAULT_MODEL_DIR / "zip2zip_config.json").read_text())["compression"]
    codec = LZWCompressor(**cfg, pad_token_id=32000)
    stats = defaultdict(Counter)
    buffers = defaultdict(list)
    for source, doc in batch:
        c = stats[source]
        c["documents"] += 1
        if source == STACK:
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", SyntaxWarning)
                    tree = ast.parse(doc)
                c["python_parse"] += 1
                c["python_function"] += int(
                    any(isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) for node in ast.walk(tree))
                )
            except (SyntaxError, ValueError, RecursionError, MemoryError):
                pass
        buf = buffers[source]
        buf.extend([1, *tok.encode(doc, add_special_tokens=False).ids, 32000])
        while len(buf) >= 4096:
            n = len(codec.encode(buf[:4096])[0])
            del buf[:4096]
            c["windows"] += 1
            c["underfilled"] += int(n <= 2048)
            c["units"] += n
        c["tail_ids"] = len(buf)
    return stats


def languages():
    import onnxruntime as ort
    from magika import Magika

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1

    class SingleThread(Magika):
        def _init_onnx_session(self):
            return ort.InferenceSession(self._model_path, opts, providers=["CPUExecutionProvider"])

    model = SingleThread()
    counts = Counter()
    for source, doc in records("z2z1b", ["source", "text"], False):
        if source == STACK:
            counts[model.identify_bytes(doc.encode()).output.label.value] += 1
    return counts


def main():
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    summary = defaultdict(Counter)
    with ProcessPoolExecutor(13) as pool:
        labels = pool.submit(languages)
        for batch in pool.map(measure, batched(records("z2z1b", ["source", "text"], False), 4096)):
            for source, counts in batch.items():
                summary[source].update(counts)
        results = {"sources": summary, "stack_languages": labels.result()}
    dest = Path("outputs/recovery/audit.json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(results, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
