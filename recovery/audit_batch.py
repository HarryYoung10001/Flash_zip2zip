"""Compare saved bench_batch traces with the static baseline. CPU only."""

import argparse
import hashlib
import json
import math
from itertools import zip_longest
from pathlib import Path
from statistics import median


def read(path):
    return json.loads(path.read_text())


def check_block(block, cases):
    """Check one timed call, including the whole refill window when applicable."""
    if not cases or len(block) != len(cases):
        raise ValueError("Incomplete batch")
    elapsed = block[0]["batch_seconds"]
    for r, case in zip(block, cases, strict=True):
        if any(r[k] != case[k] for k in ("id", "task", "prompt_hash", "input_base")):
            raise ValueError(f"Unpaired prompt for {case['id']}")
        if (
            r["batch_id"] != cases[0]["id"]
            or r["batch_size"] != len(cases)
            or r["batch_seconds"] != elapsed
            or not math.isfinite(elapsed)
            or elapsed <= 0
            or not math.isclose(r["seconds"] * len(cases), elapsed)
        ):
            raise ValueError(f"Invalid batch timing for {case['id']}")
        if (
            len(r["emitted_ids"]) != r["output_units"]
            or len(r["expanded_ids"]) != r["output_base"]
            or not isinstance(r["text"], str)
            or not isinstance(r["correct"], bool)
            or (
                case["task"] == "math500"
                and not isinstance(r.get("math_checked"), bool)
            )
        ):
            raise ValueError(f"Incomplete trace for {case['id']}")


def load_task(folder, records):
    cfg = read(folder / "settings.json")
    modes, size, count = cfg["modes"], cfg["batch"], cfg["batches"]
    if modes not in (["static", "compact"], ["static", "compact", "refill"]):
        raise ValueError(f"Unexpected modes in {folder}")
    cases = [r for r in records if r["task"] == cfg["task"]][: size * count]
    frozen = json.dumps(cases, sort_keys=True, ensure_ascii=False).encode()
    if (
        not cases
        or hashlib.sha256(frozen).hexdigest() != cfg["cases"]
        or len({c["id"] for c in cases}) != len(cases)
        or len(list(folder.glob("batch-*.json"))) != count
    ):
        raise ValueError(f"Case fingerprint, IDs or batch count mismatch in {folder}")
    runs = {mode: [] for mode in modes}
    for i in range(count):
        pair = read(folder / f"batch-{i:03d}.json")
        for mode in ("static", "compact"):
            check_block(pair[mode], cases[i * size : (i + 1) * size])
            runs[mode].extend(pair[mode])
    if "refill" in runs:
        runs["refill"] = read(folder / "refill.json")
        check_block(runs["refill"], cases)
    return cfg, runs


def first_diff(a, b):
    """One-based position, counting a missing suffix as a difference."""
    return next((i for i, (x, y) in enumerate(zip_longest(a, b), 1) if x != y), None)


def compare(reference, rows):
    pairs = list(zip(reference, rows, strict=True))
    if any(a["input_units"] != b["input_units"] for a, b in pairs):
        raise ValueError("Input compression differs between modes")

    def agreement(key):
        return sum(a[key] == b[key] for a, b in pairs)

    def score(key):
        gains = sum(not a[key] and b[key] for a, b in pairs)
        losses = sum(a[key] and not b[key] for a, b in pairs)
        return f"{sum(b[key] for b in rows)} / {agreement(key)} / +{gains} −{losses}"

    def divergence(key):
        positions = [first_diff(a[key], b[key]) for a, b in pairs if a[key] != b[key]]
        return (
            f"{min(positions)} / {median(positions):g} / {max(positions)}"
            if positions
            else "—"
        )

    elapsed = math.fsum(r["seconds"] for r in rows)
    speedup = math.fsum(r["seconds"] for r in reference) / elapsed
    checked = (
        score("math_checked") if all(r["task"] == "math500" for r in rows) else "—"
    )
    metrics = (
        f"{len(rows)} | {sum(r['output_units'] for r in rows)} | {elapsed:.2f} | {speedup:.2f}×"
        f" | {agreement('emitted_ids')} | {agreement('expanded_ids')} | {agreement('text')}"
        f" | {score('correct')} | {checked}"
    )
    return metrics, f"{divergence('emitted_ids')} | {divergence('expanded_ids')}"


def examples(reference, rows):
    found = {}
    for a, b in zip(reference, rows, strict=True):
        for key, title in (("correct", "主分"), ("math_checked", "复核")):
            if a.get(key) != b.get(key):
                found.setdefault(title + ("得" if b[key] else "失"), b["id"])
        if (
            a["emitted_ids"] != b["emitted_ids"]
            and a["expanded_ids"] == b["expanded_ids"]
        ):
            found.setdefault("仅单元不同", b["id"])
    return (
        "，".join(
            "、".join(label for label, value in found.items() if value == key)
            + f" `{key}`"
            for key in dict.fromkeys(found.values())
        )
        or "—"
    )


def report(root, records):
    folders = (
        [root]
        if (root / "settings.json").exists()
        else sorted(p.parent for p in root.glob("*/settings.json"))
    )
    if not folders:
        raise ValueError(f"No batch settings under {root}")
    groups = {}
    settings = None
    for folder in folders:
        cfg, runs = load_task(folder, records)
        shared = {
            k: v
            for k, v in cfg.items()
            if k not in {"task", "cases", "batches", "visible"}
        }
        if (settings is not None and settings != shared) or cfg["task"] in groups:
            raise ValueError(f"Incompatible runs in {root}")
        settings = shared
        groups[cfg["task"]] = runs
    if len(groups) > 1:
        groups["合计"] = {
            mode: [r for group in groups.values() for r in group[mode]]
            for mode in settings["modes"]
        }

    lines = [
        f"# {settings['experiment']['name']} 批量推理逐题核对",
        "",
        f"设备 {settings['device']}，批量上限 {settings['batch']}。按冻结题单和提示指纹逐题对齐，以 static 为基准。",
        "单元、展开 ID、文本三列均为整条回答完全一致的题数。主分 `correct` 和 MATH 复核 `math_checked` 列依次为答对题数、判分一致题数、由错转对及由对转错的题数。",
        "用时按每次生成调用计一次，补批的整段窗口只计一次。合计倍速按总用时计算。仅读取保存的输出与判分，未重新推理或评分。",
        "",
        "|任务|方式|题数|生成单元总数|秒|倍速|单元|展开 ID|文本|主分|MATH 复核|",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|",
    ]
    details = [
        "",
        "## 首次分叉",
        "",
        "仅统计对应序列不同的题目，位置从 1 开始，列出最小值、中位数、最大值。前缀完全相同时，取较短序列结束后的第一位。",
        "",
        "|任务|方式|生成单元|展开 ID|示例题号|",
        "|---|---|---|---|---|",
    ]
    for task, runs in groups.items():
        for mode, rows in runs.items():
            scores, divergence = compare(runs["static"], rows)
            lines.append(f"|{task}|{mode}|{scores}|")
            if mode != "static":
                sample = examples(runs["static"], rows) if task != "合计" else "—"
                details.append(f"|{task}|{mode}|{divergence}|{sample}|")
    return "\n".join(lines + details)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="A bench_batch directory or its parent")
    parser.add_argument(
        "--cases", type=Path, default=Path("data/recovery/eval/cases.jsonl")
    )
    args = parser.parse_args()
    with args.cases.open() as handle:
        print(report(args.root, [json.loads(line) for line in handle]))
