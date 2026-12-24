"""Combine both free-generation suites with the two controlled decode probes."""

import argparse
from pathlib import Path
from statistics import median

from quality import evaluation
from recovery import decode_options as opts
from recovery.audit_batch import read
from recovery.bench_fixed_decode import TASKS, summary
from recovery.bench_gsm64 import ROOT
from recovery.decode_matrix import fingerprint
from recovery.joint_report import monitor
from recovery.longrope.matrix import resolve
from recovery.setup import sha256


def probes(folder, code, torch_version, driver):
    data = {}
    for stem in ("check", "fixed"):
        watch = monitor(folder / f"watch-{stem}")
        p = data[stem] = read(folder / f"{stem}.json")
        modes = {
            key: list(mode)
            for key, mode in opts.MODES.items()
            if stem == "fixed" or mode[0] == "E3"
        }
        if (
            not p["complete"]
            or p["rounds"] != 3
            or len(p["runs"]) != 3
            or p["modes"] != modes
            or any(r.keys() != modes.keys() for r in p["runs"])
            or watch["uuid"] != p["gpu"]
            or watch["driver"] != driver
            or p["torch"] != torch_version
            or p["checkpoint"] != sha256(resolve(ROOT, "E3").path / "verified.json")
            or (p["precision"], p["backend"], p["rope"]) != ("bf16", "sdpa", "C")
        ):
            raise ValueError(f"Incomplete or incompatible {stem} probe")
        for name, digest in p["code"].items():
            if digest != code.get(
                "recovery/" + name, sha256(Path(__file__).with_name(name))
            ):
                raise ValueError(f"Probe source changed for {name}")
        for row in p["runs"]:
            for key, trial in row.items():
                calls = (
                    p["steps"] * len(p["cases"])
                    if stem == "check"
                    else sum(trial[t]["steps"] - 1 for t in TASKS)
                )
                replays = calls if key.endswith("1") else 0
                rt = trial["runtime"]
                if (rt["decode_calls"], rt["graph_calls"], rt["graph_replays"]) != (
                    calls,
                    replays,
                    64 * replays,
                ):
                    raise ValueError(f"Incomplete {stem} graph coverage for {key}")
    check, fixed = data["check"], data["fixed"]
    if (
        check["steps"] != 48
        or set(check["cases"]) != {"math500", "mbpp", "gsm8k"}
        or fixed["summary"] != summary(fixed["runs"])
        or any(
            len(fixed["samples"][t]["ids"]) != 32
            or fixed["samples"][t]["base_ids_per_request"] != n
            for t, n in TASKS.items()
        )
    ):
        raise ValueError("Unexpected probe workload or stale summary")
    return check, fixed


def combine(prefix, main, check, fixed):
    # Same text is forced on each task. Sum the three synchronized durations
    # before taking the per-round ratio. Never pool B1 and B32 requests.
    seconds = [
        {k: sum(row[k][t]["seconds"] for t in TASKS) for k in opts.MODES}
        for row in fixed["runs"]
    ]
    result = {}
    for key, (name, graph, impl) in opts.MODES.items():
        single, batch = prefix["summary"][key], main["summary"][key]
        phi = "A" + key[1]
        mismatches = None
        if name == "E3":
            mismatches = sum(
                t["comparisons"][key]["argmax_changed"] for t in check["cases"].values()
            )
        result[key] = {
            "model": name,
            "graph": graph,
            "lora_impl": impl,
            "matched": single["equivalent"] and batch["equivalent"] and not mismatches,
            "replay_argmax_changes": mismatches,
            "fixed_seconds": median(r[key] for r in seconds),
            "fixed_vs_phi": median(r[phi] / r[key] for r in seconds),
            "prefix_seconds": single["seconds"]["median"],
            "main_seconds": batch["seconds"]["median"],
            "prefix_vs_phi": 1.0 if phi == key else single["speedups"][phi]["median"],
            "main_vs_phi": 1.0 if phi == key else batch["speedups"][phi]["median"],
            "prefix_correct": single["correct"]["median"],
            "main_score": batch.get("score", {}).get("median"),
            "main_cost_s": (batch.get("cost_s") or {}).get("median"),
        }
    return result


def markdown(result, pilot):
    suite = "pilot" if pilot else "full"
    yield "# 解码优化汇总" + (" · 仅小样本验证" if pilot else " · 三轮")
    yield ""
    yield "加速比为同轮同图设置的 Phi 耗时除以候选耗时，取中位数。固定文本合计三批 96 条，包含预填。两组自由生成各自汇总。"
    yield "一致要求两组逐题输出、停止和判分均与各自原版相同且跨轮稳定。E3 还检查固定轨迹中的有效选词。实验项保留实测分数。"
    yield ""
    yield "|配置|实现|前缀秒|前缀加速比|前缀答对|静态秒|静态加速比|综合分|秒/正常答对|固定文本秒|固定文本加速比|回放选词变化|核对|"
    yield "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|"
    for key, v in result.items():
        score, cost = v["main_score"], v["main_cost_s"]
        score = "—" if score is None else f"{score:.3f}"
        cost = "—" if cost is None else f"{cost:.3f}"
        changes = v["replay_argmax_changes"]
        yield (
            f"|{key}|{v['model']} {v['graph']} {v['lora_impl']}|{v['prefix_seconds']:.2f}|"
            f"{v['prefix_vs_phi']:.3f}×|{v['prefix_correct']}|{v['main_seconds']:.2f}|"
            f"{v['main_vs_phi']:.3f}×|{score}|{cost}|{v['fixed_seconds']:.3f}|{v['fixed_vs_phi']:.3f}×|"
            f"{'—' if changes is None else changes}|{'一致' if v['matched'] else '实验'}|"
        )
    yield ""
    yield f"[单请求分项与配对范围]({suite}/prefix.md) · [静态批量分项与配对范围]({suite}/main.md) · [固定文本](probes/fixed.json) · [固定轨迹](probes/check.json)"


def run(root, pilot=False):
    suite = root / ("pilot" if pilot else "full")
    prefix, main = [read(suite / f"{s}.json") for s in ("prefix", "main")]
    code = fingerprint()
    first = prefix["rounds"][0]["monitors"][0]
    for name, report in (("prefix", prefix), ("main", main)):
        if (
            report["pilot"] != pilot
            or report["suite"] != name
            or len(report["rounds"]) != (1 if pilot else 3)
        ):
            raise ValueError("Expected both complete validated suites")
        for row in report["rounds"]:
            for m in row["monitors"]:
                if (m["code"], m["torch"], m["driver"]) != (
                    code,
                    first["torch"],
                    first["driver"],
                ):
                    raise ValueError("Inconsistent measurements")
    check, fixed = probes(root / "probes", code, first["torch"], first["driver"])
    result = combine(prefix, main, check, fixed)
    target = root / ("pilot-summary" if pilot else "summary")
    evaluation.atomic(target.with_suffix(".json"), {"pilot": pilot, "results": result})
    tmp = target.with_suffix(".tmp")
    tmp.write_text("\n".join(markdown(result, pilot)) + "\n")
    tmp.replace(target.with_suffix(".md"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    run(args.root, args.pilot)
