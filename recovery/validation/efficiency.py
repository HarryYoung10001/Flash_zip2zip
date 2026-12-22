"""Compare completed main/off journals offline. Only write the report to stdout."""

import argparse
import json
from pathlib import Path

from recovery.eval_data import P0

from . import stats


def show(value, spec=".1%"):
    return "—" if value is None else format(value, spec)


def batch_mode(protocol):
    if protocol is None:
        return "—"
    if protocol["refill_batches"] > 1:
        return f"动态补位（每组至多 {protocol['refill_batches']} 批）"
    return "动态移除" if protocol["compact"] else "静态批量"


def markdown(summaries, tasks=P0):
    yield "## 输出质量与压缩成本"
    yield (
        "节省率按 1 − 总模型单元 / 总展开位置计算。正常完成排除空答、首步结束、截断和高重复。"
        "正确组沿用主评分。最后两列是各类回答对全部自由输出节省量的贡献，两组可能重叠。"
        "缺测或分母为零显示为 —。"
    )
    yield "|组别|任务|正确|数学复核正确|正常完成|正常且正确|参考节省率|全部节省率|正常节省率|正确节省率|截断贡献|高重复贡献|"
    yield "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    for name, summary in summaries.items():
        for task in tasks:
            t = summary["tasks"][task]
            e = t["efficiency"]
            rates = "|".join(
                show(e.get(key, {}).get("saving_rate"))
                for key in ("reference", "output", "completed", "correct")
            )
            yield (
                f"|{name}|{task}|{t['correct']}/{t['n']}|{t.get('math_checked', '—')}|"
                f"{e['completed']['n']}|{e['completed_correct']}|{rates}|"
                f"{show(e['truncated']['saved_share'])}|{show(e['high_repeat']['saved_share'])}|"
            )
    yield (
        "每答对一题的成本含错误回答消耗，时间按各题分摊的生成秒数求和，吞吐包含预填，排除评分。"
        "P95 衡量整组完成时间，普通模式一组一批，跨批补位时一组覆盖整个补位窗口，不能解释为单题延迟。"
        "槽位利用率是实际生成单元占批内计算位置的比例。"
        "静态回放按相同轨迹、输入长度和题号重建批量 32 的分组，只估算槽位占用。"
    )
    yield "|组别|任务|调度|秒/答对|秒/正常答对|单元/正常答对|展开 token/s|题/s|实测槽位利用率|静态回放利用率|整组 P95 秒|峰值分配 MiB|"
    yield "|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    for name, summary in summaries.items():
        for task in tasks:
            t = summary["tasks"][task]
            e = t["efficiency"]
            peak = e.get("peak_allocated_bytes")
            yield (
                f"|{name}|{task}|{batch_mode(summary.get('protocol'))}|"
                f"{show(t['seconds_per_correct'], '.2f')}|"
                f"{show(e['seconds_per_completed_correct'], '.2f')}|"
                f"{show(e['units_per_completed_correct'], '.1f')}|"
                f"{show(e['base_tokens_per_second'], '.1f')}|"
                f"{show(e['requests_per_second'], '.2f')}|"
                f"{show(e.get('slot_utilization'))}|{show(e['static_b32_replay']['utilization'])}|"
                f"{show(e.get('p95_batch_seconds'), '.2f')}|"
                f"{show(peak / 2**20 if peak is not None else None, '.1f')}|"
            )


def collect(candidate, baseline=None, *, compare_batching=False):
    if compare_batching and baseline is None:
        raise ValueError("--compare-batching requires a baseline")
    summaries, settings, records = {}, {}, []
    for label, path in (("候选", candidate), ("对照", baseline)):
        if path is None:
            continue
        info = json.loads((path / "settings.json").read_bytes())
        if info["suite"] not in ("main", "off"):
            raise ValueError("Expected a main or off evaluation directory")
        items = stats.read_rows(path, info["suite"])
        records.append(items)
        settings[label] = info
        name = f"{label} {info['experiment']['name']}/{info['suite']}"
        summaries[name] = stats.summarize(items)
    result = {"summary": summaries, "settings": settings}
    if baseline is not None:
        if settings["候选"]["cases"] != settings["对照"]["cases"]:
            raise ValueError("Different case fingerprints")
        if compare_batching:
            # Isolate scheduling by matching the model, policy, suite and scorers.
            allowed = {"compact", "refill_batches", "rescored_from"}
            a, b = (
                {k: v for k, v in s.items() if k not in allowed}
                for s in settings.values()
            )
            if a != b:
                raise ValueError(
                    "Only batching settings may differ in --compare-batching mode"
                )
        result["paired"] = stats.paired(*records, compare_batching=compare_batching)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("candidate", type=Path)
    p.add_argument("baseline", type=Path, nargs="?")
    p.add_argument(
        "--compare-batching",
        action="store_true",
        help="Allow different scheduling modes for an otherwise identical run",
    )
    p.add_argument("--json", action="store_true")
    args = p.parse_args()
    result = collect(
        args.candidate, args.baseline, compare_batching=args.compare_batching
    )
    if args.json:
        print(json.dumps(result, allow_nan=False, ensure_ascii=False, indent=2))
        return
    print("# 主任务离线评测\n")
    for label, info in result["settings"].items():
        print(f"- {label} {info['experiment']['name']}，位置配置 {info['rope']}。")
    print("\n时间来自原始生成记录。比较加速效果时应在同一设备和负载条件下交替复测。")
    previous = ""
    for line in markdown(result["summary"]):
        if not (line.startswith("|") and previous.startswith("|")):
            print()
        print(line)
        previous = line
    if "paired" in result:
        print("\n### 两组均正常完成的同题输出\n")
        print("|任务|共同题数|候选节省率|对照节省率|差值（百分点）|")
        print("|---|---:|---:|---:|---:|")
        for task in P0:
            pair = result["paired"][task]["common_completed_output"]
            a, b = pair["candidate"], pair["baseline"]
            print(
                f"|{task}|{a['n']}|{show(a['saving_rate'])}|{show(b['saving_rate'])}|"
                f"{show(pair['delta_pp'], '+.2f')}|"
            )


if __name__ == "__main__":
    main()
