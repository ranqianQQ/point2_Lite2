"""Compare Stats and Stats-FiLM on the same ten fixed splits.

Example:
    python summarize_stats_film.py old/chameleon.json new/chameleon.json \
        old/actor.json new/actor.json --output comparison.md
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from statistics import mean, stdev

from scipy.stats import t


METRICS = (("test_accuracy", "Accuracy"), ("test_macro_f1", "Macro-F1"))


def load_result(path: Path, dataset: str, mode: str):
    data = json.loads(path.read_text(encoding="utf-8"))
    if data.get("dataset") != dataset or data.get("structure_encoding") != mode:
        raise ValueError(f"{path}: expected dataset={dataset!r}, encoding={mode!r}")
    rows = {}
    for row in data.get("records", []):
        split = row.get("split")
        if type(split) is not int or split in rows:
            raise ValueError(f"{path}: invalid or duplicate split {split!r}")
        for metric, _ in METRICS:
            value = row.get(metric)
            if (isinstance(value, bool) or not isinstance(value, (float, int))
                    or not math.isfinite(value) or not 0 <= value <= 1):
                raise ValueError(f"{path}: invalid {metric} in split {split}: {value!r}")
        rows[split] = row
    if set(rows) != set(range(10)):
        raise ValueError(f"{path}: expected exactly splits 0–9; found {sorted(rows)}")
    return data, rows


def paired(baseline, variant, dataset):
    base, b_rows = baseline
    film, f_rows = variant
    if base.get("config") != film.get("config") or base.get("max_epochs") != film.get("max_epochs"):
        raise ValueError(f"{dataset}: configuration or maximum epochs differ")
    for split in sorted(b_rows):
        b, f = b_rows[split], f_rows[split]
        if (b.get("seed") is None or b.get("seed") != f.get("seed")
                or not b.get("split_hash") or b["split_hash"] != f.get("split_hash")):
            raise ValueError(f"{dataset}: seed or split hash mismatch at split {split}")
    return [(b_rows[i], f_rows[i]) for i in sorted(b_rows)]


def interval(values):
    center = mean(values)
    sd = stdev(values)
    half = t.ppf(0.975, len(values) - 1) * sd / math.sqrt(len(values))
    return center, sd, center - half, center + half


def report(paths):
    comparisons = {}
    for dataset, old, new in (("chameleon", paths[0], paths[1]), ("actor", paths[2], paths[3])):
        comparisons[dataset] = paired(load_result(old, dataset, "stats"),
                                      load_result(new, dataset, "stats-film"), dataset)
    lines = ["# Stats-FiLM 与 Stats 实验对照", "",
             "十组固定划分的测试指标，表中为均值 ± 样本标准差（%）。",
             "", "| 数据集 | 方法 | Accuracy（%） | Macro-F1（%） |",
             "| --- | --- | ---: | ---: |"]
    for dataset, pairs in comparisons.items():
        for index, mode in ((0, "Stats"), (1, "Stats-FiLM")):
            stats = []
            for metric, _ in METRICS:
                values = [100 * pair[index][metric] for pair in pairs]
                stats.append(f"{mean(values):.2f} ± {stdev(values):.2f}")
            lines.append(f"| {dataset} | {mode} | {stats[0]} | {stats[1]} |")
    lines.extend(["", "配对差值为 Stats-FiLM 减 Stats，单位为百分点；正数代表新方法更高。", "",
                  "| 数据集 | 指标 | 平均差 ± 样本标准差 | 胜 / 负 / 平 | 95% 配对 t 区间 |",
                  "| --- | --- | ---: | ---: | ---: |"])
    for dataset, pairs in comparisons.items():
        for metric, label in METRICS:
            diffs = [(f[metric] - b[metric]) * 100 for b, f in pairs]
            center, sd, low, high = interval(diffs)
            wins = sum(d > 1e-8 for d in diffs)
            losses = sum(d < -1e-8 for d in diffs)
            ties = len(diffs) - wins - losses
            lines.append(f"| {dataset} | {label} | {center:+.2f} ± {sd:.2f} | "
                         f"{wins} / {losses} / {ties} | [{low:+.2f}, {high:+.2f}] |")
    lines.extend(["", "各划分的配对差值（百分点）：", "",
                  "| 数据集 | Split | Seed | Accuracy Δ | Macro-F1 Δ |",
                  "| --- | ---: | ---: | ---: | ---: |"])
    for dataset, pairs in comparisons.items():
        for b, f in pairs:
            acc = (f["test_accuracy"] - b["test_accuracy"]) * 100
            f1 = (f["test_macro_f1"] - b["test_macro_f1"]) * 100
            lines.append(f"| {dataset} | {b['split']} | {b['seed']} | {acc:+.2f} | {f1:+.2f} |")
    lines.extend(["", "配对已检查数据集、模型配置、训练轮次上限、划分哈希与种子。"
                  "固定划分共享同一张图且测试节点可能重叠，t 区间仅供探索，"
                  "不可视作独立样本保证或跨数据集泛化证据。两个数据集同时具有不同图、特征和配置，"
                  "结果差异不能直接归因于网络层数。", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chameleon_stats", type=Path)
    parser.add_argument("chameleon_film", type=Path)
    parser.add_argument("actor_stats", type=Path)
    parser.add_argument("actor_film", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = report((args.chameleon_stats, args.chameleon_film, args.actor_stats, args.actor_film))
    if args.output:
        args.output.write_text(output, encoding="utf-8")
    else:
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8")
        print(output)


if __name__ == "__main__":
    main()
