"""Validate fixed-split runs and report model, intervention and probe comparisons."""
import argparse
import hashlib
import json
import math
import os
from functools import lru_cache
from pathlib import Path
from statistics import mean, stdev

from config import CONFIGS, ROOT
from data import load_masks, read_graph
from summarize_stats_film import METRICS, interval, load_result, paired


MODES = ("backbone", "stats", "peers", "edge-marginal", "edge-triples", "edge-joint",
         "table-1", "table-2", "table-3")
COMPARISONS = (("stats", "backbone"), ("peers", "backbone"), ("peers", "stats"),
               ("edge-joint", "stats"),
               ("edge-joint", "backbone"), ("edge-triples", "edge-marginal"),
               ("edge-joint", "edge-triples"), ("edge-joint", "edge-marginal"),
               ("table-3", "stats"), ("table-3", "backbone"),
               ("table-2", "stats"), ("table-2", "backbone"),
               ("table-2", "table-1"), ("table-3", "table-2"))


def measured(rows, metric):
    scores = [r[metric] * 100 for r in rows]
    return f"{mean(scores):.2f} ± {stdev(scores):.2f}"


def difference(rows, baseline, metric):
    delta = [100 * (r[metric] - b[metric]) for r, b in zip(rows, baseline)]
    center, _, lo, hi = interval(delta)
    wins = sum(x > 1e-6 for x in delta)
    losses = sum(x < -1e-6 for x in delta)
    return f"{center:+.2f} [{lo:+.2f}, {hi:+.2f}] | {wins}/{losses}/{len(delta)-wins-losses}"


@lru_cache(maxsize=None)
def mask_hashes(name):
    # Use the distributed split definitions as an independent check on pairing.
    labels = read_graph(name, ROOT / "data" / CONFIGS[name].graph_file)[1]
    masks = load_masks(name, ROOT / "data", len(labels))
    return [hashlib.sha256(mask.numpy().tobytes()).hexdigest() for mask in masks]


def check_masks(name, rows):
    if [r["split"] for r in rows] != list(range(10)):
        raise ValueError(f"Expected ordered splits 0-9 for {name}")
    for row, expected in zip(rows, mask_hashes(name)):
        if row["split_hash"] != expected:
            raise ValueError(f"Mask mismatch for {name}, split {row['split']}")


def probe_row(data, modes):
    rows = [[r[m] for r in data["records"]] for m in modes]
    metrics = " | ".join(measured(r, "test_accuracy") for r in rows)
    delta = " | ".join(difference(rows[k], rows[k-1], "test_accuracy") for k in (2, 3))
    return f"| {data['dataset']} | {metrics} | {delta} |"


def summarize(paths, probe, output):
    def link(path):
        return Path(os.path.relpath(path, output.parent)).as_posix()
    runs = {}
    for path in paths:
        raw = json.loads(path.read_text(encoding="utf-8"))
        name, mode = raw["dataset"], raw["structure_encoding"]
        data = runs.setdefault(name, {})
        if mode not in MODES or mode in data:
            raise ValueError(f"Unexpected or duplicate mode {mode} for {name}")
        result = load_result(path, name, mode)
        rows = [result[1][i] for i in range(10)]
        if data:
            paired(next(iter(data.values()))[0], result, name)
        else:
            check_masks(name, rows)
        if any(r["seed"] != 42 + r["split"] or not math.isfinite(r["best_val_accuracy"])
               or not 1 <= r["best_epoch"] <= r["epochs"] <= raw["max_epochs"] for r in rows):
            raise ValueError(f"Invalid seed, epochs or score in {path}")
        data[mode] = result, rows, path

    lines = ["# 共边扩展实验记录", "",
             "每行汇总十个固定划分。准确率与 Macro-F1 为百分数的均值 ± 样本标准差。"
             "按验证准确率选最早的最佳轮次。方法名链接至逐划分记录。"
             "每个数据集均核对本地掩码哈希、模型配置、种子和轮次上限。", "",
             "差值按左减右计算，单位为百分点。方括号是配对差值的探索性 95% t 区间。"
             "划分共享同一张图，测试节点有重叠，且做了多项比较，区间不能作为独立重复试验的显著性证据。"
             "用时为单划分均值，历史与本次作业的并发、保存选项不同，用时只作运行预算参考。"]
    for name, data in runs.items():
        lines.extend(["", f"## {name}", "",
                      "| 结构分支 | 参数量 | 最佳验证准确率 | 测试准确率 | 测试 Macro-F1 | 秒 |",
                      "|---|---:|---:|---:|---:|---:|"])
        for mode in MODES:
            if mode not in data:
                continue
            _, rows, path = data[mode]
            lines.append(f"| [{mode}]({link(path)}) | {rows[0]['parameters']:,} | "
                         f"{measured(rows, 'best_val_accuracy')} | {measured(rows, 'test_accuracy')} | "
                         f"{measured(rows, 'test_macro_f1')} | {mean(r['training_seconds'] for r in rows):.1f} |")
        lines.extend(["", "| 配对 | 准确率差 | 胜/负/平 | Macro-F1 差 | 胜/负/平 |", "|---|---:|---:|---:|---:|"])
        for left, right in COMPARISONS:
            if left not in data or right not in data:
                continue
            rows, baseline = data[left][1], data[right][1]
            values = " | ".join(difference(rows, baseline, m) for m, _ in METRICS)
            lines.append(f"| {left} − {right} | {values} |")
        interventions = []
        for mode, (_, rows, _) in data.items():
            for control in rows[0].get("interventions", {}):
                alt = [r["interventions"][control] for r in rows]
                count = sum(r["changed_predictions"] for r in alt)
                size = sum(r["test_size"] for r in alt)
                tv = mean(r["mean_probability_tv"] for r in alt)
                delta = mean(100 * (a["test_accuracy"] - b["test_accuracy"]) for a, b in zip(alt, rows))
                interventions.append(f"| {mode} → {control} | {count}/{size} | {tv:.6f} | {delta:+.3f} |")
        if interventions:
            lines.extend(["", "同一最佳模型切换输入的结果。TV 为测试节点类别概率的平均总变差距离。"
                          "下列差值是切换后减切换前，预测数按测试记录计算。", "",
                          "| 干预 | 改变预测 | 平均 TV | 准确率差 |", "|---|---:|---:|---:|", *interventions])
    if probe:
        info = json.loads(probe.read_text(encoding="utf-8"))
        lines.extend(["", "## 仅用结构的岭回归", "",
                      f"[原始记录]({link(probe)})中的各读出只在训练集上拟合，验证集选择正则系数。"
                      "root 只看根度分组，三个 table 读出依次保留一元、二元、三元及以下项，不输入根属性。", "",
                      "| 数据集 | root 准确率 | 一元 | 至二元 | 至三元 | 二元 − 一元 | 胜/负/平 | 三元 − 二元 | 胜/负/平 |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for data in info["datasets"]:
            check_masks(data["dataset"], data["records"])
            lines.append(probe_row(data, ("root", "table-1", "table-2", "table-3")))
        if all("orbit" in d["widths"] for d in info["datasets"]):
            lines.extend(["", "使用相同度分组，将原 27 类关系的条件分布作为 108 维输入。"
                          "右侧对照依次加入 table 的各阶信息。", "",
                          "| 数据集 | 仅轨道 | 轨道 + 一元 | 轨道 + 至二元 | 轨道 + 至三元 | 二元 − 一元 | 胜/负/平 | 三元 − 二元 | 胜/负/平 |",
                          "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
            for data in info["datasets"]:
                lines.append(probe_row(data, ("orbit", "orbit+1", "orbit+2", "orbit+3")))
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+")
    parser.add_argument("--probe", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summarize(args.paths, args.probe, args.output)
