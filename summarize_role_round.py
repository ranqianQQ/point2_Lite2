"""Audit and summarize the completed ten-split role-structure experiments."""
import argparse
import hashlib
import json
import math
from dataclasses import asdict
from pathlib import Path
from statistics import mean, stdev

from config import CONFIGS, EPOCHS, ROLE_ENCODINGS, ROOT
from run_role_round import BASELINES, data_manifest, source_manifest
from summarize_extensions import mask_hashes


METRICS = ("test_accuracy", "test_macro_f1")
DATASETS = ("chameleon", "squirrel", "actor")
PAIRS = (("z-role", "clr-role"), ("z-joint", "z-role"),
         ("closure-role", "closure"), ("conditional-closure", "closure-role"),
         ("role-product", "role-pooling"), ("role-difference", "role-product"),
         ("closure-feature", "role-product"), ("role-sum", "role-pooling"),
         ("adaptive-role-aggregation", "role-pooling"))


def canonical_paths(hashes):
    return {name.replace("\\", "/"): value for name, value in hashes.items()}


def load_complete(path, mode, dataset):
    raw = json.loads(path.read_text(encoding="utf-8"))
    if (raw["dataset"], raw["structure_encoding"], raw["max_epochs"], raw["splits"]) != (
            dataset, mode, EPOCHS, list(range(10))):
        raise ValueError(f"Wrong experiment identity in {path}")
    if raw["config"] != asdict(CONFIGS[dataset]):
        raise ValueError(f"Training configuration mismatch in {path}")
    if canonical_paths(raw["data_sha256"]) != canonical_paths(data_manifest(dataset)):
        raise ValueError(f"Raw graph or split file mismatch in {path}")
    records = raw["records"]
    if len(records) != 10:
        return None, len(records)
    for split, (row, expected_hash) in enumerate(zip(records, mask_hashes(dataset))):
        if row["split"] != split or row["seed"] != 42 + split or row["split_hash"] != expected_hash:
            raise ValueError(f"Split or seed mismatch in {path}, row {split}")
        if not 1 <= row["best_epoch"] <= row["epochs"] <= EPOCHS:
            raise ValueError(f"Epoch mismatch in {path}, row {split}")
        if row["epochs"] < EPOCHS and row["epochs"] - row["best_epoch"] != CONFIGS[dataset].patience:
            raise ValueError(f"Early stopping mismatch in {path}, row {split}")
        for metric in (*METRICS, "best_val_accuracy"):
            if not math.isfinite(row[metric]) or not 0 <= row[metric] <= 1:
                raise ValueError(f"Invalid {metric} in {path}, row {split}")
        if row["parameters"] != records[0]["parameters"]:
            raise ValueError(f"Parameter count changed in {path}")
    return records, 10


def average(rows, metric):
    return mean(row[metric] for row in rows) * 100


def measured(rows, metric):
    values = [row[metric] * 100 for row in rows]
    return f"{mean(values):.2f} ± {stdev(values):.2f}"


def deltas(rows, baseline):
    return [average(rows, metric) - average(baseline, metric) for metric in METRICS]


def paired_summary(rows, baseline, metric):
    differences = [100 * (row[metric] - other[metric]) for row, other in zip(rows, baseline)]
    win = sum(x > 1e-6 for x in differences)
    loss = sum(x < -1e-6 for x in differences)
    return f"{mean(differences):+.2f} ± {stdev(differences):.2f} ({win}/{loss}/{10-win-loss})"


def summarize(directory, output):
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if manifest["max_epochs"] != EPOCHS or manifest["splits"] != list(range(10)):
        raise ValueError("Expected the formal run manifest")
    if canonical_paths(manifest["source_sha256"]) != canonical_paths(source_manifest()):
        raise ValueError("Run source digest differs from the local implementation")
    modes = BASELINES + ROLE_ENCODINGS
    runs, progress = {}, {}
    for dataset in DATASETS:
        for mode in modes:
            path = directory / mode / f"{dataset}.json"
            rows, count = load_complete(path, mode, dataset) if path.exists() else (None, 0)
            progress[dataset, mode] = count
            if rows:
                runs[dataset, mode] = rows
    completed_variants = [mode for mode in ROLE_ENCODINGS
                          if all((dataset, mode) in runs for dataset in DATASETS)]
    new_count = sum(progress[dataset, mode] for dataset in DATASETS for mode in ROLE_ENCODINGS)
    base_count = sum(progress[dataset, mode] for dataset in DATASETS for mode in BASELINES)
    expected = 10 * len(DATASETS)
    lines = ["# 角色与闭合结构实验", "",
             f"正式训练已完成 **{len(completed_variants)}/{len(ROLE_ENCODINGS)}** 个完整新变体，"
             f"新变体 {new_count}/{expected * len(ROLE_ENCODINGS)} 次、"
             f"基线 {base_count}/{expected * len(BASELINES)} 次。", "",
             f"运行环境为 Python {manifest['python']}，PyTorch {manifest['torch']}，"
             f"NumPy {manifest['numpy']}，SciPy {manifest['scipy']}，{manifest['gpu']}。", "",
             "每个数值使用固定种子 42–51，原训练配置和验证准确率早停。准确率和 Macro-F1 均为百分数，"
             "标准差使用样本标准差。配对差单位为百分点。显存为每次训练 PyTorch 峰值分配字节换算为 MiB，"
             "包含已加载的图算子。图预处理时间包含读取数据、构建算子和设备传输，同类方法可复用同一份算子。", ""]
    for dataset in DATASETS:
        lines.extend([f"## {dataset}", "",
                      "| 方法 | 划分 | Accuracy | Macro-F1 | 验证 Acc | 参数量 | 训练秒/划分 | 图预处理秒 | 峰值显存 MiB |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for mode in modes:
            count = progress[dataset, mode]
            rows = runs.get((dataset, mode))
            link = f"../{directory.relative_to(ROOT).as_posix()}/{mode}/{dataset}.json"
            if rows is None:
                lines.append(f"| {mode} | {count}/10 | — | — | — | — | — | — | — |")
                continue
            prep = mean(row["graph_preprocessing_seconds"] for row in rows)
            peak = max(row.get("peak_cuda_allocated_bytes", 0) for row in rows) / 1024**2
            lines.append(f"| [{mode}]({link}) | 10/10 | {measured(rows, METRICS[0])} | "
                         f"{measured(rows, METRICS[1])} | {measured(rows, 'best_val_accuracy')} | "
                         f"{rows[0]['parameters']:,} | {mean(row['training_seconds'] for row in rows):.1f} | "
                         f"{prep:.2f} | {peak:.1f} |")
        lines.extend(["", "### 相对四个基线的平均配对差（Accuracy / Macro-F1）", "",
                      "| 方法 | Backbone | Stats | Table-2 | Edge-Joint |", "|---|---:|---:|---:|---:|"])
        for mode in ROLE_ENCODINGS:
            rows = runs.get((dataset, mode))
            if rows is None:
                continue
            cells = []
            for baseline in BASELINES:
                other = runs.get((dataset, baseline))
                cells.append(" / ".join(f"{x:+.2f}" for x in deltas(rows, other)) if other else "—")
            lines.append(f"| {mode} | " + " | ".join(cells) + " |")
        lines.extend(["", "### 单机制配对（差值均值 ± 标准差，胜/负/平）", "",
                      "| 方法对 | Accuracy | Macro-F1 |", "|---|---:|---:|"])
        for left, right in PAIRS:
            a, b = runs.get((dataset, left)), runs.get((dataset, right))
            if a and b:
                lines.append(f"| {left} − {right} | " + " | ".join(paired_summary(a, b, metric) for metric in METRICS) + " |")
        lines.append("")

    lines.extend(["## 跨数据集（三图等权平均）", "",
                  "| 方法 | Accuracy | Macro-F1 | Δ Stats Acc/F1 | Δ Backbone Acc/F1 | 验证 Acc |",
                  "|---|---:|---:|---:|---:|---:|"])
    for mode in modes:
        if not all((dataset, mode) in runs for dataset in DATASETS):
            continue
        values = [mean(average(runs[dataset, mode], metric) for dataset in DATASETS) for metric in METRICS]
        comparisons = []
        for base in ("stats", "backbone"):
            if all((dataset, base) in runs for dataset in DATASETS):
                changes = [mean(deltas(runs[dataset, mode], runs[dataset, base])[i] for dataset in DATASETS)
                           for i in range(2)]
                comparisons.append(" / ".join(f"{x:+.2f}" for x in changes))
            else:
                comparisons.append("—")
        val = mean(average(runs[dataset, mode], "best_val_accuracy") for dataset in DATASETS)
        lines.append(f"| {mode} | {values[0]:.2f} | {values[1]:.2f} | {' | '.join(comparisons)} | {val:.2f} |")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return new_count, base_count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "research/role_round1_results.md")
    args = parser.parse_args()
    counts = summarize(args.directory.resolve(), args.output)
    print(f"Completed new/baseline trainings: {counts[0]}/{counts[1]}")
