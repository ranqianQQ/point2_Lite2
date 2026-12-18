"""Summarize the round-2 structure experiments on fixed ten-split runs."""
import argparse
import json
import math
from dataclasses import asdict
from pathlib import Path
from statistics import mean, stdev

from config import CONFIGS, EPOCHS, ROOT, STRUCTURE_V2_ENCODINGS
from run_structure_round2 import (BASELINES, DATASETS, MODES, data_manifest,
                                  source_manifest)
from summarize_extensions import mask_hashes


METRICS = ("test_accuracy", "test_macro_f1")


def canonical(hashes):
    return {name.replace("\\", "/"): value for name, value in hashes.items()}


def load_complete(path, mode, dataset):
    raw = json.loads(path.read_text(encoding="utf-8"))
    if (raw["dataset"], raw["structure_encoding"], raw["max_epochs"], raw["splits"]) != (
            dataset, mode, EPOCHS, list(range(10))):
        raise ValueError(f"Wrong experiment identity in {path}")
    if raw["config"] != asdict(CONFIGS[dataset]):
        raise ValueError(f"Training configuration mismatch in {path}")
    if canonical(raw["data_sha256"]) != canonical(data_manifest(dataset)):
        raise ValueError(f"Raw graph or split file mismatch in {path}")
    records = raw["records"]
    if len(records) != 10:
        return None, len(records)
    for split, (row, expected) in enumerate(zip(records, mask_hashes(dataset))):
        if row["split"] != split or row["seed"] != 42 + split or row["split_hash"] != expected:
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
    return f"{mean(differences):+.2f} ± {stdev(differences):.2f} ({win}/{loss}/{10 - win - loss})"


def summarize(directory, output):
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if manifest["max_epochs"] != EPOCHS or manifest["splits"] != list(range(10)):
        raise ValueError("Expected the formal run manifest")
    if canonical(manifest["source_sha256"]) != canonical(source_manifest()):
        raise ValueError("Run source digest differs from the local implementation")
    runs, progress = {}, {}
    for dataset in DATASETS:
        for mode in MODES:
            path = directory / mode / f"{dataset}.json"
            rows, count = load_complete(path, mode, dataset) if path.exists() else (None, 0)
            progress[dataset, mode] = count
            if rows:
                runs[dataset, mode] = rows
    completed = [mode for mode in STRUCTURE_V2_ENCODINGS if all((d, mode) in runs for d in DATASETS)]
    new_count = sum(progress[d, m] for d in DATASETS for m in STRUCTURE_V2_ENCODINGS)
    base_count = sum(progress[d, m] for d in DATASETS for m in BASELINES)
    expected = 10 * len(DATASETS)
    lines = ["# 第二轮结构分支实验（方向感知与结构角色图）", "",
             f"正式训练已完成 **{len(completed)}/{len(STRUCTURE_V2_ENCODINGS)}** 个完整新变体，"
             f"新变体 {new_count}/{expected * len(STRUCTURE_V2_ENCODINGS)} 次、"
             f"基线 {base_count}/{expected * len(BASELINES)} 次。", "",
             f"运行环境为 Python {manifest['python']}，PyTorch {manifest['torch']}，"
             f"NumPy {manifest['numpy']}，SciPy {manifest['scipy']}，{manifest['gpu']}。", "",
             "每个数值使用固定种子 42–51，原训练配置和验证准确率早停。准确率和 Macro-F1 均为百分数，"
             "标准差使用样本标准差。配对差单位为百分点。", ""]
    for dataset in DATASETS:
        lines.extend([f"## {dataset}", "",
                      "| 方法 | 划分 | Accuracy | Macro-F1 | 验证 Acc | 参数量 | 训练秒/划分 | 图预处理秒 | 峰值显存 MiB |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for mode in MODES:
            count = progress[dataset, mode]
            rows = runs.get((dataset, mode))
            link = f"../{directory.relative_to(ROOT).as_posix()}/{mode}/{dataset}.json"
            if rows is None:
                lines.append(f"| {mode} | {count}/10 | — | — | — | — | — | — | — |")
                continue
            prep = mean(row["graph_preprocessing_seconds"] for row in rows)
            peak = max(row.get("peak_cuda_allocated_bytes", 0) for row in rows) / 1024**2
            lines.append(f"| [{mode}]({link}) | 10/10 | {measured(rows, 'test_accuracy')} | "
                         f"{measured(rows, 'test_macro_f1')} | {measured(rows, 'best_val_accuracy')} | "
                         f"{rows[0]['parameters']:,} | {mean(row['training_seconds'] for row in rows):.1f} | "
                         f"{prep:.2f} | {peak:.1f} |")
        lines.extend(["", "### 相对三个基线的平均配对差（Accuracy / Macro-F1）", "",
                      "| 方法 | Backbone | Stats | Closure |", "|---|---:|---:|---:|"])
        for mode in STRUCTURE_V2_ENCODINGS:
            rows = runs.get((dataset, mode))
            if rows is None:
                continue
            cells = []
            for baseline in BASELINES:
                other = runs.get((dataset, baseline))
                cells.append(" / ".join(f"{x:+.2f}" for x in deltas(rows, other)) if other else "—")
            lines.append(f"| {mode} | " + " | ".join(cells) + " |")
        lines.append("")
    lines.extend(["## 跨数据集（三图等权平均）", "",
                  "| 方法 | Accuracy | Macro-F1 | Δ Backbone Acc/F1 | Δ Stats Acc/F1 | Δ Closure Acc/F1 | 验证 Acc |",
                  "|---|---:|---:|---:|---:|---:|---:|"])
    for mode in MODES:
        if not all((dataset, mode) in runs for dataset in DATASETS):
            continue
        values = [mean(average(runs[d, mode], metric) for d in DATASETS) for metric in METRICS]
        comparisons = []
        for base in BASELINES:
            if all((d, base) in runs for d in DATASETS):
                changes = [mean(deltas(runs[d, mode], runs[d, base])[i] for d in DATASETS) for i in range(2)]
                comparisons.append(" / ".join(f"{x:+.2f}" for x in changes))
            else:
                comparisons.append("—")
        val = mean(average(runs[d, mode], "best_val_accuracy") for d in DATASETS)
        lines.append(f"| {mode} | {values[0]:.2f} | {values[1]:.2f} | " + " | ".join(comparisons) + f" | {val:.2f} |")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return new_count, base_count


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path, default=ROOT / "research/structure_round2_results.md")
    args = parser.parse_args()
    counts = summarize(args.directory.resolve(), args.output)
    print(f"Completed new/baseline trainings: {counts[0]}/{counts[1]}")
