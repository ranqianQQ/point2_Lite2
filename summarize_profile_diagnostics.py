"""Summarize paired classification and structural-attention experiments.

Example:
  python summarize_profile_diagnostics.py stats.json tanh.json linear.json noglobal.json

Inputs are the four per-dataset JSON files produced by main.py, in that order.
No model-selection or significance decision is made by this script.
"""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
from pathlib import Path

from scipy.stats import t


def _finite(value):
    if isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value):
        return float(value)
    return None


def _nested(item, *keys):
    for key in keys:
        if not isinstance(item, dict):
            return None
        item = item.get(key)
    return _finite(item)


def _summary(values):
    values = [value for value in (_finite(v) for v in values) if value is not None]
    if not values:
        return "—"
    def fmt(value):
        return f"{value:.3e}" if value and (abs(value) < 1e-3 or abs(value) >= 1e4) else f"{value:.4f}"
    if len(values) == 1:
        return f"{fmt(values[0])} (n=1)"
    return f"{fmt(statistics.mean(values))} ± {fmt(statistics.stdev(values))} (n={len(values)})"


def _paired(reference, candidate, metric):
    pairs = []
    for split in sorted(reference.keys() & candidate.keys()):
        a, b = reference[split], candidate[split]
        # Pair only when both split identities and seeds are explicitly present and match.
        if (not a.get("split_hash") or a.get("split_hash") != b.get("split_hash")
                or a.get("seed") is None or a.get("seed") != b.get("seed")):
            continue
        x, y = _finite(a.get(metric)), _finite(b.get(metric))
        if x is not None and y is not None:
            pairs.append((split, (y - x) * 100))
    return pairs


def _interval(pairs):
    values = [value for _, value in pairs]
    if not values:
        return "—"
    center = statistics.mean(values)
    if len(values) < 2:
        return f"{center:+.2f} (n=1; CI unavailable)"
    sd = statistics.stdev(values)
    half = t.ppf(0.975, len(values) - 1) * sd / math.sqrt(len(values))
    return f"{center:+.2f} ± {sd:.2f}; [{center - half:+.2f}, {center + half:+.2f}] (n={len(values)})"


def _records(path):
    data = json.loads(path.read_text(encoding="utf-8"))
    records = {}
    for row in data.get("records", []):
        split = row.get("split")
        if not isinstance(split, int) or split in records:
            raise ValueError(f"{path}: invalid or duplicate split {split!r}")
        records[split] = row
    return data, records


def summarize(paths):
    names = ("Stats", "Profile-Tanh", "Profile-Linear", "Profile-NoGlobal")
    loaded = {name: _records(path) for name, path in zip(names, paths)}
    datasets = {data.get("dataset") for data, _ in loaded.values()}
    if len(datasets) != 1 or None in datasets:
        raise ValueError(f"Inputs must refer to the same dataset; found {datasets}")
    expected = dict(zip(names, ("stats", "profile", "profile-linear", "profile-noglobal")))
    for name, (data, _) in loaded.items():
        if data.get("structure_encoding") != expected[name]:
            raise ValueError(f"{name}: expected {expected[name]!r}, found {data.get('structure_encoding')!r}")
    lines = [f"# {next(iter(datasets))}: profile diagnostics", "",
             "Sample standard deviations across splits; accuracy and F1 are in percent. "
             "Attention and gradient metrics are summarized per split, not pooled over nodes.", "",
             "| Mode | Splits | Accuracy (%) | Macro-F1 (%) |", "|---|---:|---:|---:|"]
    for name, (_, rows) in loaded.items():
        accuracy = _summary([r.get("test_accuracy") * 100 if _finite(r.get("test_accuracy")) is not None else None
                             for r in rows.values()])
        f1 = _summary([r.get("test_macro_f1") * 100 if _finite(r.get("test_macro_f1")) is not None else None
                       for r in rows.values()])
        lines.append(f"| {name} | {len(rows)} | {accuracy} | {f1} |")

    lines.extend(["", "## Matched differences", "",
                  "Candidate minus reference, in percentage points: mean ± paired sample SD; "
                  "95% paired t interval. Only equal split hashes and seeds are included.", "",
                  "| Comparison | Accuracy Δ ± SD; 95% CI | Macro-F1 Δ ± SD; 95% CI |",
                  "|---|---:|---:|"])
    comparisons = [("Stats", name) for name in names[1:]] + [
        ("Profile-Tanh", "Profile-Linear"), ("Profile-Tanh", "Profile-NoGlobal")]
    for ref, candidate in comparisons:
        reference, current = loaded[ref][1], loaded[candidate][1]
        acc, f1 = (_interval(_paired(reference, current, metric))
                   for metric in ("test_accuracy", "test_macro_f1"))
        lines.append(f"| {candidate} − {ref} | {acc} | {f1} |")

    lines.extend(["", "## Structural attention at the validation-best checkpoint", "",
                  "All-node topology summaries exclude nodes without active relations; TV, entropy and "
                  "top-1 change below use nodes with at least two active relations. "
                  "Statistics are descriptive and do not use labels. `—` means unavailable.", "",
                  "| Mode | Scale | Raw mean | Raw SD | Raw min | Raw max | Transformed SD | "
                  "Bias SD | Centered bias SD | Relative bias SD | TV | Top-1 change | Entropy before → after | Max weight before → after |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for name in names:
        rows = loaded[name][1].values()
        def vals(*keys):
            return [_nested(row, "diagnostics", *keys) for row in rows]
        def group(*keys):
            return vals("groups", "all", *keys)
        scale = _summary(vals("structure_scale"))
        raw_mean, raw_sd, raw_min, raw_max = (_summary(group("raw", key))
                                               for key in ("mean", "std", "min", "max"))
        transformed = _summary(group("transformed", "std"))
        bias = _summary(group("bias", "std"))
        centered = _summary(group("centered_bias", "std"))
        relative = _summary(group("relative_bias_std"))
        competitive = ("multiple_relations",)
        tv = _summary(group(*competitive, "tv", "mean"))
        top1 = _summary(group(*competitive, "top1_change_rate"))
        entropy_before = _summary(group(*competitive, "content_entropy", "mean"))
        entropy_after = _summary(group(*competitive, "full_entropy", "mean"))
        max_before = _summary(group(*competitive, "content_max_weight", "mean"))
        max_after = _summary(group(*competitive, "full_max_weight", "mean"))
        lines.append(f"| {name} | {scale} | {raw_mean} | {raw_sd} | {raw_min} | {raw_max} | "
                     f"{transformed} | {bias} | {centered} | {relative} | {tv} | {top1} | "
                     f"{entropy_before} → {entropy_after} | {max_before} → {max_after} |")

    lines.extend(["", "## Parameter and gradient norms", "",
                  "Gradient norms are from the training forward/backward at the indicated epoch; "
                  "parameters are measured at the validation-best checkpoint. NoGlobal intentionally "
                  "disconnects the profile network, so missing gradients are expected.", "",
                  "| Mode | Parameter | Best-checkpoint parameter norm | First-epoch gradient norm | "
                  "Best-epoch gradient norm |", "|---|---|---:|---:|---:|"])
    param_names = ("profile.0.weight", "profile.0.bias", "profile.2.weight", "profile.2.bias",
                   "profile_hidden.weight", "profile_hidden.bias", "profile_output.weight",
                   "profile_output.bias", "structure_scale")
    for name in names[1:]:
        rows = loaded[name][1].values()
        def p(*keys):
            return [_nested(row, "diagnostics", *keys) for row in rows]
        for parameter in param_names:
            weight = (_summary(p("structure_scale")) if parameter == "structure_scale"
                      else _summary(p("parameter_norms", "attention." + parameter)))
            first = _summary(p("gradient_norms", "first_epoch", parameter))
            best = _summary(p("gradient_norms", "best_epoch", parameter))
            lines.append(f"| {name} | {parameter} | {weight} | {first} | {best} |")

    lines.extend(["", "## Splits 3 and 7", "",
                  "| Split | Mode | Accuracy (%) | Macro-F1 (%) | Test predictions by class | "
                  "Scale | TV (multiple relations) | Top-1 change |",
                  "|---:|---|---:|---:|---|---:|---:|---:|"])
    for split in (3, 7):
        for name in names:
            row = loaded[name][1].get(split, {})
            def number(value, scale=1):
                value = _finite(value)
                return "—" if value is None else f"{value * scale:.4f}"
            tv = _nested(row, "diagnostics", "groups", "all", "multiple_relations", "tv", "mean")
            top1 = _nested(row, "diagnostics", "groups", "all", "multiple_relations", "top1_change_rate")
            predictions = row.get("test_prediction_counts", "—")
            lines.append(f"| {split} | {name} | {number(row.get('test_accuracy'), 100)} | "
                         f"{number(row.get('test_macro_f1'), 100)} | {predictions} | "
                         f"{number(_nested(row, 'diagnostics', 'structure_scale'))} | {number(tv)} | {number(top1)} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stats", type=Path)
    parser.add_argument("tanh", type=Path)
    parser.add_argument("linear", type=Path)
    parser.add_argument("noglobal", type=Path)
    parser.add_argument("--output", type=Path, help="Write Markdown to this file instead of stdout")
    args = parser.parse_args()
    output = summarize((args.stats, args.tanh, args.linear, args.noglobal))
    if args.output:
        args.output.write_text(output, encoding="utf-8")
    else:
        if hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8")
        print(output, end="")


if __name__ == "__main__":
    main()
