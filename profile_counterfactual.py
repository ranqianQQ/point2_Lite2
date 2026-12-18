"""Inspect fixed-checkpoint interventions on Profile attention; no retraining.

Each checkpoint is evaluated normally, with its global profile replaced by zero,
and with the entire structural attention bias disabled by setting its scale to 0.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from dataclasses import asdict
from pathlib import Path

import torch
from torch.nn import functional as F

from config import CONFIGS
from data import load_dataset
from models.model import RouteQK


def mean_or_none(x):
    return x.float().mean().item() if x.numel() else None


def scores(model, graph, hidden, own, zero):
    out, diag = model.attention(hidden, own, zero, graph, return_diagnostics=True)
    for layer in model.layers:
        out, _ = layer(out, graph.adjacency)
    return model.classifier(out), diag


def compare(original, modified, active, mask, logits_original, logits_modified):
    selected = mask & (active.sum(dim=0) > 1)
    valid_pairs = active & mask.unsqueeze(0)
    tv = 0.5 * (original["weights"] - modified["weights"]).abs().sum(dim=0)
    top1 = original["weights"].argmax(dim=0) != modified["weights"].argmax(dim=0)
    bias_diff = original["bias"] - modified["bias"]
    count = active.sum(dim=0).clamp_min(1)
    bias_mean = (bias_diff * active).sum(dim=0) / count
    centered = bias_diff - bias_mean.unsqueeze(0)
    predictions = logits_original.argmax(dim=1) != logits_modified.argmax(dim=1)
    return {"nodes": int(mask.sum().item()), "competitive_nodes": int(selected.sum().item()),
            "attention_tv_mean": mean_or_none(tv[selected]),
            "attention_top1_change_rate": mean_or_none(top1[selected]),
            "centered_bias_difference_abs_mean": mean_or_none(centered[valid_pairs].abs()),
            "prediction_change_rate": mean_or_none(predictions[mask]),
            "prediction_changes": int(predictions[mask].sum().item()),
            "logit_difference_abs_mean": mean_or_none((logits_original - logits_modified)[mask].abs())}


def evaluation(logits, labels, test_mask, classes):
    pred = logits.argmax(dim=1)[test_mask]
    truth = labels[test_mask]
    counts = torch.bincount(pred, minlength=classes)
    correct = torch.bincount(truth[pred == truth], minlength=classes)
    denominators = counts + torch.bincount(truth, minlength=classes)
    return {"accuracy": (pred == truth).float().mean().item(),
            "macro_f1": (2 * correct / denominators.clamp_min(1)).mean().item(),
            "prediction_counts": counts.tolist()}


@torch.no_grad()
def analyze(result_path: Path, device: str):
    result = json.loads(result_path.read_text(encoding="utf-8"))
    if result["structure_encoding"] != "profile":
        raise ValueError("Expected a Profile-Tanh result file")
    name = result["dataset"]
    cfg = CONFIGS[name]
    if result["config"] != asdict(cfg):
        raise ValueError("Current configuration does not match the saved run")
    torch.set_num_threads(1)
    data = load_dataset(name, device=device, structure_encoding="profile")
    rows = []
    for record in result["records"]:
        split = record["split"]
        split_hash = hashlib.sha256(data.masks[split].cpu().numpy().tobytes()).hexdigest()
        if split_hash != record["split_hash"]:
            raise ValueError(f"Dataset split mismatch for split {split}")
        checkpoint_path = result_path.parent / record["checkpoint"]
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        if (checkpoint["split"] != split or checkpoint["seed"] != record["seed"]
                or checkpoint["best_epoch"] != record["best_epoch"]
                or checkpoint["config"] != asdict(cfg)
                or checkpoint["structure_encoding"] != "profile"):
            raise ValueError(f"Checkpoint mismatch for split {split}")
        model = RouteQK(data.features.size(1), data.num_classes, cfg, "profile").to(device)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()
        hidden, own = model.first(data.features, data.operators.adjacency, data.operators.input_hops)
        zero = F.relu(own @ model.first.fusion.weights[0])
        stats = data.operators.structure_stats
        profile = model.attention.profile(stats.permute(1, 0, 2).reshape(stats.size(1), -1))
        original_logits, original = scores(model, data.operators, hidden, own, zero)
        model.attention.structure_encoding = "profile-noglobal"
        no_profile_logits, no_profile = scores(model, data.operators, hidden, own, zero)
        model.attention.structure_encoding = "profile"
        scale = model.attention.structure_scale.detach().clone()
        model.attention.structure_scale.zero_()
        no_bias_logits, no_bias = scores(model, data.operators, hidden, own, zero)
        model.attention.structure_scale.copy_(scale)
        train, val, test = data.masks[split]
        masks = {"all": torch.ones_like(test), "train": train, "validation": val, "test": test}
        groups = {}
        for label, mask in masks.items():
            vector = profile[mask]
            node_norm = vector.norm(dim=1)
            groups[label] = {
                "profile_l2_mean": mean_or_none(node_norm),
                "profile_l2_max": node_norm.max().item() if node_norm.numel() else None,
                "profile_zero_node_rate": mean_or_none(node_norm == 0),
                "profile_zero_coordinate_rate": mean_or_none(vector == 0),
                "without_global_profile": compare(original, no_profile, original["active"], mask,
                                                    original_logits, no_profile_logits),
                "without_any_structure_bias": compare(original, no_bias, original["active"], mask,
                                                        original_logits, no_bias_logits)}
        orig_eval = evaluation(original_logits, data.labels, test, data.num_classes)
        actual_counts = orig_eval["prediction_counts"]
        if (actual_counts != record["test_prediction_counts"]
                or abs(orig_eval["accuracy"] - record["test_accuracy"]) > 1e-7
                or abs(orig_eval["macro_f1"] - record["test_macro_f1"]) > 1e-7):
            raise ValueError(f"Restored evaluation differs from saved run in split {split}")
        rows.append({"split": split, "seed": record["seed"], "best_epoch": record["best_epoch"],
                     "structure_scale": scale.item(), "original": orig_eval,
                     "without_global_profile": evaluation(no_profile_logits, data.labels, test, data.num_classes),
                     "without_any_structure_bias": evaluation(no_bias_logits, data.labels, test, data.num_classes),
                     "groups": groups})
    return {"dataset": name, "source": str(result_path), "device": device,
            "note": "Fixed checkpoint interventions, not retrained variants.", "records": rows}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = analyze(args.results, args.device)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    for mode in ("without_global_profile", "without_any_structure_bias"):
        print(mode)
        for group in ("all", "test"):
            metrics = ("attention_tv_mean", "attention_top1_change_rate", "prediction_change_rate")
            print(group, {metric: statistics.mean(r["groups"][group][mode][metric]
                                                  for r in result["records"]) for metric in metrics})
    for row in result["records"]:
        if row["split"] in (3, 7):
            print("split", row["split"], "original", row["original"],
                  "profile removed", row["without_global_profile"],
                  "bias removed", row["without_any_structure_bias"])


if __name__ == "__main__":
    main()
