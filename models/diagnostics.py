"""Summaries of structural attention at a restored validation-best checkpoint."""
from __future__ import annotations

import torch
from torch.nn import functional as F


def _distribution(values: torch.Tensor) -> dict:
    values = values.detach().float().reshape(-1)
    if values.numel() == 0:
        return {"count": 0, "mean": None, "std": None, "min": None, "max": None}
    return {"count": values.numel(), "mean": values.mean().item(),
            "std": values.std(unbiased=False).item(),
            "min": values.min().item(), "max": values.max().item()}


def _attention_summary(info: dict, nodes: torch.Tensor) -> dict:
    active = info["active"].bool()
    counts = active.sum(dim=0)
    valid_nodes = nodes & (counts > 0)
    competitive_nodes = nodes & (counts > 1)
    valid_pairs = active & nodes.unsqueeze(0)
    result = {"nodes": int(nodes.sum().item()),
              "nodes_with_relations": int(valid_nodes.sum().item()),
              "nodes_with_multiple_relations": int(competitive_nodes.sum().item()),
              "active_pairs": int(valid_pairs.sum().item())}

    for name in ("raw", "transformed", "bias"):
        value = info[name]
        result[name] = _distribution(value[valid_pairs]) if value is not None else None
    raw = info["raw"]
    result["raw_tanh"] = _distribution(raw[valid_pairs].tanh()) if raw is not None else None
    content_scores = info["content_scores"]
    center_content = (content_scores * active).sum(dim=0) / counts.clamp_min(1)
    result["centered_content_scores"] = _distribution(
        (content_scores - center_content.unsqueeze(0))[valid_pairs])
    if info["bias"] is not None:
        bias = info["bias"]
        # Node-wise constants cancel under softmax; this measures relative bias.
        center = (bias * active).sum(dim=0) / counts.clamp_min(1)
        result["centered_bias"] = _distribution((bias - center.unsqueeze(0))[valid_pairs])
        bias_std = result["centered_bias"]["std"]
        content_std = result["centered_content_scores"]["std"]
        result["relative_bias_std"] = (bias_std / content_std
                                       if content_std is not None and content_std > 0 else None)

    content, full = info["content_weights"], info["weights"]
    tv = (full - content).abs().sum(dim=0) * 0.5
    # Empty relation rows are excluded; clamp only protects log(0).
    content_entropy = -(content * content.clamp_min(1e-30).log()).sum(dim=0)
    full_entropy = -(full * full.clamp_min(1e-30).log()).sum(dim=0)
    content_max, content_top = content.max(dim=0)
    full_max, full_top = full.max(dim=0)
    changed = (content_top != full_top).float()
    for label, selected in (("all_valid", valid_nodes), ("multiple_relations", competitive_nodes)):
        result[label] = {
            "tv": _distribution(tv[selected]),
            "content_entropy": _distribution(content_entropy[selected]),
            "full_entropy": _distribution(full_entropy[selected]),
            "content_max_weight": _distribution(content_max[selected]),
            "full_max_weight": _distribution(full_max[selected]),
            "top1_change_rate": _distribution(changed[selected])["mean"],
        }
    return result


@torch.no_grad()
def collect_diagnostics(model, features, graph, masks=None) -> dict:
    """Analyze attention without labels or altering the model's train/eval state.

    ``masks``, if given, contains the train, validation and test node masks in
    that order. The same summary is returned for all nodes and each partition.
    """
    was_training = model.training
    model.eval()
    try:
        hidden, own = model.first(features, graph.adjacency, graph.input_hops)
        zero = F.relu(own @ model.first.fusion.weights[0])
        _, info = model.attention(hidden, own, zero, graph, return_diagnostics=True)
        node_masks = {"all": torch.ones(features.size(0), dtype=torch.bool, device=features.device)}
        if masks is not None:
            for name, mask in zip(("train", "validation", "test"), masks):
                node_masks[name] = mask.bool()
        groups = {name: _attention_summary(info, mask) for name, mask in node_masks.items()}
        parameters = {name: parameter.detach().norm().item()
                      for name, parameter in model.named_parameters()
                      if name.startswith(("attention.profile.", "attention.profile_hidden.",
                                          "attention.profile_output.", "attention.role",
                                          "attention.output."))}
        scale = info["scale"]
        return {"structure_scale": None if scale is None else scale.item(),
                "parameter_norms": parameters, "groups": groups}
    finally:
        model.train(was_training)
