"""Measure which role marginals carry class signal without learning a GNN."""
import argparse
import hashlib
import json
from datetime import datetime
from statistics import mean

import torch
import numpy as np
import scipy.sparse as sp
from torch.nn import functional as F

from config import CONFIGS, DEFAULT_DATASETS, ROOT
from data import load_masks, read_graph
from main import macro_f1
from models.orbit_factored import FactoredOrbitBank
from models.orbits import NUM_RELATIONS, build_operators
from models.role_tables import CONTRAST, degree_marks


PENALTIES = (0.0001, 0.001, 0.01, 0.1, 1., 10.)


def fit_ridge(x, y, masks, classes):
    """Centered ridge on train only. Choose lambda on validation, score test once."""
    train, valid, test = masks
    x = x.double()
    x = x - x[train].mean(0)
    labels = F.one_hot(y[train], classes).double()
    prior = labels.mean(0)
    n = labels.size(0)
    gram = x[train].T @ x[train] / n
    rhs = x[train].T @ (labels - prior) / n
    identity = torch.eye(gram.size(0), dtype=gram.dtype)
    best = -1
    for penalty in PENALTIES:
        w = torch.linalg.solve(gram + penalty * identity, rhs)
        pred = (x[valid] @ w + prior).argmax(1)
        score = (pred == y[valid]).double().mean().item()
        if score > best:
            best, selected, weights = score, penalty, w
    pred = (x[test] @ weights + prior).argmax(1)
    return dict(penalty=selected, best_val_accuracy=best,
                test_accuracy=(pred == y[test]).double().mean().item(),
                test_macro_f1=macro_f1(pred, y[test], classes))


def orbit_marginals(adjacency, marks):
    """Apply the same four contrasts to each normalized original orbit row."""
    u, v = adjacency.indices().numpy()
    keep = u != v
    a = sp.csr_matrix((np.ones(keep.sum(), dtype=np.int64), (u[keep], v[keep])),
                      shape=adjacency.shape)
    bank = FactoredOrbitBank(a)
    packed = bank(CONTRAST[marks].float())
    n = len(marks)
    out = packed.new_zeros(NUM_RELATIONS, n, 4)
    out[bank.active] = packed
    return out.transpose(0, 1).reshape(n, -1)


def probe(name, include_orbits=False):
    features, y, edges = read_graph(name, ROOT / "data" / CONFIGS[name].graph_file)
    del features
    y = torch.as_tensor(y, dtype=torch.long)
    masks = load_masks(name, ROOT / "data", len(y))
    graph = build_operators(edges, len(y), branch="table")
    table, orders = graph.mark_table
    degree = torch.bincount(graph.adjacency.indices()[0], minlength=len(y)) - 1
    marks = degree_marks(degree)
    # The baseline sees only the root mark. Other probes see only partner
    # and extension marks and the availability of each pattern.
    features = {"root": F.one_hot(marks, 4)}
    features.update({f"table-{k}": table[:, orders <= k] for k in (1, 2, 3)})
    if include_orbits:
        orbit = orbit_marginals(graph.adjacency, marks)
        features["orbit"] = orbit
        for k in (1, 2, 3):
            features[f"orbit+{k}"] = torch.cat((orbit, features[f"table-{k}"]), dim=1)
    result = dict(dataset=name, degree_bins=torch.bincount(marks, minlength=4).tolist(),
                  widths={m: x.size(1) for m, x in features.items()}, records=[])
    for split, mask in enumerate(masks):
        row = dict(split=split, split_hash=hashlib.sha256(mask.numpy().tobytes()).hexdigest())
        for mode, x in features.items():
            row[mode] = fit_ridge(x, y, mask, int(y.max()) + 1)
        result["records"].append(row)
    for mode in features:
        acc = mean(r[mode]["test_accuracy"] for r in result["records"])
        print(name, mode, f"{acc:.2%}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=CONFIGS, default=DEFAULT_DATASETS)
    parser.add_argument("--orbit", action="store_true", help="Include the 27 matched role histograms")
    args = parser.parse_args()
    torch.set_num_threads(2)
    output = ROOT / "exp_results" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True)
    path = output / "role_probe.json"
    print(path, flush=True)
    report = dict(torch_version=torch.__version__, penalties=PENALTIES, datasets=[])
    for name in dict.fromkeys(args.datasets):
        report["datasets"].append(probe(name, args.orbit))
        path.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
