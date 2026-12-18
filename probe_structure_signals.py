"""Read-only diagnostics of direction and structural-role signals in the raw graphs.

Uses only the graph and labels for measurement; no model is trained.
"""
import argparse

import numpy as np
import scipy.sparse as sp
import torch

from config import CONFIGS, ROOT
from data import read_graph
from models.structure_bank import _standardize, directed_graphs, directed_statistics, random_walk_features


def edge_homophily(y, ad, recip, uni, au):
    n = len(y)
    iu, ju = sp.triu(au, k=1).nonzero()
    ru, rv = recip.nonzero()
    uu, uv = uni.nonzero()
    return dict(
        undirected=float(np.mean(y[iu] == y[ju])) if len(iu) else float("nan"),
        directed=float(np.mean(y[ad.nonzero()[0]] == y[ad.nonzero()[1]])) if ad.nnz else float("nan"),
        reciprocal=float(np.mean(y[ru] == y[rv])) if len(ru) else float("nan"),
        unidirectional=float(np.mean(y[uu] == y[uv])) if len(uu) else float("nan"),
        reciprocal_share=float(recip.nnz / max(1, ad.nnz)),
        one_way_share=float(uni.nnz / max(1, ad.nnz)),
    )


def topk_label_agreement(y, au, profile, topk=10, metric="cosine"):
    n = len(y)
    profile = _standardize(profile)
    if metric == "cosine":
        x = torch.from_numpy(profile).float()
        x = x / x.norm(dim=1, keepdim=True).clamp_min(1e-9)
        similarity = x @ x.T
    elif metric == "negative_distance":
        d = torch.from_numpy(np.asarray(profile[:, 0], dtype=np.float32))
        similarity = -(d[:, None] - d[None, :]).abs()
    else:
        raise ValueError(metric)
    banned = torch.from_numpy(np.asarray((au + sp.eye(n)).todense()) > 0)
    similarity = similarity.masked_fill(banned, -1e9)
    _, indices = similarity.topk(topk, dim=1)
    return float((y[indices.numpy()] == y[:, None]).mean())


def run(name, topk=10):
    _, y, edges = read_graph(name, ROOT / "data" / CONFIGS[name].graph_file)
    y = np.asarray(y).reshape(-1)
    n = len(y)
    ad, recip, uni, au = directed_graphs(edges, n)
    stats = directed_statistics(ad, recip, au)
    rw = random_walk_features(au, steps=8)
    profile = np.concatenate((_standardize(stats), _standardize(rw)), axis=1)
    degree = np.log1p(np.asarray(au.sum(axis=1)).ravel())[:, None]
    prior = np.bincount(y, minlength=int(y.max()) + 1) / n
    result = dict(dataset=name, nodes=n, edges=ad.nnz)
    result.update(edge_homophily(y, ad, recip, uni, au))
    result["random_agree"] = float((prior ** 2).sum())
    result["role_topk"] = topk_label_agreement(y, au, profile, topk)
    result["role_topk_directed_only"] = topk_label_agreement(y, au, stats, topk)
    result["degree_topk"] = topk_label_agreement(y, au, degree, topk, metric="negative_distance")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=["chameleon", "squirrel", "actor"])
    parser.add_argument("--topk", type=int, default=10)
    args = parser.parse_args()
    for name in args.datasets:
        row = run(name, args.topk)
        print(name, {key: round(value, 4) if isinstance(value, float) else value
                     for key, value in row.items()}, flush=True)


if __name__ == "__main__":
    main()
