"""Load the node features, graph operators and ten fixed node splits."""
import pickle
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch
from torch.nn import functional as F

from config import (CONFIGS, EDGE_ENCODINGS, ROLE_PAIR_ENCODINGS, ROLE_POOL_ENCODINGS,
                    ROLE_STAT_ENCODINGS, ROOT, STRUCTURE_ENCODINGS, STRUCTURE_V2_ENCODINGS,
                    TABLE_ENCODINGS)
from models.orbits import GraphOperators, build_operators


@dataclass(frozen=True)
class Dataset:
    features: torch.Tensor
    labels: torch.Tensor
    operators: GraphOperators
    masks: torch.Tensor

    @property
    def num_classes(self) -> int:
        return int(self.labels.max()) + 1


def read_graph(name, path):
    if name == "blogcatalog":
        from scipy.io import loadmat
        graph = loadmat(path, variable_names=("Network", "Attributes", "Label"))
        a = graph["Network"].tocoo()
        x = graph["Attributes"].astype(np.float32).toarray()
        y = graph["Label"].ravel().astype(np.int64) - 1
        return x, y, np.column_stack((a.row, a.col))

    if name == "actor":
        rows = (path / "out1_node_feature_label.txt").read_text(encoding="utf-8").splitlines()[1:]
        nodes = [row.split("\t") for row in rows]
        width = 1 + max(int(i) for _, indices, _ in nodes for i in indices.split(","))
        x = np.zeros((len(nodes), width), dtype=np.float32)
        y = np.empty(len(nodes), dtype=np.int64)
        for node, indices, label in nodes:
            x[int(node), np.fromstring(indices, sep=",", dtype=np.int64)] = 1
            y[int(node)] = int(label)
        edges = np.loadtxt(path / "out1_graph_edges.txt", dtype=np.int64, skiprows=1)
        return x, y, edges

    if name == "pubmed":
        def load(suffix):
            with open(f"{path}.{suffix}", "rb") as f:
                return pickle.load(f, encoding="latin1")

        order = np.loadtxt(f"{path}.test.index", dtype=np.int64)
        x = sp.vstack((load("allx"), load("tx"))).toarray()
        y = np.vstack((load("ally"), load("ty"))).argmax(axis=1)
        x[order], y[order] = x[np.sort(order)], y[np.sort(order)]
        edges = [(i, j) for i, neighbors in load("graph").items() for j in neighbors]
        return x, y, np.asarray(edges, dtype=np.int64)

    with np.load(path, allow_pickle=False) as graph:
        if name == "photo":
            def matrix(key):
                arrays = tuple(graph[f"{key}_{k}"] for k in ("data", "indices", "indptr"))
                return sp.csr_matrix(arrays, shape=tuple(graph[f"{key}_shape"]))
            adj = matrix("adj").tocoo()
            return matrix("attr").toarray(), graph["labels"], np.column_stack((adj.row, adj.col))
        return graph["node_features"], np.asarray(graph["node_labels"]).reshape(-1), graph["edges"]


def load_dataset(name: str, root: Path = ROOT / "data", *, device="cpu",
                 structure_encoding="stats") -> Dataset:
    config = CONFIGS[name]
    x, y, edges = read_graph(name, root / config.graph_file)
    features = torch.as_tensor(x, dtype=torch.float32)
    labels = torch.as_tensor(y, dtype=torch.long, device=device)
    if config.normalize_features:
        features = F.normalize(features, p=2, dim=1)

    masks = load_masks(name, root, len(labels))
    if structure_encoding not in STRUCTURE_ENCODINGS:
        raise ValueError(f"Unknown structure encoding: {structure_encoding}")
    if structure_encoding in EDGE_ENCODINGS + ROLE_PAIR_ENCODINGS or structure_encoding == "peers":
        branch = "edge"
    elif structure_encoding in TABLE_ENCODINGS:
        branch = "table"
    elif structure_encoding in ROLE_STAT_ENCODINGS:
        branch = "role-stats"
    elif structure_encoding in ROLE_POOL_ENCODINGS:
        branch = "closure-features" if structure_encoding == "closure-feature" else "role-pool"
    elif structure_encoding in STRUCTURE_V2_ENCODINGS:
        branch = "structure"
    else:
        branch = "backbone" if structure_encoding == "backbone" else "orbits"
    use_stats = branch == "orbits" and structure_encoding != "none"
    ops = build_operators(edges, len(labels), name, branch=branch, structure_stats=use_stats,
                          structure_mode=structure_encoding if branch == "structure" else "")
    if structure_encoding == "peers":
        from models.peers import peer_features
        remote = peer_features(ops.extensions, features)
        ops = replace(ops, extensions=None, peer_features=remote)
    ops = ops.to(device)
    features = features.to(device)
    if config.cache_hops:
        hops = [features]
        for _ in range(config.hops):
            hops.append(torch.sparse.mm(ops.adjacency, hops[-1]))
        ops = replace(ops, input_hops=tuple(hops))
    return Dataset(features, labels, ops, masks.to(device))


def load_masks(name, root, num_nodes):
    # The distributed .npy files contain pickled lists of node indices.
    source = "pyg" if name in ("actor", "photo", "pubmed") else "critical"
    if name == "blogcatalog":
        source = "cola"
    path = root / "random_splits" / "fixed_splits" / f"{name}_{source}-48-32-splitsx10.npy"
    with path.open("rb") as handle:
        splits = pickle.load(handle)
    masks = torch.zeros(10, 3, num_nodes, dtype=torch.bool)
    for i in range(10):
        for j, key in enumerate(("train", "valid", "test")):
            masks[i, j, torch.as_tensor(splits[i][key], dtype=torch.long)] = True
    if not masks.any(dim=2).all() or not (masks.sum(dim=1) == 1).all():
        raise ValueError(f"Each split must partition the nodes into three nonempty sets for {name}")

    return masks
