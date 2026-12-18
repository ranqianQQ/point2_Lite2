"""Direction-aware structural statistics, directed propagation and structural role graphs.

The raw graphs in this project are directed; the default backbone symmetrizes them.
The helpers below keep direction and build label-free node descriptors that can be
used as a first-layer structural residual or as a sparse non-local role graph.
"""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import torch
from torch import nn

from .orbits import sparse_tensor


DIRECTED_CHANNELS = ("out", "in", "reciprocal", "unidirectional_out", "unidirectional_in")
DIRECTED_FEATURES = 14
DEGREE_FEATURES = 4
RWSE_STEPS = 16
PROFILE_RWSE_STEPS = 8
ROLE_PEER_K = 10
ROLE_SEED = 2026


def _standardize(features: np.ndarray) -> np.ndarray:
    features = np.asarray(features, dtype=np.float64)
    mean = features.mean(axis=0)
    std = features.std(axis=0)
    active = std > 1e-8
    out = np.zeros_like(features)
    out[:, active] = (features[:, active] - mean[active]) / std[active]
    return out.astype(np.float32)


def _row_normalize(matrix: sp.csr_matrix) -> sp.csr_matrix:
    matrix = matrix.tocsr().astype(np.float32)
    sums = np.asarray(matrix.sum(axis=1)).ravel()
    scale = np.divide(1.0, sums, out=np.zeros_like(sums), where=sums > 0).astype(np.float32)
    matrix.data *= np.repeat(scale, np.diff(matrix.indptr))
    return matrix


def directed_graphs(edges, num_nodes: int):
    """Binary directed adjacency without self loops, its reciprocal / one-way parts and symmetrization."""
    edges = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    u, v = edges[:, 0], edges[:, 1]
    keep = u != v
    u, v = u[keep], v[keep]
    ad = sp.csr_matrix((np.ones(len(u), dtype=np.float64), (u, v)), shape=(num_nodes, num_nodes))
    ad.data.fill(1.0)
    ad.setdiag(0)
    ad.eliminate_zeros()
    ad.data.fill(1.0)
    recip = ad.multiply(ad.T).tocsr()
    recip.eliminate_zeros()
    recip.data.fill(1.0)
    uni = (ad - recip).tocsr()
    uni.eliminate_zeros()
    uni.data.fill(1.0)
    au = ad.maximum(ad.T).tocsr()
    au.setdiag(0)
    au.eliminate_zeros()
    au.data.fill(1.0)
    return ad, recip, uni, au


def _pagerank(matrix: sp.csr_matrix, iterations: int = 60, damping: float = 0.85) -> np.ndarray:
    n = matrix.shape[0]
    out = np.asarray(matrix.sum(axis=1)).ravel()
    inv = np.divide(1.0, out, out=np.zeros_like(out), where=out > 0)
    p = np.full(n, 1.0 / n)
    transposed = matrix.T.tocsr()
    for _ in range(iterations):
        p = (1.0 - damping) / n + damping * transposed.dot(p * inv)
    return p


def directed_statistics(ad: sp.csr_matrix, recip: sp.csr_matrix,
                        au: sp.csr_matrix) -> np.ndarray:
    """Label-free node descriptors. The undirected control reuses the same formula with ad=au."""
    n = ad.shape[0]
    out_deg = np.asarray(ad.sum(axis=1)).ravel()
    in_deg = np.asarray(ad.sum(axis=0)).ravel()
    recip_deg = np.asarray(recip.sum(axis=1)).ravel()
    log_out = np.log1p(out_deg)
    log_in = np.log1p(in_deg)
    reciprocity = recip_deg / np.maximum(1.0, out_deg)
    tri_source = np.asarray(ad.dot(ad).dot(ad.T).diagonal()).ravel()
    tri_sink = np.asarray(ad.T.dot(ad.T).dot(ad).diagonal()).ravel()
    tri_middle = np.asarray(ad.T.dot(ad).dot(ad.T).diagonal()).ravel()
    tri_cycle = np.asarray(ad.dot(ad).dot(ad).diagonal()).ravel()
    out_neighbor = np.asarray(ad.dot(out_deg)).ravel() / np.maximum(1.0, out_deg)
    in_neighbor = np.asarray(ad.T.dot(in_deg)).ravel() / np.maximum(1.0, in_deg)
    pr_out = _pagerank(ad)
    pr_in = _pagerank(ad.T.tocsr())
    tri = np.asarray(au.multiply(au.dot(au)).sum(axis=1)).ravel() / 2.0
    return np.stack([
        log_out, log_in, log_out - log_in, reciprocity, np.log1p(recip_deg),
        np.log1p(tri_source), np.log1p(tri_sink), np.log1p(tri_middle), np.log1p(tri_cycle),
        np.log1p(out_neighbor), np.log1p(in_neighbor),
        np.log1p(pr_out * n), np.log1p(pr_in * n), np.log1p(tri),
    ], axis=1)


def directed_operators(ad: sp.csr_matrix, recip: sp.csr_matrix,
                       uni: sp.csr_matrix) -> list[sp.csr_matrix]:
    """Row-normalized propagation operators: out, in, reciprocal, one-way out, one-way in."""
    return [_row_normalize(matrix) for matrix in (ad, ad.T, recip, uni, uni.T)]


def random_walk_features(au: sp.csr_matrix, steps: int = RWSE_STEPS, block: int = 256) -> np.ndarray:
    """Exact diagonal of (D^{-1}(A+I))^k for k=1..steps, computed in source blocks."""
    n = au.shape[0]
    adj = (au + sp.eye(n, format="csr", dtype=np.float64)).tocsr()
    degree = np.asarray(adj.sum(axis=1)).ravel()
    inv = np.divide(1.0, degree, out=np.zeros_like(degree), where=degree > 0)
    transition = (sp.diags(inv) @ adj).tocsr()
    values = np.zeros((n, steps), dtype=np.float64)
    for start in range(0, n, block):
        end = min(n, start + block)
        width = end - start
        vector = np.zeros((n, width), dtype=np.float64)
        vector[np.arange(start, end), np.arange(width)] = 1.0
        rows = np.arange(start, end)
        for k in range(steps):
            vector = transition.dot(vector)
            values[start:end, k] = vector[rows, np.arange(width)]
    return np.log1p(np.clip(values, 0.0, None) * 1e3)


def topk_role_graph(profile: np.ndarray, au: sp.csr_matrix, k: int = ROLE_PEER_K,
                    metric: str = "cosine") -> torch.Tensor:
    """Sparse row-normalized similarity graph over non-neighbors (self and 1-hop excluded)."""
    n = profile.shape[0]
    k = max(1, min(k, n - 1))
    profile = _standardize(profile)
    if metric == "cosine":
        x = torch.from_numpy(profile).float()
        x = x / x.norm(dim=1, keepdim=True).clamp_min(1e-9)
    elif metric == "negative_distance":
        d = torch.from_numpy(np.asarray(profile[:, 0], dtype=np.float32))
    else:
        raise ValueError(f"Unknown role-graph metric: {metric}")
    banned_graph = (au + sp.eye(n, format="csr")).tocsr()
    rows, cols, weights = [], [], []
    chunk = 1024
    for start in range(0, n, chunk):
        end = min(n, start + chunk)
        if metric == "cosine":
            similarity = x[start:end] @ x.T
        else:
            similarity = -(d[start:end, None] - d[None, :]).abs()
        banned = torch.from_numpy(banned_graph[start:end].toarray() > 0)
        similarity = similarity.masked_fill(banned, -1e9)
        values, indices = similarity.topk(k, dim=1)
        weight = values.clamp_min(0.0).float()
        empty = weight.sum(dim=1) <= 1e-8
        if bool(empty.any()):
            weight[empty] = 1.0
        weight = weight / weight.sum(dim=1, keepdim=True)
        rows.append(torch.arange(start, end).unsqueeze(1).expand_as(indices).reshape(-1))
        cols.append(indices.reshape(-1))
        weights.append(weight.reshape(-1))
    indices = torch.stack((torch.cat(rows), torch.cat(cols)))
    return torch.sparse_coo_tensor(indices, torch.cat(weights), (n, n)).coalesce()


def random_role_graph(au: sp.csr_matrix, k: int = ROLE_PEER_K, seed: int = ROLE_SEED) -> torch.Tensor:
    """Uniform random non-neighbor graph used as a capacity-matched control."""
    n = au.shape[0]
    k = max(1, min(k, n - 1))
    banned_graph = (au + sp.eye(n, format="csr")).tocsr()
    generator = torch.Generator().manual_seed(seed)
    rows, cols, weights = [], [], []
    chunk = 1024
    for start in range(0, n, chunk):
        end = min(n, start + chunk)
        banned = torch.from_numpy(banned_graph[start:end].toarray() > 0)
        score = torch.rand((end - start, n), generator=generator).masked_fill(banned, -1.0)
        _, indices = score.topk(k, dim=1)
        allowed = (score.gather(1, indices) >= 0).float()
        weight = allowed / allowed.sum(dim=1, keepdim=True).clamp_min(1.0)
        rows.append(torch.arange(start, end).unsqueeze(1).expand_as(indices).reshape(-1))
        cols.append(indices.reshape(-1))
        weights.append(weight.reshape(-1))
    indices = torch.stack((torch.cat(rows), torch.cat(cols)))
    return torch.sparse_coo_tensor(indices, torch.cat(weights), (n, n)).coalesce()


class StructureBank(nn.Module):
    """Precomputed label-free structure tensors for one round-2 encoding."""

    def __init__(self, edges, num_nodes: int, mode: str):
        super().__init__()
        self.mode = mode
        ad, recip, uni, au = directed_graphs(edges, num_nodes)
        if mode in ("dir-stat", "dir-role", "dir-deg", "dir-role-knn", "role-knn"):
            stats = directed_statistics(ad, recip, au)
        if mode in ("dir-stat", "dir-role", "dir-role-knn"):
            self.register_buffer("stats", torch.from_numpy(_standardize(stats)), persistent=False)
        elif mode == "dir-deg":
            self.register_buffer("stats", torch.from_numpy(_standardize(stats[:, :DEGREE_FEATURES])),
                                 persistent=False)
        elif mode == "dir-shuffle":
            shuffled = directed_statistics(ad, recip, au)
            rng = np.random.default_rng(ROLE_SEED)
            shuffled = shuffled[rng.permutation(num_nodes)]
            self.register_buffer("stats", torch.from_numpy(_standardize(shuffled)), persistent=False)
        elif mode == "undir-stat":
            control = directed_statistics(au, au, au)
            self.register_buffer("stats", torch.from_numpy(_standardize(control)), persistent=False)
        elif mode == "rwse":
            self.register_buffer("stats",
                                 torch.from_numpy(_standardize(random_walk_features(au, RWSE_STEPS))),
                                 persistent=False)
        if mode in ("dir-prop", "dir-role", "dir-role-knn"):
            for i, operator in enumerate(directed_operators(ad, recip, uni)):
                self.register_buffer(f"op_{i}", sparse_tensor(operator), persistent=False)
        if mode in ("role-knn", "dir-role-knn"):
            profile = np.concatenate((_standardize(stats),
                                      _standardize(random_walk_features(au, PROFILE_RWSE_STEPS))), axis=1)
            self.register_buffer("role_adj", topk_role_graph(profile, au), persistent=False)
        elif mode == "role-knn-deg":
            degree = np.log1p(np.asarray(au.sum(axis=1)).ravel())[:, None]
            self.register_buffer("role_adj",
                                 topk_role_graph(degree, au, metric="negative_distance"), persistent=False)
        elif mode == "role-knn-rand":
            self.register_buffer("role_adj", random_role_graph(au), persistent=False)

    def operators(self):
        return [getattr(self, f"op_{i}") for i in range(len(DIRECTED_CHANNELS))]
