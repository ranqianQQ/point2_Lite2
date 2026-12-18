"""Induced graphlet counts and normalized propagation matrices."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Union

import numpy as np
import scipy.sparse as sp
import torch

DIRECT = ("1-2", "2-1", "3-3", "4-5", "5-4", "5-5", "6-7", "7-6", "8-8",
          "9-11", "11-9", "10-10", "10-11", "11-10", "12-13", "13-12", "13-13", "14-14")
INDIRECT = ("1--1", "4--5", "5--4", "6--6", "8--8", "9--10", "10--9", "12--12", "4---4")
NUM_RELATIONS = len(DIRECT) + len(INDIRECT)


@dataclass(frozen=True)
class GraphOperators:
    adjacency: torch.Tensor
    orbits: Union[torch.Tensor, torch.nn.Module, None] = None
    active: torch.Tensor | None = None
    positions: torch.Tensor | None = None
    input_hops: tuple[torch.Tensor, ...] = ()
    structure_stats: torch.Tensor | None = None
    extensions: torch.nn.Module | None = None
    mark_table: tuple[torch.Tensor, torch.Tensor] | None = None
    peer_features: torch.Tensor | None = None
    role_bank: torch.nn.Module | None = None
    structure_bank: torch.nn.Module | None = None

    def to(self, device: torch.device) -> "GraphOperators":
        def move(x):
            return None if x is None else x.to(device)

        return GraphOperators(
            adjacency=move(self.adjacency), orbits=move(self.orbits), active=move(self.active),
            positions=move(self.positions), input_hops=tuple(map(move, self.input_hops)),
            structure_stats=move(self.structure_stats), extensions=move(self.extensions),
            mark_table=None if self.mark_table is None else tuple(map(move, self.mark_table)),
            peer_features=move(self.peer_features),
            role_bank=move(self.role_bank),
            structure_bank=move(self.structure_bank),
        )


def orbit_counts(a: sp.csr_matrix):
    """Yield row role, graphlet distance (hyphens), column role and exact counts.

    For x,y partition neighbours into common C and exclusive X,Y (exclude x,y).
    The triangle incidence product counts edges internal to C. A^3 accounts
    for walks through X-Y, X-C, C-Y, C-C and, on edges, backtracks.
    """
    d = np.diff(a.indptr).astype(np.int64)
    w = a @ a
    t = a.multiply(w).tocsr()
    e, f = sp.triu(a, k=1).nonzero()
    inc = a[:, e].multiply(a[:, f]).tocsr()
    inside = inc @ inc.T
    cy_raw = a @ t
    common_degree = a.multiply(d).tocsr() @ a
    walks = w @ a
    yield from relations_from_products(a, w, t, inside, cy_raw, common_degree, walks)


def relations_from_products(a, w, t, inside, cy_raw, common_degree, walks, *, direct_only=False):
    d = np.diff(a.indptr).astype(np.int64)
    tri = t.sum(1).A1 // 2
    neighbor_degree = a @ d

    def pair(x, y, v):
        if v.min(initial=0) < 0:
            raise ArithmeticError("Negative induced orbit count")
        return sp.csr_matrix((v, (x, y)), shape=a.shape)

    def both(i, j, h, mat):
        yield str(i) + "-"*h + str(j), mat
        yield str(j) + "-"*h + str(i), mat.T.tocsr()

    def values(mat, x, y):
        return mat[x, y].A1 if len(x) else np.empty(0, dtype=np.int64)

    for edge in (True, False):
        if edge:
            x, y = a.nonzero()
        else:
            x, y = w.nonzero()
            keep = (x != y) & (values(a, x, y) == 0)
            x, y = x[keep], y[keep]
        k = values(w, x, y)
        dx, dy = d[x]-k-int(edge), d[y]-k-int(edge)
        cc = values(inside, x, y)
        cy = values(cy_raw, x, y) - int(edge)*k - 2*cc
        xc = values(cy_raw, y, x) - int(edge)*k - 2*cc
        outer = values(common_degree, x, y) - 2*k - 2*cc - xc - cy
        if edge:
            xy = values(walks, x, y) - d[x] - d[y] + 1 - xc - cy - 2*cc
            yy = tri[y] - k - cc - cy
            tail = neighbor_degree[y] - d[x] - values(common_degree, x, y) - dy - 2*yy - cy - xy
            yield from both(1, 2, 1, pair(x, y, dy))
            yield "3-3", t
            yield from both(4, 5, 1, pair(x, y, tail))
            yield "5-5", pair(x, y, dx*dy - xy)
            yield from both(6, 7, 1, pair(x, y, dy*(dy-1)//2 - yy))
            yield "8-8", pair(x, y, xy)
            yield from both(9, 11, 1, pair(x, y, yy))
            yield "10-10", pair(x, y, outer)
            yield from both(10, 11, 1, pair(x, y, k*dy - cy))
            yield from both(12, 13, 1, pair(x, y, cy))
            yield "13-13", pair(x, y, k*(k-1)//2 - cc)
            yield "14-14", pair(x, y, cc)
            if direct_only:
                return
        else:
            yield "1--1", pair(x, y, k)
            yield from both(4, 5, 2, pair(x, y, k*dy - cy))
            yield "6--6", pair(x, y, outer)
            yield "8--8", pair(x, y, k*(k-1)//2 - cc)
            yield from both(9, 10, 2, pair(x, y, cy))
            yield "12--12", pair(x, y, cc)
    # Some endpoints at distance three inside a path have no common neighbour.
    path = walks - cy_raw - cy_raw.T + 2*inside
    path = (path - path.multiply(a)).tocsr()
    path = path - sp.diags(path.diagonal(), format="csr")
    path.eliminate_zeros()
    yield "4---4", path


def sparse_tensor(matrix: sp.csr_matrix) -> torch.Tensor:
    coo = matrix.tocoo()
    indices = torch.from_numpy(np.stack((coo.row, coo.col))).long()
    values = torch.as_tensor(coo.data, dtype=torch.float32)
    return torch.sparse_coo_tensor(indices, values, coo.shape).coalesce()


def normalize(counts):
    matrix = counts.astype(np.float32)
    sums = matrix.sum(axis=1).A1
    scale = np.divide(1.0, sums, out=np.zeros_like(sums), where=sums > 0)
    matrix.data *= np.repeat(scale, np.diff(matrix.indptr))
    return matrix


def relation_row_statistics(counts: sp.csr_matrix):
    """Return raw row totals, distinct neighbors, and entropy before normalization."""
    counts = counts.tocsr().astype(np.float64)
    counts.eliminate_zeros()
    totals = counts.sum(axis=1).A1
    neighbors = np.diff(counts.indptr)
    # The nonzero entries have positive counts. Empty rows contribute zero.
    weights = counts.copy()
    inverse = np.divide(1.0, totals, out=np.zeros_like(totals), where=totals > 0)
    weights.data *= np.repeat(inverse, neighbors)
    weights.data *= -np.log(weights.data)
    entropy = weights.sum(axis=1).A1
    return totals, neighbors, entropy


def pack_structure_stats(rows) -> torch.Tensor:
    """Make [relation, node, 4] log-count, log-neighbor, proportion, entropy features."""
    totals, neighbors, entropy = (np.stack(values) for values in zip(*rows))
    grand_total = totals.sum(axis=0, keepdims=True)
    proportion = np.divide(totals, grand_total, out=np.zeros_like(totals), where=grand_total > 0)
    stats = np.stack((np.log1p(totals), np.log1p(neighbors), proportion, entropy), axis=-1)
    return torch.from_numpy(stats.astype(np.float32))


def build_operators(edges: np.ndarray, num_nodes: int, name: str = "", *,
                    structure_stats: bool = False, branch: str = "orbits",
                    structure_mode: str = "") -> GraphOperators:
    """Pack nonempty rows in relation order so all orbits share one multiplication."""
    a = sp.csr_matrix((np.ones(len(edges), dtype=np.int64), edges.T),
                      shape=(num_nodes, num_nodes))
    a = a.maximum(a.T).tocsr()
    a.setdiag(0)
    a.eliminate_zeros()
    a.data.fill(1)

    adjacency = sparse_tensor(a + sp.eye(num_nodes, format="csr"))
    i, j = adjacency.indices()
    inv = torch.bincount(i, minlength=num_nodes).float().pow(-0.5)
    adjacency = torch.sparse_coo_tensor(adjacency.indices(), inv[i] * inv[j], a.shape).coalesce()
    if branch == "backbone":
        return GraphOperators(adjacency)
    if branch == "structure":
        from .structure_bank import StructureBank
        return GraphOperators(adjacency, structure_bank=StructureBank(edges, num_nodes, structure_mode))
    if branch in ("role-stats", "role-pool", "closure-features"):
        from .role_interactions import RoleBank
        return GraphOperators(adjacency, role_bank=RoleBank(a, branch))
    if branch in ("edge", "table"):
        from .extensions import EdgeExtensions
        bank = EdgeExtensions(a)
        if branch == "table":
            from .role_tables import role_tables
            return GraphOperators(adjacency, mark_table=role_tables(bank))
        return GraphOperators(adjacency, extensions=bank)
    if branch != "orbits":
        raise ValueError(f"Unknown structure branch: {branch}")

    if name in ("photo", "blogcatalog"):
        from .orbit_factored import FactoredOrbitBank
        bank = FactoredOrbitBank(a, structure_stats=structure_stats)
        return GraphOperators(adjacency, bank, bank.active, bank.active.flatten().nonzero().flatten(),
                              structure_stats=bank.structure_stats)

    rows, masks, stats_rows = [], [], []
    for _, counts in orbit_counts(a):
        counts.eliminate_zeros()
        if structure_stats:
            stats_rows.append(relation_row_statistics(counts))
        matrix = normalize(counts)
        active = np.diff(matrix.indptr) > 0
        rows.append(matrix[active])
        masks.append(active)

    packed = sp.vstack(rows, format="csr")
    # Use a dense product when the packed float32 matrix fits in 512 MiB.
    if packed.shape[0] * num_nodes <= 128 * 1024**2:
        orbits = torch.from_numpy(packed.toarray()).float()
    else:
        orbits = sparse_tensor(packed)
    active = torch.from_numpy(np.stack(masks))
    positions = active.flatten().nonzero().flatten()
    stats = pack_structure_stats(stats_rows) if structure_stats else None
    return GraphOperators(adjacency, orbits, active, positions, structure_stats=stats)
