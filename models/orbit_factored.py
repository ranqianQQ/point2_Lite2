"""Memory-bounded products for all 27 orbit operators on dense two-hop graphs.

Apply A^3, A diag(d) A, A T and their corrections to the projected input
instead of storing all node pairs. The only nonlinear operations on counts
are formed explicitly. There is no sampling or truncation.
"""
import numpy as np
import scipy.sparse as sp
import torch
from torch import nn

from .orbits import (DIRECT, INDIRECT, normalize, pack_structure_stats,
                     relation_row_statistics, relations_from_products)


def _edge_part(left, right, mask, block=128):
    """Keep only diagonal and original edges, with a bounded temporary product."""
    chunks = []
    for i in range(0, mask.shape[0], block):
        rows = slice(i, i + block)
        chunks.append((left[rows] @ right).multiply(mask[rows]).tocsr())
    return sp.vstack(chunks, format="csr")


def _coincidences(a):
    e, f = sp.triu(a, k=1).nonzero()
    if len(e) == 0:
        return sp.csr_matrix(a.shape, dtype=a.dtype)
    columns = []
    for i in range(0, len(e), 4096):
        sel = slice(i, i + 4096)
        columns.append(a[:, e[sel]].multiply(a[:, f[sel]]))
    inc = sp.hstack(columns, format="csr")
    return (inc @ inc.T).tocsr()


def _csr(matrix, dtype):
    m = matrix.tocsr()
    m.eliminate_zeros()
    m.sort_indices()
    return torch.sparse_csr_tensor(torch.from_numpy(m.indptr), torch.from_numpy(m.indices),
                                   torch.from_numpy(m.data.astype(dtype)), size=m.shape)


class _FixedMM(torch.autograd.Function):
    """Only the dense feature matrix needs a gradient. Avoid a dense CSR adjoint."""
    @staticmethod
    def forward(ctx, x, mat, adjoint):
        ctx.save_for_backward(adjoint)
        return torch.mm(mat, x.contiguous())

    @staticmethod
    def backward(ctx, grad):
        adjoint, = ctx.saved_tensors
        return torch.mm(adjoint, grad.contiguous()), None, None


class _Product(nn.Module):
    def __init__(self, matrix, symmetric=True, dtype=np.float64):
        super().__init__()
        self.register_buffer("mat", _csr(matrix, dtype), persistent=False)
        self.register_buffer("adjoint", None if symmetric else _csr(matrix.T, dtype), persistent=False)

    def forward(self, x):
        return _FixedMM.apply(x, self.mat, self.mat if self.adjoint is None else self.adjoint)


class FactoredOrbitBank(nn.Module):
    @staticmethod
    def products(a, mask, d):
        w = a @ a
        t = a.multiply(w).tocsr()
        t.eliminate_zeros()
        walks = _edge_part(w, a, mask)
        # On nonedges, choose(k,2) counts pairs of common neighbors.
        w.data = w.data * (w.data - 1) // 2
        w.eliminate_zeros()
        cycles = w - w.multiply(mask)
        del w
        inside = _coincidences(a)
        c = _edge_part(a, t, mask)
        degree_edges = _edge_part(a.multiply(d).tocsr(), a, mask)
        return t, inside, c, degree_edges, walks, cycles

    def __init__(self, a, structure_stats=False):
        super().__init__()
        n = a.shape[0]
        d = np.diff(a.indptr).astype(np.int64)
        mask = a + sp.eye(n, dtype=np.int64, format="csr")
        t, inside, c, degree_edges, walks, cycles = self.products(a, mask, d)
        direct, active, names = [], [], []
        direct_stats = []
        for key, matrix in relations_from_products(a, t, t, inside, c, degree_edges, walks,
                                                   direct_only=True):
            matrix.eliminate_zeros()
            if structure_stats:
                direct_stats.append(relation_row_statistics(matrix))
            keep = np.diff(matrix.indptr) > 0
            active.append(keep)
            direct.append(normalize(matrix)[keep])
            names.append(key)
        if tuple(names) != DIRECT:
            raise ValueError("Unexpected direct orbit order")
        self.direct = _Product(sp.vstack(direct, format="csr"), symmetric=False, dtype=np.float32)
        del direct
        self.a = _Product(a)
        self.t = _Product(t)
        self.c = _Product(c, symmetric=False)
        self.ct = _Product(c.T, symmetric=False)
        self.degree_edges = _Product(degree_edges)
        self.walk_edges = _Product(walks)
        self.cycles = _Product(cycles)
        self.inside = _Product(inside - inside.multiply(mask))
        self.register_buffer("degree", torch.from_numpy(d[:, None]).double(), persistent=False)
        # Applying the same linear maps to ones gives exact row counts in float64.
        totals = self._indirect(torch.ones((n, 1), dtype=torch.float64)).flatten()
        if totals.min() < 0 or not torch.equal(totals, totals.round()):
            raise ValueError("Invalid indirect orbit counts")
        present = totals > 0
        self.register_buffer("selected", present.nonzero().flatten(), persistent=False)
        self.register_buffer("scale", totals[present, None].reciprocal(), persistent=False)
        self.register_buffer("active", torch.cat((torch.from_numpy(np.stack(active)),
                             present.view(len(INDIRECT), n))), persistent=False)
        stats = None
        if structure_stats:
            stats = self._structure_stats(n, direct_stats, totals)
        self.register_buffer("structure_stats", stats, persistent=False)

    def _structure_stats(self, n, direct_stats, totals):
        """Exact per-row count statistics without materializing indirect matrices.

        Each identity block reveals a bounded set of columns of every indirect
        count matrix. Accumulating c*log(c) yields entropy as log(s)-sum(c*log(c))/s.
        """
        shape = (len(INDIRECT), n)
        indirect_totals = torch.zeros(shape, dtype=torch.float64)
        indirect_neighbors = torch.zeros(shape, dtype=torch.float64)
        indirect_count_logs = torch.zeros(shape, dtype=torch.float64)
        block_size = max(1, min(64, 262144 // max(n, 1)))
        with torch.no_grad():
            for start in range(0, n, block_size):
                stop = min(start + block_size, n)
                basis = torch.zeros((n, stop - start), dtype=torch.float64)
                basis[torch.arange(start, stop), torch.arange(stop - start)] = 1
                counts = self._indirect(basis).view(len(INDIRECT), n, -1)
                if counts.min() < 0 or not torch.equal(counts, counts.round()):
                    raise ValueError("Invalid indirect orbit counts in structural statistics")
                indirect_totals += counts.sum(dim=-1)
                indirect_neighbors += (counts > 0).sum(dim=-1)
                indirect_count_logs += (counts * counts.clamp_min(1).log()).sum(dim=-1)
        if not torch.equal(indirect_totals.flatten(), totals):
            raise ValueError("Indirect structural statistics do not match orbit totals")

        entropy = torch.where(indirect_totals > 0,
                              indirect_totals.clamp_min(1).log()
                              - indirect_count_logs / indirect_totals.clamp_min(1), 0)
        indirect_stats = [(indirect_totals[i].numpy(), indirect_neighbors[i].numpy(), entropy[i].numpy())
                          for i in range(len(INDIRECT))]
        return pack_structure_stats(direct_stats + indirect_stats)

    def _indirect(self, x):
        # D is the degree diagonal. Subtract edge and diagonal terms from each
        # product. Use float64 for cancellation before returning float32 messages.
        ax = self.a(x)
        aax = self.a(ax)
        tx = self.t(x)
        k = aax - tx - self.degree*x
        kd = self.a(self.a(self.degree*x)) - self.t(self.degree*x) - self.degree.square()*x
        pairs = self.cycles(x)
        inside = self.inside(x)
        cy = self.a(tx) - self.c(x) - 2*inside
        xc = self.t(ax) - self.ct(x) - 2*inside
        outer = self.a(self.degree*ax) - self.degree_edges(x) - 2*k - 2*inside - xc - cy
        path = self.a(aax) - self.walk_edges(x) - cy - xc - 2*inside
        by_key = {"1--1": k, "4--5": kd - k - 2*pairs - cy,
                  "5--4": (self.degree - 1)*k - 2*pairs - xc, "6--6": outer,
                  "8--8": pairs - inside, "9--10": cy, "10--9": xc,
                  "12--12": inside, "4---4": path}
        return torch.cat([by_key[key] for key in INDIRECT])

    def forward(self, x):
        indirect = self._indirect(x.double()).index_select(0, self.selected)
        return torch.cat((self.direct(x), (indirect*self.scale).to(x.dtype)))
