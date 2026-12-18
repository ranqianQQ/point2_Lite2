"""Nonlocal attribute transport through shared rooted graphlet configurations."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import torch
from torch import nn

from .layers import BackboneRoute
from .role_tables import TABLE_WIDTH, mark_counts, degree_marks


def peer_incidence(bank):
    """One virtual vertex for each (root mark, pattern, ordered member marks)."""
    marks = degree_marks(torch.bincount(bank.root, minlength=bank.adj.size(0)))
    blocks = [sp.csr_matrix((counts / mass.clamp_min(1)).numpy())
              for _, counts, mass in mark_counts(bank, marks)]
    block = sp.hstack(blocks, format="coo")
    col = block.col + TABLE_WIDTH * marks.numpy()[block.row]
    return sp.csr_matrix((block.data, (block.row, col)), shape=(len(marks), 4 * TABLE_WIDTH))


def nonlocal_average(incidence, adjacency, x):
    """Apply row-normalized off-neighborhood B diag(1 / colsum B) B^T.

    The input is fixed, so both message passing steps are cached once. Compute
    only the dot products needed for removal, never an N x N peer matrix.
    """
    b = incidence.astype(np.float64)
    totals = b.sum(0).A1
    scale = np.divide(1., totals, out=np.zeros_like(totals), where=totals > 0)
    to_group = b.multiply(scale).tocsr()
    n = b.shape[0]
    mask = adjacency.maximum(sp.eye(n, format="csr")).tocsr()
    i, j = mask.nonzero()
    values = np.empty(len(i), dtype=np.float64)
    for start in range(0, len(i), 2048):
        part = slice(start, start + 2048)
        values[part] = to_group[i[part]].multiply(b[j[part]]).sum(1).A1
    excluded = sp.csr_matrix((values, (i, j)), shape=(n, n))
    excluded.eliminate_zeros()
    remaining = b.sum(1).A1 - excluded.sum(1).A1
    # Do not amplify roundoff on rows with no remote matches.
    valid = remaining > 1e-12
    out = np.zeros_like(x, dtype=np.float32)
    for start in range(0, x.shape[1], 128):
        part = slice(start, start + 128)
        block = x[:, part].astype(np.float64, copy=False)
        remote = b @ (to_group.T @ block) - excluded @ block
        out[valid, part] = remote[valid] / remaining[valid, None]
    return out


def peer_features(bank, features):
    b = peer_incidence(bank)
    i, j = bank.root.numpy(), bank.partner.numpy()
    adj = sp.csr_matrix((np.ones(len(i)), (i, j)), shape=(b.shape[0], b.shape[0]))
    return torch.from_numpy(nonlocal_average(b, adj, features.numpy()))


class PeerRoute(BackboneRoute):
    """Read nonlocal raw attributes independently of local graph propagation."""

    def __init__(self, in_dim, config, classes):
        super().__init__(config.hidden_dim)
        self.readout = nn.Sequential(
            nn.Dropout(config.input_dropout),
            nn.Linear(in_dim, config.orbit_dim, bias=False),
            nn.LayerNorm(config.orbit_dim, elementwise_affine=False),
            nn.GELU(),
            nn.Linear(config.orbit_dim, classes, bias=False),
        )
        nn.init.zeros_(self.readout[-1].weight)
