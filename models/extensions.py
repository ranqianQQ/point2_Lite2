"""Rooted moments of distinct extensions of the same oriented edge."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import torch
from torch import nn
from torch.nn import functional as F

from config import EDGE_ENCODINGS
from .layers import BackboneRoute
from .orbits import sparse_tensor


# C = common neighbors, L = root-only, R = partner-only (both endpoints excluded).
# Repeated slots are ordered draws WITHOUT replacement. The two extension
# vertices may or may not be adjacent. These are not induced 4-node orbits.
PATTERNS = ("C", "L", "R", "CC", "CL", "CR", "LL", "LR", "RR")
# For every pattern: a partner mean, one mean per distinct extension role,
# and one joint (or independently remixed) diagonal moment.
CHANNELS = sum(2 + len(set(p)) for p in PATTERNS)


class EdgeExtensions(nn.Module):
    """Factor a sum over rooted triples/quadruples using sparse edge incidence."""

    def __init__(self, a: sp.csr_matrix):
        super().__init__()
        u, v = sp.triu(a, k=1).nonzero()
        # Only one row per undirected edge. Avoid a full edge x vertex product.
        parts = []
        for start in range(0, len(u), 4096):
            s = slice(start, start + 4096)
            parts.append(a[u[s]].multiply(a[v[s]]))
        common = sp.vstack(parts, format="csr") if parts else sp.csr_matrix((0, a.shape[0]))
        i, j = np.r_[u, v], np.r_[v, u]
        degree = np.diff(a.indptr).astype(np.int64)
        c = np.tile(np.diff(common.indptr).astype(np.int64), 2)
        sizes = {"C": c, "L": degree[i] - 1 - c, "R": degree[j] - 1 - c}
        mass = []
        for pattern in PATTERNS:
            count = sizes[pattern[0]]
            if len(pattern) == 2:
                count = count * (sizes[pattern[1]] - int(pattern[0] == pattern[1]))
            totals = np.zeros(a.shape[0], dtype=np.int64)
            np.add.at(totals, i, count)
            mass.append(totals)

        def buffer(name, value):
            self.register_buffer(name, value, persistent=False)
        buffer("root", torch.from_numpy(i).long())
        buffer("partner", torch.from_numpy(j).long())
        buffer("sizes", torch.from_numpy(np.stack(list(sizes.values()))).unsqueeze(-1))
        buffer("mass", torch.from_numpy(np.stack(mass)).unsqueeze(-1))
        buffer("adj", sparse_tensor(a))
        buffer("common", sparse_tensor(common))

    def forward(self, z: torch.Tensor, mode: str = "edge-joint") -> torch.Tensor:
        """Return [nodes, channels, width]. Empty patterns have all-zero channels."""
        if mode not in EDGE_ENCODINGS:
            raise ValueError(f"Unknown extension encoding: {mode}")
        full = mode == "edge-joint"
        x = torch.cat((z, z.square()), dim=1) if full else z
        neighbors = torch.sparse.mm(self.adj, x)
        c = torch.sparse.mm(self.common, x).repeat(2, 1)
        i, j = self.root, self.partner
        other = x.index_select(0, j)
        left = neighbors.index_select(0, i) - other - c
        right = neighbors.index_select(0, j) - x.index_select(0, i) - c
        width = z.size(1)
        anchor = other[:, :width]
        sizes = dict(zip("CLR", self.sizes.to(z.dtype).unbind()))
        sums = dict(zip("CLR", (c, left, right)))
        totals = self.mass.to(z.dtype).clamp_min(1).unbind()

        def pool(value, total):
            return z.new_zeros(z.shape).index_add_(0, i, value) / total

        channels = []
        for pattern, total in zip(PATTERNS, totals):
            a = pattern[0]
            na, sa = sizes[a], sums[a][:, :width]
            if len(pattern) == 1:
                means = [pool(anchor * na, total), pool(sa * (na > 0), total)]
                if mode != "edge-marginal":
                    moment = pool(anchor * sa * (na > 0), total)
                else:
                    moment = means[0] * means[1]
            else:
                b = pattern[1]
                nb, sb = sizes[b], sums[b][:, :width]
                distinct = nb - int(a == b)
                valid = (na > 0) & (distinct > 0)
                # Each role mean is weighted by its number of completions.
                means = [pool(anchor * (na * distinct), total),
                         pool(sa * distinct * valid, total)]
                if a != b:
                    means.append(pool(sb * na * valid, total))
                if full:
                    pairs = sa * sb
                    if a == b:
                        pairs = pairs - sums[a][:, width:]
                    moment = pool(anchor * pairs * valid, total)
                else:
                    # Independent slots, conditional on the same root and pattern.
                    moment = means[0] * means[1] * means[-1]
            channels.extend(means)
            channels.append(moment)
        return torch.stack(channels, dim=1)

    def pair_moments(self, z, mode):
        """Exact elementwise products or squared distances of the two extensions."""
        x = torch.cat((z, z.square()), dim=1)
        neighbors = torch.sparse.mm(self.adj, x)
        common = torch.sparse.mm(self.common, x).repeat(2, 1)
        i, j = self.root, self.partner
        sums = dict(zip("CLR", (common, neighbors[i] - x[j] - common,
                                neighbors[j] - x[i] - common)))
        sizes = dict(zip("CLR", self.sizes.to(z.dtype).unbind()))
        channels = []
        for pattern, mass in zip(PATTERNS[3:], self.mass[3:]):
            a, b = pattern
            sa, qa = sums[a].chunk(2, dim=1)
            sb, qb = sums[b].chunk(2, dim=1)
            na, nb = sizes[a], sizes[b]
            repeated = int(a == b)
            valid = (na > 0) & (nb > repeated)
            product = sa * sb - repeated * qa
            if mode == "role-product":
                value = product
            elif mode == "role-difference":
                value = ((nb - repeated) * qa + (na - repeated) * qb - 2 * product).clamp_min(0)
            else:
                raise ValueError(f"Unknown pair moment: {mode}")
            channels.append(z.new_zeros(z.shape).index_add_(0, i, value * valid) /
                            mass.to(z.dtype).clamp_min(1))
        return torch.stack(channels, dim=1)


class ExtensionRoute(BackboneRoute):
    """Replace the orbit bank and its attention with a shared-edge readout."""

    def __init__(self, hidden_dim, width, mode):
        super().__init__(hidden_dim)
        self.structure_encoding = mode
        self.project = nn.Linear(hidden_dim, width, bias=False)
        self.mix = nn.Linear(CHANNELS * width, width, bias=False)
        self.output = nn.Linear(width, hidden_dim, bias=False)
        nn.init.zeros_(self.output.weight)
        self.gate = nn.Linear(hidden_dim + width, hidden_dim)

    def forward(self, hidden, own, zero, graph):
        if graph.extensions is None:
            raise ValueError("Edge extensions are required for this branch")
        base = super().forward(hidden, own, zero, graph)
        z = self.project(own)
        z = F.layer_norm(z, (z.size(-1),))
        features = graph.extensions(z, self.structure_encoding)
        context = F.gelu(self.mix(features.flatten(1)))
        gate = self.gate(torch.cat((base, context), dim=1)).sigmoid()
        return base + gate * self.output(context)
