"""Exact joint distributions of discrete structural marks in rooted extensions."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .extensions import PATTERNS, EdgeExtensions
from .layers import BackboneRoute


# Column 0 is constant. The other columns are mutually orthogonal and sum to 0.
CONTRAST = torch.tensor([[1, 1, 1, 1], [1, -1, 1, -1],
                         [1, 1, -1, -1], [1, -1, -1, 1]], dtype=torch.float64)
TABLE_WIDTH = sum(4 ** (1 + len(p)) for p in PATTERNS)


def degree_marks(degree):
    """Four bins by empirical midrank. Tied degrees get the same mark."""
    ordered = degree.sort().values
    twice_midrank = (torch.searchsorted(ordered, degree)
                     + torch.searchsorted(ordered, degree, right=True))
    return torch.div(2 * twice_midrank, len(degree), rounding_mode="floor").clamp_max(3)


def contrast_basis(arity):
    """Kronecker basis on ordered marks. Order counts nonconstant slots."""
    basis = CONTRAST
    order = torch.arange(4).ne(0).long()
    for _ in range(arity - 1):
        basis = torch.kron(basis, CONTRAST)
        order = (order[:, None] + torch.arange(4).ne(0)).flatten()
    return basis, order


def mark_counts(bank: EdgeExtensions, marks):
    """Yield the same exact counts for table readout and nonlocal propagation."""
    n = bank.adj.size(0)
    i, j = bank.root, bank.partner
    if marks.shape != (n,) or marks.dtype != torch.long or i.device.type != "cpu":
        raise ValueError("Expected CPU graph and one integer mark per vertex")
    x = F.one_hot(marks, 4).double()
    neighbors = torch.sparse.mm(bank.adj.double(), x)
    c = torch.sparse.mm(bank.common.double(), x).repeat(2, 1)
    hist = {"C": c, "L": neighbors[i] - x[j] - c, "R": neighbors[j] - x[i] - c}
    # Index the anchor partner by its mark so it remains a separate slot.
    receiver = 4 * i + marks[j]
    for p, mass in zip(PATTERNS, bank.mass):
        h = hist[p[0]]
        if len(p) == 2:
            pairs = h.unsqueeze(2) * hist[p[1]].unsqueeze(1)
            if p[0] == p[1]:
                pairs.diagonal(dim1=1, dim2=2).sub_(h)
            h = pairs.flatten(1)
        totals = x.new_zeros(n * 4, h.size(1)).index_add_(0, receiver, h).view(n, -1)
        if not torch.equal(totals.sum(1, keepdim=True), mass.double()):
            raise ArithmeticError(f"Incorrect number of completions for {p}")
        yield p, totals, mass


@torch.no_grad()
def role_tables(bank: EdgeExtensions, marks=None):
    """Precompute on CPU, then discard edge incidence. No features or labels."""
    if marks is None:
        marks = degree_marks(torch.bincount(bank.root, minlength=bank.adj.size(0)))
    bases = {arity: contrast_basis(arity) for arity in (2, 3)}
    columns, orders = [], []
    for p, totals, mass in mark_counts(bank, marks):
        basis, order = bases[len(p) + 1]
        columns.append(((totals @ basis) / mass.clamp_min(1)).float())
        orders.append(order)
    return torch.cat(columns, dim=1), torch.cat(orders)


class TableRoute(BackboneRoute):
    """Read the same mark tables with an optional interaction-order cutoff."""

    def __init__(self, hidden_dim, width, mode):
        super().__init__(hidden_dim)
        self.structure_encoding = mode
        self.mix = nn.Linear(TABLE_WIDTH, width, bias=False)
        self.output = nn.Linear(width, hidden_dim, bias=False)
        nn.init.zeros_(self.output.weight)
        self.gate = nn.Linear(hidden_dim + width, hidden_dim)

    def forward(self, hidden, own, zero, graph):
        if graph.mark_table is None:
            raise ValueError("Missing role table")
        base = super().forward(hidden, own, zero, graph)
        table, orders = graph.mark_table
        limit = int(self.structure_encoding[-1])
        context = F.gelu(self.mix(table * (orders <= limit)))
        gate = self.gate(torch.cat((base, context), dim=1)).sigmoid()
        return base + gate * self.output(context)
