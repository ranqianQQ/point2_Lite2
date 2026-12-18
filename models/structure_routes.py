"""First-layer residuals for directed statistics, directed propagation and role graphs."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .layers import BackboneRoute
from .structure_bank import DEGREE_FEATURES, DIRECTED_CHANNELS, DIRECTED_FEATURES, RWSE_STEPS


class DirectedRoute(BackboneRoute):
    """Gated residual fed by directed statistics, directed propagation, or both."""

    def __init__(self, hidden_dim: int, width: int, mode: str):
        super().__init__(hidden_dim)
        self.structure_encoding = mode
        self.use_stats = mode in ("dir-stat", "dir-role", "dir-deg", "undir-stat",
                                  "dir-shuffle", "dir-role-knn")
        self.use_prop = mode in ("dir-prop", "dir-role", "dir-role-knn")
        self.use_role = mode == "dir-role-knn"
        channels = 0
        if self.use_stats:
            count = DEGREE_FEATURES if mode == "dir-deg" else DIRECTED_FEATURES
            self.stats_mix = nn.Linear(count, width, bias=False)
            channels += width
        if self.use_prop or self.use_role:
            self.project = nn.Linear(hidden_dim, width, bias=False)
        if self.use_prop:
            self.prop_mix = nn.Linear(len(DIRECTED_CHANNELS) * width, width, bias=False)
            channels += width
        if self.use_role:
            self.role_mix = nn.Linear(width, width, bias=False)
            channels += width
        self.mix = nn.Linear(channels, width, bias=False)
        self.output = nn.Linear(width, hidden_dim, bias=False)
        nn.init.zeros_(self.output.weight)
        self.gate = nn.Linear(hidden_dim + width, hidden_dim)

    def forward(self, hidden, own, zero, graph):
        if graph.structure_bank is None:
            raise ValueError("A structure bank is required for directed encodings")
        base = super().forward(hidden, own, zero, graph)
        bank = graph.structure_bank
        parts = []
        if self.use_stats:
            if not hasattr(bank, "stats"):
                raise ValueError("Directed structural statistics are missing")
            parts.append(F.gelu(self.stats_mix(bank.stats)))
        if self.use_prop or self.use_role:
            z = F.layer_norm(self.project(own), (self.project.out_features,))
        if self.use_prop:
            messages = torch.cat([torch.sparse.mm(op, z) for op in bank.operators()], dim=1)
            parts.append(F.gelu(self.prop_mix(messages)))
        if self.use_role:
            parts.append(F.gelu(self.role_mix(torch.sparse.mm(bank.role_adj, z))))
        context = F.gelu(self.mix(torch.cat(parts, dim=1)))
        gate = self.gate(torch.cat((base, context), dim=1)).sigmoid()
        return base + gate * self.output(context)


class RoleGraphRoute(BackboneRoute):
    """Gated residual that aggregates non-neighbor attributes over a structural role graph."""

    def __init__(self, hidden_dim: int, width: int, mode: str):
        super().__init__(hidden_dim)
        self.structure_encoding = mode
        self.project = nn.Linear(hidden_dim, width, bias=False)
        self.mix = nn.Linear(width, width, bias=False)
        self.output = nn.Linear(width, hidden_dim, bias=False)
        nn.init.zeros_(self.output.weight)
        self.gate = nn.Linear(hidden_dim + width, hidden_dim)

    def forward(self, hidden, own, zero, graph):
        if graph.structure_bank is None or not hasattr(graph.structure_bank, "role_adj"):
            raise ValueError("A role graph is required for role-knn encodings")
        base = super().forward(hidden, own, zero, graph)
        z = F.layer_norm(self.project(own), (self.project.out_features,))
        context = F.gelu(self.mix(torch.sparse.mm(graph.structure_bank.role_adj, z)))
        gate = self.gate(torch.cat((base, context), dim=1)).sigmoid()
        return base + gate * self.output(context)


class PositionRoute(BackboneRoute):
    """Gated residual fed by global random-walk positional features."""

    def __init__(self, hidden_dim: int, width: int, mode: str):
        super().__init__(hidden_dim)
        self.structure_encoding = mode
        self.stats_mix = nn.Linear(RWSE_STEPS, width, bias=False)
        self.mix = nn.Linear(width, width, bias=False)
        self.output = nn.Linear(width, hidden_dim, bias=False)
        nn.init.zeros_(self.output.weight)
        self.gate = nn.Linear(hidden_dim + width, hidden_dim)

    def forward(self, hidden, own, zero, graph):
        if graph.structure_bank is None or not hasattr(graph.structure_bank, "stats"):
            raise ValueError("Random-walk positional features are missing")
        base = super().forward(hidden, own, zero, graph)
        context = F.gelu(self.mix(F.gelu(self.stats_mix(graph.structure_bank.stats))))
        gate = self.gate(torch.cat((base, context), dim=1)).sigmoid()
        return base + gate * self.output(context)
