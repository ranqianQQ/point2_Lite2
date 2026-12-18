"""Node-wise channel fusion and graphlet attention."""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F

from config import Config, ORBIT_ENCODINGS
from .orbits import NUM_RELATIONS, GraphOperators


def projection(in_dim: int, config: Config, dropout: float) -> nn.Sequential:
    layers = [nn.Dropout(dropout), nn.Linear(in_dim, config.hidden_dim)]
    if config.normalization == "batch":
        layers.append(nn.BatchNorm1d(config.hidden_dim))
    elif config.normalization == "layer":
        layers.append(nn.LayerNorm(config.hidden_dim))
    if config.relu:
        layers.append(nn.ReLU())
    return nn.Sequential(*layers)


class ChannelFusion(nn.Module):
    """Mix hops 0 through K with node-specific attention."""

    def __init__(self, width: int, channels: int):
        super().__init__()
        self.weights = nn.ParameterList([nn.Parameter(torch.empty(width, width)) for _ in range(channels)])
        self.vectors = nn.ParameterList([nn.Parameter(torch.empty(width, 1)) for _ in range(channels)])
        self.norms = nn.ModuleList([nn.LayerNorm(width) for _ in range(channels)])
        self.interaction = nn.Parameter(torch.empty(channels, channels))
        bound = 1 / math.sqrt(width)
        for weight, vector in zip(self.weights, self.vectors):
            nn.init.uniform_(weight, -bound, bound)
            nn.init.uniform_(vector, -1, 1)
        nn.init.uniform_(self.interaction, -1 / math.sqrt(channels), 1 / math.sqrt(channels))

    def forward(self, hops: list[torch.Tensor]) -> torch.Tensor:
        channels = [F.relu(x @ w) for x, w in zip(hops, self.weights)]
        scores = torch.cat([norm(x) @ v for x, norm, v in
                            zip(channels, self.norms, self.vectors)], dim=1)
        weights = (scores.sigmoid() @ self.interaction / len(hops)).softmax(dim=1)
        return len(hops) * (weights.unsqueeze(-1) * torch.stack(channels, dim=1)).sum(dim=1)


class GraphLayer(nn.Module):
    """Return the fused representation and the zero-hop input used in fusion."""

    def __init__(self, in_dim: int, config: Config, *, cached=False):
        super().__init__()
        self.input = nn.Identity()
        dropout = config.input_dropout
        if config.pre_project:
            self.input = projection(in_dim, config, dropout)
            in_dim = config.hidden_dim
            dropout = config.hidden_dropout
        self.transforms = nn.ModuleList(
            projection(in_dim, config, dropout) for _ in range(config.hops + 1)
        )
        self.bias = None if cached else nn.Parameter(torch.zeros(config.hops, in_dim))
        self.fusion = ChannelFusion(config.hidden_dim, config.hops + 1)

    def forward(self, x: torch.Tensor, adjacency: torch.Tensor, input_hops=()) -> tuple[torch.Tensor, torch.Tensor]:
        if self.bias is None:
            if len(input_hops) != len(self.transforms):
                raise ValueError("Missing precomputed input hops")
            hops = [layer(h) for layer, h in zip(self.transforms, input_hops)]
        else:
            x = self.input(x)
            hops = [self.transforms[0](x)]
            for i in range(1, len(self.transforms)):
                x = torch.sparse.mm(adjacency, x) + self.bias[i - 1]
                hops.append(self.transforms[i](x))
        return self.fusion(hops), hops[0]


class RelationInteraction(nn.Module):
    """Exchange difference messages among a node's distinct active relations."""

    def __init__(self, width: int):
        super().__init__()
        self.query = nn.Linear(width, width, bias=False)
        self.key = nn.Linear(width, width, bias=False)
        self.value = nn.Linear(width, width, bias=False)
        self.output = nn.Linear(width, width, bias=False)
        nn.init.zeros_(self.output.weight)

    def forward(self, values: torch.Tensor, active: torch.Tensor,
                role: torch.Tensor) -> torch.Tensor:
        tokens = values.transpose(0, 1)
        valid = active.transpose(0, 1)
        identity = role.squeeze(1).unsqueeze(0)
        query = self.query(tokens + identity)
        key = self.key(tokens + identity)
        projected = self.value(tokens)
        scores = torch.matmul(query, key.transpose(-1, -2)) / math.sqrt(tokens.size(-1))
        nonself = ~torch.eye(tokens.size(1), dtype=torch.bool, device=tokens.device)
        allowed = valid.unsqueeze(-1) & valid.unsqueeze(-2) & nonself
        scores = scores.masked_fill(~allowed, torch.finfo(scores.dtype).min)
        weights = scores.softmax(dim=-1) * allowed
        # Linearity gives sum_s A_rs W(V_s - V_r) = sum_s A_rs W V_s - W V_r.
        # Empty rows must subtract nothing, including isolated relations.
        has_other = allowed.any(dim=-1, keepdim=True)
        difference = torch.matmul(weights, projected) - projected * has_other
        return (tokens + self.output(difference)).transpose(0, 1)


class BackboneRoute(nn.Module):
    """Same zero-hop router as RouteAttention, with no structural residual."""

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.router = nn.Linear(3 * hidden_dim, 1)
        nn.init.zeros_(self.router.weight)
        nn.init.constant_(self.router.bias, -3.0)

    def forward(self, hidden, own, zero, graph):
        fraction = self.router(torch.cat((zero, hidden, hidden - zero), dim=1)).sigmoid()
        return torch.lerp(hidden, zero, fraction)


class RouteAttention(nn.Module):
    """Route between fused and zero-hop features, then add gated orbit messages."""

    def __init__(self, hidden_dim: int, width: int, structure_encoding: str = "stats"):
        super().__init__()
        if structure_encoding not in ORBIT_ENCODINGS:
            raise ValueError(f"Unknown structure encoding: {structure_encoding}")
        self.structure_encoding = structure_encoding
        self.project = nn.Linear(hidden_dim, width, bias=False)
        self.output = nn.Linear(width, hidden_dim, bias=False)
        nn.init.zeros_(self.output.weight)
        self.gate = nn.Linear(hidden_dim + width, hidden_dim)
        self.gamma = nn.Parameter(torch.ones(NUM_RELATIONS, 1, width))
        self.beta = nn.Parameter(torch.zeros(NUM_RELATIONS, 1, width))
        self.prior = nn.Parameter(torch.zeros(NUM_RELATIONS, 1))
        self.query = nn.Linear(width, width, bias=False)
        self.key = nn.Linear(width, width, bias=False)
        self.role = nn.Parameter(torch.zeros(NUM_RELATIONS, 1, width))
        self.scale = nn.Parameter(torch.tensor(math.log2(NUM_RELATIONS)))
        self.router = nn.Linear(3 * hidden_dim, 1)
        nn.init.zeros_(self.router.weight)
        nn.init.constant_(self.router.bias, -3.0)
        # Shared across nodes and relations; zero output starts from the baseline.
        self.structure_score = None
        if structure_encoding in ("stats", "stats-film", "stats-irfi"):
            self.structure_score = nn.Sequential(nn.Linear(4, width), nn.ReLU(), nn.Linear(width, 1))
            nn.init.zeros_(self.structure_score[-1].weight)
            nn.init.zeros_(self.structure_score[-1].bias)
        self.profile = None
        if structure_encoding in ("profile", "profile-linear", "profile-noglobal"):
            self.profile = nn.Sequential(nn.Linear(NUM_RELATIONS * 4, width), nn.ReLU(),
                                         nn.Linear(width, width), nn.ReLU())
            self.profile_hidden = nn.Linear(4 + 2 * width, width)
            self.profile_output = nn.Linear(width, 1)
            nn.init.zeros_(self.profile_output.weight)
            nn.init.zeros_(self.profile_output.bias)
            self.structure_scale = nn.Parameter(torch.tensor(1.0))
        self.structure_film = None
        if structure_encoding == "stats-film":
            # Added after the Stats parameters so their seeded initialization stays identical.
            self.structure_film = nn.Linear(4, 2 * width)
            nn.init.zeros_(self.structure_film.weight)
            nn.init.zeros_(self.structure_film.bias)
        # Created after Stats to preserve all original seeded parameters.
        self.relation_interaction = RelationInteraction(width) if structure_encoding == "stats-irfi" else None

    def propagate(self, x: torch.Tensor, graph: GraphOperators) -> torch.Tensor:
        # Restore the relation-major layout after multiplying only nonempty rows.
        packed = graph.orbits(x) if isinstance(graph.orbits, nn.Module) else torch.mm(graph.orbits, x)
        messages = x.new_zeros(graph.active.numel(), x.size(1))
        messages.index_copy_(0, graph.positions, packed)
        return messages.view(NUM_RELATIONS, x.size(0), -1)

    def forward(self, hidden: torch.Tensor, own: torch.Tensor, zero: torch.Tensor,
                graph: GraphOperators, *, return_diagnostics: bool = False):
        fraction = self.router(torch.cat((zero, hidden, hidden - zero), dim=1)).sigmoid()
        base = torch.lerp(hidden, zero, fraction)

        messages = self.propagate(self.project(own), graph)
        # The query uses the original multi-hop representation, before routing.
        query = F.normalize(self.query(self.project(hidden)), dim=-1, eps=1e-6)
        active = graph.active
        if self.structure_film is None:
            values = F.gelu(messages * self.gamma + self.beta)
        else:
            if graph.structure_stats is None:
                raise ValueError("Relation structure statistics are required for stats-film encoding")
            delta_gamma, delta_beta = self.structure_film(graph.structure_stats).chunk(2, dim=-1)
            values = F.gelu(messages * (self.gamma + delta_gamma) + self.beta + delta_beta)
        if self.relation_interaction is not None:
            values = self.relation_interaction(values, active, self.role)
        keys = F.normalize(self.key(values) + self.role, dim=-1, eps=1e-6)
        scores = self.prior + self.scale * (query.unsqueeze(0) * keys).sum(-1)
        content_scores = scores if return_diagnostics else None
        raw = transformed = bias = None
        if self.structure_score is not None:
            if graph.structure_stats is None:
                raise ValueError("Relation structure statistics are required for stats encoding")
            raw = self.structure_score(graph.structure_stats).squeeze(-1)
            transformed = bias = raw
            scores = scores + bias
        if self.profile is not None:
            if graph.structure_stats is None:
                raise ValueError("Relation structure statistics are required for profile encoding")
            stats = graph.structure_stats
            profile = self.profile(stats.permute(1, 0, 2).reshape(stats.size(1), -1))
            if self.structure_encoding == "profile-noglobal":
                profile = torch.zeros_like(profile)
            # Split the first affine layer to avoid a large expanded concatenation.
            weight = self.profile_hidden.weight
            width = profile.size(-1)
            encoded = (F.linear(stats, weight[:, :4], self.profile_hidden.bias)
                       + F.linear(profile, weight[:, 4:4 + width]).unsqueeze(0)
                       + F.linear(self.role, weight[:, 4 + width:]))
            raw = self.profile_output(F.relu(encoded)).squeeze(-1)
            transformed = raw if self.structure_encoding == "profile-linear" else raw.tanh()
            bias = self.structure_scale * transformed
            scores = scores + bias
        scores = scores.masked_fill(~active, torch.finfo(scores.dtype).min)
        weights = scores.softmax(dim=0) * active
        context = (weights.unsqueeze(-1) * values).sum(dim=0)
        gate = self.gate(torch.cat((base, context), dim=1)).sigmoid()
        output = base + gate * self.output(context)
        if not return_diagnostics:
            return output
        content_masked = content_scores.masked_fill(~active, torch.finfo(content_scores.dtype).min)
        content_weights = content_masked.softmax(dim=0) * active
        diagnostics = dict(
            raw=None if raw is None else raw.detach(),
            transformed=None if transformed is None else transformed.detach(),
            bias=None if bias is None else bias.detach(),
            content_scores=content_scores.detach(),
            content_weights=content_weights.detach(),
            weights=weights.detach(),
            active=active.detach(),
            scale=None if self.profile is None else self.structure_scale.detach(),
        )
        return output, diagnostics
