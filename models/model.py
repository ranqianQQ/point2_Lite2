"""MOFI node classifier."""
import torch
from torch import nn
from torch.nn import functional as F

from config import (Config, DIRECTED_ENCODINGS, EDGE_ENCODINGS, POSITION_ENCODINGS,
                    ROLE_ENCODINGS, ROLE_GRAPH_ENCODINGS, TABLE_ENCODINGS)
from .extensions import ExtensionRoute
from .layers import BackboneRoute, GraphLayer, RouteAttention
from .orbits import GraphOperators
from .peers import PeerRoute
from .role_tables import TableRoute
from .role_interactions import RoleRoute
from .structure_routes import DirectedRoute, PositionRoute, RoleGraphRoute


class RouteQK(nn.Module):
    """Combine local propagation with the configured structural branch."""

    def __init__(self, in_dim: int, num_classes: int, config: Config,
                 structure_encoding: str = "stats"):
        super().__init__()
        self.first = GraphLayer(in_dim, config, cached=config.cache_hops)
        self.layers = nn.ModuleList(
            GraphLayer(config.hidden_dim, config) for _ in range(config.depth - 1)
        )
        self.classifier = nn.Sequential(
            nn.Dropout(config.classifier_dropout),
            nn.Linear(config.hidden_dim, num_classes),
        )
        if structure_encoding == "backbone":
            self.attention = BackboneRoute(config.hidden_dim)
        elif structure_encoding == "peers":
            self.attention = PeerRoute(in_dim, config, num_classes)
        elif structure_encoding in EDGE_ENCODINGS:
            self.attention = ExtensionRoute(config.hidden_dim, config.orbit_dim, structure_encoding)
        elif structure_encoding in TABLE_ENCODINGS:
            self.attention = TableRoute(config.hidden_dim, config.orbit_dim, structure_encoding)
        elif structure_encoding in ROLE_ENCODINGS:
            self.attention = RoleRoute(config.hidden_dim, config.orbit_dim, structure_encoding)
        elif structure_encoding in DIRECTED_ENCODINGS:
            self.attention = DirectedRoute(config.hidden_dim, config.orbit_dim, structure_encoding)
        elif structure_encoding in ROLE_GRAPH_ENCODINGS:
            self.attention = RoleGraphRoute(config.hidden_dim, config.orbit_dim, structure_encoding)
        elif structure_encoding in POSITION_ENCODINGS:
            self.attention = PositionRoute(config.hidden_dim, config.orbit_dim, structure_encoding)
        else:
            self.attention = RouteAttention(config.hidden_dim, config.orbit_dim, structure_encoding)

    def forward(self, features: torch.Tensor, graph: GraphOperators) -> torch.Tensor:
        hidden, own = self.first(features, graph.adjacency, graph.input_hops)
        zero = F.relu(own @ self.first.fusion.weights[0])
        hidden = self.attention(hidden, own, zero, graph)
        for layer in self.layers:
            hidden, _ = layer(hidden, graph.adjacency)
        logits = self.classifier(hidden)
        if isinstance(self.attention, PeerRoute):
            if graph.peer_features is None:
                raise ValueError("Precomputed peer features are required")
            logits = logits + self.attention.readout(graph.peer_features)
        return logits
