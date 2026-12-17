"""MOFI node classifier."""
import torch
from torch import nn
from torch.nn import functional as F

from config import Config
from .layers import GraphLayer, RouteAttention
from .orbits import GraphOperators


class RouteQK(nn.Module):
    """Inject routed orbit messages once, after the first multi-hop block."""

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
        self.attention = RouteAttention(config.hidden_dim, config.orbit_dim, structure_encoding)

    def forward(self, features: torch.Tensor, graph: GraphOperators) -> torch.Tensor:
        hidden, own = self.first(features, graph.adjacency, graph.input_hops)
        zero = F.relu(own @ self.first.fusion.weights[0])
        hidden = self.attention(hidden, own, zero, graph)
        for layer in self.layers:
            hidden, _ = layer(hidden, graph.adjacency)
        return self.classifier(hidden)
