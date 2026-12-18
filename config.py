"""Dataset-specific settings for MOFI."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EPOCHS = 2000
DEFAULT_DATASETS = ("chameleon", "roman-empire", "squirrel", "actor")
ORBIT_ENCODINGS = ("none", "stats", "stats-film", "stats-irfi", "profile",
                   "profile-linear", "profile-noglobal")
EDGE_ENCODINGS = ("edge-marginal", "edge-triples", "edge-joint")
TABLE_ENCODINGS = ("table-1", "table-2", "table-3")
ROLE_STAT_ENCODINGS = ("clr-role", "z-role", "z-joint", "closure", "closure-role",
                       "conditional-closure")
ROLE_POOL_ENCODINGS = ("role-pooling", "role-sum", "adaptive-role-aggregation", "closure-feature")
ROLE_PAIR_ENCODINGS = ("role-product", "role-difference")
ROLE_ENCODINGS = ROLE_STAT_ENCODINGS + ROLE_POOL_ENCODINGS + ROLE_PAIR_ENCODINGS
DIRECTED_ENCODINGS = ("dir-stat", "dir-prop", "dir-role", "dir-deg", "undir-stat",
                      "dir-shuffle", "dir-role-knn")
ROLE_GRAPH_ENCODINGS = ("role-knn", "role-knn-deg", "role-knn-rand")
POSITION_ENCODINGS = ("rwse",)
STRUCTURE_V2_ENCODINGS = DIRECTED_ENCODINGS + ROLE_GRAPH_ENCODINGS + POSITION_ENCODINGS
STRUCTURE_ENCODINGS = (ORBIT_ENCODINGS + ("backbone", "peers") + EDGE_ENCODINGS + TABLE_ENCODINGS
                       + ROLE_ENCODINGS + STRUCTURE_V2_ENCODINGS)


@dataclass(frozen=True)
class Config:
    graph_file: str
    hidden_dim: int
    orbit_dim: int
    depth: int
    learning_rate: float
    orbit_lr_multiplier: float
    weight_decay: float
    patience: int
    input_dropout: float
    hidden_dropout: float
    classifier_dropout: float
    pre_project: bool = True
    normalization: str = "none"
    relu: bool = True
    normalize_features: bool = False
    hops: int = 1
    cache_hops: bool = False


CONFIGS = {
    "blogcatalog": Config(
        graph_file="blogcatalog/raw/BlogCatalog.mat",
        hidden_dim=512, orbit_dim=32, depth=1, hops=1,
        learning_rate=0.001, orbit_lr_multiplier=1.0, weight_decay=5e-5, patience=100,
        input_dropout=0.8, hidden_dropout=0.8, classifier_dropout=0.9,
        normalization="layer",
    ),
    "roman-empire": Config(
        graph_file="roman_empire.npz",
        hidden_dim=256, orbit_dim=32, depth=5,
        learning_rate=0.005, orbit_lr_multiplier=1.0, weight_decay=5e-5, patience=200,
        input_dropout=0.5, hidden_dropout=0.2, classifier_dropout=0.4,
        normalization="batch",
    ),
    "chameleon": Config(
        graph_file="chameleon_filtered_directed.npz",
        hidden_dim=128, orbit_dim=32, depth=5,
        learning_rate=0.001, orbit_lr_multiplier=1.0, weight_decay=1e-4, patience=150,
        input_dropout=0.8, hidden_dropout=0.4, classifier_dropout=0.3,
        relu=False,
    ),
    "squirrel": Config(
        graph_file="squirrel_filtered_directed.npz",
        hidden_dim=128, orbit_dim=64, depth=2, hops=4,
        learning_rate=0.0025, orbit_lr_multiplier=1.0, weight_decay=0.0, patience=200,
        input_dropout=0.8, hidden_dropout=0.2, classifier_dropout=0.8,
        pre_project=False, normalize_features=True,
    ),
    "actor": Config(
        graph_file="actor/raw",
        hidden_dim=512, orbit_dim=32, depth=1, hops=1,
        learning_rate=0.0005, orbit_lr_multiplier=0.5, weight_decay=0.0, patience=100,
        input_dropout=0.1, hidden_dropout=0.8, classifier_dropout=0.9,
        pre_project=False, normalization="layer",
    ),
    "photo": Config(
        graph_file="photo/raw/amazon_electronics_photo.npz",
        hidden_dim=512, orbit_dim=32, depth=2, hops=2,
        learning_rate=0.001, orbit_lr_multiplier=1.0, weight_decay=0.0, patience=150,
        input_dropout=0.5, hidden_dropout=0.6, classifier_dropout=0.2,
        pre_project=False, normalization="batch",
    ),
    "pubmed": Config(
        graph_file="pubmed/raw/ind.pubmed",
        hidden_dim=128, orbit_dim=32, depth=1, hops=6,
        learning_rate=0.01, orbit_lr_multiplier=1.0, weight_decay=5e-4, patience=100,
        input_dropout=0.2, hidden_dropout=0.5, classifier_dropout=0.6,
        pre_project=False, cache_hops=True,
    ),
}
