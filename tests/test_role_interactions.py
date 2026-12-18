import itertools
import unittest

import numpy as np
import scipy.sparse as sp
import torch

from config import CONFIGS, ROLE_ENCODINGS
from models.extensions import EdgeExtensions, PATTERNS
from models.model import RouteQK
from models.orbits import build_operators
from models.role_interactions import SLOT_RELATIONS, slot_matrices


def explicit_events(a):
    n = len(a)
    expected = {(pair, closed): np.zeros((2, n, n), dtype=np.int64)
                for pair, closed, _, _ in SLOT_RELATIONS}
    for i, j in zip(*a.nonzero()):
        roles = {v: { (1, 1): "C", (1, 0): "L", (0, 1): "R", (0, 0): "Z"}[a[i, v], a[j, v]]
                 for v in range(n) if v not in (i, j)}
        for u, v in itertools.permutations(roles, 2):
            pattern = roles[u] + roles[v]
            key = (pattern, bool(a[u, v]))
            if key in expected:
                expected[key][0, i, u] += 1
                expected[key][1, i, v] += 1
    return expected


class RoleInteractionTests(unittest.TestCase):
    def test_all_four_vertex_graphs_and_random_overlaps(self):
        rng = np.random.default_rng(42)
        graphs = []
        pairs = list(itertools.combinations(range(4), 2))
        for mask in range(64):
            a = np.zeros((4, 4), dtype=np.int64)
            for bit, (u, v) in enumerate(pairs):
                a[u, v] = a[v, u] = (mask >> bit) & 1
            graphs.append(a)
        for _ in range(12):
            a = np.triu(rng.integers(0, 2, (8, 8)), k=1)
            graphs.append(a + a.T)
        for a in graphs:
            expected = explicit_events(a)
            for pair, closed, left, right in slot_matrices(sp.csr_matrix(a)):
                np.testing.assert_array_equal(left.toarray(), expected[pair, closed][0])
                np.testing.assert_array_equal(right.toarray(), expected[pair, closed][1])

    def test_extension_pair_moments(self):
        a = np.array([[0,1,1,1,0], [1,0,1,0,1], [1,1,0,1,0],
                      [1,0,1,0,1], [0,1,0,1,0]], dtype=np.int64)
        z = torch.arange(15, dtype=torch.double).view(5,3) - 4
        bank = EdgeExtensions(sp.csr_matrix(a)).double()
        for mode in ("role-product", "role-difference"):
            expected = torch.zeros(5, 6, 3, dtype=torch.double)
            count = torch.zeros(5, 6, 1, dtype=torch.double)
            for i, j in zip(*a.nonzero()):
                roles = {v: {(1,1): "C", (1,0): "L", (0,1): "R", (0,0): "Z"}[a[i,v], a[j,v]]
                         for v in range(5) if v not in (i,j)}
                for u, v in itertools.permutations(roles, 2):
                    pattern = roles[u] + roles[v]
                    if pattern not in PATTERNS[3:]:
                        continue
                    p = PATTERNS[3:].index(pattern)
                    expected[i, p] += z[u] * z[v] if mode == "role-product" else (z[u] - z[v]).square()
                    count[i,p] += 1
            torch.testing.assert_close(bank.pair_moments(z, mode), expected / count.clamp_min(1))

    def test_modes_train_and_initial_gate_matches_backbone(self):
        edges = np.array([[0,1],[1,2],[2,0],[1,3],[3,4]])
        x = torch.randn(6, 7)
        cfg = CONFIGS["chameleon"]
        torch.manual_seed(42)
        backbone = RouteQK(7, 3, cfg, "backbone").eval()
        expected = backbone(x, build_operators(edges, 6, branch="backbone"))
        from config import ROLE_STAT_ENCODINGS, ROLE_PAIR_ENCODINGS
        for mode in ROLE_ENCODINGS:
            branch = ("role-stats" if mode in ROLE_STAT_ENCODINGS else "edge" if mode in ROLE_PAIR_ENCODINGS
                      else "closure-features" if mode == "closure-feature" else "role-pool")
            ops = build_operators(edges, 6, branch=branch)
            torch.manual_seed(42)
            model = RouteQK(7, 3, cfg, mode).eval()
            actual = model(x, ops)
            torch.testing.assert_close(actual, expected)
            optimizer = torch.optim.Adam(model.parameters())
            for _ in range(2):
                optimizer.zero_grad()
                model(x, ops).square().sum().backward()
                optimizer.step()
            self.assertTrue(torch.isfinite(model(x, ops)).all())


if __name__ == "__main__":
    unittest.main()
