"""Checks for directed structural statistics, directed propagation and role graphs."""
import itertools
import unittest

import numpy as np
import scipy.sparse as sp
import torch

from config import CONFIGS, STRUCTURE_V2_ENCODINGS
from models.model import RouteQK
from models.orbits import build_operators
from models.structure_bank import (
    DIRECTED_CHANNELS,
    DIRECTED_FEATURES,
    DEGREE_FEATURES,
    RWSE_STEPS,
    StructureBank,
    directed_graphs,
    directed_operators,
    directed_statistics,
    random_walk_features,
    topk_role_graph,
)


def brute_directed_stats(edges, n):
    """Enumerate directed statistics directly over triples."""
    ad = {(u, v) for u, v in edges if u != v}
    out_deg = np.array([sum(1 for a, _ in ad if a == v) for v in range(n)], dtype=float)
    in_deg = np.array([sum(1 for _, b in ad if b == v) for v in range(n)], dtype=float)
    recip = np.array([sum(1 for u, w in ad if u == v and (w, u) in ad) for v in range(n)], dtype=float)
    source = np.zeros(n)
    sink = np.zeros(n)
    middle = np.zeros(n)
    cycle = np.zeros(n)
    for u, w in itertools.permutations(range(n), 2):
        for v in range(n):
            if v in (u, w):
                continue
            if (v, u) in ad and (v, w) in ad and (u, w) in ad:
                source[v] += 1
            if (u, v) in ad and (w, v) in ad and (u, w) in ad:
                sink[v] += 1
            if (u, v) in ad and (v, w) in ad and (u, w) in ad:
                middle[v] += 1
            if (v, u) in ad and (u, w) in ad and (w, v) in ad:
                cycle[v] += 1
    return out_deg, in_deg, recip, source, sink, middle, cycle


class StructureBranchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_directed_statistics_match_enumeration(self):
        edges = [(0, 1), (1, 0), (1, 2), (2, 0), (2, 3), (3, 4), (4, 2), (0, 4)]
        n = 5
        ad, recip, uni, au = directed_graphs(edges, n)
        stats = directed_statistics(ad, recip, au)
        self.assertEqual(stats.shape, (n, DIRECTED_FEATURES))
        out_deg, in_deg, rec, source, sink, middle, cycle = brute_directed_stats(edges, n)
        np.testing.assert_allclose(stats[:, 0], np.log1p(out_deg))
        np.testing.assert_allclose(stats[:, 1], np.log1p(in_deg))
        np.testing.assert_allclose(stats[:, 3], rec / np.maximum(1, out_deg))
        np.testing.assert_allclose(stats[:, 5], np.log1p(source))
        np.testing.assert_allclose(stats[:, 6], np.log1p(sink))
        np.testing.assert_allclose(stats[:, 7], np.log1p(middle))
        np.testing.assert_allclose(stats[:, 8], np.log1p(cycle))
        self.assertTrue(np.isfinite(stats).all())
        # Directed one-way part excludes reciprocal edges.
        self.assertEqual(uni.nnz, ad.nnz - recip.nnz)
        # Undirected control: in and out degrees coincide.
        control = directed_statistics(au, au, au)
        np.testing.assert_allclose(control[:, 0], control[:, 1])
        np.testing.assert_allclose(control[:, 2], 0.0)
        self.assertEqual(stats.shape[1], control.shape[1])

    def test_directed_operators_row_normalized(self):
        edges = [(0, 1), (1, 0), (1, 2), (2, 3)]
        ad, recip, uni, au = directed_graphs(edges, 4)
        ops = directed_operators(ad, recip, uni)
        self.assertEqual(len(ops), len(DIRECTED_CHANNELS))
        for matrix in ops:
            row_sums = np.asarray(matrix.sum(axis=1)).ravel()
            nonzero = row_sums > 1e-8
            np.testing.assert_allclose(row_sums[nonzero], 1.0, rtol=1e-6)
        # out operator of node 1 has mass on 0 and 2; in operator has mass from 0.
        out_op, in_op = ops[0], ops[1]
        np.testing.assert_allclose(out_op[1].toarray().ravel()[:4], [0.5, 0, 0.5, 0])
        np.testing.assert_allclose(in_op[0].toarray().ravel()[:4], [0, 1, 0, 0])

    def test_random_walk_features_and_role_graph(self):
        edges = [(0, 1), (1, 0), (1, 2), (2, 3), (3, 2), (3, 4), (4, 5), (5, 4), (0, 5)]
        n = 6
        _, _, _, au = directed_graphs(edges, n)
        rw = random_walk_features(au, steps=4)
        self.assertEqual(rw.shape, (n, 4))
        self.assertTrue(np.isfinite(rw).all())
        profile = np.random.default_rng(0).normal(size=(n, 6))
        role = topk_role_graph(profile, au, k=2)
        self.assertEqual(tuple(role.shape), (n, n))
        row_sums = torch.zeros(n).index_add_(0, role.indices()[0], role.values())
        np.testing.assert_allclose(row_sums.numpy(), 1.0, rtol=1e-5)
        banned = (au + sp.eye(n, format="csr")).tocsr()
        for i, j in zip(*role.indices().numpy()):
            self.assertEqual(banned[i, j], 0, msg=f"role graph kept banned edge {i}->{j}")
            self.assertNotEqual(i, j)

    def test_structure_bank_modes_and_controls(self):
        edges = [(0, 1), (1, 0), (1, 2), (2, 0), (2, 3), (3, 4), (4, 2), (0, 4)]
        n = 5
        bank = StructureBank(edges, n, "dir-stat")
        self.assertEqual(tuple(bank.stats.shape), (n, DIRECTED_FEATURES))
        degree = StructureBank(edges, n, "dir-deg")
        np.testing.assert_allclose(degree.stats.numpy(), bank.stats.numpy()[:, :DEGREE_FEATURES], atol=1e-5)
        shuffled = StructureBank(edges, n, "dir-shuffle")
        np.testing.assert_allclose(np.sort(shuffled.stats.numpy(), axis=0),
                                   np.sort(bank.stats.numpy(), axis=0), atol=1e-6)
        undirected = StructureBank(edges, n, "undir-stat")
        self.assertEqual(tuple(undirected.stats.shape), (n, DIRECTED_FEATURES))
        prop = StructureBank(edges, n, "dir-prop")
        self.assertEqual(len(prop.operators()), len(DIRECTED_CHANNELS))
        rwse = StructureBank(edges, n, "rwse")
        self.assertEqual(tuple(rwse.stats.shape), (n, RWSE_STEPS))
        for mode in ("role-knn", "role-knn-deg", "role-knn-rand", "dir-role-knn"):
            mode_bank = StructureBank(edges, n, mode)
            self.assertTrue(hasattr(mode_bank, "role_adj"))
        # Role-knn-deg uses nearest degree, not cosine sign.
        self.assertEqual(tuple(StructureBank(edges, n, "role-knn-deg").role_adj.shape), (n, n))

    def test_modes_match_backbone_at_initialization_and_train(self):
        edges = np.array([[0, 1], [1, 2], [2, 0], [1, 3], [3, 4], [4, 5], [5, 3], [0, 5]])
        n = 6
        x = torch.randn(n, 7)
        cfg = CONFIGS["chameleon"]
        torch.manual_seed(42)
        backbone = RouteQK(7, 3, cfg, "backbone").eval()
        expected = backbone(x, build_operators(edges, n, branch="backbone"))
        for mode in STRUCTURE_V2_ENCODINGS:
            with self.subTest(mode=mode):
                ops = build_operators(edges, n, branch="structure", structure_mode=mode)
                torch.manual_seed(42)
                model = RouteQK(7, 3, cfg, mode).eval()
                actual = model(x, ops)
                torch.testing.assert_close(actual, expected)
                optimizer = torch.optim.Adam(model.parameters())
                for _ in range(2):
                    optimizer.zero_grad()
                    model.train()
                    model(x, ops).square().sum().backward()
                    optimizer.step()
                self.assertTrue(torch.isfinite(model(x, ops)).all())


if __name__ == "__main__":
    unittest.main()
