"""Nonlocal transport must exclude self, direct neighbors and unmatched roots."""
from dataclasses import replace
from itertools import combinations
import unittest

import numpy as np
import scipy.sparse as sp
import torch

from config import CONFIGS
from models import RouteQK
from models.orbits import build_operators
from models.peers import nonlocal_average, peer_features, peer_incidence


class PeerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_factorization_matches_dense_walk_and_excludes_original_edges(self):
        rng = np.random.default_rng(143)
        for p in (0, .18, .53, .8, 1):
            edges = np.array([e for e in combinations(range(17), 2) if rng.random() < p],
                             dtype=np.int64).reshape(-1, 2)
            bank = build_operators(edges, 18, branch="edge").extensions
            incidence = peer_incidence(bank)
            adjacency = sp.csr_matrix(bank.adj.to_dense().numpy())
            b = incidence.toarray()
            weighted = b / np.where(b.sum(0) > 0, b.sum(0), 1)
            kernel = np.einsum("ik,jk->ij", weighted, b)
            np.fill_diagonal(kernel, 0)
            kernel[adjacency.toarray() > 0] = 0
            mass = kernel.sum(1, keepdims=True)
            expected = kernel / np.where(mass > 0, mass, 1)
            actual = nonlocal_average(incidence, adjacency, np.eye(18))
            np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-7)
            x = torch.from_numpy(rng.normal(size=(18, 260)).astype(np.float32))
            np.testing.assert_allclose(peer_features(bank, x), np.einsum("ij,jk->ik", expected, x.numpy()),
                                       rtol=1e-5, atol=1e-6)

    def test_remote_component_and_isolate(self):
        # Each K3 shares all its roles only with the opposite K3 after excluding edges.
        edges = np.asarray([(0, 1), (1, 2), (0, 2), (3, 4), (4, 5), (3, 5)])
        bank = build_operators(edges, 7, branch="edge").extensions
        x = torch.arange(7.).view(7, 1)
        remote = peer_features(bank, x)
        torch.testing.assert_close(remote.flatten(), torch.tensor([4., 4., 4., 1., 1., 1., 0.]))
        x[:3] += 100
        torch.testing.assert_close(peer_features(bank, x)[:3], remote[:3])
        perm = np.array([5, 0, 2, 4, 1, 3, 6])
        moved = build_operators(perm[edges], 7, branch="edge").extensions
        torch.testing.assert_close(peer_features(moved, x[perm.argsort()])[perm], peer_features(bank, x))

    def test_readout_starts_at_backbone_and_has_no_bias_for_unsupported_nodes(self):
        cfg = replace(CONFIGS["actor"], hidden_dim=8, orbit_dim=4)
        x = torch.randn(7, 3)
        graph = build_operators(np.asarray([(0, 1), (1, 2), (3, 4), (4, 5)]), 7, branch="edge")
        graph = replace(graph, peer_features=peer_features(graph.extensions, x), extensions=None)
        torch.manual_seed(43)
        model = RouteQK(3, 2, cfg, "peers").eval()
        torch.manual_seed(43)
        reference = RouteQK(3, 2, cfg, "backbone").eval()(x, graph)
        initial = model(x, graph)
        torch.testing.assert_close(initial, reference)
        initial[0, 0].backward()
        weight = model.attention.readout[-1].weight
        self.assertGreater(weight.grad.abs().sum().item(), 0)
        with torch.no_grad():
            weight.copy_(weight.grad)
            output = model(x, graph)
            self.assertGreater(output[0, 0], initial[0, 0])
            torch.testing.assert_close(output[-1], reference[-1])


if __name__ == "__main__":
    unittest.main()
