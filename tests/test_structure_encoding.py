"""Checks for relation structural statistics and their use in attention."""
import unittest
from dataclasses import replace

import numpy as np
import scipy.sparse as sp
import torch

from models.layers import RouteAttention
from models.orbits import (
    NUM_RELATIONS,
    build_operators,
    pack_structure_stats,
    relation_row_statistics,
)


class StructureEncodingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_manual_statistics_include_scale_diversity_share_and_entropy(self):
        # Row 0 has counts 1 and 3; row 1 is empty. A second relation
        # contributes two more occurrences for row 0.
        first = sp.csr_matrix([[0, 1, 3], [0, 0, 0], [0, 0, 0]])
        second = sp.csr_matrix([[0, 2, 0], [0, 0, 0], [0, 0, 0]])
        stats = pack_structure_stats([relation_row_statistics(first),
                                      relation_row_statistics(second)])
        entropy = -0.25 * np.log(0.25) - 0.75 * np.log(0.75)
        np.testing.assert_allclose(stats[0, 0].numpy(),
                                   [np.log(5), np.log(3), 4 / 6, entropy], rtol=1e-6)
        np.testing.assert_allclose(stats[1, 0].numpy(),
                                   [np.log(3), np.log(2), 2 / 6, 0], rtol=1e-6)
        self.assertTrue(torch.equal(stats[:, 1], torch.zeros_like(stats[:, 1])))
        self.assertTrue(torch.isfinite(stats).all())

    def test_factored_matches_explicit_statistics_and_propagation(self):
        # Mixed motifs, asymmetric orbit relations and an isolated node.
        graphs = [
            (8, [(0, 1), (1, 2), (2, 0), (2, 3), (3, 4),
                 (4, 5), (5, 2), (1, 4), (4, 6)]),
            (7, [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)]),
            # A lone edge creates no 3- or 4-node graphlet relations.
            (3, [(0, 1)]),
            (3, []),
            # More than one identity block exercises the streaming accumulator.
            (66, [(i, i + 1) for i in range(64)]),
        ]
        for n, pairs in graphs:
            with self.subTest(n=n):
                edges = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
                explicit = build_operators(edges, n, structure_stats=True)
                factored = build_operators(edges, n, name="photo", structure_stats=True)
                self.assertEqual(explicit.structure_stats.shape, (NUM_RELATIONS, n, 4))
                self.assertTrue(torch.equal(explicit.active, factored.active))
                torch.testing.assert_close(explicit.structure_stats, factored.structure_stats,
                                           rtol=1e-6, atol=1e-6)
                x = torch.randn(n, 3)
                expected = explicit.orbits @ x
                torch.testing.assert_close(factored.orbits(x), expected, rtol=1e-5, atol=1e-6)
                self.assertTrue(torch.equal(explicit.structure_stats[:, -1],
                                            torch.zeros_like(explicit.structure_stats[:, -1])))

    def test_attention_baseline_switch_and_training(self):
        torch.manual_seed(17)
        edges = np.asarray([(0, 1), (1, 2), (2, 0), (2, 3), (3, 4),
                            (4, 5), (5, 2), (1, 4)], dtype=np.int64)
        graph = build_operators(edges, 7, structure_stats=True)
        no_stats = build_operators(edges, 7, structure_stats=False)
        self.assertIsNone(no_stats.structure_stats)
        baseline = RouteAttention(5, 4, structure_encoding="none")
        enhanced = RouteAttention(5, 4, structure_encoding="stats")
        enhanced.load_state_dict(baseline.state_dict(), strict=False)
        # Make the context observable while preserving the zero structural score.
        with torch.no_grad():
            baseline.output.weight.fill_(0.2)
            enhanced.output.weight.copy_(baseline.output.weight)
        hidden, own, zero = (torch.randn(7, 5) for _ in range(3))
        torch.testing.assert_close(baseline(hidden, own, zero, no_stats),
                                   enhanced(hidden, own, zero, graph))
        with self.assertRaises(ValueError):
            enhanced(hidden, own, zero, no_stats)

        # Set a nonconstant structural scorer and verify it affects the result.
        with torch.no_grad():
            enhanced.structure_score[0].weight.fill_(0.2)
            enhanced.structure_score[0].bias.fill_(0.1)
            enhanced.structure_score[-1].weight.fill_(0.4)
        out = enhanced(hidden.requires_grad_(), own, zero, graph)
        self.assertTrue(torch.isfinite(out).all())
        without_structural_variation = replace(graph, structure_stats=torch.zeros_like(graph.structure_stats))
        other = enhanced(hidden, own, zero, without_structural_variation)
        self.assertGreater((out - other).abs().max().item(), 1e-7)
        out.square().sum().backward()
        self.assertTrue(torch.isfinite(hidden.grad).all())
        grad = enhanced.structure_score[-1].weight.grad
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(grad.abs().sum().item(), 0)
        # Node 6 has no active orbit relations and receives only its routed base.
        fraction = enhanced.router(torch.cat((zero, hidden, hidden - zero), dim=1)).sigmoid()
        base = torch.lerp(hidden, zero, fraction)
        torch.testing.assert_close(out[-1], base[-1])


if __name__ == "__main__":
    unittest.main()
