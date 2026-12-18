"""Exact colored witnesses and numerical checks on the original seven encoders."""
from collections import Counter
from dataclasses import replace
from itertools import combinations, permutations
import unittest

import numpy as np
import scipy.sparse as sp
import torch

from config import CONFIGS
from models import RouteQK
from models.orbits import build_operators, orbit_counts


def line_graph_example():
    """The line graph of K6 with red edges forming a C6 or two triangles."""
    pairs = list(combinations(range(6), 2))
    edges = [(i, j) for i, j in combinations(range(15), 2) if set(pairs[i]) & set(pairs[j])]
    cycle = {(i, i + 1) for i in range(5)} | {(0, 5)}
    triangles = set(combinations(range(3), 2)) | set(combinations(range(3, 6), 2))
    colors = [[p in red for p in pairs] for red in (cycle, triangles)]
    return np.asarray(edges, dtype=np.int64), torch.tensor(colors, dtype=torch.float32), 0


def shared_edge_example():
    """The square of the 4-cube with two balanced binary colorings."""
    edges = [(i, j) for i, j in combinations(range(16), 2) if bin(i ^ j).count("1") <= 2]
    sets = ({1, 2, 5, 6, 9, 10, 13, 14}, {1, 4, 5, 6, 9, 10, 11, 14})
    colors = [[i in red for i in range(16)] for red in sets]
    return np.asarray(edges, dtype=np.int64), torch.tensor(colors, dtype=torch.float32), 1


def adjacency(edges, n):
    a = np.zeros((n, n), dtype=np.int64)
    a[edges[:, 0], edges[:, 1]] = 1
    return a + a.T


class StructureWitnessTests(unittest.TestCase):
    def test_rook_and_shrikhande_need_the_edge_between_extensions(self):
        # Vertices are Z4 x Z4. Both graphs have degree 6 and exactly two
        # common neighbors per edge. Only the rook graph closes them into K4.
        pairs = list(combinations(range(16), 2))
        rook = [(i, j) for i, j in pairs if i // 4 == j // 4 or i % 4 == j % 4]
        generators = {(1, 0), (3, 0), (0, 1), (0, 3), (1, 1), (3, 3)}
        shrikhande = [(i, j) for i, j in pairs
                      if ((i // 4 - j // 4) % 4, (i - j) % 4) in generators]
        z = torch.ones(16, 1)
        for pairs, has_cliques in ((rook, True), (shrikhande, False)):
            edges = np.asarray(pairs, dtype=np.int64)
            a = adjacency(edges, 16)
            counts = dict(orbit_counts(sp.csr_matrix(a)))["14-14"].toarray()
            np.testing.assert_array_equal(counts, a if has_cliques else np.zeros_like(a))
            bank = build_operators(edges, 16, branch="edge").extensions
            # C, L and R have sizes 2, 3 and 3. All patterns are nonempty,
            # so every marginal and every product of unit features is one.
            self.assertTrue((bank.mass > 0).all())
            for mode in ("edge-joint", "edge-triples", "edge-marginal"):
                torch.testing.assert_close(bank(z, mode), torch.ones(16, 30, 1))

    def test_colored_rows_match_for_every_relation(self):
        for example in (line_graph_example, shared_edge_example):
            edges, colors, _ = example()
            a = adjacency(edges, colors.size(1))
            operators = [a] + [m.toarray() for _, m in orbit_counts(sp.csr_matrix(a))]
            self.assertEqual(len(operators), 28)
            for m in operators:
                # A row multiset fixes the row statistics and color-weighted messages.
                for color in (0, 1):
                    profiles = {tuple(sorted(zip(row, x))) for x in colors.int().tolist()
                                for i, row in enumerate(m) if x[i] == color}
                    self.assertEqual(len(profiles), 1)

    def test_triangle_separates_first_pair(self):
        edges, colors, root = line_graph_example()
        a = adjacency(edges, colors.size(1))
        counts = [sum(a[root, j] * a[root, k] * a[j, k] * x[j] * x[k]
                      for j, k in combinations(range(len(x)), 2)) for x in colors.int().tolist()]
        self.assertEqual(counts, [0, 1])

    def test_exact_separation_by_implemented_channels(self):
        for example, pattern, channel, expected in (
                (line_graph_example, 0, 2, [0, 2]),
                (shared_edge_example, 3, 11, [6, 4])):
            edges, colors, root = example()
            bank = build_operators(edges, colors.size(1), branch="edge").extensions.double()
            z = colors.double().T.contiguous()
            full = bank(z, "edge-joint")[root]
            torch.testing.assert_close(full[channel] * bank.mass[pattern, root],
                                       torch.tensor(expected, dtype=z.dtype))
            independent = bank(z, "edge-marginal")[root]
            torch.testing.assert_close(independent[:, 0], independent[:, 1])
            triples = bank(z, "edge-triples")[root]
            if example == shared_edge_example:
                torch.testing.assert_close(triples[:, 0], triples[:, 1])
            else:
                torch.testing.assert_close(triples[channel], full[channel])

    def test_shared_edge_separates_despite_all_colored_triples_matching(self):
        edges, colors, root = shared_edge_example()
        a = adjacency(edges, colors.size(1))
        profiles = {}
        multiplicities = []
        for x in colors.int().tolist():
            for i in range(len(x)):
                # Include disconnected triples and both orders of the non-root pair.
                counts = Counter((a[i, j], a[i, k], a[j, k], x[j], x[k])
                                 for j, k in permutations(set(range(len(x))) - {i}, 2))
                self.assertEqual(counts, profiles.setdefault(x[i], counts))
            common = [sum(a[root, k] * a[j, k] * x[k] for k in range(len(x)))
                      for j in range(len(x)) if a[root, j] and x[j]]
            multiplicities.append(sorted(common))
        self.assertEqual(multiplicities, [[0, 2, 2, 2], [1, 1, 2, 2]])
        self.assertEqual([sum(c * (c - 1) for c in row) for row in multiplicities], [6, 4])

    @torch.no_grad()
    def test_original_encoders_cannot_separate_either_pair(self):
        modes = ("none", "stats", "stats-film", "stats-irfi", "profile",
                 "profile-linear", "profile-noglobal")
        cfg = replace(CONFIGS["chameleon"], hidden_dim=12, orbit_dim=6, depth=3, hops=2)
        threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(1)
        for example in (line_graph_example, shared_edge_example):
            edges, colors, _ = example()
            graph = build_operators(edges, colors.size(1), structure_stats=True)
            for mode in modes:
                with self.subTest(example=example.__name__, mode=mode), torch.random.fork_rng(devices=[]):
                    torch.random.default_generator.manual_seed(91)
                    model = RouteQK(2, 3, cfg, mode).eval()
                    # Activate every initially zero projection, including optional heads.
                    for param in model.attention.parameters():
                        if torch.count_nonzero(param) == 0:
                            param.normal_(std=0.15)
                    features = [torch.stack((x, 1 - x), dim=1) for x in colors]
                    logits = torch.stack([model(x, graph) for x in features])
                    for color in (0, 1):
                        group = logits[colors == color]
                        torch.testing.assert_close(group, group[:1].expand_as(group),
                                                   rtol=1e-5, atol=2e-6)
                    # Guard against an accidentally disabled structural residual.
                    model.attention.output.weight.zero_()
                    base = model(features[0], graph)
                    self.assertGreater((logits[0] - base).abs().max().item(), 1e-7)


if __name__ == "__main__":
    unittest.main()
