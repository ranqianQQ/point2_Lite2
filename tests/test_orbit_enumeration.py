"""Independent exhaustive enumeration of induced graphlet orbit-pair counts.

The templates encode the standard orbit numbering; NetworkX isomorphisms and
automorphisms identify a node's orbit without using the matrix count formulas.
"""
import itertools
import random
import unittest

import networkx as nx
import numpy as np
import scipy.sparse as sp

from models.orbits import DIRECT, INDIRECT, orbit_counts


# Edges and orbit labels for one labeled representative of each connected
# induced graphlet on three or four vertices. Template labels must remain
# invariant under every automorphism of that template.
TEMPLATES = (
    (3, [(0, 1), (1, 2)], (1, 2, 1)),
    (3, [(0, 1), (1, 2), (2, 0)], (3, 3, 3)),
    (4, [(0, 1), (1, 2), (2, 3)], (4, 5, 5, 4)),
    (4, [(0, 1), (0, 2), (0, 3)], (7, 6, 6, 6)),
    (4, [(0, 1), (1, 2), (2, 3), (3, 0)], (8, 8, 8, 8)),
    (4, [(0, 1), (1, 2), (2, 0), (0, 3)], (11, 10, 10, 9)),
    (4, [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3)], (13, 13, 12, 12)),
    (4, list(itertools.combinations(range(4), 2)), (14, 14, 14, 14)),
)


def graph(n, edges):
    result = nx.Graph()
    result.add_nodes_from(range(n))
    result.add_edges_from(edges)
    return result


TEMPLATE_GRAPHS = [(graph(n, edges), labels) for n, edges, labels in TEMPLATES]


def enumerate_counts(g):
    """Count each induced instance once, then each ordered vertex pair once."""
    keys = DIRECT + INDIRECT
    expected = {key: np.zeros((len(g), len(g)), dtype=np.int64) for key in keys}
    for size in (3, 4):
        for nodes in itertools.combinations(g.nodes, size):
            sub = g.subgraph(nodes)
            if not nx.is_connected(sub):
                continue
            for template, labels in TEMPLATE_GRAPHS:
                if len(template) != size:
                    continue
                matcher = nx.algorithms.isomorphism.GraphMatcher(sub, template)
                if not matcher.is_isomorphic():
                    continue
                # Automorphisms must agree on every vertex's orbit number.
                mappings = list(matcher.isomorphisms_iter())
                roles = {u: labels[mappings[0][u]] for u in sub}
                for mapping in mappings:
                    if any(roles[u] != labels[mapping[u]] for u in sub):
                        raise AssertionError("Orbit labels disagree across automorphisms")
                for u, v in itertools.permutations(sub.nodes, 2):
                    distance = nx.shortest_path_length(sub, u, v)
                    key = f"{roles[u]}{'-' * distance}{roles[v]}"
                    expected[key][u, v] += 1
                break
            else:
                raise AssertionError(f"Missing template for graphlet {list(sub.edges)}")
    return expected


class OrbitEnumerationTests(unittest.TestCase):
    def assert_counts(self, g):
        n = len(g)
        a = sp.csr_matrix(nx.to_numpy_array(g, nodelist=range(n), dtype=np.int64))
        actual = dict(orbit_counts(a))
        expected = enumerate_counts(g)
        self.assertEqual(tuple(actual), DIRECT + INDIRECT)
        for key, matrix in expected.items():
            with self.subTest(relation=key, edges=list(g.edges)):
                np.testing.assert_array_equal(actual[key].toarray(), matrix)

    def test_each_canonical_graphlet(self):
        for template, _ in TEMPLATE_GRAPHS:
            with self.subTest(edges=list(template.edges)):
                self.assert_counts(template)

    def test_all_four_node_graphs(self):
        possible = list(itertools.combinations(range(4), 2))
        for bits in range(1 << len(possible)):
            edges = [edge for i, edge in enumerate(possible) if bits & (1 << i)]
            self.assert_counts(graph(4, edges))

    def test_overlapping_graphlets(self):
        rng = random.Random(2026)
        for n in (5, 6, 7):
            for _ in range(8):
                edges = [e for e in itertools.combinations(range(n), 2) if rng.random() < 0.45]
                self.assert_counts(graph(n, edges))


if __name__ == "__main__":
    unittest.main()
