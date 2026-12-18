"""Explicit instance oracle, ablations and end-to-end checks."""
from dataclasses import replace
from itertools import combinations, product
import unittest

import numpy as np
import torch

from config import CONFIGS, EDGE_ENCODINGS
from models import RouteQK
from models.extensions import CHANNELS, PATTERNS
from models.orbits import build_operators


def enumerate_messages(edges, z, mode):
    """Group ordered tuples by the induced edges to i and j, without factorization."""
    n, width = z.shape
    adj = np.zeros((n, n), dtype=bool)
    for u, v in edges:
        if u != v:
            adj[u, v] = adj[v, u] = True
    roles = {(True, True): "C", (True, False): "L", (False, True): "R"}
    counts = np.zeros((len(PATTERNS), n), dtype=np.int64)
    output = []
    for i in range(n):
        groups = {p: [] for p in PATTERNS}
        for j in np.flatnonzero(adj[i]):
            slots = {k: roles.get((adj[i, k], adj[j, k])) for k in range(n) if k not in (i, j)}
            for k, a in slots.items():
                if a is None:
                    continue
                groups[a].append((j, k))
                for l, b in slots.items():
                    if l != k and b is not None and a + b in groups:
                        groups[a + b].append((j, k, l))
        row = []
        for p, (pattern, members) in enumerate(groups.items()):
            counts[p, i] = len(members)
            if not members:
                row.extend([z.new_zeros(width)] * (2 + len(set(pattern))))
                continue
            instances = z[torch.tensor(members)]
            means = instances.mean(0)
            row.extend(means[:1 + len(set(pattern))].unbind())
            coupled = mode == "edge-joint" or (mode == "edge-triples" and len(pattern) == 1)
            row.append(instances.prod(1).mean(0) if coupled else means.prod(0))
        output.append(torch.stack(row))
    return counts, torch.stack(output)


class EdgeExtensionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_all_labeled_four_vertex_graphs(self):
        pairs = list(combinations(range(4), 2))
        z = torch.tensor([[1., -2.], [0., 1.], [-2., 4.], [3., -3.]])
        for bits in product((0, 1), repeat=6):
            edges = np.asarray([e for e, keep in zip(pairs, bits) if keep], dtype=np.int64).reshape(-1, 2)
            bank = build_operators(edges, 4, branch="edge").extensions
            counts, expected = enumerate_messages(edges, z, "edge-joint")
            np.testing.assert_array_equal(counts, bank.mass.squeeze(-1).numpy())
            torch.testing.assert_close(bank(z), expected, rtol=1e-6, atol=1e-6)

    def test_hub_completion_count_exceeds_signed_int32(self):
        d = 1303
        edges = np.column_stack((np.zeros(d, dtype=np.int64), np.arange(1, d + 1)))
        bank = build_operators(edges, d + 1, branch="edge").extensions
        expected = d * (d-1) * (d-2)
        self.assertGreater(expected, 2**31 - 1)
        self.assertEqual(bank.mass[PATTERNS.index("LL"), 0].item(), expected)
        self.assertEqual(bank.common._nnz(), 0)

    def test_sparse_factorization_matches_value_and_gradient(self):
        rng = np.random.default_rng(54)
        for _ in range(4):
            edges = np.asarray([p for p in combinations(range(8), 2) if rng.random() < .53])
            graph = build_operators(edges, 9, branch="edge")
            self.assertIsNone(graph.orbits)
            bank = graph.extensions.double()
            z = torch.tensor(rng.normal(size=(9, 3)), requires_grad=True)
            for mode in EDGE_ENCODINGS:
                actual = bank(z, mode)
                _, expected = enumerate_messages(edges, z, mode)
                torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)
                self.assertEqual(actual.size(1), CHANNELS)
                self.assertEqual(actual[-1].count_nonzero(), 0)
                grads = [torch.autograd.grad(y.square().sum(), z)[0] for y in (actual, expected)]
                torch.testing.assert_close(*grads, atol=1e-10, rtol=1e-10)

    def test_invariance_to_edge_order_duplicates_loops_and_relabeling(self):
        edges = np.asarray([(0, 1), (1, 2), (2, 0), (0, 4), (1, 4), (4, 5), (1, 3)])
        perm = np.array([6, 3, 0, 2, 1, 5, 4])
        changed = perm[np.vstack([edges[::-1], edges[:, ::-1], [[4, 4], [6, 6]]])]
        a, b = [build_operators(e, 7, branch="edge").extensions for e in (edges, changed)]
        z = torch.randn(7, 5, dtype=torch.double)
        for mode in EDGE_ENCODINGS:
            torch.testing.assert_close(a.double()(z, mode), b.double()(z[perm.argsort()], mode)[perm])

    def test_shared_initialization_routing_and_training(self):
        edges = np.asarray([(0, 1), (1, 2), (0, 2), (0, 3), (1, 3), (1, 4)])
        cfg = replace(CONFIGS["chameleon"], hidden_dim=12, orbit_dim=6, depth=1)
        graph = build_operators(edges, 6, branch="edge").to("cpu")
        bare = build_operators(edges, 6, branch="backbone")
        x = torch.randn(6, 5)
        torch.manual_seed(123)
        backbone = RouteQK(5, 3, cfg, "backbone").eval()
        initial = backbone(x, bare).detach()
        parameters = None
        for mode in EDGE_ENCODINGS:
            torch.manual_seed(123)
            model = RouteQK(5, 3, cfg, mode).eval()
            if parameters is None:
                parameters = {key: value.clone() for key, value in model.state_dict().items()}
            for key, value in model.state_dict().items():
                torch.testing.assert_close(value, parameters[key])
            torch.testing.assert_close(model(x, graph), initial)
            with self.assertRaises(ValueError):
                model(x, bare)
            with torch.no_grad():
                model.attention.output.weight.fill_(0.1)
            logits = model(x, graph)
            torch.testing.assert_close(logits[-1], initial[-1])
            logits.square().sum().backward()
            for p in (model.attention.project.weight, model.attention.mix.weight):
                self.assertTrue(p.grad.isfinite().all())
                self.assertGreater(p.grad.abs().sum().item(), 0)


if __name__ == "__main__":
    unittest.main()
