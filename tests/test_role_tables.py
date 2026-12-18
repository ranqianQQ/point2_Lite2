"""Independent ordered-instance oracle and interaction-order witnesses."""
from dataclasses import replace
from itertools import combinations, permutations, product
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from config import CONFIGS
from main import pairing_interventions
from models import RouteQK
from models.orbits import build_operators
from models.role_tables import TABLE_WIDTH, contrast_basis, degree_marks, role_tables
from probe_role_tables import fit_ridge, orbit_marginals


PATTERNS = ("C", "L", "R", "CC", "CL", "CR", "LL", "LR", "RR")


def enumerate_tables(edges, marks, roots=None):
    """List distinct ordered tuples, including repeated marks on different vertices."""
    n = len(marks)
    adj = np.zeros((n, n), dtype=bool)
    for i, j in edges:
        if i != j:
            adj[i, j] = adj[j, i] = True
    cells = {p: np.zeros((n,) + (4,) * (len(p) + 1), dtype=np.int64) for p in PATTERNS}
    roles = {(True, True): "C", (True, False): "L", (False, True): "R"}
    for i in range(n) if roots is None else roots:
        for arity in (2, 3):
            for slots in permutations(set(range(n)) - {i}, arity):
                j = slots[0]
                if not adj[i, j]:
                    continue
                pattern = "".join(roles.get((adj[i, k], adj[j, k]), "-") for k in slots[1:])
                if pattern in cells:
                    cells[pattern][(i,) + tuple(marks[k] for k in slots)] += 1
    return cells


def parity_tree(parity):
    """The default degree marks encode a three-bit parity constraint at root 0."""
    edges = []

    def attach(parent):
        node = len(edges) + 1
        edges.append((parent, node))
        return node

    for a, b in product(range(2), repeat=2):
        j = attach(0)
        if a:
            attach(j)
        for bit in (b, a ^ b ^ parity):
            k = attach(j)
            if bit:
                attach(k)
                attach(k)
    return np.asarray(edges, dtype=np.int64)


class RoleTableTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_walsh_characters_inverse_and_preserved_marginals(self):
        for arity in (2, 3):
            basis, order = contrast_basis(arity)
            words = list(product(range(4), repeat=arity))
            expected = [[(-1) ** bin(i & j).count("1") for j in range(len(words))]
                        for i in range(len(words))]
            torch.testing.assert_close(basis, torch.tensor(expected, dtype=torch.float64))
            self.assertEqual(order.tolist(), [sum(v != 0 for v in w) for w in words])
            # Every point mass as a row, so these are linear identities for all tables.
            size = len(words)
            identity = torch.eye(size, dtype=torch.float64)
            torch.testing.assert_close(basis @ basis.T / size, identity)
            for cutoff in range(1, arity):
                projected = (basis * (order <= cutoff)) @ basis.T / size
                for keep in range(1, cutoff + 1):
                    for drop in combinations(range(1, arity + 1), arity - keep):
                        shape = (size,) + (4,) * arity
                        torch.testing.assert_close(projected.reshape(shape).sum(drop),
                                                   identity.reshape(shape).sum(drop))

    def test_decode_every_ordered_cell_and_mass(self):
        pairs = list(combinations(range(4), 2))
        cases = [([e for e, bit in zip(pairs, flags) if bit], marks)
                 for flags in product(range(2), repeat=6)
                 for marks in ([0, 1, 2, 3], [2, 2, 2, 2])]
        cases.append(([(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (1, 4), (1, 5),
                       (2, 4), (4, 5)], [2, 1, 2, 2, 3, 1, 0]))
        for pairs, marks in cases:
            edges = np.asarray(pairs, dtype=np.int64).reshape(-1, 2)
            n = len(marks)
            expected = enumerate_tables(edges, marks)
            bank = build_operators(edges, n, branch="edge").extensions
            table, orders = role_tables(bank, torch.tensor(marks))
            start = 0
            for index, (p, cells) in enumerate(expected.items()):
                basis, order = contrast_basis(1 + len(p))
                end = start + len(order)
                torch.testing.assert_close(orders[start:end], order)
                counts = cells.reshape(n, -1)
                mass = counts.sum(1, keepdims=True)
                np.testing.assert_array_equal(bank.mass[index].numpy(), mass)
                decoded = table[:, start:end].double() @ basis.T / len(order)
                np.testing.assert_allclose(decoded.numpy(), counts / mass.clip(min=1),
                                           rtol=0, atol=1e-7)
                start = end
            self.assertEqual(start, TABLE_WIDTH)
            self.assertEqual(table.shape, (n, 432))
            self.assertEqual(orders.bincount().tolist(), [9, 72, 189, 162])

    def test_degree_ties_and_relabeling(self):
        edges = parity_tree(0)
        degrees = torch.bincount(torch.tensor(edges).flatten(), minlength=24)
        expected = [min(3, (4 * (degrees < d).sum() + 2 * (degrees == d).sum()).item() // 24)
                    for d in degrees]
        self.assertEqual(degree_marks(degrees).tolist(), expected)
        self.assertEqual(degree_marks(torch.full((9,), 5)).tolist(), [2] * 9)
        perm = np.random.default_rng(55).permutation(24)
        changed = perm[np.vstack([edges[::-1], edges[:, ::-1], [[0, 0], [23, 23]]])]
        original, moved = [build_operators(e, 24, branch="table").to("cpu")
                           for e in (edges, changed)]
        self.assertIsNone(original.extensions)
        self.assertIsNone(original.orbits)
        table, orders = original.mark_table
        torch.testing.assert_close(moved.mark_table[0][perm], table)
        torch.testing.assert_close(moved.mark_table[1], orders)
        self.assertEqual(table[-1].count_nonzero(), 0)
        bank = build_operators(edges, 24, branch="edge").extensions
        torch.testing.assert_close(role_tables(bank, torch.tensor(expected)), original.mark_table)

    def test_matched_orbit_probe_and_test_label_isolation(self):
        edges = np.asarray([(0, 1), (1, 2), (2, 0), (1, 3), (2, 3), (3, 4), (1, 4)])
        graph = build_operators(edges, 6)
        marks = torch.tensor([0, 2, 3, 1, 1, 3])
        actual = orbit_marginals(graph.adjacency, marks)
        basis, _ = contrast_basis(1)
        expected = torch.zeros(27, 6, 4)
        expected[graph.active] = graph.orbits @ basis[marks].float()
        torch.testing.assert_close(actual, expected.transpose(0, 1).reshape(6, -1))
        masks = torch.arange(3).repeat_interleave(2).view(1, -1) == torch.arange(3).view(-1, 1)
        y = torch.tensor([1, 0, 0, 1, 1, 0])
        fit = fit_ridge(actual, y, masks, 2)
        y[masks[2]] = 1 - y[masks[2]]
        changed = fit_ridge(actual, y, masks, 2)
        self.assertEqual(fit["penalty"], changed["penalty"])
        self.assertEqual(fit["best_val_accuracy"], changed["best_val_accuracy"])
        self.assertAlmostEqual(fit["test_accuracy"] + changed["test_accuracy"], 1.)

    def test_matching_pair_marginals_but_different_joint_on_real_degree_marks(self):
        histograms, tables = [], []
        for parity in (0, 1):
            edges = parity_tree(parity)
            degrees = np.bincount(edges.flatten())
            self.assertEqual(np.bincount(degrees).tolist(), [0, 14, 0, 6, 3])
            marks = [{1: 1, 3: 2, 4: 3}[d] for d in degrees]
            histograms.append(enumerate_tables(edges, marks, roots=[0]))
            table, orders = build_operators(edges, 23, branch="table").mark_table
            tables.append(table[0])
        for p in PATTERNS:
            a, b = (h[p][0] for h in histograms)
            if p != "RR":
                np.testing.assert_array_equal(a, b)
            else:
                self.assertEqual(a.sum(), 16)
                self.assertFalse(np.array_equal(a, b))
                for axis in range(3):
                    np.testing.assert_array_equal(a.sum(axis), b.sum(axis))
        changed = tables[0] != tables[1]
        self.assertEqual(changed.sum().item(), 8)
        self.assertTrue((orders[changed] == 3).all())
        # RR is the final block. The (1, 2, 2) Walsh character detects parity.
        column = TABLE_WIDTH - 64 + 16 + 2 * 4 + 2
        self.assertEqual([row[column].item() for row in tables], [0.5, -0.5])

    @torch.no_grad()
    def test_readouts_and_fixed_weight_interventions(self):
        cfg = replace(CONFIGS["chameleon"], hidden_dim=8, orbit_dim=4, depth=1)
        graphs = [build_operators(parity_tree(p), 23, branch="table") for p in (0, 1)]
        features = torch.zeros(23, 1)
        for cutoff in (1, 2, 3):
            model = RouteQK(1, 2, cfg, "table-" + str(cutoff)).eval()
            # Read a nonzero coefficient from each order independently. Zero
            # backbone and gate logits give a known 1/2 residual multiplier.
            for parameter in model.parameters():
                parameter.zero_()
            model.attention.output.weight[0, 0] = 1
            model.classifier[-1].weight[0, 0] = 1
            table, orders = graphs[0].mark_table
            for order in (1, 2, 3):
                column = int(((orders == order) & (table[0] != 0)).nonzero()[0])
                model.attention.mix.weight.zero_()
                model.attention.mix.weight[0, column] = 1
                expected = 0.5 * F.gelu(table[:, column]) * (order <= cutoff)
                torch.testing.assert_close(model(features, graphs[0])[:, 0], expected)
            model.attention.mix.weight.zero_()
            model.attention.mix.weight[0, 394] = 1
            actual = torch.stack([model(features, g)[0, 0] for g in graphs])
            expected = 0.5 * F.gelu(torch.tensor([0.5, -0.5])) * (cutoff == 3)
            torch.testing.assert_close(actual, expected)

        data = SimpleNamespace(features=features, operators=graphs[1],
                               labels=torch.ones(23, dtype=torch.long), num_classes=2)
        test = torch.arange(23) == 0
        full = model(features, graphs[1])
        result = pairing_interventions(model, data, test)
        self.assertEqual(set(result), {"table-1", "table-2"})
        for row in result.values():
            self.assertEqual(row["changed_predictions"], 1)
            self.assertEqual(row["test_size"], 1)
            self.assertEqual(row["test_accuracy"], 0)
            self.assertAlmostEqual(row["mean_probability_tv"], 0.5 - full[0].softmax(0)[0].item())
        self.assertEqual(model.attention.structure_encoding, "table-3")
        torch.testing.assert_close(model(features, graphs[1]), full)
        with patch.object(model, "forward", side_effect=[full, RuntimeError("interrupted")]):
            with self.assertRaisesRegex(RuntimeError, "interrupted"):
                pairing_interventions(model, data, test)
        self.assertEqual(model.attention.structure_encoding, "table-3")


if __name__ == "__main__":
    unittest.main()
