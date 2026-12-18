"""Tests for structure-conditioned relation value modulation."""
import unittest
from dataclasses import replace

import numpy as np
import torch

from config import CONFIGS
from models.layers import RouteAttention
from models.model import RouteQK
from models.orbits import build_operators


def toy_graph():
    # Mix overlapping motifs with an isolated vertex.
    edges = np.asarray([(0, 1), (1, 2), (2, 0), (2, 3), (3, 4),
                        (4, 5), (5, 2), (1, 4)], dtype=np.int64)
    return build_operators(edges, 7, structure_stats=True)


class StatsFiLMTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_initial_parameters_and_training_and_evaluation_outputs_match_stats(self):
        config = replace(CONFIGS['chameleon'], hidden_dim=8, orbit_dim=4, depth=2,
                         input_dropout=0.2, hidden_dropout=0.2, classifier_dropout=0.2)
        torch.manual_seed(2026)
        baseline = RouteQK(5, 3, config, 'stats')
        torch.manual_seed(2026)
        model = RouteQK(5, 3, config, 'stats-film')
        original, modified = baseline.state_dict(), model.state_dict()
        for name, value in original.items():
            with self.subTest(parameter=name):
                self.assertTrue(torch.equal(value, modified[name]))
        self.assertTrue(torch.equal(model.attention.structure_film.weight,
                                    torch.zeros_like(model.attention.structure_film.weight)))
        self.assertTrue(torch.equal(model.attention.structure_film.bias,
                                    torch.zeros_like(model.attention.structure_film.bias)))

        graph = toy_graph()
        features = torch.randn(7, 5)
        for training in (False, True):
            baseline.train(training)
            model.train(training)
            torch.manual_seed(42)
            expected = baseline(features, graph)
            torch.manual_seed(42)
            actual = model(features, graph)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_structure_modulates_values_and_receives_gradients(self):
        torch.manual_seed(17)
        graph = toy_graph()
        model = RouteAttention(5, 4, structure_encoding='stats-film')
        with torch.no_grad():
            # The original zero output layer blocks any structural gradient at
            # initialization; open it to check the actual modulation path.
            model.output.weight.fill_(0.2)
            model.structure_film.weight[:4, 0] = 0.3
            model.structure_film.weight[4:, 0] = 0.2
        hidden, own, zero = (torch.randn(7, 5) for _ in range(3))
        output = model(hidden, own, zero, graph)

        altered = graph.structure_stats.clone()
        altered[..., 0] += graph.active.to(altered.dtype)
        changed = model(hidden, own, zero, replace(graph, structure_stats=altered))
        self.assertGreater((output - changed).abs().max().item(), 1e-6)

        output.square().sum().backward()
        grad = model.structure_film.weight.grad
        self.assertIsNotNone(grad)
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(grad[:4].abs().sum().item(), 0)
        self.assertGreater(grad[4:].abs().sum().item(), 0)

    def test_inactive_relations_do_not_affect_output(self):
        torch.manual_seed(19)
        graph = toy_graph()
        model = RouteAttention(5, 4, structure_encoding='stats-film')
        with torch.no_grad():
            model.output.weight.fill_(0.2)
            model.structure_film.weight.fill_(0.1)
            model.structure_score[-1].weight.fill_(0.1)
        hidden, own, zero = (torch.randn(7, 5) for _ in range(3))
        expected = model(hidden, own, zero, graph)
        altered = graph.structure_stats.clone()
        altered[~graph.active] = 100.0
        actual = model(hidden, own, zero, replace(graph, structure_stats=altered))
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


if __name__ == '__main__':
    unittest.main()
