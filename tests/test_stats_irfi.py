"""Tests for node-local, cross-relation difference interactions."""
import unittest
from dataclasses import replace

import numpy as np
import torch

from config import CONFIGS
from models.layers import RelationInteraction
from models.model import RouteQK
from models.orbits import NUM_RELATIONS, build_operators


def toy_graph():
    # Several overlapping graphlets and one isolated vertex.
    edges = np.asarray([(0, 1), (1, 2), (2, 0), (2, 3), (3, 4),
                        (4, 5), (5, 2), (1, 4)], dtype=np.int64)
    return build_operators(edges, 7, structure_stats=True)


class RelationInteractionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_stats_seeded_initialization_and_initial_model_outputs_match(self):
        config = replace(CONFIGS['chameleon'], hidden_dim=8, orbit_dim=4, depth=2,
                         input_dropout=0.2, hidden_dropout=0.2, classifier_dropout=0.2)
        torch.manual_seed(2026)
        baseline = RouteQK(5, 3, config, 'stats')
        torch.manual_seed(2026)
        model = RouteQK(5, 3, config, 'stats-irfi')
        baseline_state, new_state = baseline.state_dict(), model.state_dict()
        for name, value in baseline_state.items():
            with self.subTest(parameter=name):
                self.assertTrue(torch.equal(value, new_state[name]))
        interaction = model.attention.relation_interaction
        self.assertTrue(torch.equal(interaction.output.weight,
                                    torch.zeros_like(interaction.output.weight)))

        graph, features = toy_graph(), torch.randn(7, 5)
        for training in (False, True):
            baseline.train(training)
            model.train(training)
            torch.manual_seed(42)
            expected = baseline(features, graph)
            torch.manual_seed(42)
            actual = model(features, graph)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_mask_self_exclusion_and_difference_messages(self):
        # Uniform scores and identity value/output yield the average of the
        # other valid relations. Deliberately use an invalid high-valued token.
        module = RelationInteraction(2)
        with torch.no_grad():
            module.query.weight.zero_()
            module.key.weight.zero_()
            module.value.weight.copy_(torch.eye(2))
            module.output.weight.copy_(torch.eye(2))
        values = torch.zeros(NUM_RELATIONS, 4, 2)
        active = torch.zeros(NUM_RELATIONS, 4, dtype=torch.bool)
        values[:3, :, :] = torch.tensor([[[1., 2.]], [[3., 6.]], [[8., 4.]]])
        values[3, :, :] = 10000.
        active[0, 0] = True           # one valid relation
        # node 1 has no valid relation
        active[[0, 2], 2] = True      # exactly one distinct source each
        active[:3, 3] = True          # two distinct sources each
        role = torch.zeros(NUM_RELATIONS, 1, 2)
        out = module(values, active, role)
        self.assertTrue(torch.isfinite(out).all())
        torch.testing.assert_close(out[:, 0], values[:, 0], rtol=0, atol=0)
        torch.testing.assert_close(out[:, 1], values[:, 1], rtol=0, atol=0)
        torch.testing.assert_close(out[0, 2], values[2, 2], rtol=0, atol=0)
        torch.testing.assert_close(out[2, 2], values[0, 2], rtol=0, atol=0)
        for target in range(3):
            sources = [i for i in range(3) if i != target]
            torch.testing.assert_close(out[target, 3], values[sources, 3].mean(0), rtol=0, atol=0)

        altered = values.clone()
        altered[~active] += 12345.
        perturbed = module(altered, active, role)
        torch.testing.assert_close(perturbed[active], out[active], rtol=0, atol=0)

    def test_equal_values_no_update_and_nonzero_finite_gradients(self):
        torch.manual_seed(144)
        module = RelationInteraction(4)
        with torch.no_grad():
            module.output.weight.copy_(torch.eye(4))
        role = torch.randn(NUM_RELATIONS, 1, 4)
        active = torch.zeros(NUM_RELATIONS, 3, dtype=torch.bool)
        active[:4, 0] = True
        active[:2, 1] = True
        # Node 2 has no relation. Equal tokens produce zero difference messages
        # even when the role embeddings and attention scores differ.
        identical = torch.randn(1, 3, 4).expand(NUM_RELATIONS, -1, -1).clone()
        equal_out = module(identical, active, role)
        torch.testing.assert_close(equal_out, identical, rtol=0, atol=1e-6)

        values = torch.randn(NUM_RELATIONS, 3, 4, requires_grad=True)
        output = module(values, active, role)
        (output[active] ** 2).sum().backward()
        self.assertTrue(torch.isfinite(values.grad).all())
        for name in ('query', 'key', 'value', 'output'):
            grad = getattr(module, name).weight.grad
            with self.subTest(parameter=name):
                self.assertIsNotNone(grad)
                self.assertTrue(torch.isfinite(grad).all())
                self.assertGreater(grad.abs().sum().item(), 0)


if __name__ == '__main__':
    unittest.main()
