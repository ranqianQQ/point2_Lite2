"""Cross-relation profile scoring and its integration into attention."""
import unittest

import numpy as np
import torch
from torch.nn import functional as F

from models.layers import RouteAttention
from models.orbits import GraphOperators, NUM_RELATIONS, build_operators


class ProfileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def test_split_affine_matches_concatenated_linear(self):
        torch.manual_seed(91)
        layer = RouteAttention(6, 4, "profile")
        stats = torch.randn(NUM_RELATIONS, 3, 4)
        with torch.no_grad():
            layer.role.normal_()
        profile = layer.profile(stats.permute(1, 0, 2).reshape(3, -1))
        weight = layer.profile_hidden.weight
        split = (F.linear(stats, weight[:, :4], layer.profile_hidden.bias)
                 + F.linear(profile, weight[:, 4:8]).unsqueeze(0)
                 + F.linear(layer.role, weight[:, 8:]))
        concat = torch.cat((stats, profile.unsqueeze(0).expand(NUM_RELATIONS, -1, -1),
                            layer.role.expand(-1, 3, -1)), dim=-1)
        torch.testing.assert_close(split, layer.profile_hidden(concat), rtol=1e-5, atol=1e-6)

    def test_other_relations_change_relative_scores(self):
        # Nodes have identical local features for relations 0 and 1, but
        # different features for relation 2; the score gap must change.
        layer = RouteAttention(2, 2, "profile")
        with torch.no_grad():
            for p in layer.profile.parameters():
                p.zero_()
            layer.profile[0].weight[0, 8] = 1
            layer.profile[2].weight[0, 0] = 1
            layer.profile_hidden.weight.zero_()
            layer.profile_hidden.bias.zero_()
            layer.profile_hidden.weight[0, 0] = -1
            layer.profile_hidden.weight[0, 4] = 1
            layer.profile_hidden.bias[0] = 0.5
            layer.profile_output.weight.zero_()
            layer.profile_output.bias.zero_()
            layer.profile_output.weight[0, 0] = 1
        stats = torch.zeros(NUM_RELATIONS, 2, 4)
        stats[1, :, 0] = 1
        stats[2, 1, 0] = 0.5
        graph = GraphOperators(torch.eye(2), torch.zeros(NUM_RELATIONS * 2, 2),
                               torch.ones(NUM_RELATIONS, 2, dtype=torch.bool),
                               torch.arange(NUM_RELATIONS * 2), structure_stats=stats)
        captured = []
        hook = layer.profile_output.register_forward_hook(lambda m, a, out: captured.append(out))
        layer(torch.randn(2, 2), torch.randn(2, 2), torch.randn(2, 2), graph)
        hook.remove()
        bias = layer.structure_scale * captured[0].squeeze(-1).tanh()
        gap = bias[0] - bias[1]
        self.assertGreater((gap[0] - gap[1]).abs().item(), 0.1)

    def test_zero_initialization_and_trainable_gradients(self):
        torch.manual_seed(5)
        edges = np.asarray([(0, 1), (1, 2), (2, 0), (2, 3), (3, 4),
                            (4, 5), (5, 2), (1, 4)], dtype=np.int64)
        graph = build_operators(edges, 7, structure_stats=True)
        base = RouteAttention(5, 4, "none")
        model = RouteAttention(5, 4, "profile")
        model.load_state_dict(base.state_dict(), strict=False)
        with torch.no_grad():
            base.output.weight.fill_(0.2)
            model.output.weight.copy_(base.output.weight)
        args = tuple(torch.randn(7, 5) for _ in range(3))
        self.assertTrue(torch.equal(model.profile_output.weight,
                                    torch.zeros_like(model.profile_output.weight)))
        self.assertNotEqual(model.structure_scale.item(), 0)
        torch.testing.assert_close(model(*args, graph), base(*args, graph))
        model(*args, graph).square().sum().backward()
        grad = model.profile_output.weight.grad
        self.assertTrue(torch.isfinite(grad).all())
        self.assertGreater(grad.abs().sum().item(), 0)

        # After the output layer departs from zero, profile and hidden layers
        # also receive gradients from the complete attention output.
        model.zero_grad()
        with torch.no_grad():
            model.profile_output.weight.fill_(0.5)
            for p in model.profile.parameters():
                p.fill_(0.1)
            model.profile_hidden.weight.fill_(0.1)
            model.profile_hidden.bias.fill_(0.1)
        model(*args, graph).square().sum().backward()
        for p in (model.profile[0].weight, model.profile_hidden.weight,
                  model.profile_output.weight, model.structure_scale):
            self.assertTrue(torch.isfinite(p.grad).all())
            self.assertGreater(p.grad.abs().sum().item(), 0)


if __name__ == "__main__":
    unittest.main()
