"""Tests for isolated profile controls, attention diagnostics, and checkpoints."""
import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from config import CONFIGS
from main import prepare_graph, train_split
from models import RouteQK
from models.diagnostics import _attention_summary, collect_diagnostics
from models.layers import RouteAttention
from models.orbits import NUM_RELATIONS, build_operators


class DiagnosticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        edges = np.asarray([(0, 1), (1, 2), (2, 0), (2, 3), (3, 4)], dtype=np.int64)
        cls.graph = build_operators(edges, 6, structure_stats=True)

    def test_controls_change_only_the_target_mechanism(self):
        torch.manual_seed(5)
        tanh = RouteAttention(5, 4, "profile")
        linear = RouteAttention(5, 4, "profile-linear")
        no_global = RouteAttention(5, 4, "profile-noglobal")
        with torch.no_grad():
            for p in tanh.profile.parameters():
                p.fill_(0.05)
            tanh.profile_hidden.weight.fill_(0.05)
            tanh.profile_hidden.bias.fill_(0.05)
            tanh.profile_output.weight.fill_(0.2)
            tanh.profile_output.bias.fill_(0.2)
        linear.load_state_dict(tanh.state_dict())
        no_global.load_state_dict(tanh.state_dict())
        args = tuple(torch.rand(6, 5) for _ in range(3))
        output, reference = tanh(*args, self.graph, return_diagnostics=True)
        torch.testing.assert_close(output, tanh(*args, self.graph))
        _, lin = linear(*args, self.graph, return_diagnostics=True)
        _, no = no_global(*args, self.graph, return_diagnostics=True)
        torch.testing.assert_close(reference["raw"], lin["raw"])
        torch.testing.assert_close(reference["bias"], reference["scale"] * reference["raw"].tanh())
        torch.testing.assert_close(lin["bias"], lin["scale"] * lin["raw"])
        self.assertGreater((no["raw"] - reference["raw"]).abs().max().item(), 1e-5)
        with torch.no_grad():
            for p in no_global.profile.parameters():
                p.add_(1)
        _, no_changed = no_global(*args, self.graph, return_diagnostics=True)
        torch.testing.assert_close(no["raw"], no_changed["raw"])
        no_global(*args, self.graph).square().sum().backward()
        self.assertTrue(all(p.grad is None for p in no_global.profile.parameters()))

    def test_attention_summary_masks_absent_and_single_relations(self):
        active = torch.zeros(NUM_RELATIONS, 3, dtype=torch.bool)
        active[0, 1:] = True
        active[1, 2] = True
        content = torch.zeros(NUM_RELATIONS, 3)
        content[0, 1] = 1
        content[0, 2], content[1, 2] = 0.25, 0.75
        full = content.clone()
        full[0, 2], full[1, 2] = 0.5, 0.5
        raw = torch.full((NUM_RELATIONS, 3), 10000.)
        raw[active] = torch.tensor([1., 2., 4.])
        info = dict(active=active, raw=raw, transformed=raw, bias=raw,
                    content_scores=torch.zeros_like(content),
                    content_weights=content, weights=full)
        result = _attention_summary(info, torch.ones(3, dtype=torch.bool))
        self.assertEqual(result["nodes_with_relations"], 2)
        self.assertEqual(result["nodes_with_multiple_relations"], 1)
        self.assertEqual(result["active_pairs"], 3)
        self.assertAlmostEqual(result["raw"]["mean"], 7 / 3, places=6)
        self.assertAlmostEqual(result["all_valid"]["tv"]["mean"], 0.125)
        self.assertAlmostEqual(result["multiple_relations"]["tv"]["mean"], 0.25)
        empty = _attention_summary(info, torch.tensor([True, False, False]))
        self.assertEqual(empty["nodes_with_relations"], 0)
        self.assertIsNone(empty["all_valid"]["tv"]["mean"])
        json.dumps(empty, allow_nan=False)

    def test_collector_respects_masks_and_restores_model_mode(self):
        cfg = replace(CONFIGS["chameleon"], hidden_dim=8, orbit_dim=4, depth=1)
        model = RouteQK(3, 2, cfg, "profile")
        features = torch.rand(6, 3)
        masks = torch.tensor([[1, 1, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0],
                              [0, 0, 0, 1, 1, 1]], dtype=torch.bool)
        for initial in (True, False):
            model.train(initial)
            result = collect_diagnostics(model, features, self.graph, masks)
            self.assertEqual(model.training, initial)
            self.assertEqual(result["groups"]["test"]["nodes"], 3)
            self.assertEqual(result["groups"]["all"]["nodes_with_relations"], 5)
            json.dumps(result, allow_nan=False)

    def test_best_checkpoint_restores_recorded_predictions_and_gradients(self):
        with tempfile.TemporaryDirectory() as tmp:
            record = train_split("chameleon", "cpu", 3, "profile", 0,
                                 checkpoint_dir=Path(tmp))
            checkpoint = torch.load(Path(tmp) / record["checkpoint"], map_location="cpu")
            self.assertEqual(checkpoint["best_epoch"], record["best_epoch"])
            self.assertEqual(checkpoint["structure_encoding"], "profile")
            self.assertIn("gradient_norms", record["diagnostics"])
            gradients = record["diagnostics"]["gradient_norms"]
            self.assertIn("profile_output.weight", gradients["best_epoch"])
            data = prepare_graph("chameleon", "cpu", "profile")
            model = RouteQK(data.features.size(1), data.num_classes, CONFIGS["chameleon"], "profile")
            model.load_state_dict(checkpoint["model_state_dict"])
            model.eval()
            with torch.no_grad():
                predictions = model(data.features, data.operators).argmax(dim=1)
            _, val, test = data.masks[0]
            val_accuracy = (predictions[val] == data.labels[val]).float().mean().item()
            test_accuracy = (predictions[test] == data.labels[test]).float().mean().item()
            self.assertAlmostEqual(val_accuracy, record["best_val_accuracy"])
            self.assertAlmostEqual(test_accuracy, record["test_accuracy"])
            json.dumps(record, allow_nan=False)


if __name__ == "__main__":
    unittest.main()
