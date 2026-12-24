"""Synthetic contracts for class weighting; no real Test predictions."""
import math
import unittest

import pandas as pd
import torch

from src.models.transformer.weighted_common import (
    class_weights, confusion_details, experiment_paths, loss_tensor, parse_args,
)


class WeightedContracts(unittest.TestCase):
    order = ["negative", "neutral", "positive"]
    labels = pd.Series(["negative"] * 3 + ["neutral"] + ["positive"] * 6)

    def test_cli_default_preserves_unweighted(self):
        self.assertEqual(parse_args([]).loss_mode, "unweighted")
        self.assertEqual(parse_args([]).seed, 42)
        self.assertEqual(parse_args(["--loss-mode", "mild"]).loss_mode, "mild")
        self.assertEqual(parse_args(["--loss-mode", "balanced"]).loss_mode, "balanced")
        self.assertEqual(parse_args(["--seed", "123"]).seed, 123)

    def test_requested_weight_formulas_and_order(self):
        balanced = class_weights(self.labels, "balanced", self.order)
        mild = class_weights(self.labels, "mild", self.order)
        expected = {"negative": 10 / 9, "neutral": 10 / 3, "positive": 10 / 18}
        for label in self.order:
            self.assertAlmostEqual(balanced[label], expected[label])
            self.assertAlmostEqual(mild[label], math.sqrt(expected[label]))
        tensor = loss_tensor(mild, self.order, torch.device("cpu"))
        self.assertEqual(tensor.dtype, torch.float32)
        for actual, expected_value in zip(tensor.tolist(), (mild[label] for label in self.order)):
            self.assertAlmostEqual(actual, expected_value, places=6)

    def test_confusion_orientation(self):
        detail = confusion_details([[5, 2, 1], [3, 7, 4], [6, 8, 9]])
        self.assertEqual(detail["neutral_to_neutral"], 7)
        self.assertEqual(detail["neutral_to_negative"], 3)
        self.assertEqual(detail["neutral_to_positive"], 4)
        self.assertEqual(detail["positive_to_neutral"], 8)
        self.assertEqual(detail["negative_to_neutral"], 2)
        self.assertEqual(detail["neutral_predicted"], 17)

    def test_unweighted_loss_is_equivalent(self):
        logits = torch.tensor([[1.2, -0.3, 0.5], [-0.4, 0.7, 0.1]], dtype=torch.float32)
        labels = torch.tensor([0, 2])
        plain = torch.nn.CrossEntropyLoss()(logits, labels)
        ones = torch.nn.CrossEntropyLoss(weight=torch.ones(3))(logits, labels)
        self.assertEqual(plain, ones)

    def test_multiseed_paths_do_not_overlap_seed_42(self):
        seed_42 = experiment_paths("mild", 42, 32)
        seed_123 = experiment_paths("mild", 123, 32)
        self.assertNotEqual(seed_42["metrics"], seed_123["metrics"])
        self.assertIn("multiseed", seed_123["metrics"].parts)
        self.assertIn("seed_123", seed_123["local"].parts)


if __name__ == "__main__":
    unittest.main()
