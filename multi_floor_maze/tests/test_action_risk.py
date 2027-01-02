"""Regression tests for action-risk gating and reranking."""

import unittest
from unittest.mock import Mock

import numpy as np
import torch

from mfm.env.observation import N_CHANNELS, N_VEC
from mfm.models.action_risk import ActionRiskReranker, has_visible_hazard


class ActionRiskTests(unittest.TestCase):
    def setUp(self):
        self.obs = {
            "visual": np.zeros((4 * N_CHANNELS, 9, 9), dtype=np.float32),
            "vector": np.zeros(4 * N_VEC, dtype=np.float32),
        }
        self.probs = np.zeros(10, dtype=np.float32)
        self.probs[:4] = [0.4, 0.25, 0.095, 0.255]
        self.mask = np.zeros(10, dtype=bool)
        self.mask[:3] = True
        logits = torch.zeros((1, 10))
        logits[0, :4] = torch.tensor([12.0, 0.0, -12.0, -12.0])
        self.head = Mock(return_value=logits)
        self.head.eval.return_value = self.head

    def test_only_current_traps_and_combat_channels_trigger_hazard(self):
        visual = self.obs["visual"]
        visual[1, 4, 4] = 1.0
        visual[-N_CHANNELS + 2, 4, 4] = 1.0
        self.assertFalse(has_visible_hazard(self.obs))
        for channel in (1, 10, 11, 12, 13, 14):
            with self.subTest(channel=channel):
                visual[-N_CHANNELS + channel, 4, 4] = 1.0
                self.assertTrue(has_visible_hazard(self.obs))
                visual[-N_CHANNELS + channel, 4, 4] = 0.0

    def test_zero_strength_preserves_masked_argmax(self):
        self.obs["visual"][-N_CHANNELS + 1, 4, 4] = 1.0
        self.obs["vector"][-N_VEC] = -0.2
        self.probs[3] = 1.0
        rerank = ActionRiskReranker(self.head, strength=0.0)
        self.assertEqual(rerank(self.obs, self.probs, self.mask), (0, False, False))
        self.head.assert_not_called()

    def test_requires_visible_hazard_and_current_hp_at_most_half(self):
        rerank = ActionRiskReranker(self.head, strength=3.0)
        self.obs["vector"][-N_VEC] = -0.2
        self.assertEqual(rerank(self.obs, self.probs, self.mask), (0, False, False))
        self.obs["visual"][-N_CHANNELS + 10, 4, 4] = 1.0
        self.obs["vector"][0] = -1.0
        self.obs["vector"][-N_VEC] = 0.2
        self.assertEqual(rerank(self.obs, self.probs, self.mask), (0, False, False))
        self.head.assert_not_called()

        self.obs["vector"][-N_VEC] = 0.0
        self.assertEqual(rerank(self.obs, self.probs, self.mask), (1, True, True))

    def test_risk_does_not_promote_invalid_or_low_prior_actions(self):
        self.obs["visual"][-N_CHANNELS + 13, 4, 4] = 1.0
        weak = ActionRiskReranker(self.head, strength=0.1)
        strong = ActionRiskReranker(self.head, strength=3.0)
        self.assertEqual(weak(self.obs, self.probs, self.mask), (0, True, False))
        self.assertEqual(strong(self.obs, self.probs, self.mask), (1, True, True))

        self.probs[2] = 0.1
        self.assertEqual(strong(self.obs, self.probs, self.mask), (2, True, True))

    def test_keeps_original_action_without_plausible_alternative(self):
        self.obs["visual"][-N_CHANNELS + 12, 4, 4] = 1.0
        self.mask[1] = False
        rerank = ActionRiskReranker(self.head, strength=3.0)
        self.assertEqual(rerank(self.obs, self.probs, self.mask), (0, True, False))
        self.head.assert_not_called()


if __name__ == "__main__":
    unittest.main()
