"""Regression tests for simulator isolation and augmentation of risk labels."""

import unittest

import numpy as np
import torch

from mfm.env import MazeEnv
from mfm.env.tiles import Tile
from mfm.env.wrappers import FrameStackDictWrapper, compute_action_mask, transform_mask_d4
from mfm.training.action_risk import augment_risk_batch, counterfactual_hp_losses


class ActionRiskTrainingTests(unittest.TestCase):
    def test_counterfactual_actions_share_start_state_without_mutating_it(self):
        grid = np.full((7, 7), Tile.WALL, dtype=np.int32)
        grid[1:-1, 1:-1] = Tile.FLOOR
        grid[3, 2] = Tile.KEY
        grid[3, 4] = Tile.TRAP
        grid[4, 5] = Tile.GOAL
        map_data = {
            "floors": [grid], "start": (3, 3, 0), "goal": (5, 4, 0),
            "n_floors": 1, "width": 7, "height": 7,
        }
        env = FrameStackDictWrapper(MazeEnv(), n_stack=4)
        self.addCleanup(env.close)
        obs, original_info = env.reset(seed=1, options={"map_data": map_data})
        base = env.unwrapped
        cached_distances = base._distance_cache.copy()
        legal = compute_action_mask(env, enemy_aware_shoot=True)

        result = counterfactual_hp_losses(env, legal)

        np.testing.assert_array_equal(np.flatnonzero(result), [3, 8])
        np.testing.assert_array_equal(base.floors[0], grid)
        np.testing.assert_array_equal(env._stacked()["visual"], obs["visual"])
        self.assertEqual(base._info(), original_info)
        self.assertEqual(base._distance_cache, cached_distances)
        self.assertEqual(env.step(2)[4]["keys_collected"], 1)

    def test_d4_permutes_dense_binary_targets_and_masks_together(self):
        visuals = torch.zeros((8, 64, 9, 9))
        vectors = torch.zeros((8, 60))
        mask = np.isin(np.arange(10), [1, 2, 6, 8, 9])
        targets = np.isin(np.arange(10), [2, 8])
        masks = torch.from_numpy(np.stack([mask] * 8))
        labels = torch.from_numpy(np.stack([targets] * 8))

        _, _, masks_aug, targets_aug = augment_risk_batch(
            visuals, vectors, masks, labels, torch.arange(8)
        )

        for symmetry, (aug_mask, aug_labels) in enumerate(zip(masks_aug, targets_aug)):
            np.testing.assert_array_equal(aug_mask.numpy(), transform_mask_d4(mask, symmetry))
            np.testing.assert_array_equal(aug_labels.numpy(), transform_mask_d4(targets, symmetry))
            self.assertFalse((aug_labels & ~aug_mask).any())


if __name__ == "__main__":
    unittest.main()
