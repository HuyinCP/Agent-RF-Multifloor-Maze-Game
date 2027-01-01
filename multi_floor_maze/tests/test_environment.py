"""Check the public environment contract without starting an episode."""

import unittest

from mfm.config.curriculum import CURRICULUM
from mfm.config.rewards import DEFAULT_REWARDS
from mfm.config.training import CURRICULUM_PLAN
from mfm.env import DIR_DELTA, N_CHANNELS, N_VEC, MazeEnv


class EnvironmentTests(unittest.TestCase):
    def test_levels_match_training_plan(self):
        self.assertEqual(list(CURRICULUM), list(range(1, 10)))
        self.assertEqual([s["level"] for s in CURRICULUM_PLAN], list(CURRICULUM))
        self.assertEqual(sum(s["timesteps"] for s in CURRICULUM_PLAN), 3_350_000)

    def test_observation_and_movement_constants(self):
        self.assertEqual((N_CHANNELS, N_VEC), (16, 15))
        self.assertEqual(DIR_DELTA, {0: (0, -1), 1: (0, 1), 2: (-1, 0), 3: (1, 0)})

    def test_default_rewards(self):
        self.assertIs(MazeEnv.REWARD, DEFAULT_REWARDS)
        self.assertEqual(DEFAULT_REWARDS["goal"], 25)
        self.assertEqual(DEFAULT_REWARDS["approach"], 0.1)
