"""Regression checks for the Cellular Automata OOD map generator across all 9 levels."""

import copy
import unittest

from mfm.config.curriculum import CURRICULUM
from mfm.env import MazeEnv
from mfm.generation.cellular_automata import CellularAutomataGenerator, generate_ca_map
from mfm.generation.validation import validate


class CellularAutomataTests(unittest.TestCase):
    def test_generates_valid_playable_maps_for_all_levels(self):
        for level in range(1, 10):
            cfg = copy.deepcopy(CURRICULUM[level])
            for seed in (100 + level, 200 + level, 300 + level):
                with self.subTest(level=level, seed=seed):
                    md = generate_ca_map(cfg, seed)
                    ok, reason = validate(md, cfg)
                    self.assertTrue(ok, msg=f"L{level} seed={seed} invalid: {reason}")
                    env = MazeEnv(config=cfg)
                    obs, info = env.reset(seed=seed, options={"map_data": md})
                    self.assertEqual(obs["visual"].shape, (16, 9, 9))
                    self.assertEqual(info["outcome"], "continue")
                    env.close()

    def test_deterministic_by_seed(self):
        cfg = copy.deepcopy(CURRICULUM[7])
        m1 = CellularAutomataGenerator(42).generate(cfg)
        m2 = CellularAutomataGenerator(42).generate(cfg)
        self.assertEqual(m1["start"], m2["start"])
        self.assertEqual(m1["goal"], m2["goal"])
        for g1, g2 in zip(m1["floors"], m2["floors"], strict=True):
            self.assertTrue((g1 == g2).all())


if __name__ == "__main__":
    unittest.main()
