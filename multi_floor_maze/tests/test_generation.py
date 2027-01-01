"""Check generation configuration and the notebook compatibility surface."""

import unittest

from mfm.config.curriculum import CURRICULUM
from mfm.generation.generator import ProceduralMapGenerator
from mfm.generation.validation import bfs_multi, validate


class GenerationTests(unittest.TestCase):
    def test_generator_api(self):
        self.assertIs(ProceduralMapGenerator._bfs_multi, bfs_multi)
        self.assertIs(ProceduralMapGenerator.validate, validate)

    def test_floor_references(self):
        for level, config in CURRICULUM.items():
            with self.subTest(level=level):
                floors = range(config["n_floors"])
                self.assertIn(config["start_floor"], floors)
                self.assertIn(config["goal_floor"], floors)
                for lock in config["locks"]:
                    self.assertIn(lock["k"], floors)
                    self.assertIn(lock["d"], floors)
                for enemy in config["enemies"]:
                    self.assertIn(enemy["floor"], floors)
