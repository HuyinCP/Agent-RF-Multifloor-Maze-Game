"""Verify public imports and command locations without executing commands."""

import unittest
from importlib.util import find_spec

from mfm import env, paths
from mfm.entities.enemies import SniperEnemy
from mfm.env.maze_env import MazeEnv
from mfm.generation.generator import ProceduralMapGenerator


class ImportTests(unittest.TestCase):
    def test_public_api(self):
        self.assertIs(env.MazeEnv, MazeEnv)
        self.assertIs(env.ProceduralMapGenerator, ProceduralMapGenerator)
        self.assertIs(env.SniperEnemy, SniperEnemy)
        for name in env.__all__:
            self.assertIsNotNone(getattr(env, name))

    def test_commands_exist(self):
        for command in (
            "training.ppo",
            "training.a2c",
            "training.experiments",
            "evaluation.experiments",
            "rendering.gifs",
            "rendering.maps",
            "rendering.formulas",
            "demo.play",
            "demo.app",
        ):
            with self.subTest(command=command):
                self.assertIsNotNone(find_spec(f"mfm.{command}"))

    def test_output_paths(self):
        self.assertTrue((paths.ROOT / "requirements.txt").is_file())
        self.assertEqual(paths.OUTPUTS, paths.ROOT / "outputs")
        self.assertEqual(paths.DEMOS_DIR, paths.OUTPUTS / "demos")
        self.assertEqual(paths.EVALS_DIR, paths.OUTPUTS / "evals")
        self.assertEqual(paths.MAPS_DIR, paths.OUTPUTS / "level_maps")
        self.assertEqual(paths.FORMULAS_DIR, paths.ROOT.parent / "assets" / "formulas")
