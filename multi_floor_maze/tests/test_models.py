"""Inspect model options and checkpoint paths without loading weights."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from mfm.config.experiments import EXPERIMENTS
from mfm.models import checkpoints


class CheckpointTests(unittest.TestCase):
    def test_experiment_variants(self):
        runs = {name: entry["run"] for name, entry in EXPERIMENTS.items()}
        self.assertEqual(runs["exp1_ppo"].algorithm, "ppo")
        self.assertEqual(runs["exp2_a2c"].algorithm, "a2c")
        self.assertEqual(runs["exp3_ppo_gamma095"].gamma, 0.95)
        self.assertEqual(runs["exp4_ppo_smallnet"].features_dim, 64)
        self.assertEqual(runs["exp5_ppo_ent02"].ent_coef, 0.02)

    def test_no_output_directory(self):
        with (
            TemporaryDirectory() as temp,
            patch.object(checkpoints, "OUTPUTS", Path(temp) / "missing"),
        ):
            self.assertEqual(checkpoints.list_available_models(), [])
            with self.assertRaises(FileNotFoundError):
                checkpoints.resolve_model("exp2_a2c")
            self.assertFalse(checkpoints.OUTPUTS.exists())

    def test_demo_paths(self):
        with (
            TemporaryDirectory() as temp,
            patch.object(checkpoints, "OUTPUTS", Path(temp)),
        ):
            for name in EXPERIMENTS:
                with self.subTest(name=name):
                    kind = "A2C" if name == "exp2_a2c" else "PPO"
                    flat = Path(temp) / f"{name}_final.zip"
                    flat.touch()
                    self.assertEqual(checkpoints.resolve_model(name), (flat, kind))
                    nested = Path(temp) / name / flat.name
                    nested.parent.mkdir()
                    flat.rename(nested)
                    self.assertEqual(checkpoints.resolve_model(name), (nested, kind))
                    self.assertEqual(
                        checkpoints.resolve_model(str(nested)), (nested, kind)
                    )
            self.assertEqual(checkpoints.list_available_models(), sorted(EXPERIMENTS))
