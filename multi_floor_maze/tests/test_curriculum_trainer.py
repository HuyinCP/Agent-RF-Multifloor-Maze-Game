"""Regression checks for curriculum promotion and checkpoint selection."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from mfm.config.training import TrainingRun

try:
    from mfm.training import trainer
except ImportError:  # The dataset-only installation can omit SB3.
    trainer = None


@unittest.skipUnless(trainer, "requires stable-baselines3")
class CurriculumTests(unittest.TestCase):
    def test_best_advances_and_unmastered_level_stops(self):
        plan = [
            {"level": level, "timesteps": 128, "mastery": 0.5}
            for level in (1, 2, 3)
        ]
        scores = [
            dict(wins=wins, n_maps=2, win_rate=wins / 2, mean_return_raw=0.0)
            for wins in (2, 0, 0, 0)
        ]
        with (
            TemporaryDirectory() as temp,
            patch.object(trainer, "OUTPUTS", Path(temp)),
            patch.object(trainer, "PPO_ROLLOUT_STEPS", 16),
            patch.object(trainer, "CURRICULUM_PLAN", plan),
            patch.object(trainer, "validate_policy", side_effect=scores),
        ):
            trainer.train("test", TrainingRun("a2c", seed=0))
            directory, = Path(temp).glob("*_run_*")
            summary = json.loads((directory / "summary.json").read_text())
            first, second = summary["levels"]
            self.assertEqual(summary["status"], "mastery_not_reached")
            self.assertEqual((first["best"], first["last"]), ("eval_1", "eval_2"))
            self.assertTrue(first["mastered"])
            self.assertFalse(second["mastered"])
            self.assertEqual(second["evaluations"][-1]["timesteps"], 256)
            self.assertFalse((directory / "level_3").exists())
            folder = directory / "level_1"
            for alias, name in (("best", "eval_1"), ("last", "eval_2")):
                self.assertEqual((folder / f"{alias}.zip").read_bytes(),
                                 (folder / name / "model.zip").read_bytes())
                self.assertEqual((folder / f"{alias}.vecnormalize.pkl").read_bytes(),
                                 (folder / name / "vecnormalize.pkl").read_bytes())
