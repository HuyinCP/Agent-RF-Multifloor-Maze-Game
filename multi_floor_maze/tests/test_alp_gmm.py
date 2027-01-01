"""Regression checks for ALP-GMM and Mixed Uniform dataset curriculum training."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from mfm.config.training import TrainingRun
from mfm.training import alp_gmm


class AlpGmmTests(unittest.TestCase):
    def test_alp_gmm_teacher_updates_and_samples_within_bounds(self):
        bounds = [(1.0, 9.0), (5.0, 100.0), (0.0, 3.0)]
        teacher = alp_gmm.ALPGMM(bounds, min_samples=10, fit_rate=5, seed=0)
        for i in range(25):
            sample = teacher.sample()
            self.assertEqual(sample.shape, (3,))
            for val, (lo, hi) in zip(sample, bounds, strict=True):
                self.assertGreaterEqual(val, lo)
                self.assertLessEqual(val, hi)
            alp = teacher.update(sample, float(i % 5) * 3.0)
            self.assertGreaterEqual(alp, 0.0)
        self.assertTrue(teacher.stats()["gmm_fitted"])

    def test_dataset_sampler_modes_and_cap(self):
        for mode in ("mixed", "alp_gmm"):
            sampler = alp_gmm.DatasetCurriculumSampler(
                "maze_v1", mode=mode, seed=0, max_per_level=5, min_samples=5, fit_rate=5
            )
            self.assertEqual(len(sampler.scenario_ids), 45)
            for i in range(12):
                sid, feat = sampler.sample()
                self.assertIn(sid, sampler.scenario_ids)
                self.assertEqual(len(feat), 6)
                sampler.update(feat, float(i))

    def test_train_adaptive_smoke(self):
        fake_val = {
            "mean_win_rate": 0.25,
            "mean_return_raw": 1.5,
            "per_level": {str(lvl): {"win_rate": 0.25, "mean_return_raw": 1.5} for lvl in range(1, 10)},
        }
        with (
            TemporaryDirectory() as temp,
            patch.object(alp_gmm, "OUTPUTS", Path(temp)),
            patch.object(alp_gmm, "PPO_ROLLOUT_STEPS", 16),
            patch.object(alp_gmm, "validate_all_levels", return_value=fake_val),
        ):
            final_zip = alp_gmm.train_adaptive(
                "alp_smoke",
                TrainingRun("a2c", dataset="maze_v1", seed=0),
                mode="alp_gmm",
                total_timesteps=128,
                eval_every=64,
            )
            self.assertTrue(final_zip.is_file())
            run_dir = final_zip.parent
            summary = json.loads((run_dir / "summary.json").read_text(encoding="utf-8"))
            self.assertEqual(summary["status"], "completed")
            self.assertEqual(summary["mode"], "alp_gmm")
            self.assertEqual(len(summary["evaluations"]), 2)
            self.assertTrue((run_dir / "best.zip").is_file())
            self.assertTrue((run_dir / "last.zip").is_file())


if __name__ == "__main__":
    unittest.main()
