"""Inspect model options and checkpoint paths without loading weights."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from mfm.config.experiments import EXPERIMENTS
from mfm.models import checkpoints
from mfm.models.organize_checkpoints import organize_checkpoints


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

    def test_catalog_uses_validation_and_keeps_run_metadata(self):
        with TemporaryDirectory() as temp:
            outputs = Path(temp)
            for name, extractor, seed, spl in (
                ("m13_drc_s0", "drc_plan", 0, 0.60),
                ("m13_drc_s1", "drc_plan", 1, 0.66),
                ("m13_simba_s0", "simba_coord", 0, 0.72),
            ):
                run = outputs / "champions" / name
                run.mkdir(parents=True)
                (run / "final.zip").touch()
                (run / "summary.json").write_text(
                    json.dumps({
                        "config": {"seed": seed, "algorithm": "maskable_ppo", "extractor": extractor},
                        "frame_stack": 4,
                        "best": "eval_1",
                        "best_val_win_rate": 0.8,
                        "evaluations": [{"checkpoint": "eval_1", "mean_spl": spl}],
                    }),
                    encoding="utf-8",
                )
            organize_checkpoints(outputs)
            with patch.object(checkpoints, "OUTPUTS", outputs):
                drc = checkpoints.resolve_checkpoint("m13-drc")
                simba = checkpoints.resolve_checkpoint("m13-simba")
                first = checkpoints.resolve_checkpoint(outputs / "checkpoints/m13-drc/seed-0")
                self.assertEqual(drc["label"], "m13_drc_s1")
                self.assertEqual(simba["label"], "m13_simba_s0")
                self.assertEqual(first["label"], "m13_drc_s0")
                self.assertEqual(drc["frame_stack"], 4)
                self.assertTrue(drc["action_mask"])
                self.assertEqual(checkpoints.resolve_checkpoint(drc["path"]), drc)
