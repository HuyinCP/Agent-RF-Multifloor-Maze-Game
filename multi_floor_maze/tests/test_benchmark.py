"""Regression checks for dataset + procedural benchmarking and multi-seed summaries."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from mfm.evaluation.benchmark import (
    aggregate_episodes,
    benchmark_dataset,
    benchmark_procedural,
    group_seed_results,
    resolve_checkpoint,
)


class BenchmarkTests(unittest.TestCase):
    def test_random_dataset_and_procedural_benchmark(self):
        ds = benchmark_dataset(None, dataset="maze_v1", split="test", levels=[1, 2], seed=0)
        self.assertEqual(ds["overall"]["n_maps"], 20)
        self.assertEqual(set(ds["per_level"].keys()), {"1", "2"})
        self.assertEqual(len(ds["episodes"]), 20)
        for ep in ds["episodes"]:
            self.assertIn("scenario_id", ep)
            self.assertIn("spl", ep)
            self.assertGreaterEqual(ep["spl"], 0.0)
            self.assertLessEqual(ep["spl"], 1.0)
            if ep["win"]:
                self.assertGreater(ep["spl"], 0.0)
                self.assertGreater(ep["step_ratio"], 0.0)
            else:
                self.assertEqual(ep["spl"], 0.0)
                self.assertIsNone(ep["step_ratio"])

        proc = benchmark_procedural(None, levels=[1, 2], n_maps=2, seed_base=30000, seed=0)
        self.assertEqual(proc["overall"]["n_maps"], 4)
        self.assertEqual(set(proc["per_level"].keys()), {"1", "2"})

    def test_resolve_checkpoint_run_dir_and_grouping(self):
        with TemporaryDirectory() as temp:
            run_dir = Path(temp) / "ppo_maze_v1_s0_run_abc"
            (run_dir / "level_1").mkdir(parents=True)
            (run_dir / "level_2").mkdir(parents=True)
            (run_dir / "level_1" / "best.zip").write_bytes(b"l1")
            (run_dir / "level_2" / "best.zip").write_bytes(b"l2")
            (run_dir / "summary.json").write_text(
                json.dumps(
                    {
                        "config": {"algorithm": "ppo", "seed": 0},
                        "status": "mastery_not_reached",
                        "levels": [
                            {"level": 1, "mastered": True},
                            {"level": 2, "mastered": False},
                        ],
                    }
                ),
                encoding="utf-8",
            )
            meta = resolve_checkpoint(str(run_dir))
            self.assertEqual(meta["model_type"], "PPO")
            self.assertEqual(meta["path"], run_dir / "level_1" / "best.zip")
            self.assertEqual(meta["highest_mastered_level"], 1)

            (run_dir / "final.zip").write_bytes(b"final")
            meta_final = resolve_checkpoint(str(run_dir))
            self.assertEqual(meta_final["path"], run_dir / "final.zip")

        ep1 = {"outcome": "win", "win": True, "steps": 10, "episode_return_raw": 25.0,
               "visited_tiles": 8, "keys_collected": 1, "doors_opened": 1,
               "floor_changes": 0, "stationary_ratio": 0.1, "spl": 0.8, "step_ratio": 1.25}
        ep2 = {"outcome": "timeout", "win": False, "steps": 50, "episode_return_raw": -1.0,
               "visited_tiles": 12, "keys_collected": 0, "doors_opened": 0,
               "floor_changes": 0, "stationary_ratio": 0.5, "spl": 0.0, "step_ratio": None}
        agg = aggregate_episodes([ep1, ep2])
        self.assertAlmostEqual(agg["win_rate"], 0.5)
        self.assertAlmostEqual(agg["mean_spl"], 0.4)
        self.assertAlmostEqual(agg["mean_step_ratio"], 1.25)

        grouped = group_seed_results([
            {"label": "ppo_s0", "group": "ppo", "dataset_eval": {"overall": {"win_rate": 0.6, "mean_return_raw": 10.0, "mean_spl": 0.5}, "per_level": {"1": {"win_rate": 1.0, "mean_return_raw": 20.0}}}},
            {"label": "ppo_s1", "group": "ppo", "dataset_eval": {"overall": {"win_rate": 0.8, "mean_return_raw": 14.0, "mean_spl": 0.7}, "per_level": {"1": {"win_rate": 0.8, "mean_return_raw": 16.0}}}},
        ])
        self.assertAlmostEqual(grouped["ppo"]["dataset_eval"]["win_rate_mean"], 0.7)
        self.assertAlmostEqual(grouped["ppo"]["dataset_eval"]["spl_mean"], 0.6)


if __name__ == "__main__":
    unittest.main()
