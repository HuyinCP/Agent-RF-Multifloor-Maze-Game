"""Fast checks of the single-map sanity tool, without training."""

import unittest

import numpy as np

from mfm.dataset.storage import Dataset
from mfm.env import MazeEnv
from mfm.paths import DATASETS_DIR

try:
    import torch

    from mfm.config.training import TrainingRun
    from mfm.models.builders import build_model
    from mfm.training.single_map import rollout, summarize
except ImportError:  # stable-baselines3 not installed
    rollout = None


@unittest.skipUnless(rollout and (DATASETS_DIR / "maze_v1").exists(), "needs SB3 + maze_v1")
class SingleMapTests(unittest.TestCase):
    def test_fixed_map_is_deterministic_and_solution_policy_wins(self):
        sid = "L05_S0000"
        solution = iter(Dataset("maze_v1").load(sid).solution)
        env = MazeEnv(dataset="maze_v1", scenario_id=sid)
        first = rollout(env, lambda _obs: next(solution))
        self.assertTrue(first["win"])
        self.assertEqual(first["outcome"], "win")
        self.assertEqual(first["floor_changes"], 1)
        self.assertEqual(first["visited_tiles"], 18)
        self.assertEqual(first["doors_opened"], 0)
        rng = np.random.default_rng(0)
        stats = summarize([rollout(env, rng=rng) for _ in range(3)])
        self.assertEqual(sum(stats["outcomes"].values()), 3)
        self.assertEqual(env.scenario_id, sid)

    def test_seed_reproduces_initial_weights_and_spatial_grid(self):
        env = MazeEnv(dataset="maze_v1", scenario_id="L01_S0000")
        run = TrainingRun("ppo", extractor="spatial", seed=17)
        with torch.random.fork_rng(devices=[]):
            first = build_model(env, run).policy
            torch.manual_seed(100)
            second = build_model(env, run).policy
        first_conv = first.features_extractor.cnn[0]
        second_conv = second.features_extractor.cnn[0]
        torch.testing.assert_close(first_conv.weight, second_conv.weight, rtol=0, atol=0)
        obs, _ = env.reset()
        with torch.no_grad():
            visual = first.features_extractor.cnn(torch.as_tensor(obs["visual"])[None])
        self.assertEqual(tuple(visual.shape), (1, 64 * 3 * 3))


if __name__ == "__main__":
    unittest.main()
