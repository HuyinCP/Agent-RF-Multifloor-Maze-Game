"""Fast checks of the single-map sanity tool, without training."""

import unittest

import numpy as np

from mfm.dataset.storage import Dataset
from mfm.env import MazeEnv
from mfm.paths import DATASETS_DIR

try:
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
        rng = np.random.default_rng(0)
        stats = summarize([rollout(env, rng=rng) for _ in range(3)])
        self.assertEqual(sum(stats["outcomes"].values()), 3)
        self.assertEqual(env.scenario_id, sid)


if __name__ == "__main__":
    unittest.main()
