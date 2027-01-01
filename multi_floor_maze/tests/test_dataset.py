"""Dataset build, storage, validation and MazeEnv integration on a tiny build."""

import json
import shutil
import tempfile
import unittest
from pathlib import Path

from mfm.dataset.builder import build, parse_levels
from mfm.dataset.storage import Dataset
from mfm.dataset.validate import check_dataset
from mfm.env import MazeEnv
from mfm.paths import DATASETS_DIR


def _quiet(*_):
    pass


class DatasetBuildTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp())
        cls.path = build(cls.tmp / "tiny", [1, 9], per_level=3, seed=7, log=_quiet)
        cls.data = Dataset(cls.path)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp)

    def test_parse_levels(self):
        self.assertEqual(parse_levels("1-3,9"), [1, 2, 3, 9])
        with self.assertRaises(ValueError):
            parse_levels("0-2")

    def test_counts_ids_and_splits(self):
        ids = self.data.ids()
        self.assertEqual(len(ids), 6)
        self.assertEqual(
            self.data.ids(level=9), ["L09_S0000", "L09_S0001", "L09_S0002"]
        )
        self.assertEqual(
            sorted(
                self.data.ids("train")
                + self.data.ids("validation")
                + self.data.ids("test")
            ),
            ids,
        )
        self.assertEqual(len(self.data.ids("test", level=1)), 1)

    def test_every_scenario_replays_to_a_win(self):
        self.assertEqual(check_dataset(self.data), [])

    def test_build_is_deterministic(self):
        again = build(self.tmp / "again", [1, 9], per_level=3, seed=7, log=_quiet)
        first = json.loads((self.path / "manifest.json").read_text())
        second = json.loads((again / "manifest.json").read_text())
        first.pop("name"), second.pop("name")
        self.assertEqual(first, second)

    def test_existing_version_requires_force(self):
        with self.assertRaises(FileExistsError):
            build(self.path, [1], per_level=1, log=_quiet)

    def test_tampering_is_detected(self):
        copy = self.tmp / "tampered"
        shutil.copytree(self.path, copy)
        target = copy / "scenarios" / "level_01.json"
        target.write_text(target.read_text().replace('"seed":', '"seed": ', 1))
        data = Dataset(copy)
        with self.assertRaises(ValueError):
            data.load("L01_S0000")

    def test_env_dataset_mode_stays_in_split(self):
        env = MazeEnv(dataset=self.path, split="train", level=9)
        seen = set()
        for i in range(4):
            env.reset(seed=i if i == 0 else None)
            seen.add(env.scenario_id)
        self.assertTrue(seen <= set(self.data.ids("train", level=9)))
        self.assertEqual(env.cfg["n_floors"], 3)

    def test_env_fixed_mode_replays_solution(self):
        sid = self.data.ids("test", level=9)[0]
        env = MazeEnv(dataset=self.path, scenario_id=sid)
        env.reset()
        for action in self.data.load(sid).solution:
            env.step(action)
        self.assertTrue(env.win)

    def test_dataset_rejects_external_maps_and_level_config(self):
        with self.assertRaises(ValueError):
            MazeEnv(config={"width": 9}, dataset=self.path)
        env = MazeEnv(dataset=self.path, split="validation")
        with self.assertRaises(ValueError):
            env.reset(options={"map_data": {}})


@unittest.skipUnless(
    (DATASETS_DIR / "maze_v1" / "manifest.json").exists(), "no maze_v1"
)
class ShippedDatasetTests(unittest.TestCase):
    def test_maze_v1_manifest_and_sample(self):
        data = Dataset("maze_v1")
        self.assertEqual(data.manifest["scenario_count"], 900)
        self.assertEqual(
            data.manifest["split_sizes"], {"train": 720, "validation": 90, "test": 90}
        )
        for level in range(1, 10):
            scenario = data.load(data.ids("test", level=level)[0])
            env = MazeEnv(dataset="maze_v1", scenario_id=scenario.scenario_id)
            env.reset()
            for action in scenario.solution:
                env.step(action)
            self.assertTrue(env.win, scenario.scenario_id)


if __name__ == "__main__":
    unittest.main()
