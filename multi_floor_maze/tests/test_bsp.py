"""BSP regressions, including seeds with missing stairs in the old generator."""

import unittest
from copy import deepcopy
from itertools import pairwise
from unittest.mock import patch

import numpy as np

from mfm.config.curriculum import CURRICULUM
from mfm.env.tiles import Tile
from mfm.generation.generator import GenerationError, ProceduralMapGenerator
from mfm.generation.validation import bfs_reachable_set, validate


class BSPTests(unittest.TestCase):
    def test_levels_preserve_counts_and_are_reproducible(self):
        for level, cfg in CURRICULUM.items():
            original = deepcopy(cfg)
            for seed in (0, 42, 142, 242):
                with self.subTest(level=level, seed=seed):
                    md = ProceduralMapGenerator(seed).generate(cfg)
                    self.assertEqual(validate(md, cfg), (True, "ok"))
                    replay = ProceduralMapGenerator(seed).generate(cfg)
                    for key in ("start", "goal"):
                        self.assertEqual(md[key], replay[key])
                    np.testing.assert_array_equal(md["floors"], replay["floors"])
                    for grid in md["floors"]:
                        for tile, count in (
                            (Tile.HEALTH_PACK, "n_health"),
                            (Tile.TRAP, "n_traps"),
                            (Tile.AMMO_PACK, "n_ammo"),
                        ):
                            self.assertEqual(np.count_nonzero(grid == tile), cfg[count])
            self.assertEqual(cfg, original)

    def test_smallest_level_varies_the_walls(self):
        masks = set()
        for seed in range(150):
            grid = ProceduralMapGenerator(seed).generate(CURRICULUM[1])["floors"][0]
            masks.add((grid == Tile.WALL).tobytes())
        self.assertGreaterEqual(len(masks), 100)

    def test_paired_stairs_never_overwrite_a_landing(self):
        for seed in (20012, 20019, 20023, 20035, 20048, 20066, 20068):
            with self.subTest(seed=seed):
                md = ProceduralMapGenerator(seed).generate(CURRICULUM[9])
                floors = md["floors"]
                for lower, upper in pairwise(floors):
                    self.assertEqual(np.count_nonzero(lower == Tile.STAIR_UP), 1)
                    np.testing.assert_array_equal(
                        lower == Tile.STAIR_UP, upper == Tile.STAIR_DOWN
                    )
                reachable = bfs_reachable_set(floors, md["start"], set())
                self.assertEqual(
                    len(reachable), np.count_nonzero(np.array(floors) != Tile.WALL)
                )

    def test_each_gate_is_required_in_both_directions(self):
        varied = [
            CURRICULUM[9],
            {**CURRICULUM[9], "start_floor": 0, "goal_floor": 2, "height": 15},
            {"n_floors": 2, "locks": [{"k": 1, "d": 0}]},
            {"width": 13, "height": 13, "locks": [{"k": 0, "d": 0}] * 3},
        ]
        for cfg in varied:
            with self.subTest(cfg=cfg):
                md = ProceduralMapGenerator(42).generate(cfg)
                self.assertEqual(validate(md, cfg), (True, "ok"))
                floors = np.stack(md["floors"])
                doors = np.argwhere(floors == Tile.DOOR)
                self.assertEqual(len(doors), len(cfg["locks"]))
                for f, y, x in doors:
                    closed = floors.copy()
                    closed[f, y, x] = Tile.WALL
                    self.assertNotIn(
                        md["goal"], bfs_reachable_set(closed, md["start"], set())
                    )

    def test_exhaustion_reports_reasons_instead_of_returning_invalid_map(self):
        generator = ProceduralMapGenerator(42)
        with (
            patch.object(generator, "validate", return_value=(False, "forced")),
            self.assertRaises(GenerationError) as caught,
        ):
            generator.generate(CURRICULUM[2], max_retries=3)
        self.assertEqual(caught.exception.attempts, 3)
        self.assertEqual(sum(caught.exception.reasons.values()), 3)
        self.assertGreater(caught.exception.reasons["forced"], 0)
        generator.generate(CURRICULUM[2])
        self.assertNotIn("forced", generator.rejections)

    def test_bad_configs_are_rejected_without_spending_the_retry_budget(self):
        for config in (
            {"height": 3},
            {"start_floor": -1},
            {"n_health": -1},
            {"n_floors": 2, "locks": [{"d": 2}]},
            {"width": 5, "height": 5, "n_traps": 9},
        ):
            with (
                self.subTest(config=config),
                self.assertRaises(GenerationError) as caught,
            ):
                ProceduralMapGenerator(42).generate(config)
            self.assertEqual(caught.exception.attempts, 0)
