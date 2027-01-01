"""Small hand-authored puzzles isolate inventory and multi-floor edge cases."""

import json
import unittest

import numpy as np

from mfm.env import MazeEnv
from mfm.env.tiles import Tile
from mfm.generation.validation import bfs_multi, bfs_reachable_set
from mfm.solvers.state_space import solve
from mfm.validation.maps import analyze, validate

SYMBOLS = {
    "#": Tile.WALL,
    ".": Tile.FLOOR,
    "S": Tile.START,
    "G": Tile.GOAL,
    "K": Tile.KEY,
    "D": Tile.DOOR,
    "^": Tile.STAIR_UP,
    "v": Tile.STAIR_DOWN,
    "!": Tile.TRAP,
    "+": Tile.HEALTH_PACK,
    "*": Tile.AMMO_PACK,
}


def puzzle(*layers):
    floors = []
    md = {}
    for floor, rows in enumerate(layers):
        grid = np.array([[SYMBOLS[c] for c in row] for row in rows], dtype=np.int32)
        for symbol, key in (("S", "start"), ("G", "goal")):
            for y, row in enumerate(rows):
                if symbol in row:
                    md[key] = (row.index(symbol), y, floor)
        floors.append(grid)
    h, w = floors[0].shape
    return dict(md, floors=floors, n_floors=len(floors), height=h, width=w)


class SolverTests(unittest.TestCase):
    def test_subgoal_switch_and_unreachable_second_door(self):
        md = puzzle(["#######", "#SKDDG#", "#######"])
        env = MazeEnv()
        env.reset(options={"map_data": md})
        _, _, _, _, info = env.step(3)
        self.assertEqual(info["keys_collected"], 1)
        self.assertEqual(info["approach_reward"], 0)
        self.assertIsNone(env._cached_dist)  # One key cannot open two doors.
        _, _, _, _, info = env.step(3)
        self.assertEqual(info["doors_opened"], 1)
        self.assertEqual(info["approach_reward"], 0)

    def test_key_switch_with_reachable_goal_and_ordinary_progress(self):
        env = MazeEnv()
        env.reset(options={"map_data": puzzle(["########", "#SK.D.G#", "########"])})
        self.assertEqual(env.step(3)[4]["approach_reward"], 0)
        self.assertEqual(env.step(3)[4]["approach_reward"], env.R["approach"])

    def test_timeout_is_terminal_and_last_step_win_counts(self):
        env = MazeEnv(config={"max_steps": 1})
        md = puzzle(["#####", "#SG.#", "#####"])
        env.reset(options={"map_data": md})
        _, reward, terminated, truncated, info = env.step(2)
        self.assertEqual((terminated, truncated, info["outcome"], info["win"]),
                         (True, False, "timeout", False))
        self.assertLessEqual(reward, env.R["timeout"])
        self.assertEqual(env.step(3)[1:4], (0.0, True, False))
        env.reset(options={"map_data": md})
        _, _, terminated, truncated, info = env.step(3)
        self.assertEqual((terminated, truncated, info["outcome"]), (True, False, "win"))

    def test_dash_away_and_walk_back_has_zero_net_approach_reward(self):
        env = MazeEnv()
        md = puzzle(["#########", "#...S..G#", "#########"])
        env.reset(options={"map_data": md})
        _, _, _, _, i1 = env.step(2)  # face left & walk 1 away (+1 dist)
        _, _, _, _, i2 = env.step(8)  # dash 2 left (+2 dist)
        _, _, _, _, i3 = env.step(3)  # walk 1 right (-1 dist)
        _, _, _, _, i4 = env.step(3)  # walk 1 right (-1 dist)
        _, _, _, _, i5 = env.step(3)  # walk 1 right (-1 dist, back at S)
        self.assertEqual((env.agent.x, env.agent.y), md["start"][:2])
        net_approach = sum(i["approach_reward"] for i in (i1, i2, i3, i4, i5))
        self.assertAlmostEqual(net_approach, 0.0, places=6)

    def test_second_key_after_first_door_and_stair(self):
        md = puzzle(
            ["#######", "#GDK^.#", "#######"],
            ["#######", "#SKDv.#", "#######"],
        )
        config = {"locks": [{"k": 0, "d": 0}, {"k": 1, "d": 1}]}
        self.assertEqual(validate(md, config), (True, "ok"))
        self.assertEqual(solve(md), [3, 3, 3, 9, 2, 2, 2])
        self.assertIsNone(solve(md, blocked_doors=[(2, 1, 0)]))
        self.assertEqual(bfs_multi(md["floors"], md["start"], md["goal"]), 7)
        reachable = bfs_reachable_set(md["floors"], md["start"], {Tile.DOOR})
        self.assertNotIn((3, 1, 0), reachable)
        metrics = analyze(md, config)
        self.assertEqual(metrics["required_doors"], 2)
        self.assertEqual(metrics["floor_transitions"], 1)
        self.assertEqual(metrics["shortest_path_length"], 7)
        self.assertEqual(metrics["dead_end_count"], 4)
        self.assertEqual(metrics["branch_count"], 2)
        json.dumps(metrics, allow_nan=False)

    def test_can_revisit_opened_door_without_spending_another_key(self):
        md = puzzle(
            [
                "#########",
                "#KS..DDG#",
                "##D###..#",
                "##K######",
                "##K######",
                "#########",
            ]
        )
        before = md["floors"][0].copy()
        locks = [{"k": 0, "d": 0}] * 3
        self.assertEqual(validate(md, {"locks": locks}), (True, "ok"))
        self.assertEqual(solve(md), [2, 3, 1, 1, 1, 0, 0, 0, 3, 3, 3, 3, 3])
        np.testing.assert_array_equal(md["floors"][0], before)

    def test_cannot_farm_keys_by_revisiting_them(self):
        md = puzzle(["########", "#SKDDKG#", "########"])
        self.assertEqual(bfs_multi(md["floors"], md["start"], md["goal"]), 5)
        self.assertIsNone(solve(md))
        config = {"locks": [{"k": 0, "d": 0}] * 2}
        self.assertEqual(validate(md, config), (False, "unsolvable_locks"))
        with self.assertRaises(ValueError):
            analyze(md, config)

    def test_optional_door_rejected_even_if_other_door_mandatory(self):
        md = puzzle(["#########", "#SKKDD.G#", "#####..##", "#########"])
        # Open a detour around the second door, but not around the first.
        md["floors"][0][2, 4] = Tile.FLOOR
        config = {"locks": [{"k": 0, "d": 0}] * 2}
        self.assertEqual(validate(md, config), (False, "optional_door"))
        self.assertEqual(analyze(md, config)["required_doors"], 1)

    def test_ascending_route_in_serialized_map(self):
        md = puzzle(
            ["#######", "#S..^.#", "#######"],
            ["#######", "#G..v.#", "#######"],
        )
        md["floors"] = [grid.tolist() for grid in md["floors"]]
        md = json.loads(json.dumps(md))
        self.assertEqual(
            validate(md, {"start_floor": 0, "goal_floor": 1}), (True, "ok")
        )
        self.assertEqual(solve(md), [3, 3, 3, 9, 2, 2, 2])
        self.assertEqual(validate(md, {"start_floor": 1}), (False, "wrong_start_floor"))
        self.assertEqual(validate(md, {"goal_floor": 0}), (False, "wrong_goal_floor"))

    def test_unpaired_stairs_are_not_teleporters(self):
        md = puzzle(
            ["#######", "#G....#", "#######"],
            ["#######", "#S..v.#", "#######"],
        )
        self.assertEqual(validate(md, {}), (False, "unpaired_stair"))
        self.assertIsNone(solve(md))

    def test_static_step_budget_and_item_counts(self):
        md = puzzle(["#######", "#S!+*G#", "#######"])
        config = {"n_traps": 1, "n_health": 1, "n_ammo": 1, "max_steps": 4}
        self.assertEqual(validate(md, config), (True, "ok"))
        metrics = analyze(md, config)
        self.assertEqual(metrics["trap_density"], 1 / 5)
        self.assertEqual(metrics["walkable_ratio"], 5 / 21)
        self.assertEqual(metrics["step_budget"], 4)
        for key in ("n_traps", "n_health", "n_ammo"):
            with self.subTest(key=key):
                self.assertEqual(
                    validate(md, {**config, key: 0}), (False, key + "_mismatch")
                )
        self.assertEqual(
            validate(md, dict(config, max_steps=3)), (False, "step_limit_exceeded")
        )

    def test_structure_errors_have_reasons(self):
        md = puzzle(["#######", "#S...G#", "#######"])
        for malformed, reason in [
            (dict(md, width=8), "invalid_grid"),
            (dict(md, start=(-1, 1, 0)), "invalid_start"),
            (dict(md, goal=md["start"]), "invalid_goal"),
            (puzzle(["#######", "#S.S.G#", "#######"]), "invalid_start"),
            (puzzle(["########", "#S..#.G#", "########"]), "unreachable"),
            (puzzle(["########", "#S..G#.#", "########"]), "disconnected_floor"),
            (puzzle(["#######", "#S.K.G#", "#######"]), "lock_count_mismatch"),
        ]:
            with self.subTest(reason=reason):
                self.assertEqual(validate(malformed, {}), (False, reason))
        md["floors"][0][1, 3] = 99
        self.assertEqual(validate(md, {}), (False, "unknown_tile"))
