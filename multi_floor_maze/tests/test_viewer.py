"""Check stair overlays and step playback without a trained model or map files."""

import unittest
from xml.etree import ElementTree

import numpy as np

from mfm.dataset.schema import Scenario, layout_id, separate
from mfm.env.tiles import Tile
from mfm.rendering.map_viewer import board_html, floor_svg, replay, static_path
from mfm.validation.maps import analyze


def _fixture():
    low, high = np.ones((2, 5, 7), dtype=np.int32)
    low[1:4, 1:4] = high[1:4, 1:4] = Tile.FLOOR
    high[1, 1:4] = (Tile.START, Tile.KEY, Tile.STAIR_DOWN)
    low[1, 3:6] = (Tile.STAIR_UP, Tile.DOOR, Tile.GOAL)
    dims = {"n_floors": 2, "width": 7, "height": 5}
    config = {**dims, "locks": [{"k": 1, "d": 0}], "max_steps": 5}
    md = {**dims, "start": (1, 1, 1), "goal": (5, 1, 0), "floors": [low, high]}
    terrain, _ = separate(md)
    return Scenario(
        "L05_S001",
        layout_id(terrain),
        5,
        42,
        md,
        config,
        [],
        analyze(md, config),
        [3, 3, 9, 3, 3],
    )


class ViewerTests(unittest.TestCase):
    def test_static_path_changes_floor_only_on_stair_action(self):
        scenario = _fixture()
        path = static_path(scenario.map_data, scenario.solution)
        self.assertEqual(
            path, [(1, 1, 1), (2, 1, 1), (3, 1, 1), (3, 1, 0), (4, 1, 0), (5, 1, 0)]
        )
        self.assertEqual(
            static_path({**scenario.map_data, "start": (3, 1, 0)}, [9])[-1], (3, 1, 1)
        )

    def test_replay_preserves_initial_map_and_earlier_frames(self):
        scenario = _fixture()
        frames = replay(scenario)
        self.assertEqual(len(frames), 6)
        self.assertEqual(frames[-1].outcome, "win")
        self.assertEqual(frames[0].floors[1][1, 2], Tile.KEY)
        self.assertEqual(frames[1].floors[1][1, 2], Tile.FLOOR)
        self.assertEqual(frames[3].floors[0][1, 4], Tile.DOOR)
        self.assertEqual(frames[4].floors[0][1, 4], Tile.FLOOR)
        self.assertEqual(scenario.map_data["floors"][0][1, 4], Tile.DOOR)

    def test_overlay_visibility_and_floor_order(self):
        scenario = _fixture()
        md = scenario.map_data
        path = static_path(md, scenario.solution)
        frame = replay(scenario)[0]
        plain = floor_svg(frame, 0)
        with_path = floor_svg(frame, 0, path)
        self.assertNotEqual(plain, with_path)
        self.assertEqual(
            ElementTree.fromstring(with_path).get("viewBox"), "0 0 224 160"
        )
        board = board_html(frame, md["start"], md["goal"], path)
        self.assertLess(board.index("Bản đồ tầng 1"), board.index("Bản đồ tầng 0"))
        route = [{"type": "patrol", "floor": 1, "waypoints": [[1, 2], [2, 2]]}]
        self.assertNotIn("stroke-dasharray", floor_svg(frame, 0, path, route))
        self.assertIn("stroke-dasharray", floor_svg(frame, 1, path, route))
