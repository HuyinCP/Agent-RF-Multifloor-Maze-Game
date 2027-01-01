"""Schema v1. Coordinates are (x, y, floor), arrays are indexed [floor][y, x]."""

import copy
import hashlib
import json
from dataclasses import dataclass, field
from typing import TypedDict

import numpy as np

from mfm.env.rules import RULES_VERSION
from mfm.env.tiles import Tile
from mfm.generation.enemies import validate_enemies

SCHEMA_VERSION = 1
SPLITS = ("train", "validation", "test")
TERRAIN = (Tile.WALL, Tile.FLOOR, Tile.STAIR_UP, Tile.STAIR_DOWN)


class MapData(TypedDict):
    floors: list[np.ndarray]
    width: int
    height: int
    n_floors: int
    start: tuple[int, int, int]
    goal: tuple[int, int, int]


def layout_id(terrain):
    """Ignore object positions, seed and level when grouping layouts."""
    raw = json.dumps(terrain, separators=(",", ":")).encode()
    return "M_" + hashlib.sha256(raw).hexdigest()[:20]


def separate(md):
    """Return static terrain and sparse [x, y, floor, tile] overlays."""
    terrain = []
    objects = []
    for f, grid in enumerate(md["floors"]):
        plain = grid.copy()
        for y, x in np.argwhere(~np.isin(grid, TERRAIN)):
            objects.append([int(x), int(y), f, int(grid[y, x])])
            plain[y, x] = Tile.FLOOR
        terrain.append(plain.tolist())
    return terrain, objects


def restore(terrain, objects, start, goal):
    floors = []
    for layer in terrain:
        grid = np.asarray(layer)
        if (
            grid.ndim != 2
            or grid.dtype.kind not in "iu"
            or not np.isin(grid, TERRAIN).all()
        ):
            raise ValueError("Invalid terrain grid")
        floors.append(grid.astype(np.int32))
    if not floors or any(g.shape != floors[0].shape for g in floors):
        raise ValueError("Missing or inconsistent floors")
    h, w = floors[0].shape
    for x, y, f, t in objects:
        if (
            not (0 <= f < len(floors) and 0 <= x < w and 0 <= y < h)
            or floors[f][y, x] != Tile.FLOOR
            or Tile(t) in TERRAIN
        ):
            raise ValueError("Invalid or overlapping object")
        floors[f][y, x] = t
    for x, y, f in [start, goal]:
        if not (0 <= f < len(floors) and 0 <= x < w and 0 <= y < h):
            raise ValueError("Invalid endpoint")
    if (
        floors[start[2]][start[1], start[0]] != Tile.START
        or floors[goal[2]][goal[1], goal[0]] != Tile.GOAL
    ):
        raise ValueError("Start or goal differs from grid")
    for grid in floors:
        grid.flags.writeable = False
    return MapData(
        floors=floors,
        width=w,
        height=h,
        n_floors=len(floors),
        start=tuple(start),
        goal=tuple(goal),
    )


@dataclass(frozen=True)
class Scenario:
    """Snapshot of a fresh episode. The solution is a witness, never an observation."""

    scenario_id: str
    layout_id: str
    level: int
    seed: int
    map_data: MapData
    config: dict
    enemies: list[dict]
    metrics: dict = field(default_factory=dict)
    solution: list[int] = field(default_factory=list)

    def to_dict(self):
        """Self-contained JSON for export, including the full map and rules version."""
        md = {
            **self.map_data,
            "floors": [g.tolist() for g in self.map_data["floors"]],
            "start": list(self.map_data["start"]),
            "goal": list(self.map_data["goal"]),
        }
        return {
            "schema_version": SCHEMA_VERSION,
            "rules_version": RULES_VERSION,
            "scenario_id": self.scenario_id,
            "layout_id": self.layout_id,
            "level": self.level,
            "seed": self.seed,
            "config": copy.deepcopy(self.config),
            "enemies": copy.deepcopy(self.enemies),
            "metrics": dict(self.metrics),
            "solution": list(self.solution),
            "map_data": md,
        }

    @classmethod
    def from_dict(cls, data):
        """Read a self-contained export without invoking the generator."""
        if (
            data["schema_version"] != SCHEMA_VERSION
            or data["rules_version"] != RULES_VERSION
        ):
            raise ValueError("Unsupported scenario version")
        raw = data["map_data"]
        grids = [np.asarray(layer) for layer in raw["floors"]]
        if any(g.ndim != 2 or g.dtype.kind not in "iu" for g in grids):
            raise ValueError("Invalid tile data")
        terrain, objects = separate({"floors": grids})
        if layout_id(terrain) != data["layout_id"]:
            raise ValueError("Layout ID mismatch")
        md = restore(terrain, objects, raw["start"], raw["goal"])
        if any(raw[k] != md[k] for k in ("width", "height", "n_floors")):
            raise ValueError("Map dimensions differ from grid")
        return cls.from_parts(data, md, data["config"])

    @classmethod
    def from_parts(cls, record, md, config):
        if any(md[k] != config[k] for k in ("width", "height", "n_floors")):
            raise ValueError("Map dimensions differ from configuration")
        if any(type(a) is not int or not 0 <= a < 10 for a in record["solution"]):
            raise ValueError("Invalid replay action")
        validate_enemies(md, config, record["enemies"])
        return cls(
            record["scenario_id"],
            record["layout_id"],
            record["level"],
            record["seed"],
            md,
            copy.deepcopy(config),
            copy.deepcopy(record["enemies"]),
            dict(record["metrics"]),
            list(record["solution"]),
        )
