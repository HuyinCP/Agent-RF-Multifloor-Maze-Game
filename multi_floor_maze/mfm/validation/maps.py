"""Validate maps independently of generation and episode simulation."""

from collections import Counter
from collections.abc import Mapping
from numbers import Integral

import numpy as np

from mfm.env.tiles import Tile
from mfm.solvers.state_space import StaticMaze, stair_exit

_TILE_IDS = frozenset(int(tile) for tile in Tile)
_ITEMS = {Tile.TRAP: "n_traps", Tile.HEALTH_PACK: "n_health", Tile.AMMO_PACK: "n_ammo"}


def _integer(value):
    return isinstance(value, Integral) and not isinstance(value, bool)


def _validate_grid(md, config):
    """Check shape, tile codes, configured per-floor counts and start/goal metadata."""
    dims = ("n_floors", "height", "width")
    for key in dims:
        value = md.get(key)
        if not _integer(value) or value < 1 or config.get(key, value) != value:
            return "invalid_dimensions"
    nf, h, w = (md[key] for key in dims)
    try:
        grid = np.asarray(md.get("floors"))
    except (TypeError, ValueError):
        return "invalid_grid"
    if grid.shape != (nf, h, w) or grid.dtype.kind not in "iu":
        return "invalid_grid"

    for label, tile in (("start", Tile.START), ("goal", Tile.GOAL)):
        pos = md.get(label)
        if (
            not isinstance(pos, (tuple, list))
            or len(pos) != 3
            or not all(map(_integer, pos))
        ):
            return f"invalid_{label}"
        x, y, f = pos
        if not (0 <= x < w and 0 <= y < h and 0 <= f < nf):
            return f"invalid_{label}"
        if grid[f, y, x] != tile or np.count_nonzero(grid == tile) != 1:
            return f"invalid_{label}"
        if f != config.get(f"{label}_floor", f):
            return f"wrong_{label}_floor"

    locks = config.get("locks", [])
    if not isinstance(locks, (list, tuple)):
        return "invalid_locks"
    for lock in locks:
        if not isinstance(lock, Mapping):
            return "invalid_locks"
        for kind in ("k", "d"):
            floor = lock.get(kind, 0)
            if not _integer(floor) or not 0 <= floor < nf:
                return "invalid_locks"
    key_counts = Counter(lock.get("k", 0) for lock in locks)
    door_counts = Counter(lock.get("d", 0) for lock in locks)
    for floor, layer in enumerate(grid):
        counts = Counter(layer.ravel().tolist())
        if not _TILE_IDS.issuperset(counts):
            return "unknown_tile"
        if 5 * (w * h - counts[Tile.WALL]) < w * h:
            return "low_floor_ratio"
        if (
            counts[Tile.KEY] != key_counts[floor]
            or counts[Tile.DOOR] != door_counts[floor]
        ):
            return "lock_count_mismatch"
        for tile, key in _ITEMS.items():
            requested = config.get(key, 0)
            if not _integer(requested) or counts[tile] != requested:
                return f"{key}_mismatch"
    return None


def validate(md, config) -> tuple[bool, str]:
    """Validate static solvability, counts, stair alignment and every lock.

    Doors may be opened in sequence. A later key may require crossing an earlier
    door, so testing reachability with every door blocked is insufficient.
    """
    if not isinstance(md, Mapping) or not isinstance(config, Mapping):
        return False, "invalid_map"
    problem = _validate_grid(md, config)
    if problem:
        return False, problem
    maze = StaticMaze(md["floors"])
    for pos, tile in maze.tiles.items():
        stair = stair_exit(pos, tile)
        if stair and maze.tiles.get(stair[0]) != stair[1]:
            return False, "unpaired_stair"

    start, goal = tuple(md["start"]), tuple(md["goal"])
    reachable = maze.distances(start)
    if goal not in reachable:
        return False, "unreachable"
    if len(reachable) != len(maze.tiles):
        return False, "disconnected_floor"
    route = maze.shortest_path(start, goal)
    if route is None:
        return False, "unsolvable_locks"
    if len(route) < max(md["width"], md["height"]) // 2:
        return False, "too_short"
    budget = config.get("max_steps", 200)
    if not _integer(budget) or budget < 1:
        return False, "invalid_step_budget"
    if len(route) > budget:
        return False, "step_limit_exceeded"
    if len(maze.required_doors(start, goal)) != len(maze.doors):
        return False, "optional_door"
    return True, "ok"


def analyze(md, config) -> dict:
    """Static metrics on a solvable map. Junction degrees count stair edges.

    Walkable ratio counts all non-walls relative to grid size; trap density
    counts traps relative to non-walls. Distances include stair actions.
    """
    maze = StaticMaze(md["floors"])
    start, goal = tuple(md["start"]), tuple(md["goal"])
    route = maze.shortest_path(start, goal)
    if route is None:
        raise ValueError("No legal static route to the goal")
    degrees = [len(edges) for edges in maze.edges.values()]
    size = int(md["n_floors"]) * int(md["height"]) * int(md["width"])
    return {
        "shortest_path_length": len(route),
        "walkable_ratio": len(degrees) / size,
        "dead_end_count": degrees.count(1),
        "branch_count": sum(degree >= 3 for degree in degrees),
        "required_doors": len(maze.required_doors(start, goal)),
        "floor_transitions": route.count(9),
        "trap_density": sum(t == Tile.TRAP for t in maze.tiles.values()) / len(degrees),
        "enemy_count": len(config.get("enemies", [])),
        "step_budget": int(config.get("max_steps", 200)),
    }
