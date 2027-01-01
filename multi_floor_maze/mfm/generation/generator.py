"""Coordinate connected BSP floors, paired stairs and solvable puzzles."""

import random
from collections import Counter
from collections.abc import Mapping
from numbers import Integral

import numpy as np

from mfm.env.tiles import Tile
from mfm.generation.bsp import BSPLayout
from mfm.generation.locks import Placement
from mfm.generation.validation import bfs_multi, validate

_ITEMS = (
    ("n_traps", Tile.TRAP, ("passage", "combat", "treasure")),
    ("n_health", Tile.HEALTH_PACK, ("treasure", "passage", "spawn")),
    ("n_ammo", Tile.AMMO_PACK, ("treasure", "combat", "passage")),
)


class GenerationError(ValueError):
    """No valid candidate was found. Keep the rejection counts for dataset tooling."""

    def __init__(self, reasons, attempts=0):
        self.reasons = dict(reasons)
        self.attempts = attempts
        super().__init__(
            f"BSP generation failed after {attempts} attempts: {self.reasons}"
        )


class _Reject(Exception):
    """Discard the candidate and try fresh geometry."""


def _check_config(config):
    if not isinstance(config, Mapping):
        raise GenerationError({"invalid_config": 1})

    def number(name, default, minimum=0):
        value = config.get(name, default)
        if (
            isinstance(value, bool)
            or not isinstance(value, Integral)
            or value < minimum
        ):
            raise GenerationError({f"invalid_{name}": 1})
        return int(value)

    w, h = number("width", 12, 5), number("height", 12, 5)
    nf = number("n_floors", 1, 1)
    sf, gf = number("start_floor", nf - 1), number("goal_floor", 0)
    if max(sf, gf) >= nf:
        raise GenerationError({"invalid_floor": 1})

    locks = config.get("locks", [])
    if not isinstance(locks, (list, tuple)):
        raise GenerationError({"invalid_locks": 1})
    for lock in locks:
        if not isinstance(lock, Mapping):
            raise GenerationError({"invalid_locks": 1})
        for field in ("k", "d"):
            f = lock.get(field, 0)
            if isinstance(f, bool) or not isinstance(f, Integral) or not 0 <= f < nf:
                raise GenerationError({"invalid_locks": 1})
        if not min(sf, gf) <= lock.get("d", 0) <= max(sf, gf):
            # A floor outside the start-to-goal interval is a side branch
            # of the stair chain and cannot host a mandatory physical gate.
            raise GenerationError({"door_outside_route": 1})

    number("max_steps", 200, 1)
    enemies = config.get("enemies", [])
    if not isinstance(enemies, (list, tuple)):
        raise GenerationError({"invalid_enemies": 1})
    fixed = Counter((sf, gf))
    for enemy in enemies:
        f = enemy.get("floor", 0) if isinstance(enemy, Mapping) else None
        if isinstance(f, bool) or not isinstance(f, Integral) or not 0 <= f < nf:
            raise GenerationError({"invalid_enemies": 1})
        fixed[f] += 1
    for lock in locks:
        fixed[lock.get("d", 0)] += 1
        fixed[lock.get("k", 0)] += 1
    item_count = sum(number(name, 0) for name, _, _ in _ITEMS)
    for f in range(nf):
        stairs = int(f > 0) + int(f + 1 < nf)
        if fixed[f] + stairs + item_count > (w - 2) * (h - 2):
            raise GenerationError({"insufficient_item_space": 1})
    return w, h, nf, sf, gf


class ProceduralMapGenerator:
    """Generate validated maps; a failed batch never returns its last rejection."""

    validate = staticmethod(validate)
    _bfs_multi = staticmethod(bfs_multi)  # Used by the map research notebook.

    def __init__(self, seed=None):
        self.rng = random.Random(seed)
        self.layout = BSPLayout(self.rng)
        self.placement = Placement(self.rng)
        self.rejections: Counter[str] = Counter()

    def generate(self, config, max_retries=30):
        """Try up to max_retries candidates, recording the last batch's rejections."""
        self.rejections = Counter()
        if (
            isinstance(max_retries, bool)
            or not isinstance(max_retries, Integral)
            or max_retries < 1
        ):
            raise GenerationError({"invalid_retry_budget": 1})
        dimensions = _check_config(config)
        for _ in range(max_retries):
            try:
                md = self._generate_once(config, *dimensions)
            except _Reject as error:
                self.rejections[str(error)] += 1
                continue
            valid, reason = self.validate(md, config)
            if valid:
                return md
            self.rejections[reason] += 1
        raise GenerationError(self.rejections, max_retries)

    def _point(self, grid, *, neighbor=None, origin=None):
        """Pick a floor tile, preferring locations away from the incoming position."""
        free = grid == Tile.FLOOR
        if neighbor is not None:
            free &= neighbor == Tile.FLOOR
        ys, xs = np.nonzero(free)
        if not len(xs):
            raise _Reject("no_shared_stair" if neighbor is not None else "no_free_tile")
        if origin is None:
            index = self.rng.randrange(len(xs))
        else:
            distances = abs(xs - origin[0]) + abs(ys - origin[1])
            far = np.flatnonzero(3 * distances >= 2 * distances.max())
            index = self.rng.choice(far)
        return int(xs[index]), int(ys[index])

    def _place_stairs(self, floors):
        """Key each pair by the index of its lower floor."""
        stairs = {}
        origin = None
        for i in range(len(floors) - 1):
            # Both endpoints must still be FLOOR. Adjacent pairs therefore
            # cannot overwrite a landing on the intermediate floor.
            x, y = self._point(floors[i], neighbor=floors[i + 1], origin=origin)
            floors[i][y, x] = Tile.STAIR_UP
            floors[i + 1][y, x] = Tile.STAIR_DOWN
            stairs[i] = (x, y)
            origin = (x, y)
        return stairs

    def _place_items(self, grid, rooms, graph, entry, exit_point, f, config):
        enemy_count = sum(e.get("floor", 0) == f for e in config.get("enemies", []))
        zones = self.layout.assign_zones(rooms, graph, entry, exit_point, enemy_count)
        room_zone = {
            (x, y): zones[i]
            for i, (rx, ry, rw, rh) in enumerate(rooms)
            for y in range(ry, ry + rh)
            for x in range(rx, rx + rw)
        }
        free = [(int(x), int(y)) for y, x in np.argwhere(grid == Tile.FLOOR)]
        if len(free) < sum(config.get(name, 0) for name, _, _ in _ITEMS) + enemy_count:
            raise _Reject("insufficient_item_space")
        # Use preferred zones first. A small board may have only a spawn
        # and an exit room, so remaining free tiles are valid alternatives.
        self.rng.shuffle(free)
        for name, tile, preferred in _ITEMS:
            free.sort(key=lambda point: room_zone.get(point) in preferred)
            for _ in range(config.get(name, 0)):
                x, y = free.pop()
                grid[y, x] = tile

    def _generate_once(self, config, w, h, nf, sf, gf):
        locks = config.get("locks", [])
        locked = {lock.get("d", 0) for lock in locks}
        layouts = [
            self.layout.generate_floor(w, h, add_loops=i not in locked)
            for i in range(nf)
        ]
        floors = [layout[0] for layout in layouts]
        if any(5 * np.count_nonzero(grid != Tile.WALL) < w * h for grid in floors):
            raise _Reject("low_floor_ratio")
        stairs = self._place_stairs(floors)
        step = 1 if gf >= sf else -1
        start_stair = stairs.get(min(sf, sf + step))
        goal_stair = stairs.get(min(gf, gf - step))
        start = self._point(floors[sf], origin=start_stair)
        floors[sf][start[1], start[0]] = Tile.START
        goal = self._point(floors[gf], origin=start if sf == gf else goal_stair)
        floors[gf][goal[1], goal[0]] = Tile.GOAL
        route = {
            f: (
                start if f == sf else stairs[min(f, f - step)],
                goal if f == gf else stairs[min(f, f + step)],
            )
            for f in range(sf, gf + step, step)
        }
        if locks:
            error = self.placement.place_locks(floors, (*start, sf), route, locks)
            if error:
                raise _Reject(error)
        for f, layout in enumerate(layouts):
            entry, exit_point = route.get(
                f, (stairs.get(f - 1, start), stairs.get(f, goal))
            )
            self._place_items(*layout, entry, exit_point, f, config)
        return {
            "floors": floors,
            "n_floors": nf,
            "width": w,
            "height": h,
            "start": (*start, sf),
            "goal": (*goal, gf),
        }
