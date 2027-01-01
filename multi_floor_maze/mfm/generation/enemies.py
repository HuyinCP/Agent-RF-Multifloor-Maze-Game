"""Seeded, serializable enemy spawn points and valid patrol routes."""

import random

from mfm.env.tiles import DIR_DELTA, Tile


def _patrol_route(grid, x, y, rng):
    """A short walk and its return path form a repeatable patrol loop."""
    h, w = grid.shape
    route = [[x, y]]
    for _ in range(3):
        options = [
            [x + dx, y + dy]
            for dx, dy in DIR_DELTA.values()
            if 0 <= x + dx < w
            and 0 <= y + dy < h
            and grid[y + dy, x + dx] not in (Tile.WALL, Tile.DOOR)
            and [x + dx, y + dy] not in route
        ]
        if not options:
            break
        x, y = rng.choice(options)
        route.append([x, y])
    return route + route[-2:0:-1]


def spawn_enemies(md, config, seed):
    """Reserve distinct floor tiles, allowing the same coordinates on different floors."""
    rng = random.Random(seed)
    sx, sy, sf = md["start"]
    enemies = []
    occupied = set()
    for spec in config.get("enemies", []):
        f = spec.get("floor", 0)
        if not 0 <= f < len(md["floors"]):
            raise ValueError(f"Invalid enemy floor {f}")
        grid = md["floors"][f]
        candidates = [
            (x, y)
            for y, row in enumerate(grid)
            for x, t in enumerate(row)
            if t == Tile.FLOOR
            and (x, y, f) not in occupied
            and (f != sf or abs(x - sx) + abs(y - sy) > 1)
        ]
        if not candidates:
            raise ValueError(f"No safe enemy spawn on floor {f}")
        x, y = rng.choice(candidates)
        occupied.add((x, y, f))
        kind = spec.get("type", "patrol")
        route = _patrol_route(grid, x, y, rng) if kind == "patrol" else []
        enemies.append({"type": kind, "floor": f, "x": x, "y": y, "waypoints": route})
    return enemies


def validate_enemies(md, config, enemies):
    """Check saved spawns without generating replacements or consuming randomness."""
    specs = config.get("enemies", [])
    if len(enemies) != len(specs):
        raise ValueError("Unexpected enemy count")
    occupied = set()
    sx, sy, sf = md["start"]
    for enemy, spec in zip(enemies, specs, strict=True):
        kind = enemy["type"]
        x, y, f = enemy["x"], enemy["y"], enemy["floor"]
        if (
            kind not in ("patrol", "chaser", "sniper")
            or kind != spec.get("type", "patrol")
            or f != spec.get("floor", 0)
        ):
            raise ValueError("Enemy type/floor differs from level")
        if not (
            0 <= f < md["n_floors"] and 0 <= x < md["width"] and 0 <= y < md["height"]
        ):
            raise ValueError("Enemy outside map")
        grid = md["floors"][f]
        if (
            (x, y, f) in occupied
            or grid[y, x] != Tile.FLOOR
            or (sf == f and abs(x - sx) + abs(y - sy) <= 1)
        ):
            raise ValueError("Occupied or unsafe enemy spawn")
        occupied.add((x, y, f))
        route = enemy["waypoints"]
        if kind != "patrol":
            if route:
                raise ValueError("Only patrols have waypoints")
            continue
        if not route or tuple(route[0]) != (x, y):
            raise ValueError("Patrol must start on its route")
        for (ax, ay), (bx, by) in zip(route, route[1:] + route[:1], strict=True):
            if (
                not (0 <= bx < md["width"] and 0 <= by < md["height"])
                or grid[by, bx] in (Tile.WALL, Tile.DOOR)
                or abs(ax - bx) + abs(ay - by) > 1
            ):
                raise ValueError("Invalid patrol route")
