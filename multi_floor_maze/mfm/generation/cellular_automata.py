"""Cellular Automata (CA) organic cave generator for OOD generalization benchmarks."""

import random
from collections import Counter, deque

import numpy as np

from mfm.env.tiles import Tile
from mfm.generation.generator import GenerationError, _ITEMS, _check_config
from mfm.generation.locks import Placement
from mfm.generation.validation import validate


class CellularAutomataGenerator:
    """Generate validated organic cave-style multi-floor maps (non-BSP topology)."""

    def __init__(self, seed=None):
        self.rng = random.Random(seed)
        self.placement = Placement(self.rng)
        self.rejections: Counter[str] = Counter()

    def _ca_step(self, grid):
        h, w = grid.shape
        out = np.full((h, w), Tile.WALL, dtype=np.int32)
        for y in range(1, h - 1):
            for x in range(1, w - 1):
                walls = 0
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        if dy == 0 and dx == 0:
                            continue
                        if int(grid[y + dy, x + dx]) == int(Tile.WALL):
                            walls += 1
                out[y, x] = Tile.WALL if walls >= 5 else Tile.FLOOR
        return out

    def _components(self, grid):
        h, w = grid.shape
        visited = set()
        comps = []
        for y in range(1, h - 1):
            for x in range(1, w - 1):
                if int(grid[y, x]) == int(Tile.FLOOR) and (x, y) not in visited:
                    comp = []
                    q = deque([(x, y)])
                    visited.add((x, y))
                    while q:
                        cx, cy = q.popleft()
                        comp.append((cx, cy))
                        for dx, dy in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                            nx, ny = cx + dx, cy + dy
                            if (
                                0 < nx < w - 1
                                and 0 < ny < h - 1
                                and (nx, ny) not in visited
                                and int(grid[ny, nx]) == int(Tile.FLOOR)
                            ):
                                visited.add((nx, ny))
                                q.append((nx, ny))
                    comps.append(comp)
        comps.sort(key=len, reverse=True)
        return comps

    def _connect_components_with_tunnels(self, grid, comps):
        """Connect disconnected CA pockets with narrow 1-tile winding tunnels."""
        if len(comps) <= 1:
            return grid
        connected = list(comps[0])
        for comp in comps[1:]:
            best = None
            best_d = float("inf")
            sample_a = connected if len(connected) <= 24 else self.rng.sample(connected, 24)
            sample_b = comp if len(comp) <= 24 else self.rng.sample(comp, 24)
            for ax, ay in sample_a:
                for bx, by in sample_b:
                    d = abs(ax - bx) + abs(ay - by)
                    if d < best_d:
                        best_d = d
                        best = (ax, ay, bx, by)
            ax, ay, bx, by = best
            cx, cy = ax, ay
            while (cx, cy) != (bx, by):
                moves = []
                if cx < bx:
                    moves.append((cx + 1, cy))
                elif cx > bx:
                    moves.append((cx - 1, cy))
                if cy < by:
                    moves.append((cx, cy + 1))
                elif cy > by:
                    moves.append((cx, cy - 1))
                cx, cy = self.rng.choice(moves)
                grid[cy, cx] = Tile.FLOOR
                connected.append((cx, cy))
            connected.extend(comp)
        return grid

    def _generate_floor(self, w, h, need_choke=False):
        grid = np.full((h, w), Tile.WALL, dtype=np.int32)
        if need_choke and min(w, h) >= 9:
            # Generate two organic CA caverns separated by a natural rock ridge
            # bridged by a single 1-tile bottleneck so mandatory doors exist cleanly.
            vertical = self.rng.random() < 0.5
            if vertical:
                split = self.rng.randint(max(3, w // 3), min(w - 4, (2 * w) // 3))
                for y in range(1, h - 1):
                    for x in range(1, w - 1):
                        if x != split and self.rng.random() < 0.56:
                            grid[y, x] = Tile.FLOOR
                for _ in range(3):
                    grid = self._ca_step(grid)
                    grid[:, split] = Tile.WALL
                left = [(x, y) for y in range(1, h - 1) for x in range(1, split) if grid[y, x] == Tile.FLOOR]
                right = [(x, y) for y in range(1, h - 1) for x in range(split + 1, w - 1) if grid[y, x] == Tile.FLOOR]
                if not left or not right:
                    return self._generate_floor(w, h, need_choke=False)
                # Keep largest cave on each side and join with a single bridge cell.
                left_grid = grid.copy()
                left_grid[:, split:] = Tile.WALL
                right_grid = grid.copy()
                right_grid[:, : split + 1] = Tile.WALL
                lc = self._components(left_grid)
                rc = self._components(right_grid)
                if not lc or not rc:
                    return self._generate_floor(w, h, need_choke=False)
                clean = np.full((h, w), Tile.WALL, dtype=np.int32)
                for x, y in lc[0]:
                    clean[y, x] = Tile.FLOOR
                for x, y in rc[0]:
                    clean[y, x] = Tile.FLOOR
                # Pick bridge row closest to both caves
                best_y = None
                best_span = float("inf")
                for y in range(1, h - 1):
                    lxs = [x for x in range(1, split) if clean[y, x] == Tile.FLOOR]
                    rxs = [x for x in range(split + 1, w - 1) if clean[y, x] == Tile.FLOOR]
                    if lxs and rxs:
                        span = min(rxs) - max(lxs)
                        if span < best_span:
                            best_span = span
                            best_y = (y, max(lxs), min(rxs))
                if best_y is None:
                    return self._generate_floor(w, h, need_choke=False)
                by, lx, rx = best_y
                for x in range(lx, rx + 1):
                    clean[by, x] = Tile.FLOOR
                return clean
            else:
                split = self.rng.randint(max(3, h // 3), min(h - 4, (2 * h) // 3))
                for y in range(1, h - 1):
                    for x in range(1, w - 1):
                        if y != split and self.rng.random() < 0.56:
                            grid[y, x] = Tile.FLOOR
                for _ in range(3):
                    grid = self._ca_step(grid)
                    grid[split, :] = Tile.WALL
                top_grid = grid.copy()
                top_grid[split:, :] = Tile.WALL
                bot_grid = grid.copy()
                bot_grid[: split + 1, :] = Tile.WALL
                tc = self._components(top_grid)
                bc = self._components(bot_grid)
                if not tc or not bc:
                    return self._generate_floor(w, h, need_choke=False)
                clean = np.full((h, w), Tile.WALL, dtype=np.int32)
                for x, y in tc[0]:
                    clean[y, x] = Tile.FLOOR
                for x, y in bc[0]:
                    clean[y, x] = Tile.FLOOR
                best_x = None
                best_span = float("inf")
                for x in range(1, w - 1):
                    tys = [y for y in range(1, split) if clean[y, x] == Tile.FLOOR]
                    bys = [y for y in range(split + 1, h - 1) if clean[y, x] == Tile.FLOOR]
                    if tys and bys:
                        span = min(bys) - max(tys)
                        if span < best_span:
                            best_span = span
                            best_x = (x, max(tys), min(bys))
                if best_x is None:
                    return self._generate_floor(w, h, need_choke=False)
                bx, ty, by = best_x
                for y in range(ty, by + 1):
                    clean[y, bx] = Tile.FLOOR
                return clean

        fill = self.rng.uniform(0.50, 0.58)
        for y in range(1, h - 1):
            for x in range(1, w - 1):
                if self.rng.random() < fill:
                    grid[y, x] = Tile.FLOOR
        for _ in range(4):
            grid = self._ca_step(grid)
        comps = self._components(grid)
        if not comps:
            # Fallback carve small organic center pocket
            for y in range(1, h - 1):
                for x in range(1, w - 1):
                    if self.rng.random() < 0.65:
                        grid[y, x] = Tile.FLOOR
            comps = self._components(grid)
        if len(comps) > 1:
            # Connect top 2-3 pockets via narrow tunnels for organic cave feel
            kept = comps[:3]
            clean = np.full((h, w), Tile.WALL, dtype=np.int32)
            for comp in kept:
                for x, y in comp:
                    clean[y, x] = Tile.FLOOR
            return self._connect_components_with_tunnels(clean, kept)
        clean = np.full((h, w), Tile.WALL, dtype=np.int32)
        if comps:
            for x, y in comps[0]:
                clean[y, x] = Tile.FLOOR
        return clean

    def _point(self, grid, *, neighbor=None, origin=None):
        free = grid == Tile.FLOOR
        if neighbor is not None:
            free &= neighbor == Tile.FLOOR
        ys, xs = np.nonzero(free)
        if not len(xs):
            return None
        if origin is None:
            idx = self.rng.randrange(len(xs))
        else:
            dists = abs(xs - origin[0]) + abs(ys - origin[1])
            far = np.flatnonzero(3 * dists >= 2 * dists.max())
            idx = int(self.rng.choice(far))
        return int(xs[idx]), int(ys[idx])

    def _generate_once(self, config, w, h, nf, sf, gf):
        locks = config.get("locks", [])
        locked_floors = {lock.get("d", 0) for lock in locks}
        floors = [
            self._generate_floor(w, h, need_choke=(f in locked_floors))
            for f in range(nf)
        ]
        if any(5 * np.count_nonzero(g != Tile.WALL) < w * h for g in floors):
            return None, "low_floor_ratio"

        stairs = {}
        origin = None
        for i in range(nf - 1):
            pt = self._point(floors[i], neighbor=floors[i + 1], origin=origin)
            if pt is None:
                return None, "no_shared_stair"
            x, y = pt
            floors[i][y, x] = Tile.STAIR_UP
            floors[i + 1][y, x] = Tile.STAIR_DOWN
            stairs[i] = (x, y)
            origin = (x, y)

        step = 1 if gf >= sf else -1
        start_stair = stairs.get(min(sf, sf + step))
        goal_stair = stairs.get(min(gf, gf - step))
        start = self._point(floors[sf], origin=start_stair)
        if start is None:
            return None, "no_start"
        floors[sf][start[1], start[0]] = Tile.START
        goal = self._point(floors[gf], origin=start if sf == gf else goal_stair)
        if goal is None:
            return None, "no_goal"
        floors[gf][goal[1], goal[0]] = Tile.GOAL

        route = {
            f: (
                start if f == sf else stairs[min(f, f - step)],
                goal if f == gf else stairs[min(f, f + step)],
            )
            for f in range(sf, gf + step, step)
        }
        if locks:
            err = self.placement.place_locks(floors, (*start, sf), route, locks)
            if err:
                return None, err

        for f in range(nf):
            g = floors[f]
            enemy_count = sum(e.get("floor", 0) == f for e in config.get("enemies", []))
            free = [(int(x), int(y)) for y, x in np.argwhere(g == Tile.FLOOR)]
            needed = sum(config.get(name, 0) for name, _, _ in _ITEMS) + enemy_count
            if len(free) < needed:
                return None, "insufficient_item_space"
            self.rng.shuffle(free)
            for name, tile, _ in _ITEMS:
                for _ in range(config.get(name, 0)):
                    x, y = free.pop()
                    g[y, x] = tile

        return {
            "floors": floors,
            "n_floors": nf,
            "width": w,
            "height": h,
            "start": (*start, sf),
            "goal": (*goal, gf),
        }, None

    def generate(self, config, max_retries=80):
        self.rejections = Counter()
        dims = _check_config(config)
        for _ in range(max_retries):
            md, err = self._generate_once(config, *dims)
            if err is not None:
                self.rejections[err] += 1
                continue
            valid, reason = validate(md, config)
            if valid:
                return md
            self.rejections[reason] += 1
        raise GenerationError(self.rejections, max_retries)


def generate_ca_map(config, seed):
    """Convenience callable matching benchmark_procedural(map_generator=...)."""
    return CellularAutomataGenerator(seed).generate(config)
