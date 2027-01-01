"""Place doors on unavoidable cells and keys in the order of traversal."""

from collections import defaultdict

from mfm.env.tiles import DIR_DELTA, Tile
from mfm.generation.validation import bfs_reachable_set
from mfm.solvers.state_space import StaticMaze


class Placement:
    """Arrange locks from the start floor towards the goal, in either direction."""

    def __init__(self, rng):
        self.rng = rng

    def _doors(self, grid, entry, exit_point, count):
        # A required door lies on every solution, so one arbitrary path
        # contains all candidates. Check each cut with other doors open.
        maze = StaticMaze([grid])
        start, end = (*entry, 0), (*exit_point, 0)
        actions = maze.shortest_path(start, end)
        if not actions:
            return []
        path = []
        x, y = entry
        for action in actions[:-1]:
            dx, dy = DIR_DELTA[action]
            x, y = x + dx, y + dy
            if grid[y, x] == Tile.FLOOR:
                path.append((x, y))
        candidates = path.copy()
        self.rng.shuffle(candidates)
        doors = set()
        for point in candidates:
            if maze.shortest_path(start, end, [(*point, 0)]) is None:
                doors.add(point)
                if len(doors) == count:
                    break
        return [point for point in path if point in doors]

    def place_locks(self, floors, start, route, locks):
        """Return a rejection reason on failure; discard the partial candidate."""
        key_floors = defaultdict(list)
        for lock in locks:
            key_floors[lock.get("d", 0)].append(lock.get("k", 0))

        sequence = []
        for f, (entry, exit_point) in route.items():
            if f not in key_floors:
                continue
            doors = self._doors(floors[f], entry, exit_point, len(key_floors[f]))
            if len(doors) < len(key_floors[f]):
                return "no_mandatory_door"
            for (x, y), key_floor in zip(doors, key_floors[f], strict=True):
                floors[f][y, x] = Tile.DOOR
                sequence.append((f, x, y, key_floor))

        # Temporarily open only the doors for which a key was already placed.
        # Keep them occupied so that later keys cannot overwrite them.
        previous = set()
        occupied = {(x, y, f) for f, x, y, _ in sequence}
        for f, x, y, kf in sequence:
            reached = bfs_reachable_set(floors, start, {Tile.DOOR})
            cells = {
                cell
                for cell in reached - occupied
                if cell[2] == kf and floors[kf][cell[1], cell[0]] == Tile.FLOOR
            }
            if not cells:
                return "no_reachable_key"
            # Prefer newly opened areas. Sort before sampling for stable seeds.
            kx, ky, _ = self.rng.choice(sorted(cells - previous or cells))
            floors[kf][ky, kx] = Tile.KEY
            floors[f][y, x] = Tile.FLOOR
            previous = reached
        for f, x, y, _ in sequence:
            floors[f][y, x] = Tile.DOOR
        return None
