"""Build a connected floor using binary space partitioning (BSP)."""

from collections import deque

import numpy as np

from mfm.env.tiles import Tile


def center(room):
    x, y, width, height = room
    return x + width // 2, y + height // 2


class BSPLayout:
    """Carve one room per leaf, then join siblings across a one-cell wall."""

    def __init__(self, rng):
        self.rng = rng

    def generate_floor(self, w, h, add_loops=True):
        """Return the tile grid, room rectangles and room adjacency graph."""
        grid = np.full((h, w), Tile.WALL, dtype=np.int32)
        rooms, graph = [], {}
        # On a 7x7 board the interior spans only five cells. Allow narrow
        # leaves so different seeds actually change the walkable terrain.
        size = min(w, h)
        if size <= 7:
            minimum, depth = 1, 2
        elif size <= 10:
            minimum, depth = 2, 2
        elif size <= 14:
            minimum, depth = 3, 3
        else:
            minimum, depth = 4, 4

        def distance(i, j):
            ax, ay = center(rooms[i])
            bx, by = center(rooms[j])
            return abs(ax - bx) + abs(ay - by)

        def connect(i, j):
            graph[i].add(j)
            graph[j].add(i)
            x, y = center(rooms[i])
            tx, ty = center(rooms[j])
            # A random L bend crosses the partition at one cell.
            if self.rng.randrange(2):
                x, y, tx, ty = tx, ty, x, y
            grid[y, min(x, tx) : max(x, tx) + 1] = Tile.FLOOR
            grid[min(y, ty) : max(y, ty) + 1, tx] = Tile.FLOOR

        def partition(x, y, width, height, remaining):
            axes = [
                i for i, span in enumerate((width, height)) if span >= 2 * minimum + 1
            ]
            if remaining and axes:
                axis = self.rng.choice(axes)
                span = (width, height)[axis]
                cut = self.rng.randint(minimum, span - minimum - 1)
                if axis == 0:
                    first = partition(x, y, cut, height, remaining - 1)
                    second = partition(
                        x + cut + 1, y, width - cut - 1, height, remaining - 1
                    )
                else:
                    first = partition(x, y, width, cut, remaining - 1)
                    second = partition(
                        x, y + cut + 1, width, height - cut - 1, remaining - 1
                    )
                # The two subtrees are already connected internally.
                _, left, right = min(
                    (distance(i, j), i, j) for i in first for j in second
                )
                connect(left, right)
                return first + second

            rw = self.rng.randint(min(minimum, width), width)
            rh = self.rng.randint(min(minimum, height), height)
            rx = self.rng.randint(x, x + width - rw)
            ry = self.rng.randint(y, y + height - rh)
            grid[ry : ry + rh, rx : rx + rw] = Tile.FLOOR
            index = len(rooms)
            rooms.append((rx, ry, rw, rh))
            graph[index] = set()
            return [index]

        partition(1, 1, w - 2, h - 2, depth)
        if add_loops and len(rooms) > 2:
            extra = sorted(
                (distance(i, j), i, j)
                for i in graph
                for j in range(i)
                if j not in graph[i]
            )
            for _, i, j in self.rng.sample(
                extra, min(len(extra), max(1, len(rooms) // 4))
            ):
                connect(i, j)
        return grid, rooms, graph

    @staticmethod
    def critical_path(graph, start, goal):
        queue = deque([[start]])
        visited = {start}
        while queue:
            path = queue.popleft()
            if path[-1] == goal:
                return path
            for neighbor in sorted(graph[path[-1]] - visited):
                visited.add(neighbor)
                queue.append([*path, neighbor])
        raise ValueError("Disconnected BSP room graph")

    @staticmethod
    def assign_zones(rooms, graph, entry, exit_point, n_enemies):
        """Use the closest rooms to the actual endpoints, including stair landings."""

        def nearest(point):
            x, y = point
            return min(
                range(len(rooms)),
                key=lambda i: (
                    abs(center(rooms[i])[0] - x) + abs(center(rooms[i])[1] - y)
                ),
            )

        path = BSPLayout.critical_path(graph, nearest(entry), nearest(exit_point))
        zones = dict.fromkeys(range(len(rooms)), "treasure")
        zones[path[0]] = "spawn"
        zones[path[-1]] = "exit"
        for i in path[1:-1]:
            zones[i] = "passage"
        middle = len(path) // 2
        for i in path[
            max(1, middle - n_enemies // 2) : min(
                len(path) - 1, middle + (n_enemies + 1) // 2
            )
        ]:
            zones[i] = "combat"
        return zones
