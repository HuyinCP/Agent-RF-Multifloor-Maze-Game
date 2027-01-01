"""Shortest static routes with single-use keys and permanently opened doors.

Each movement or stair action costs one step. Traps, HP, dash, combat and
moving enemies are deliberately left to a separate replay in MazeEnv.
"""

from collections import deque
from collections.abc import Iterable

import numpy as np

from mfm.env.tiles import DIR_DELTA, Tile

Position = tuple[int, int, int]
State = tuple[Position, int, int]


def stair_exit(position: Position, tile: int) -> tuple[Position, Tile] | None:
    """Return the expected counterpart of a stair, including its orientation."""
    x, y, floor = position
    if tile == Tile.STAIR_UP:
        return (x, y, floor + 1), Tile.STAIR_DOWN
    if tile == Tile.STAIR_DOWN:
        return (x, y, floor - 1), Tile.STAIR_UP
    return None


class StaticMaze:
    """Precompute map edges once for connectivity and door-removal checks."""

    def __init__(self, floors):
        self.tiles = {
            (x, y, f): tile
            for f, grid in enumerate(floors)
            for y, row in enumerate(np.asarray(grid).tolist())
            for x, tile in enumerate(row)
            if tile != Tile.WALL
        }
        self.edges = {pos: tuple(self._moves(pos)) for pos in self.tiles}
        self.keys = self._bits(Tile.KEY)
        self.doors = self._bits(Tile.DOOR)

    def _bits(self, tile: Tile) -> dict[Position, int]:
        positions = (pos for pos, value in self.tiles.items() if value == tile)
        return {pos: 1 << index for index, pos in enumerate(positions)}

    def _moves(self, position: Position):
        x, y, f = position
        for action, (dx, dy) in DIR_DELTA.items():
            neighbor = (x + dx, y + dy, f)
            if neighbor in self.tiles:
                yield action, neighbor
        stair = stair_exit(position, self.tiles[position])
        if stair and self.tiles.get(stair[0]) == stair[1]:
            yield 9, stair[0]

    def distances(self, start: Position, blocked_types=()) -> dict[Position, int]:
        """Plain flood fill, ignoring inventory. Used for geometric checks only."""
        if start not in self.tiles:
            return {}
        distances = {start: 0}
        pending = deque([start])
        while pending:
            pos = pending.popleft()
            for _, dest in self.edges[pos]:
                if dest not in distances and self.tiles[dest] not in blocked_types:
                    distances[dest] = distances[pos] + 1
                    pending.append(dest)
        return distances

    def shortest_path(
        self, start: Position, goal: Position, blocked_doors: Iterable[Position] = (),
        *, initial_keys: int = 0,
    ) -> list[int] | None:
        """BFS on (position, collected keys, opened doors), with reusable passages."""
        blocked = {tuple(door) for door in blocked_doors}
        if start not in self.tiles or goal not in self.tiles or start in blocked:
            return None
        initial = (start, 0, 0)
        parents: dict[State, tuple[State, int]] = {}
        pending = deque([initial])
        while pending:
            state = pending.popleft()
            pos, collected, opened = state
            if pos == goal:
                actions = []
                while state != initial:
                    state, action = parents[state]
                    actions.append(action)
                return actions[::-1]

            # Every opened door consumes one key. Revisiting a key or an
            # unlocked door leaves the corresponding bit unchanged.
            available = initial_keys + collected.bit_count() - opened.bit_count()
            for action, dest in self.edges[pos]:
                if dest in blocked:
                    continue
                door = self.doors.get(dest, 0)
                if door and not (opened & door) and not available:
                    continue
                new_state = (dest, collected | self.keys.get(dest, 0), opened | door)
                if new_state == initial or new_state in parents:
                    continue
                parents[new_state] = state, action
                pending.append(new_state)
        return None

    def required_doors(self, start: Position, goal: Position) -> set[Position]:
        """Find doors whose individual blocking makes a solvable puzzle impossible."""
        return {
            door
            for door in self.doors
            if self.shortest_path(start, goal, (door,)) is None
        }


def solve(md, blocked_doors: Iterable[Position] = ()) -> list[int] | None:
    """Return shortest walk/stair actions (0..3, 9), or None if unreachable."""
    return StaticMaze(md["floors"]).shortest_path(
        tuple(md["start"]), tuple(md["goal"]), blocked_doors
    )
