"""Subgoal selection and BFS distance for reward shaping."""

from mfm.env.tiles import Tile
from mfm.solvers.state_space import StaticMaze


def dynamic_goal(agent, floors, goal):
    if agent.keys == 0:
        bd, bp = float("inf"), None
        for f, grid in enumerate(floors):
            h, w = grid.shape
            for sy in range(h):
                for sx in range(w):
                    if grid[sy][sx] == Tile.KEY:
                        d = (
                            abs(sx - agent.x)
                            + abs(sy - agent.y)
                            + abs(f - agent.floor) * 20
                        )
                        if d < bd:
                            bd, bp = d, (sx, sy, f)
        if bp:
            return bp
    return goal


def compute_distance(agent, floors, dg, maze=None):
    """Shortest feasible walk/stair route with the current inventory."""
    if maze is None:
        maze = StaticMaze(floors)
    path = maze.shortest_path(
        (agent.x, agent.y, agent.floor), dg, initial_keys=agent.keys
    )
    return None if path is None else len(path)
