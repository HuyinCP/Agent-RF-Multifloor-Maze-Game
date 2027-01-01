"""Subgoal selection and BFS distance for reward shaping."""

from collections import deque

from mfm.env.tiles import Tile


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


def compute_distance(agent, floors, dg):
    """BFS distance from the agent to the current subgoal."""
    gx, gy, gf = dg
    ax, ay, af = agent.x, agent.y, agent.floor
    if ax == gx and ay == gy and af == gf:
        return 0
    h, w = floors[0].shape
    vis = {(ax, ay, af)}
    q = deque([(ax, ay, af, 0)])
    while q:
        cx, cy, cf, d = q.popleft()
        for dx, dy in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
            nx, ny = cx + dx, cy + dy
            if 0 <= nx < w and 0 <= ny < h and (nx, ny, cf) not in vis:
                t = int(floors[cf][ny][nx])
                if t != int(Tile.WALL) and not (
                    t == int(Tile.DOOR) and agent.keys == 0
                ):
                    if nx == gx and ny == gy and cf == gf:
                        return d + 1
                    vis.add((nx, ny, cf))
                    q.append((nx, ny, cf, d + 1))
        ct = int(floors[cf][cy][cx])
        if ct == int(Tile.STAIR_UP) and cf < len(floors) - 1:
            next_floor = cf + 1
        elif ct == int(Tile.STAIR_DOWN) and cf > 0:
            next_floor = cf - 1
        else:
            continue
        destination = (cx, cy, next_floor)
        if destination not in vis:
            if destination == (gx, gy, gf):
                return d + 1
            vis.add(destination)
            q.append((*destination, d + 1))
    return 999
