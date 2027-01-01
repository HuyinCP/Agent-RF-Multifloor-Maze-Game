"""Patrol, pursuit and sniper behavior."""

import heapq

from mfm.entities.projectile import Projectile
from mfm.env.tiles import Tile


class PatrolEnemy:
    """Patrol waypoints and investigate nearby sights or sounds."""

    def __init__(self, x, y, floor, waypoints=None, vision=4):
        self.x, self.y, self.floor = x, y, floor
        self.etype = "patrol"
        self.hp = 1
        self.alive = True
        self.wps = waypoints or [(x, y)]
        self.wp_idx = 0
        self.vision = vision
        self.state = "patrol"
        self.inv_target = None
        self.inv_timer = 0
        self.old_x, self.old_y = x, y

    def update(self, grid, apos, afloor, noise, npos):
        if not self.alive:
            return
        self.old_x, self.old_y = self.x, self.y
        if self.floor != afloor:
            self._patrol(grid)
            return
        ax, ay = apos
        blocked = {(ax, ay)}
        see = self._los(grid, ax, ay) and self._d(ax, ay) <= self.vision
        hear = (
            noise > 3
            and npos
            and abs(npos[0] - self.x) + abs(npos[1] - self.y) <= noise
        )
        if see:
            self.state = "investigate"
            self.inv_target = (ax, ay)
            self.inv_timer = 10
        elif hear:
            self.state = "investigate"
            self.inv_target = npos
            self.inv_timer = 8
        if self.state == "patrol":
            self._patrol(grid, blocked)
        elif self.state == "investigate":
            if self.inv_target:
                self._toward(grid, *self.inv_target, blocked=blocked)
            self.inv_timer -= 1
            if self.inv_timer <= 0:
                self.state = "patrol"

    def _patrol(self, grid, blocked=None):
        if not self.wps:
            return
        tx, ty = self.wps[self.wp_idx]
        if self.x == tx and self.y == ty:
            self.wp_idx = (self.wp_idx + 1) % len(self.wps)
            tx, ty = self.wps[self.wp_idx]
        self._toward(grid, tx, ty, blocked=blocked)

    def _toward(self, grid, tx, ty, blocked=None):
        bd = abs(tx - self.x) + abs(ty - self.y)
        best = None
        h, w = grid.shape
        for dx, dy in [(0, -1), (0, 1), (-1, 0), (1, 0)]:
            nx, ny = self.x + dx, self.y + dy
            if (
                0 <= nx < w
                and 0 <= ny < h
                and grid[ny][nx] not in (Tile.WALL, Tile.DOOR)
            ):
                if blocked and (nx, ny) in blocked:
                    continue
                d = abs(tx - nx) + abs(ty - ny)
                if d < bd:
                    bd, best = d, (nx, ny)
        if best:
            self.x, self.y = best

    def _los(self, grid, tx, ty):
        x0, y0 = self.x, self.y
        ddx, ddy = abs(tx - x0), abs(ty - y0)
        sx = 1 if tx > x0 else -1
        sy = 1 if ty > y0 else -1
        err = ddx - ddy
        h, w = grid.shape
        for _ in range(max(ddx, ddy) + 2):
            if x0 == tx and y0 == ty:
                return True
            if not (0 <= x0 < w and 0 <= y0 < h):
                return False
            if grid[y0][x0] in (Tile.WALL, Tile.DOOR) and (
                x0,
                y0,
            ) != (self.x, self.y):
                return False
            e2 = 2 * err
            if e2 > -ddy:
                err -= ddy
                x0 += sx
            if e2 < ddx:
                err += ddx
                y0 += sy
        return False

    def _d(self, ax, ay):
        return abs(ax - self.x) + abs(ay - self.y)


class ChaserEnemy:
    """Follow the agent using A* while in pursuit."""

    def __init__(self, x, y, floor, det=6):
        self.x, self.y, self.floor = x, y, floor
        self.etype = "chaser"
        self.hp = 2
        self.alive = True
        self.det = det
        self.state = "idle"
        self.timer = 0
        self.old_x, self.old_y = x, y

    def update(self, grid, apos, afloor, noise, npos):
        if not self.alive or self.floor != afloor:
            return
        self.old_x, self.old_y = self.x, self.y
        ax, ay = apos
        dist = abs(ax - self.x) + abs(ay - self.y)
        if dist <= self.det:
            self.state = "chase"
            self.timer = 15
        elif (
            noise > 5
            and npos
            and abs(npos[0] - self.x) + abs(npos[1] - self.y) <= noise
        ):
            self.state = "chase"
            self.timer = 10
        if self.state == "chase":
            path = self._astar(grid, (self.x, self.y), (ax, ay))
            if path and len(path) > 1:
                nx, ny = path[1]
                if (nx, ny) != (ax, ay):
                    self.x, self.y = nx, ny
            self.timer -= 1
            if self.timer <= 0:
                self.state = "idle"

    def _astar(self, grid, start, goal):
        h, w = grid.shape
        op = [(0, start)]
        came = {}
        gs = {start: 0}
        while op:
            _, cur = heapq.heappop(op)
            if cur == goal:
                p = [cur]
                while cur in came:
                    cur = came[cur]
                    p.append(cur)
                return p[::-1]
            for ddx, ddy in [(0, -1), (0, 1), (-1, 0), (1, 0)]:
                nx, ny = cur[0] + ddx, cur[1] + ddy
                if (
                    0 <= nx < w
                    and 0 <= ny < h
                    and grid[ny][nx] not in (Tile.WALL, Tile.DOOR)
                ):
                    tg = gs[cur] + 1
                    if (nx, ny) not in gs or tg < gs[(nx, ny)]:
                        gs[(nx, ny)] = tg
                        heapq.heappush(
                            op,
                            (
                                tg + abs(nx - goal[0]) + abs(ny - goal[1]),
                                (nx, ny),
                            ),
                        )
                        came[(nx, ny)] = cur
        return None


class SniperEnemy:
    """Charge and fire along a row or column."""

    def __init__(self, x, y, floor):
        self.x, self.y, self.floor = x, y, floor
        self.etype = "sniper"
        self.hp = 1
        self.alive = True
        self.dir = (1, 0)
        self.charge = 0
        self.cd = 0
        self.laser_path = []
        self.charging = False
        self.old_x, self.old_y = x, y

    def update(self, grid, apos, afloor, noise, npos):
        self.laser_path = []
        proj = None
        if not self.alive or self.floor != afloor:
            return proj
        self.old_x, self.old_y = self.x, self.y
        if self.cd > 0:
            self.cd -= 1
            self.charging = False
            return proj
        ax, ay = apos
        dx, dy = ax - self.x, ay - self.y
        if abs(dx) >= abs(dy) and dx != 0:
            self.dir = (1 if dx > 0 else -1, 0)
        elif dy != 0:
            self.dir = (0, 1 if dy > 0 else -1)
        in_line = (self.dir[0] != 0 and dy == 0 and dx * self.dir[0] > 0) or (
            self.dir[1] != 0 and dx == 0 and dy * self.dir[1] > 0
        )
        if in_line:
            self.charging = True
            self.charge += 1
            h, w = grid.shape
            lx, ly = self.x, self.y
            while True:
                lx += self.dir[0]
                ly += self.dir[1]
                if not (0 <= lx < w and 0 <= ly < h) or grid[ly][lx] in (
                    Tile.WALL,
                    Tile.DOOR,
                ):
                    break
                self.laser_path.append((lx, ly))
            if self.charge >= 3:
                proj = Projectile(
                    self.x,
                    self.y,
                    self.floor,
                    self.dir[0],
                    self.dir[1],
                    "sniper",
                    0,
                )
                self.charge = 0
                self.cd = 3
                self.charging = False
        else:
            self.charge = max(0, self.charge - 1)
            self.charging = False
        return proj
