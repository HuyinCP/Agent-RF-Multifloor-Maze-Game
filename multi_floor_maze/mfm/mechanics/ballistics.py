"""Bullet motion, ricochets and hit detection."""

from mfm.entities.projectile import Projectile
from mfm.env.tiles import Tile


class BallisticsEngine:
    """Advance projectiles and emit collision events."""

    def __init__(self):
        self.bullets = []

    def fire(self, x, y, f, dx, dy, owner="agent", ric=1):
        self.bullets.append(Projectile(x, y, f, dx, dy, owner, ric))

    def add(self, p):
        if p:
            self.bullets.append(p)

    def update(self, floors, enemies, agent):
        events = []
        alive = []
        for b in self.bullets:
            grid = floors[b.floor]
            h, w = grid.shape
            if not b.alive:
                continue
            b.move()
            if not (0 <= b.x < w and 0 <= b.y < h):
                b.alive = False
                continue
            if grid[b.y][b.x] in (Tile.WALL, Tile.DOOR):
                if b.ric > 0:
                    b.ric -= 1
                    if 0 <= b.x - b.dx < w and grid[b.y][b.x - b.dx] not in (
                        Tile.WALL,
                        Tile.DOOR,
                    ):
                        b.dx = -b.dx
                    else:
                        b.dy = -b.dy
                    b.x += b.dx
                    b.y += b.dy
                    if not (0 <= b.x < w and 0 <= b.y < h) or grid[b.y][b.x] in (
                        Tile.WALL,
                        Tile.DOOR,
                    ):
                        b.alive = False
                else:
                    b.alive = False
                if b.alive:
                    alive.append(b)
                continue
            if b.owner == "agent":
                for e in enemies:
                    if e.alive and e.x == b.x and e.y == b.y and e.floor == b.floor:
                        e.hp -= 1
                        if e.hp <= 0:
                            e.alive = False
                            events.append(("kill", e))
                        b.alive = False
                        break
            elif b.x == agent.x and b.y == agent.y and b.floor == agent.floor:
                events.append(("agent_hit", b))
                b.alive = False
            if b.alive:
                alive.append(b)
        self.bullets = alive
        return events

    def positions(self, f):
        return [(b.x, b.y, b.owner) for b in self.bullets if b.alive and b.floor == f]
