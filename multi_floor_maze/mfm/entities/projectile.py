"""Projectile state and movement."""


class Projectile:
    """Track the position, owner and direction of a shot."""

    __slots__ = ("alive", "dx", "dy", "floor", "owner", "ric", "x", "y")

    def __init__(self, x, y, floor, dx, dy, owner="agent", ric=0):
        self.x, self.y, self.floor = x, y, floor
        self.dx, self.dy = dx, dy
        self.owner = owner
        self.ric = ric
        self.alive = True

    def move(self):
        self.x += self.dx
        self.y += self.dy
