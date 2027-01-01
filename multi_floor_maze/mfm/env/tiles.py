"""Tile identifiers and actions for cardinal movement."""

from enum import IntEnum


class Tile(IntEnum):
    FLOOR = 0
    WALL = 1
    STAIR_UP = 3
    STAIR_DOWN = 4
    GOAL = 5
    TRAP = 6
    START = 7
    DOOR = 10
    KEY = 20
    HEALTH_PACK = 30
    AMMO_PACK = 31


DIR_DELTA = {0: (0, -1), 1: (0, 1), 2: (-1, 0), 3: (1, 0)}
